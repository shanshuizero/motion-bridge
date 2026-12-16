"""Bake contact-sensitive channels at subframe times while retaining the input sample clock."""
import numpy as np

from fbxpipe.alignment import two_bone_ik
from fbxpipe.solver import perpendicular, swing, unit
from fbxpipe.writer_full import write_pose_tracks
from rig_v2.kneeling import minimum_height, surfaces
from rig_v2.contact_fit import mesh_points, mix_rotation, roll_offsets


def turns(before,after):
    return np.stack([swing(a,b) for a,b in zip(before,after)])


def interpolate(rig,world,ticks,windows,spec,*,substeps=16):
    ticks=np.asarray(ticks,dtype=np.int64)
    if len(ticks)<2:return None
    substeps=min(substeps,int(np.min(np.diff(ticks))))
    if substeps<2:return None
    original=world[...,:3,3]
    local,offsets=rig.localize(world[...,:3,:3],original)
    pairs=len(ticks)-1
    pelvis=rig.ids["Hips"]
    ground=spec.get("reference",{}).get("ground_y_m",0.)
    shapes=mesh_points(spec,rig)
    legs={}
    for side in "LR":
        if not all(k+"_"+side in rig.ids for k in ("Thigh","Calf","Foot")):
            continue
        ids=[rig.ids[k+"_"+side] for k in ("Thigh","Calf","Foot")]
        if rig.parents[ids[1]]!=ids[0] or rig.parents[ids[2]]!=ids[1]:
            continue
        pivot=np.full(pairs,-1)
        folded=np.zeros(pairs,bool)
        for event in windows:
            if event["foot"]!=side:continue
            span=slice(event["start"],event["end"])
            if event["source"]=="stationary_bilateral_kneel":
                folded[span]=True
            else:
                pivot[span]=rig.skeleton.index[event["joint"]]
        geo=surfaces(spec,rig,side)
        if shapes:
            geo=dict(v for k,v in shapes.items() if k.endswith("_"+side.lower()) and
                     k.startswith(("thigh_surface","shin_surface","hindfoot","forefoot")))
        foot_geo={j:v for j,v in geo.items() if j not in ids[:2]}
        legs[side]=ids,pivot,folded,geo,foot_geo
    if not legs or pairs<1:
        return None
    joints=sorted({pelvis}|{j for ids,*_ in legs.values() for j in ids}|
                  {rig.ids["Ball_"+s] for s in legs if "Ball_"+s in rig.ids})
    arms={}
    for side in "LR":
        geo=dict(v for k,v in shapes.items() if k.endswith("_"+side.lower()) and
                 k.startswith(("upper_arm_surface","forearm_surface","hand_surface")))
        if geo and all(n+"_"+side in rig.ids for n in ("UpperArm","LowerArm","Hand")):
            ids=[rig.ids[n+"_"+side] for n in ("UpperArm","LowerArm","Hand")]
            arms[side]=ids,geo
            joints.extend(ids)
    joints=sorted(set(joints))
    roll={side:roll_offsets(world,leg[0][2],leg[-1],substeps,include_height=True)
          for side,leg in legs.items() if (leg[1]>=0).any()}
    n=pairs*substeps+1
    out=np.empty((n,len(joints),4,4))
    out[::substeps]=world[:,joints]
    bake_ticks=np.empty(n,np.int64)
    bake_ticks[::substeps]=ticks
    for step in range(1,substeps):
        frac=step/substeps
        alpha=lambda a:(1.-frac)*a[:-1]+frac*a[1:]
        li=mix_rotation(local[:-1],local[1:],frac)
        off=alpha(offsets)
        sample=rig.fk(li,off)
        # Fix the bilateral knee locations using the smallest pelvis motion
        # consistent with the two thigh lengths at this subframe.
        shift=np.zeros((pairs,3))
        if len(legs)==2:
            mask=legs["L"][2]&legs["R"][2]
            if np.any(mask):
                hips=[legs[s][0][0] for s in "LR"]
                knees=[legs[s][0][1] for s in "LR"]
                target=alpha(original[:,knees])[mask]
                lengths=alpha(np.linalg.norm(original[:,hips]-original[:,knees],axis=-1))[mask]
                change=np.zeros((mask.sum(),3))
                for _ in range(6):
                    edge=sample[...,:3,3][mask][:,hips]+change[:,None]-target
                    jac=unit(edge)
                    residual=lengths-np.linalg.norm(edge,axis=-1)
                    if abs(residual).max()<1e-9:break
                    jt=jac.transpose(0,2,1)
                    delta=(jt@np.linalg.solve(jac@jt+1e-8*np.eye(2),residual[...,None]))[...,0]
                    change+=unit(delta)*np.minimum(np.linalg.norm(delta,axis=1,keepdims=True),.008)
                shift[mask]=change
        # A planted ankle can be reachable at both original keys yet exceed
        # the authored knee reach along the interpolated pelvis arc.
        reach_constraints=[]
        for side,(path,bottom) in roll.items():
            (h,k,a),pivot,folded,*_=legs[side]
            use=(pivot>=0)&~folded
            if not use.any():continue
            from rig_v2.fk_intent import extension_limit
            lengths=[np.linalg.norm(rig.rest[k]-rig.rest[h]),np.linalg.norm(rig.rest[a]-rig.rest[k])]
            goal=alpha(original[:,a])+path[step]-frac*path[-1]
            goal[:,1]=ground-bottom[step]
            reach_constraints.append((sample[:,h,:3,3]-goal,extension_limit(rig,"leg_"+side,lengths),use))
        for _ in range(24):
            delta=np.zeros_like(shift)
            for edge,reach,use in reach_constraints:
                ray=edge+shift
                deficit=np.maximum(np.linalg.norm(ray,axis=1)-reach,0.)*use
                delta-=unit(ray)*deficit[:,None]
            if np.max(abs(delta))<1e-8:break
            shift+=.65*delta
        mount=rig.parents[pelvis]
        off[:,pelvis]+=(sample[:,mount,:3,:3].transpose(0,2,1)@shift[...,None])[...,0] if mount>=0 else shift
        sample=rig.fk(li,off)
        for side,(ids,pivot,folded,geo,foot_geo) in legs.items():
            h,k,a=ids
            pos=sample[...,:3,3]
            foot=mix_rotation(world[:-1,a,:3,:3],world[1:,a,:3,:3],frac)
            ball=rig.ids.get("Ball_"+side)
            if ball is not None and rig.parents[ball]==a:
                ball_world=mix_rotation(world[:-1,ball,:3,:3],world[1:,ball,:3,:3],frac)
                li[:,ball]=foot.transpose(0,2,1)@ball_world
            li[:,a]=sample[:,k,:3,:3].transpose(0,2,1)@foot
            sample=rig.fk(li,off);pos=sample[...,:3,3]
            goal=pos[:,a].copy()
            use=pivot>=0
            if use.any():
                path,_=roll[side]
                travel=alpha(original[:,a])+path[step]-frac*path[-1]
                goal[np.ix_(use,[0,2])]=travel[np.ix_(use,[0,2])]
                goal[use,1]+=ground-minimum_height(sample[use],foot_geo)
            low=minimum_height(sample,foot_geo)
            goal[~use,1]+=np.maximum(ground-low[~use],0.)
            goal[folded]=alpha(original[:,a])[folded]
            apply=(pivot>=0)|folded|(low<ground-1e-8)
            if not apply.any():continue
            hip,knee,ankle=(pos[apply,j] for j in ids)
            chord=unit(goal[apply]-hip)
            mid=alpha(original[:,k])[apply]
            pole=unit(perpendicular(mid-hip,chord))
            lengths=np.stack((np.linalg.norm(knee-hip,axis=1),np.linalg.norm(ankle-knee,axis=1)),axis=1)
            new_knee,new_foot=two_bone_ik(hip,goal[apply],lengths,pole)
            thigh=turns(knee-hip,new_knee-hip)@sample[apply,h,:3,:3]
            shin=turns(ankle-knee,new_foot-new_knee)@sample[apply,k,:3,:3]
            fixed=folded[apply]
            if fixed.any():
                shin[fixed]=mix_rotation(world[:-1,k,:3,:3][folded],world[1:,k,:3,:3][folded],frac)
            li[apply,h]=sample[apply,rig.parents[h],:3,:3].transpose(0,2,1)@thigh
            li[apply,k]=thigh.transpose(0,2,1)@shin
            li[apply,a]=shin.transpose(0,2,1)@foot[apply]
        sample=rig.fk(li,off)
        if arms:
            from rig_v2.fk_intent import refit_leg
            for side,(ids,geo) in arms.items():
                for _ in range(6):
                    low=minimum_height(sample,geo)
                    mask=low<ground-1e-7
                    if not mask.any():break
                    h,k,a=ids
                    goal=sample[mask,a,:3,3].copy()
                    goal[:,1]+=ground-low[mask]
                    lengths=[np.linalg.norm(rig.rest[k]-rig.rest[h]),np.linalg.norm(rig.rest[a]-rig.rest[k])]
                    refit_leg(rig,sample,li,"arm_"+side,ids,lengths,mask,sample[mask,h,:3,3],goal,sample[mask,a,:3,:3])
                    sample=rig.fk(li,off)
        low=np.minimum.reduce([minimum_height(sample,d[3]) for d in legs.values()])
        sample[...,1,3]+=np.maximum(ground-low,0.)[:,None]
        out[step::substeps]=sample[:,joints]
        bake_ticks[step::substeps]=ticks[:-1]+(np.diff(ticks)*step)//substeps
    return bake_ticks,joints,out


def write_native(scene,stack,bake,rig,nodes,animated,unit):
    if bake is None:return
    ticks,ids,poses=bake
    tracks={}
    for col,j in enumerate(ids):
        node=nodes.get(rig.skeleton.names[j])
        if node is None or node.GetName() not in animated:continue
        v=poses[:,col].copy()
        v[:,:3,3]/=unit
        tracks[node.GetName()]=(node,v)
    write_pose_tracks(scene,stack.GetMember(0),ticks,tracks,translation_nodes={nodes[rig.slots["Hips"]].GetName()})
