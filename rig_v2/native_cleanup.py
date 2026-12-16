"""Batch source-rig contact cleanup for named Biped takes, using the FBX SDK."""
from pathlib import Path
from hashlib import sha256
import json
import re
from tempfile import TemporaryDirectory

import numpy as np
from fbxpipe.core import FbxFile, build_skeleton_from_global, ticks_per_second, time_from_ticks, q_from_fbx_matrix, fbx_matrix_np
from fbxpipe.solver import Rig, matrices, quaternions, unit, angle, derivatives, perpendicular
from fbxpipe.alignment import two_bone_ik
from fbxpipe.writer_full import write_pose_tracks, export_scene
from rig_v2 import contact_bake, contact_fit, fk_intent, ground_bake
from rig_v2.kneeling import runs
from rig_v2.leg_intent import transported, cone
from rig_v2.source_contact import fit_native_hinges
from rig_v2.native_clearance import bind_profile,leg_clearance,separate_knees,repair_isolated_arm_poles

def clean_name(name):
    return re.sub(r"[^a-z0-9]", "",re.sub(r"FBXASC(\d{3})",lambda m:chr(int(m[1])),name.split(":")[-1]).lower())

def source_rig(f):
    sk=f.canonical_rest_skeleton()
    pelvis=[n for n in sk.names if re.fullmatch(r"(?:bone)?bip\d+pelvis",clean_name(n))]
    if len(pelvis)!=1:raise ValueError("Expected one identifiable Biped pelvis")
    def resolve(end):
        hits=[n for n in sk.names if pelvis[0] in sk.chain(n) and clean_name(n).endswith(end.lower())]
        if len(hits)>1:raise ValueError(f"Ambiguous {end}: {hits}")
        return hits[0] if hits else None
    slots={"Hips":pelvis[0],"Spine1":resolve("spine"),"Neck":resolve("neck"),"Head":resolve("head")}
    for side in "LR":
        for role,node in (("Thigh","Thigh"),("Calf","Calf"),("Foot","Foot"),("Ball","Toe0"),("Toe","Toe0Nub"),
                          ("Clavicle","Clavicle"),("UpperArm","UpperArm"),("LowerArm","Forearm"),("Hand","Hand")):
            slots[role+"_"+side]=resolve(side+node)
    if any(not name for slot,name in slots.items() if not slot.startswith("Toe_")):
        raise ValueError(f"Incomplete humanoid chains: {slots}")
    worlds,rest=sk.fk()
    names=[n for n in sk.names if n in slots.values()]
    parents={n:next((p for p in sk.chain(n)[-2::-1] if p in names and p!=n),None) for n in names}
    ids=[sk.index[n] for n in names]
    sub=build_skeleton_from_global(names,parents,dict(zip(names,rest[ids])),dict(zip(names,quaternions(worlds[ids,:3,:3]))))
    rig=Rig(sub,{n:s for s,n in slots.items()},single_toe_heading=True)
    for side in "LR":
        seq=[rig.ids[k+"_"+side] for k in ("Thigh","Calf","Foot","Ball")]
        if [rig.parents[j] for j in seq]!=[rig.ids["Hips"],*seq[:-1]]:
            raise ValueError(f"Unexpected Biped leg hierarchy on {side}")
        arm=[rig.ids[k+"_"+side] for k in ("Clavicle","UpperArm","LowerArm","Hand")]
        if [rig.parents[j] for j in arm[1:]]!=arm[:-1]:
            raise ValueError(f"Unexpected Biped arm hierarchy on {side}")
    mount=f.bone_by_name[pelvis[0]].node.GetParent()
    if not mount or clean_name(mount.GetName())!=clean_name(pelvis[0])[:-6]:
        raise ValueError("Could not verify the Biped COM directly above the pelvis")
    rig.native_com=mount.GetName()
    return rig

def sample(f,stack,rig,ticks,joints=None):
    f.set_stack(stack)
    times=[time_from_ticks(int(t)) for t in ticks]
    w=np.broadcast_to(np.eye(4),(len(ticks),len(rig.skeleton.names),4,4)).copy()
    basis=f.axis_to_canonical()
    for j in (range(len(rig.skeleton.names)) if joints is None else joints):
        node=f.bone_by_name[rig.skeleton.names[j]].node
        # Autodesk reuses the evaluated matrix buffer between time queries.
        positions=[];orientations=[]
        for t in times:
            matrix=node.EvaluateGlobalTransform(t)
            positions.append(tuple(matrix.GetT())[:3])
            orientations.append(q_from_fbx_matrix(matrix))
        w[:,j,:3,3]=np.asarray(positions)@basis.T*f.meters_per_unit
        w[:,j,1,3]-=getattr(rig,"ground_y_m",0.)
        w[:,j,:3,:3]=basis@matrices(orientations)@basis.T
    return w

def foot_shapes(rig,w):
    spec={"reference":{"ground_y_m":0.},"proxy_meshes":{}}
    for side in "LR":
        a,b=[rig.ids[k+"_"+side] for k in ("Foot","Ball")]
        ray=w[:,b,:3,3]-w[:,a,:3,3]
        length=np.median(np.linalg.norm(ray,axis=1))
        tip=rig.ids.get("Toe_"+side)
        # A flat forefoot has its toe extension parallel to the floor.
        # With a single toe witness use the observed ankle-to-ball pitch of a planted foot.
        low=w[:,a,1,3]<=np.quantile(w[:,a,1,3],.52)
        criterion=(abs((w[:,tip,1,3]-w[:,b,1,3])) if tip is not None else abs(ray[:,1]+.52*length))
        idx=np.flatnonzero(low)[np.argmin(criterion[low])]
        axis=ray[idx].copy();axis[1]=0.;axis=unit(axis)
        up=np.array([0.,1.,0.]);flat=np.stack([np.cross(up,axis),up,axis],axis=1)
        forward_extent=np.linalg.norm(w[idx,tip,:3,3]-w[idx,b,:3,3]) if tip is not None else .30*length
        for role,j,center,radii in (
            ("hindfoot",a,-.23*length*axis+up*(ray[idx,1]-.005),[.21*length,.010,.20*length]),
            ("forefoot",b,axis*.43*forward_extent-up*.004,[.26*length,.011,.70*forward_extent])):
            inv=w[idx,j,:3,:3].T
            spec["proxy_meshes"][role+"_"+side.lower()]=dict(parent=rig.skeleton.names[j],local_center_m=inv@center,
                local_axes=inv@flat,radii_m=radii)
    return spec

def geometry(spec,rig):
    shapes=contact_fit.mesh_points(spec,rig)
    return {s:dict(v for k,v in shapes.items() if k.endswith("_"+s.lower())) for s in "LR"}


def support_geometry(rig, geometry, side, method):
    role={"confirmed_heel":"Foot","confirmed_forefoot":"Ball","predicted_heel":"Foot","predicted_forefoot":"Ball"}.get(method)
    if role is None:
        return geometry[side]
    joint=rig.ids[role+"_"+side]
    if joint not in geometry[side]:
        raise ValueError(f"Missing {side} {role} contact surface")
    return {joint:geometry[side][joint]}

def low_motion_windows(w,rig,geo,time):
    windows=[]
    for side in "LR":
        ankle=rig.ids["Foot_"+side];ball=rig.ids["Ball_"+side]
        vertices=contact_fit.surface_vertices(w,geo[side]);height=vertices[...,1].min(axis=1)
        j=((vertices[1:,:,1]+vertices[:-1,:,1])/2).argmin(axis=1)
        step=(vertices[1:]-vertices[:-1])[np.arange(len(j)),j]
        # Allow captured drift around planted toes, but keep high-speed travel and pivots with moving contact free.
        speed=np.linalg.norm(step[:,[0,2]],axis=1)/np.diff(time)
        vheight=np.abs(np.diff(height))/np.diff(time)
        near=np.maximum(height[1:],height[:-1])<.055
        active=near&(speed<.62)&(vheight<.37)
        for a,b in list(runs(~active)):
            if a and b<len(active) and b-a<=2 and near[a:b].all() and speed[a:b].max()<.95 and vheight[a:b].max()<.55:
                active[a:b]=True
        for a,b in runs(active):
            if b-a<3 or np.percentile(speed[a:b],25)>.37:continue
            if windows and windows[-1][0]==side:
                _,first,end,*_=windows[-1]
                if a-end<=2 and np.max(height[end-1:a+1])<.065 and np.sum(speed[end-1:a]*np.diff(time)[end-1:a])<.05:
                    a=first
                    windows.pop()
            windows.append((side,a,b+1,ball,w[a,ball,:3,3].copy(),"observed_native_sole"))
    return windows

def smooth_fixed(points,fixed,rate):
    """Fit a zero-phase trajectory with exact planted samples and a jerk penalty."""
    n=len(points)
    bands=np.zeros((4,n))
    bands[0]=1.
    for coeff,weight in (([1,-2,1],3.*(rate/30.)**4),([-1,3,-3,1],12.*(rate/30.)**6)):
        count=n-len(coeff)+1
        if count<=0:continue
        for i,a in enumerate(coeff):
            for j in range(i,len(coeff)):
                bands[j-i,i:i+count]+=weight*a*coeff[j]
    rhs=points.copy()
    for d in range(1,min(n,4)):
        values=bands[d,:n-d]
        rhs[d:]-=(values*fixed[:-d])[:,None]*points[:-d]
        rhs[:-d]-=(values*fixed[d:])[:,None]*points[d:]
        values[fixed[d:]|fixed[:-d]]=0.
    bands[0,fixed]=1.
    rhs[fixed]=points[fixed]
    # Eliminate only the three adjacent rows. Memory and time grow linearly.
    for i in range(n):
        width=min(4,n-i)
        for d in range(1,width):
            factor=bands[d,i]/bands[0,i]
            bands[:width-d,i+d]-=factor*bands[d:width,i]
            rhs[i+d]-=factor*rhs[i]
    out=rhs
    for i in reversed(range(n)):
        width=min(4,n-i)
        out[i]=(rhs[i]-bands[1:width,i]@out[i+1:i+width])/bands[0,i]
    return out

def bend_plane(points):
    upper=points[:,1]-points[:,0]
    chord=unit(points[:,2]-points[:,0])
    normal=perpendicular(upper,chord)
    valid=(np.linalg.norm(normal,axis=1)>.04*np.linalg.norm(upper,axis=1))&(np.linalg.norm(chord,axis=1)>.5)
    return chord,unit(normal),valid


def support_pole(source, fitted, chord, proposed):
    # A translated endpoint can move past a smoothed knee even when the authored
    # bend plane barely turns. Carry that plane onto the new hip-to-ankle chord.
    ref,observed,valid=bend_plane(source)
    if len(source)>2:
        # Compare planes on the middle chord so a fast-moving leg can turn as a unit.
        prev=transported(ref[1:-1],ref[:-2],observed[:-2])
        following=transported(ref[1:-1],ref[2:],observed[2:])
        isolated=(valid[:-2]&valid[1:-1]&valid[2:]&(angle(prev,following)<25)
                  &(angle(prev,observed[1:-1])>110)&(angle(following,observed[1:-1])>110))
        observed[np.flatnonzero(isolated)+1]=unit((prev+following)[isolated])
    prior,direction,known=bend_plane(fitted)
    measured=transported(chord,ref,observed)
    fitted_pole=transported(chord,prior,direction)
    guide=np.where(valid[:,None],measured,fitted_pole)
    limit=cone(proposed,guide,np.deg2rad(20.))
    gain=np.clip((45.-angle(proposed,guide))/30.,0.,1.)
    gain=(gain*gain*(3.-2.*gain))[:,None]
    limit=guide+gain*(limit-guide)
    return np.where((valid|known)[:,None],unit(limit),proposed)


def smooth_support_edges(rig,w,geo,legs,windows,clock,authored):
    """Ease into and out of the locked footprints without displacing a contact."""
    fixed=np.zeros(len(w),bool);fixed[[0,-1]]=True
    rate=1./np.median(np.diff(clock));pos=w[...,:3,3]
    local,offset=rig.localize(w[...,:3,:3],pos)
    center=smooth_fixed(pos[:,rig.root],fixed,rate)
    shift=center-pos[:,rig.root]
    shift=unit(shift)*np.minimum(np.linalg.norm(shift,axis=1,keepdims=True),.018)
    targets={}
    for s,ids in legs.items():
        h,k,a=ids;mask=fixed.copy()
        for side,first,end,*_ in windows:
            if s==side:mask[first:end]=True
        goal=smooth_fixed(pos[:,a],mask,rate)
        low=contact_fit.surface_vertices(w,geo[s])[...,1].min(axis=1)
        goal[:,1]=np.maximum(goal[:,1],pos[:,a,1]-low)
        lengths=np.stack([np.linalg.norm(pos[:,k]-pos[:,h],axis=1),np.linalg.norm(pos[:,a]-pos[:,k],axis=1)],axis=1)
        ah,ak,aa=[authored[:,j,:3,3] for j in ids]
        bend=np.clip(angle(ak-ah,aa-ak)-2.,0.,55.)
        reach=np.sqrt((lengths**2).sum(axis=1)+2.*lengths.prod(axis=1)*np.cos(np.deg2rad(bend)))
        reach=np.minimum(reach,fk_intent.extension_limit(rig,"leg_"+s,lengths.mean(axis=0)))
        targets[s]=(goal,smooth_fixed(pos[:,k],fixed,rate),reach)
    lower=np.zeros(len(w))
    for s,(goal,_,reach) in targets.items():
        ray=pos[:,legs[s][0]]+shift-goal
        ceiling=np.sqrt(np.maximum(0.,reach**2-(ray[:,[0,2]]**2).sum(axis=1)))
        lower=np.maximum(lower,ray[:,1]-ceiling)
    # Ease common height changes across the extension and recovery of the knee.
    radius=max(1,round(.065*rate))
    pad=np.pad(lower,radius,mode="edge")
    envelope=np.maximum.reduce([pad[i:i+len(w)] for i in range(2*radius+1)])
    shift[:,1]-=np.convolve(np.pad(envelope,radius,mode="edge"),np.ones(2*radius+1)/(2*radius+1),mode="valid")
    # Both limbs share one pelvis. Stay inside both reachable volumes before fitting the poles.
    for _ in range(24):
        delta=np.zeros_like(shift)
        for s,(goal,_,reach) in targets.items():
            ray=pos[:,legs[s][0]]+shift-goal
            delta-=unit(ray)*np.maximum(np.linalg.norm(ray,axis=1)-reach,0.)[:,None]
        if np.max(abs(delta))<1e-8:break
        shift+=.65*delta
    offset[:,rig.root]+=shift
    for s,(goal,middle,_) in targets.items():
        h,k,a=legs[s];hip=pos[:,h]+shift
        lengths=np.stack([np.linalg.norm(pos[:,k]-pos[:,h],axis=1),np.linalg.norm(pos[:,a]-pos[:,k],axis=1)],axis=1)
        chord=unit(goal-hip)
        pole=unit(perpendicular(middle-hip,chord))
        backup=unit(perpendicular(pos[:,k]-pos[:,h],chord))
        pole=np.where((pole*backup).sum(axis=1,keepdims=True)>.25,pole,backup)
        pole=support_pole(authored[...,:3,3][:,[h,k,a]],pos[:,[h,k,a]],chord,pole)
        knee,ankle=two_bone_ik(hip,goal,lengths,pole)
        upper=fk_intent.aim(pos[:,k]-pos[:,h],knee-hip,w[:,h,:3,:3])
        shin=fk_intent.aim(pos[:,a]-pos[:,k],ankle-knee,w[:,k,:3,:3])
        local[:,h]=w[:,rig.parents[h],:3,:3].transpose(0,2,1)@upper
        local[:,k]=upper.transpose(0,2,1)@shin
        local[:,a]=shin.transpose(0,2,1)@w[:,a,:3,:3]
    return rig.fk(local,offset)

def repair(f,rg,original,time,ticks,stack,spec,windows,binding=None):
    w=original.copy()
    geo=geometry(spec,rg)
    leg_ids={s:[rg.ids[k+"_"+s] for k in ("Thigh","Calf","Foot")] for s in "LR"}
    local,offset=rg.localize(w[...,:3,:3],w[...,:3,3])
    events=np.zeros(len(time),bool)
    for _,a,b,*_ in windows:events[[a,b-1]]=True
    # Smooth short oscillations in local axes. Keep the pitch release and upper-body channels authored.
    for j in sum(leg_ids.values(),[]):
        axes=local[:,j].transpose(0,2,1)*.35
        smooth=fk_intent.gaussian(axes,time,np.ones(axes.shape[:2],bool),events,[],cap_m=.010)
        u,_,v=np.linalg.svd(smooth.transpose(0,2,1))
        u[:,:,-1]*=np.linalg.det(u@v)[:,None]
        local[:,j]=u@v
    w=rg.fk(local,offset)
    # Estimate a shared vertical correction from both surfaces. During a flight interpolate
    # between neighboring stance heights so airborne motion retains its clearance.
    observed=np.full((len(time),2),np.nan)
    for side,a,b,*_ in windows:
        vert=contact_fit.surface_vertices(w[a:b],geo[side])
        observed[a:b,"LR".index(side)]=vert[...,1].min(axis=1)
    valid=np.isfinite(observed).any(axis=1)
    low=np.minimum.reduce([contact_fit.surface_vertices(w,g)[...,1].min(axis=1) for g in geo.values()])
    height=np.interp(time,time[valid],np.nanmin(observed[valid],axis=1)) if valid.any() else np.zeros_like(time)
    radius=4
    weights=np.exp(-.5*(np.arange(-radius,radius+1)/1.45)**2);weights/=weights.sum()
    height=np.minimum(np.convolve(np.pad(height,radius,mode="edge"),weights,mode="valid"),low)
    offset[:,rg.root,1]-=height
    w=rg.fk(local,offset)
    soles={s:(ids[-1],list(geo[s])) for s,ids in leg_ids.items()}
    chains={}
    for side,ids in leg_ids.items():
        hip,knee,ankle=(original[:,j,:3,3] for j in ids)
        lengths=np.median(np.stack((np.linalg.norm(knee-hip,axis=1),np.linalg.norm(ankle-knee,axis=1))),axis=1)
        # The FBX default can itself be a pitched pose. Its knee bend is not a minimum allowed flexion.
        ref=rg.reference_planes["leg_"+side]
        ref["flexion_deg"]=min(ref["flexion_deg"],float(np.percentile(angle(knee-hip,ankle-knee),1)),8.)
        chains["leg_"+side]=(ids,None,lengths)
    support=np.ones(w.shape[:2],bool)
    solved,events,_=contact_fit.fit_floor(rg,spec,w,chains,soles,windows,time,[],np.ones((len(w),2),bool),
                                          np.zeros(len(w)),fk_intent.refit_leg,fk_intent.extension_limit,support)
    contact=[dict(foot=s,start=a,end=b-1,joint=rg.skeleton.names[j],source=reason) for s,a,b,j,_,reason in events]
    solved=smooth_support_edges(rg,solved,geo,leg_ids,windows,time,original)
    solved=separate_knees(rg,solved,leg_ids,spec["leg_clearance_m"],
                          1./np.median(np.diff(time)),garment=binding is not None)
    dense,ids,poses=contact_bake.interpolate(rg,solved,ticks,contact,spec,substeps=16)
    # A reference mesh supplies contact geometry. Its hinge axes belong to that rig.
    fit_native_hinges(f,rg,poses,ids)
    # Preserve source offsets and auxiliary nodes. Write shared translation on the Biped COM.
    driven={rg.ids["Hips"],*sum(leg_ids.values(),[])}
    basis=f.axis_to_canonical()
    tracks={}
    for col,j in enumerate(ids):
        if j not in driven:continue
        n=rg.skeleton.names[j];v=poses[:,col].copy()
        v[:,1,3]+=getattr(rg,"ground_y_m",0.)
        v[:,:3,:3]=basis.T@v[:,:3,:3]@basis;v[:,:3,3]=v[:,:3,3]@basis/f.meters_per_unit
        tracks[n]=(f.bone_by_name[n].node,v)
    pelvis=rg.slots["Hips"]
    pelvis_node,poses=tracks[pelvis]
    driver=f.bone_by_name[rg.native_com].node;parent=driver.GetParent()
    times=[time_from_ticks(int(t)) for t in dense]
    translations=[]
    for t,want in zip(times,poses):
        observed=np.asarray(tuple(pelvis_node.EvaluateGlobalTransform(t).GetT())[:3])
        delta=np.linalg.solve(fbx_matrix_np(parent.EvaluateGlobalTransform(t))[:3,:3],want[:3,3]-observed)
        translations.append(np.asarray(tuple(driver.EvaluateLocalTranslation(t))[:3])+delta)
    values=np.array(translations)
    layer=stack.GetMember(0)
    for col,axis in enumerate("XYZ"):
        curve=driver.LclTranslation.GetCurve(layer,axis,True)
        curve.KeyModifyBegin()
        for key in reversed(range(curve.KeyGetCount())):
            if dense[0]<=curve.KeyGetTime(key).Get()<=dense[-1]:curve.KeyRemove(key)
        for t,value in zip(times,values[:,col]):
            k=curve.KeyAdd(t)[0];curve.KeySetValue(k,float(value))
            curve.KeySetInterpolation(k,f.fbx.FbxAnimCurveDef.EInterpolationType.eInterpolationLinear)
        curve.KeyModifyEnd()
    write_pose_tracks(f.scene,layer,dense,{n:t for n,t in tracks.items() if n!=pelvis},
                      replace_interval=True,translation_nodes=set())
    arm_repairs={}
    for side in "LR":
        arm_names=[rg.slots[part+"_"+side] for part in ("UpperArm","LowerArm","Hand")]
        arms=[rg.skeleton.index[name] for name in arm_names]
        arm_poses=original[:,arms].copy()
        corrected=repair_isolated_arm_poles(arm_poses)
        arm_repairs[side]=corrected
        if not corrected:continue
        # The COM correction translates every arm joint by the same amount.
        delta=sample(f,stack,rg,ticks,arms[:1])[:,arms[0],:3,3]-original[:,arms[0],:3,3]
        arm_poses[:,:,:3,3]+=delta[:,None]
        fit_native_hinges(f,rg,arm_poses,arms,chains=(("UpperArm","LowerArm","Hand"),))
        arm_tracks={}
        for col,name in enumerate(arm_names):
            tr=arm_poses[:,col].copy()
            tr[:,1,3]+=getattr(rg,"ground_y_m",0.)
            tr[:,:3,:3]=basis.T@tr[:,:3,:3]@basis;tr[:,:3,3]=tr[:,:3,3]@basis/f.meters_per_unit
            arm_tracks[name]=(f.bone_by_name[name].node,tr)
        mask=np.zeros(len(ticks),bool)
        for i in corrected:mask[max(0,i-1):i+2]=True
        for a,b in runs(mask):
            segment={name:(node,tr[a:b]) for name,(node,tr) in arm_tracks.items()}
            write_pose_tracks(f.scene,layer,ticks[a:b],segment,replace_interval=True,translation_nodes=set())
    return tracks,dense,arm_repairs

def subframe_samples(file,stack,rig,ticks,density,joints):
    # Adjacent blocks share an endpoint so every source interval contributes once.
    for start in range(0,len(ticks)-1,32):
        block=ticks[start:start+33]
        clock=np.r_[(block[:-1,None]+np.diff(block)[:,None]*np.arange(density)//density).ravel(),block[-1]]
        yield start*density,clock,sample(file,stack,rig,clock,joints)


def metrics(file,stack,rig,geo,windows,ticks,base,density):
    legs={s:[rig.ids[k+"_"+s] for k in ("Thigh","Calf","Foot")] for s in "LR"}
    needed={j for side in "LR" for j in (*legs[side],*geo[side])}
    needed.update(j for k,j in rig.ids.items() if k.startswith("Toe_"))
    result={s:{"min_proxy_mm":np.inf,"min_landmark_mm":np.inf} for s in "LR"}
    spacing=np.inf
    records=[dict(side=s,frames=[a,b],method=method,sum_sq=0.,count=0,max_clearance_mm=-np.inf)
             for s,a,b,_,_,method in windows]
    for start,clock,w in subframe_samples(file,stack,rig,ticks,density,needed):
        spacing=min(spacing,float(leg_clearance(w[...,:3,3],legs).min()))
        for side in "LR":
            v=contact_fit.surface_vertices(w,geo[side])
            y=v[...,1].min(axis=1)*1000.
            bones=[j for k,j in rig.ids.items() if k.endswith("_"+side) and k.split("_")[0] in ("Foot","Toe","Ball","Calf")]
            result[side]["min_proxy_mm"]=min(result[side]["min_proxy_mm"],float(y.min()))
            result[side]["min_landmark_mm"]=min(result[side]["min_landmark_mm"],float(w[:,bones,1,3].min()*1000.))
            for row in records:
                if row["side"]!=side:continue
                a,b=row["frames"]
                lo=max(0,a*density-start);hi=min(len(clock),(b-1)*density-start+1)
                if hi-lo<2:continue
                geom=support_geometry(rig,geo,side,row["method"])
                points=v[lo:hi] if geom is geo[side] else contact_fit.surface_vertices(w[lo:hi],geom)
                j=(points[1:,:,1]+points[:-1,:,1]).argmin(axis=1)
                step=np.diff(points,axis=0)[np.arange(len(j)),j]
                dt=np.diff(clock[lo:hi])/ticks_per_second()
                row["sum_sq"]+=float(((step[:,[0,2]]/dt[:,None])**2).sum())
                row["count"]+=len(dt)
                row["max_clearance_mm"]=max(row["max_clearance_mm"],float(points[:,:,1].min(axis=1).max()*1000))
    for row in records:row["rms_mps"]=float(np.sqrt(row.pop("sum_sq")/row.pop("count")))
    jerk=[np.linalg.norm(derivatives(base[:,legs[s][1],:3,3],ticks/ticks_per_second())["jerk_mps3"],axis=1) for s in "LR"]
    measured=np.concatenate([v[2:-2] if len(v)>4 else v for v in jerk])
    result.update(windows=records,knee_jerk_p95_mps3=float(np.percentile(measured,95)),min_leg_spacing_m=spacing)
    return result


def mapped_source_rig(file, skeleton, mapping):
    """Construct the analysis chains from actual node ancestry; write back on the full scene."""
    from product.workflow import validate_mapping
    slots = validate_mapping(skeleton, mapping).copy()
    for side in "LR":
        toe = slots.get("Toe_"+side)
        if "Ball_"+side not in slots and toe and clean_name(toe).endswith(("toe0", "toebase", "toes")):
            slots["Ball_"+side] = slots.pop("Toe_"+side)
    required = [part+"_"+side for side in "LR"
                for part in ("Thigh","Calf","Foot","Ball","UpperArm","LowerArm","Hand")]
    missing = [slot for slot in required if slot not in slots]
    if missing:
        raise ValueError("Missing observed joints for native contact repair: " + ", ".join(missing))
    pelvis = slots["Hips"]
    thighs = [slots["Thigh_"+side] for side in "LR"]
    driver = pelvis
    if not all(pelvis in skeleton.chain(n) for n in thighs):
        driver = skeleton.by_name[pelvis].parent
        if not driver or not all(driver in skeleton.chain(n) for n in thighs):
            raise ValueError("No common carrier for both legs and pelvis")
    elif slots.get("motion_root") == skeleton.by_name[pelvis].parent and re.fullmatch(
            r"(?:bone)?bip\d+", clean_name(slots.get("motion_root") or "")):
        driver = slots["motion_root"]
    slots.pop("motion_root", None)
    names = [n for n in skeleton.names if n in slots.values()]
    parents = {n:next((p for p in skeleton.chain(n)[-2::-1] if p in names), None) for n in names}
    for thigh in thighs:
        parents[thigh] = pelvis
    # A sibling leg may precede the pelvis in SDK traversal order.
    names.sort(key=lambda n: (n != pelvis, len(skeleton.chain(n))))
    worlds, positions = skeleton.fk()
    ids = [skeleton.index[n] for n in names]
    reduced = build_skeleton_from_global(names, parents, dict(zip(names, positions[ids])),
                                         dict(zip(names, quaternions(worlds[ids,:3,:3]))))
    rig = Rig(reduced, {n:s for s,n in slots.items()}, single_toe_heading=True)
    for side in "LR":
        for parts in (("Thigh","Calf","Foot","Ball"), ("UpperArm","LowerArm","Hand")):
            seq = [rig.ids[p+"_"+side] for p in parts]
            if [rig.parents[i] for i in seq[1:]] != seq[:-1]:
                raise ValueError(f"Invalid reduced {side} chain: {parts}")
    rig.native_com = driver
    return rig


def untouched_take_digest(scene, selected):
    """Fingerprint authored TRS curves of every other stack on the original SDK clock."""
    import struct
    result = sha256()
    for stack in scene.stacks:
        if stack.GetName() == selected:
            continue
        result.update(repr((stack.GetName(),scene.take_ticks(stack),stack.GetMemberCount())).encode())
        for idx in range(stack.GetMemberCount()):
            layer = stack.GetMember(idx)
            for node in scene.nodes:
                for channel in ("LclTranslation","LclRotation","LclScaling"):
                    for axis in "XYZ":
                        curve = getattr(node,channel).GetCurve(layer,axis)
                        if curve is None or not curve.KeyGetCount():
                            continue
                        result.update(repr((idx,layer.GetName(),node.GetName(),channel,axis)).encode())
                        for k in range(curve.KeyGetCount()):
                            result.update(struct.pack("<qfI",curve.KeyGetTime(k).Get(),curve.KeyGetValue(k),
                                                      curve.KeyGetInterpolation(k).value))
    return result.hexdigest()


def channel_signatures(scene, stack):
    """Capture local TRS defaults and key clocks, values and interpolation on the selected layer."""
    import struct
    layer=stack.GetMember(0)
    signatures={}
    for node in scene.nodes:
        if node==scene.root:
            continue
        path=[]
        current=node
        while current and current!=scene.root:
            path.append(current.GetName())
            current=current.GetParent()
        for channel in ("LclTranslation","LclRotation","LclScaling"):
            prop=getattr(node,channel)
            fingerprint=sha256(np.asarray(tuple(prop.Get())[:3],dtype="<f4").tobytes())
            for axis in "XYZ":
                curve=prop.GetCurve(layer,axis)
                length=curve.KeyGetCount() if curve else 0
                fingerprint.update(struct.pack("<I",length))
                for k in range(length):
                    fingerprint.update(struct.pack("<qfI",curve.KeyGetTime(k).Get(),curve.KeyGetValue(k),
                                                   curve.KeyGetInterpolation(k).value))
            signatures[tuple(reversed(path)),channel]=fingerprint.digest()
    return signatures


def refine_sole_intervals(file, stack, rig, geo, dense, tracks):
    """One feedback pass on actual baked sole penetration. Keep the ankle's authored orientation."""
    w = sample(file,stack,rig,dense)
    basis = file.axis_to_canonical()
    updates = []
    for side in "LR":
        h,k,a = [rig.ids[part+"_"+side] for part in ("Thigh","Calf","Foot")]
        y = contact_fit.surface_vertices(w,geo[side])[...,1].min(axis=1)
        for start,end in runs(y < -.0001):
            lo,hi = max(0,start-1),min(len(dense),end+1)
            poses = w[lo:hi,[h,k,a]].copy()
            hip,knee,ankle = [poses[:,j,:3,3].copy() for j in range(3)]
            lengths = np.stack((np.linalg.norm(knee-hip,axis=1),np.linalg.norm(ankle-knee,axis=1)),axis=1)
            goal = ankle.copy()
            goal[:,1] += np.maximum(-y[lo:hi]+.00002,0.)
            old = unit(ankle-hip)
            pole = fk_intent.transported(unit(goal-hip),old,unit(perpendicular(knee-hip,old)))
            if np.any(np.linalg.norm(pole,axis=1)<.5):
                raise ValueError(f"Ambiguous {side} knee near native sample {lo//16}")
            middle,tip = two_bone_ik(hip,goal,lengths,pole)
            poses[:,0,:3,:3] = fk_intent.aim(knee-hip,middle-hip,poses[:,0,:3,:3])
            poses[:,1,:3,:3] = fk_intent.aim(ankle-knee,tip-middle,poses[:,1,:3,:3])
            poses[:,1,:3,3],poses[:,2,:3,3] = middle,tip
            fit_native_hinges(file,rig,poses,[h,k,a])
            interval = {}
            for j,col in enumerate((h,k,a)):
                name = rig.skeleton.names[col]
                native = poses[:,j].copy()
                native[:,1,3] += getattr(rig,"ground_y_m",0.)
                native[:,:3,:3] = basis.T@native[:,:3,:3]@basis
                native[:,:3,3] = native[:,:3,3]@basis/file.meters_per_unit
                node,expected = tracks[name]
                expected[lo:hi] = native
                interval[name] = (node,native)
            write_pose_tracks(file.scene,stack.GetMember(0),dense[lo:hi],interval,replace_interval=True,
                              translation_nodes=set(),respect_limits=True)
            updates.append(dict(side=side,start_dense=lo,end_dense=hi,depth_m=float(-y[start:end].min())))
    return updates


def render(src,dst,reference=None,*,mapping=None,take=None,support=None,ground_y_m=0.,review_diagnostics=None):
    name=src.name
    with FbxFile(src) as f:
        if len(f.stacks)!=1 and take is None:
            raise ValueError("Select a take for native cleanup")
        st=f.take(take)
        if st.GetMemberCount()!=1:
            raise ValueError("Select a take with one animation layer for native cleanup")
        if any(t.GetName()!=st.GetName() and any(t.GetMember(i).GetUniqueID()==st.GetMember(0).GetUniqueID()
               for i in range(t.GetMemberCount())) for t in f.stacks):
            raise ValueError("The selected animation layer is shared with another take")
        frozen_takes=untouched_take_digest(f,st.GetName())
        source_channels=channel_signatures(f,st)
        rg=source_rig(f) if mapping is None else mapped_source_rig(f,f.canonical_rest_skeleton(),mapping)
        rg.ground_y_m=float(ground_y_m)
        ticks=np.array(f.sample_ticks(st));clock=ticks/ticks_per_second()
        if len(ticks)<2 or np.any(np.diff(ticks)<=0):raise ValueError("Expected at least two increasing sample times")
        w=sample(f,st,rg,ticks);spec=foot_shapes(rg,w)
        shoes,radii=bind_profile(reference,rg)
        if shoes:spec["proxy_meshes"]=shoes
        hip_width=np.median(np.linalg.norm(w[:,rg.ids["Thigh_L"],:3,3]-w[:,rg.ids["Thigh_R"],:3,3],axis=1))
        spec["leg_clearance_m"]=sum(radii.values())+.006 if radii else hip_width*.76
        geo=geometry(spec,rg)
        win=low_motion_windows(w,rg,geo,clock) if support is None else support
        print(name,"source support",[(s,a,b) for s,a,b,*_ in win],flush=True)
        d=64
        before=metrics(f,st,rg,geo,win,ticks,w,d)
        from contextlib import nullcontext
        with (FbxFile(reference) if reference else nullcontext(None)) as binding:
            tracks,dense,arm_repairs=repair(f,rg,w,clock,ticks,st,spec,win,binding)
        def residual_floor():
            floors=[]
            for start,_,certified in subframe_samples(f,st,rg,ticks,32,set(geo["L"])|set(geo["R"])):
                floor=np.minimum.reduce([contact_fit.surface_vertices(certified,g)[:,:,1].min(axis=1) for g in geo.values()])
                floors.append(floor[1:] if start else floor)
            return ground_bake.floor_envelope(ticks,np.concatenate(floors),32)
        margin=residual_floor()
        refined=[]
        if (mapping is not None or review_diagnostics is not None) and margin.max()>.00095:
            refined=refine_sole_intervals(f,st,rg,geo,dense,tracks)
            margin=residual_floor()
        if review_diagnostics is not None:
            review_diagnostics.update(refined_intervals=refined,required_lift_mm=float(margin.max()*1000),
                                      worst_sample=int(np.argmax(margin)))
            # Preserve the fitted limb tracks for inspection when the center lift is unsafe.
            # Raise after SDK export so a diagnostic snapshot cannot pass normal acceptance.
            if margin.max()>.00095:
                margin=np.zeros_like(margin)
        ground_bake.apply(f,st,f.bone_by_name[rg.native_com].node,ticks,envelope=margin)
        if shoes:
            # Skin blending between the hindfoot and toe can lower a cleat beyond
            # the rigid contact hull. Keep the measured 2 mm skin clearance on the COM.
            sole_skin_margin_m=.002
            driver=f.bone_by_name[rg.native_com].node
            ground_bake.apply(f,st,driver,ticks,envelope=np.full(len(ticks),sole_skin_margin_m),
                              max_lift_m=sole_skin_margin_m)
            margin=margin+sole_skin_margin_m
        frames={n:(node,v[::16].copy()) for n,(node,v) in tracks.items()}
        for node,v in frames.values():v[:,:3,3]+=margin[:,None]*f.axis_to_canonical()[1]/f.meters_per_unit
        checks=export_scene(f.manager,f.ios,f.scene,dst,[(st.GetName(),ticks,frames)])
        if review_diagnostics is not None and review_diagnostics["required_lift_mm"]>.95:
            raise ValueError(f"Residual floor collision needs IK review ({review_diagnostics['required_lift_mm']/1000:.6f} m)")
        with FbxFile(dst) as out:
            if (f.stack_names()!=out.stack_names() or f.fps_fraction!=out.fps_fraction or
                    f.time_mode()!=out.time_mode() or f.sample_ticks(st)!=out.sample_ticks(out.take(st.GetName())) or
                    frozen_takes!=untouched_take_digest(out,st.GetName())):
                raise ValueError("Output take or source clock changed")
            tree=lambda x:[(n.GetName(),n.GetParent().GetName()) for n in x.nodes if n.GetParent()]
            if tree(f)!=tree(out):raise ValueError("Output hierarchy changed")
            output_stack=out.take(st.GetName())
            allowed_rotation=set(tracks)-{rg.slots["Hips"]}
            for side,corrected in arm_repairs.items():
                if corrected:
                    allowed_rotation.update(rg.slots[part+"_"+side] for part in ("UpperArm","LowerArm","Hand"))
            preserved=0
            for (path,channel),value in channel_signatures(out,output_stack).items():
                if channel=="LclTranslation" and path[-1]==rg.native_com:
                    continue
                if channel=="LclRotation" and path[-1] in allowed_rotation:
                    continue
                if source_channels.get((path,channel))!=value:
                    raise ValueError(f"Protected {channel} changed at {'/'.join(path)}")
                preserved+=1
            new=sample(out,output_stack,rg,ticks)
            after=metrics(out,output_stack,rg,geo,win,ticks,new,d)
            knees=[rg.ids["Calf_"+s] for s in "LR"]
            knee_gap=np.linalg.norm(new[:,knees[0],:3,3]-new[:,knees[1],:3,3],axis=1)
            if radii and knee_gap.min()<sum(radii.values()):
                raise ValueError(f"Knee clearance requires review at sample {int(knee_gap.argmin())}")
            for side in "LR":
                arm=[rg.ids[k+"_"+side] for k in ("UpperArm","LowerArm","Hand")]
                unstable=repair_isolated_arm_poles(new[:,arm].copy())
                if unstable:raise ValueError(f"Unresolved {side} elbow pole reversals at samples {unstable}")
            delta=0.
            for side in "LR":
                ids=[rg.ids[k+"_"+side] for k in ("Thigh","Calf","Foot")]
                lengths=lambda ws:np.linalg.norm(np.diff(ws[...,:3,3][:,ids],axis=1),axis=-1)
                delta=max(delta,float(np.max(abs(lengths(new)-lengths(w)))))
                _,source_pole,sv=bend_plane(w[...,:3,3][:,ids])
                _,baked_pole,bv=bend_plane(new[...,:3,3][:,ids])
                common=sv&bv
                jump=common[1:]&common[:-1]&(angle(source_pole[1:],source_pole[:-1])<30)&(angle(baked_pole[1:],baked_pole[:-1])>60)
                if jump.any():
                    raise ValueError(f"New {side} knee pole jump at source sample {int(np.flatnonzero(jump)[0])+1}")
            if delta>=1.e-5:raise ValueError(f"Leg length changed by {delta*1000:.3f} mm")
            if min(after[s]["min_proxy_mm"] for s in "LR")<0.:raise ValueError(f"Ground penetration: {after['L']}, {after['R']}")
            if max((v["rms_mps"] for v in after["windows"]),default=0.)>=.05:raise ValueError(f"Support speed exceeded tolerance: {after['windows']}")
            for row in after["windows"]:
                if row["method"].startswith("confirmed_") and row["max_clearance_mm"]>5.:
                    raise ValueError(f"Confirmed {row['side']} contact floats at {row['frames']}: {row['max_clearance_mm']:.2f} mm")
            if after["knee_jerk_p95_mps3"]>before["knee_jerk_p95_mps3"]*1.05+1.:
                raise ValueError(f"Knee jerk regression: {before['knee_jerk_p95_mps3']:.2f} -> {after['knee_jerk_p95_mps3']:.2f} m/s^3")
            record=dict(filename=name,take=st.GetName(),fps=str(f.fps_fraction),sample_ticks=[int(ticks[0]),int(ticks[-1])],
                frames=len(ticks),nodes=len(f.nodes),source_sha256=sha256(src.read_bytes()).hexdigest(),output_sha256=sha256(dst.read_bytes()).hexdigest(),
                ground=f"Y={ground_y_m:g}",foot_geometry="bind shoe surface" if shoes else "estimated",sample_density=64,
                com=rg.native_com,required_leg_spacing_m=spec["leg_clearance_m"],
                min_leg_spacing_m=after["min_leg_spacing_m"],min_knee_distance_m=float(knee_gap.min()),isolated_elbow_repairs=arm_repairs,
                before=before,after=after,fbx_readback=checks,max_leg_length_delta_mm=float(delta*1000),
                sole_refinement_intervals=refined,protected_local_properties=preserved)
            return record

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",nargs="+",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--report",type=Path)
    args=parser.parse_args()
    for p in args.inputs:
        if not p.is_dir() and not (p.is_file() and p.suffix.lower()==".fbx"):
            parser.error(f"Input must be an existing FBX or directory: {p}")
    files=[f.resolve() for p in args.inputs for f in (sorted(p.glob("*")) if p.is_dir() else [p]) if f.is_file() and f.suffix.lower()==".fbx"]
    if not files or len({p.name.casefold() for p in files})!=len(files):parser.error("Empty input or conflicting output filenames")
    if args.report and args.report.suffix.lower()!=".json":parser.error("Use a .json path for --report")
    args.output.mkdir(parents=True,exist_ok=True)
    if any((args.output/p.name).resolve() in files for p in files):parser.error("Choose an output directory separate from the sources")
    results=[]
    for src in files:
        dest=args.output/src.name
        try:
            with TemporaryDirectory(prefix=".native-",dir=args.output) as tmp:
                stage=Path(tmp)/src.name
                result=render(src,stage,args.reference)
                stage.replace(dest)
                results.append(result)
                print("Verified",dest,flush=True)
        except Exception as exc:
            results.append({"filename":src.name,"error":repr(exc)})
            print(src.name,repr(exc),flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding="utf8")
    return int(any("error" in r for r in results))

if __name__=="__main__":
    raise SystemExit(main())
