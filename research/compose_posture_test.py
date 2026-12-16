"""Join five compatible same-rig game clips using observed posture and endpoint motion."""
import argparse
from collections import Counter
from itertools import permutations
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
from fbxpipe.core import FbxFile, q_from_fbx_matrix, time_from_ticks, ticks_per_second
from fbxpipe.writer_full import create_take, export_scene, write_curves
from product import workflow as work
from rig_v2.mapping import infer


# This experiment scopes the candidate pool to ordinary locomotion and posture transitions.
POOL = set("Stand_Idle Walk_F Walk_B Walk_L Walk_R SlowMove_F Run_F Dash_Run_F Crouch_Idle Crouch_F Crouch_B Crouch_L Crouch_R Crawl_Idle Crawl_F Stand_To_Crawl Crawl_To_Stand Crouch_To_Crawl Crawl_To_Crouch Run_To_Craw".split())
ROLES = ["Hips","Head","Neck"] + [p+"_"+s for s in "LR" for p in
         ("UpperArm","LowerArm","Hand","Thigh","Calf","Foot","Toe")]
FEET = [ROLES.index("Toe_"+s) for s in "LR"]


def angle(a,b):
    dot=np.sum(a*b,axis=-1)
    return np.degrees(np.arccos(np.clip(dot/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)),-1,1)))


def sample(path,weights):
    with FbxFile(path,motion_only=True) as f:
        sk=f.canonical_rest_skeleton()
        mapped,_=infer(sk,weights,allow_partial=True)
        slots=work.validate_mapping(sk,mapped)
        data,_=f.sample_world(names=[slots[r] for r in ROLES])
        xyz=np.stack([data[slots[r]]["p"] for r in ROLES],axis=1)*f.meters_per_unit
        if not np.allclose(f.axis_to_canonical(),np.eye(3)) or f.fps_fraction!=30:
            raise ValueError("Fixture requires Y-up and 30 fps")
        quats=np.stack([data[slots[r]]["q"] for r in ROLES],axis=1)
        leg=xyz[:,[ROLES.index(r+"_L") for r in ("Thigh","Calf","Foot")]]
        length=float(np.median(np.linalg.norm(np.diff(leg,axis=1),axis=-1).sum(axis=1)))
        tilt=angle(xyz[:,1]-xyz[:,0],np.array([0.,1.,0.]))
        height=xyz[:,0,1]/length
        knee=angle(leg[:,0]-leg[:,1],leg[:,2]-leg[:,1])
        def endpoint(window):
            h,t,k=[float(np.median(arr[window])) for arr in (height,tilt,knee)]
            state="prone" if h<.42 and t>50 else "crouched" if h<.85 else "upright"
            return dict(state=state,hip_y_over_leg=h,torso_tilt_deg=t,left_knee_interior_deg=k)
        family=tuple(sorted((b.name,b.parent or "") for b in f.bones))
        return dict(path=path,take=f.stack.GetName(),xyz=xyz,q=quats,family=family,
                    start=endpoint(slice(0,3)),end=endpoint(slice(-3,None)),frames=len(xyz))


def edge(a,b):
    p,q=a["xyz"],b["xyz"]
    jump=np.linalg.norm(p[-1]-q[0],axis=1)
    rot=np.degrees(2*np.arccos(np.abs(np.sum(a["q"][-1]*b["q"][0],axis=-1)).clip(0,1)))
    dv=np.linalg.norm(((p[-1]-p[-2])-(q[1]-q[0]))*30,axis=1)
    # Contact proxy uses the known horizontal floor and toe velocity on each side.
    def support(pos,velocity):
        return (pos[FEET,1]<.065)&(np.linalg.norm(velocity[FEET],axis=1)<.25)
    sa=support(p[-1],(p[-1]-p[-2])*30)
    sb=support(q[0],(q[1]-q[0])*30)
    return dict(pose_rms_mm=float(np.sqrt(np.mean(jump**2))*1000),
                max_angle_deg=float(rot.max()),velocity_rms_mps=float(np.sqrt(np.mean(dv**2))),
                outgoing_speed_rms_mps=float(np.sqrt(np.mean(np.sum(((p[-1]-p[-2])*30)**2,axis=1)))),
                toe_gap_mm=(jump[FEET]*1000).tolist(),outgoing_contact=sa.tolist(),
                incoming_contact=sb.tolist(),state_agrees=a["end"]["state"]==b["start"]["state"])


def choose(clips,seed):
    pairs={(a,b):edge(x,y) for a,x in clips.items() for b,y in clips.items()
           if a!=b and x["family"]==y["family"]}
    def fits(a,b):
        e=pairs.get((a,b))
        # Leaving a hold can start with a contact release. Ease into the recorded
        # transition only if the held pose matches and at least one support persists.
        return (e and e["state_agrees"] and e["pose_rms_mm"]<15 and e["max_angle_deg"]<15
                and max(e["toe_gap_mm"])<20 and
                ((e["velocity_rms_mps"]<.65 and e["incoming_contact"]==e["outgoing_contact"])
                 or (e["outgoing_speed_rms_mps"]<.25 and
                     any(x and y for x,y in zip(e["incoming_contact"],e["outgoing_contact"])))))
    choices=[]
    def extend(path):
        if len(path)==5:
            choices.append(tuple(path))
            return
        i=len(path)
        for name,clip in clips.items():
            a,b=clip["start"]["state"],clip["end"]["state"]
            if (name in path and not (i==4 and name==path[0])) or (path and not fits(path[-1],name)):
                continue
            if (i in (0,4) and a==b!="prone" or i==1 and a!="prone" and b=="prone"
                    or i==2 and a==b=="prone" or i==3 and a=="prone" and b!="prone"):
                extend(path+[name])
    extend([])
    if not choices:
        raise ValueError("No complete compatible five-clip path at the declared limits")
    rng=random.Random(seed)
    sequence=rng.choice(choices)
    control=rng.choice(sorted({x for x in permutations(sequence) if x!=sequence and all(a!=b for a,b in zip(x,x[1:]))}))
    return sequence,control,len(choices),pairs


def bake(clips,seq,dest,pairs):
    # Keep the original rig, attachment transforms and scales. Skip the shared endpoint.
    channels=[]
    expected=[]
    ranges=[]
    count=0
    with FbxFile(clips[seq[0]]["path"]) as template:
        nodes={n.GetName():n for n in template.nodes if n!=template.root}
        parents={n:node.GetParent().GetName() for n,node in nodes.items()}
        hierarchy={j.name:j.parent for j in template.bones}
        for i,name in enumerate(seq):
            c=clips[name]
            with FbxFile(c["path"],motion_only=True) as f:
                current={n.GetName():n for n in f.nodes if n!=f.root}
                if {k:n.GetParent().GetName() for k,n in current.items()}!=parents:
                    raise ValueError(f"Incompatible attachments in {name}")
                ticks=f.sample_ticks(f.stack)
                start=int(i>0)
                e=pairs[seq[i-1],name] if i else None
                ramp=8 if e and (e["velocity_rms_mps"]>=.65 or e["outgoing_contact"]!=e["incoming_contact"]) else 0
                steps=np.arange(start,len(ticks)+ramp//2)
                samples=np.where(steps<=ramp,steps**2/(2*max(1,ramp)),steps-ramp/2) if ramp else steps
                # Key at quarter frames so curved source interpolation survives the bake.
                dense=np.arange(start,4*(len(ticks)-1+ramp//2)+1)/4
                source_dense=np.where(dense<=ramp,dense**2/(2*max(ramp,1)),dense-ramp/2) if ramp else dense
                times=[time_from_ticks(round(np.interp(x,np.arange(len(ticks)),ticks))) for x in source_dense]
                local={}
                for key in nodes:
                    n=current[key]
                    local[key]=np.array([[tuple(get(t))[:3] for get in
                            (n.EvaluateLocalTranslation,n.EvaluateLocalRotation,n.EvaluateLocalScaling)] for t in times])
                channels.append(local)
                world={}
                for bone in f.bones:
                    positions,rotations=[],[]
                    for t in times[3 if i else 0::4]:
                        m=bone.node.EvaluateGlobalTransform(t)
                        positions.append(tuple(m.GetT())[:3])
                        rotations.append(q_from_fbx_matrix(m))
                    world[bone.name]=dict(p=np.array(positions),q=np.array(rotations))
                expected.append(world)
                ranges.append(dict(clip=name,source=str(c["path"]),take=c["take"],source_sha256=work.file_hash(c["path"]),
                                   source_samples=samples.tolist(),ramp_frames=ramp,output_range=[count,count+len(samples)]))
                count+=len(samples)
        for old in template.stacks:
            old.Destroy()
        ticks=[round(i*ticks_per_second()/30) for i in range(count)]
        title="FF_Posture_Sequence"
        stack,layer=create_take(template.scene,title,ticks)
        template.scene.ActiveAnimStackName.Set(title)
        template.scene.GetGlobalSettings().SetTimelineDefaultTimeSpan(stack.GetLocalTimeSpan())
        times=[time_from_ticks(round(i*ticks_per_second()/120)) for i in range(4*(count-1)+1)]
        for key,node in nodes.items():
            trs=np.concatenate([chunk[key] for chunk in channels])
            if not str(node.GetRotationOrder(node.EPivotSet.eSourcePivot)).endswith("eEulerXYZ"):
                raise ValueError(f"Unsupported Euler order on {key}")
            # At a join, two takes may use different Euler branches for the same rotation.
            for j in range(1,len(trs)):
                old=trs[j-1,1]
                primary=trs[j,1]
                alternate=np.array([primary[0]+180,180-primary[1],primary[2]+180])
                options=np.stack([primary,alternate])
                options+=360*np.rint((old-options)/360)
                trs[j,1]=options[np.argmin(np.linalg.norm(options-old,axis=1))]
            for j,prop in enumerate((node.LclTranslation,node.LclRotation,node.LclScaling)):
                write_curves(layer,prop,times,trs[:,j])
        # Validate a temporary file before publishing the final result.
        with TemporaryDirectory(dir=dest.parent) as tmp:
            candidate=Path(tmp)/dest.name
            export_scene(template.manager,template.ios,template.scene,candidate)
            with FbxFile(candidate,motion_only=True) as f:
                assert f.stack_names()==[title] and f.fps_fraction==30 and f.sample_ticks(f.stack)==ticks
                assert hierarchy=={j.name:j.parent for j in f.bones}
                abc,_=f.sample_world()
                worst_pos=worst_rot=0.
                for bone,tr in abc.items():
                    p=np.concatenate([m[bone]["p"] for m in expected])
                    q=np.concatenate([m[bone]["q"] for m in expected])
                    worst_pos=max(worst_pos,float(np.linalg.norm(tr["p"]-p,axis=1).max())*f.meters_per_unit*1000)
                    worst_rot=max(worst_rot,float(np.degrees(2*np.arccos(np.abs((tr["q"]*q).sum(axis=1)).clip(0,1))).max()))
                if worst_pos>1 or worst_rot>1:
                    raise ValueError(f"SDK readback error {worst_pos} mm / {worst_rot} deg")
                # Independent sub-key probes at all joins, including fingers and attachment bones.
                seam_pos=seam_angle=0.
                for row in ranges[1:]:
                    shared=row["output_range"][0]-1
                    with FbxFile(row["source"],motion_only=True) as src:
                        first=src.sample_ticks(src.stack)[0]
                        for x in np.arange(1,9)/8:
                            y=x*x/(2*row["ramp_frames"]) if row["ramp_frames"] else x
                            out_t=time_from_ticks(round((shared+x)*ticks_per_second()/30))
                            src_t=time_from_ticks(first+round(y*ticks_per_second()/30))
                            for bone in f.bones:
                                u=bone.node.EvaluateGlobalTransform(out_t)
                                v=src.bone_by_name[bone.name].node.EvaluateGlobalTransform(src_t)
                                err=np.linalg.norm(np.array(tuple(u.GetT())[:3])-tuple(v.GetT())[:3])
                                d=abs(q_from_fbx_matrix(u)@q_from_fbx_matrix(v))
                                seam_pos=max(seam_pos,float(err)*1000*f.meters_per_unit)
                                seam_angle=max(seam_angle,float(np.degrees(2*np.arccos(np.clip(d,0,1)))))
                if seam_pos>2 or seam_angle>1:
                    raise ValueError(f"Subframe seam readback error {seam_pos} mm / {seam_angle} deg")
            candidate.replace(dest)
    return ranges,dict(frames=count,bones=len(hierarchy),fps=30,take=title,max_position_mm=worst_pos,max_rotation_deg=worst_rot,
                       key_rate_hz=120,subframe_seam_mm=seam_pos,subframe_seam_deg=seam_angle)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seed",type=int,default=20261204)
    args=parser.parse_args()
    files=sorted(args.library.resolve(strict=True).rglob("*.fbx"))
    profile_counts=Counter()
    for path in files:
        with FbxFile(path,motion_only=True) as f:
            profile_counts[str((len(f.bones),str(f.fps_fraction),f.meters_per_unit))]+=1
    with np.load(work.MODELS/"joint-ranker-quality-v2.npz") as models:
        clips={p.stem:sample(p,models["all_families"]) for p in files if p.stem in POOL}
    seq,control,count,pairs=choose(clips,args.seed)
    args.output.mkdir(parents=True,exist_ok=True)
    dest=args.output/"FF_Posture_Sequence.fbx"
    ranges,readback=bake(clips,seq,dest,pairs)
    with np.load(work.MODELS/"joint-ranker-quality-v2.npz") as models:
        actual=sample(dest,models["all_families"])
    post=[]
    for row in ranges[1:]:
        i=row["output_range"][0]-1
        p=actual["xyz"]
        dv=(p[i+1]-2*p[i]+p[i-1])*30
        toe_speed=np.linalg.norm((p[i+1,FEET]-p[i,FEET])*30,axis=1)
        post.append(dict(shared_frame=i,velocity_change_rms_mps=float(np.sqrt(np.mean(np.sum(dv**2,axis=1)))),
                         toe_speed_mps=toe_speed.tolist(),toe_y_m=p[i,FEET,1].tolist()))
    def seams(order):
        return [dict(previous=a,next=b,**pairs[a,b]) for a,b in zip(order,order[1:])]
    work.write_json(args.output/"test.json",dict(seed=args.seed,inventory=profile_counts,eligible_paths=count,
        candidates={k:{p:c[p] for p in ("start","end","frames","take")} for k,c in clips.items()},
        sequence=ranges,seams=seams(seq),baked_seams=post,random_control=seams(control),readback=readback))
    print(seq,count,readback,flush=True)


if __name__=="__main__":
    main()
