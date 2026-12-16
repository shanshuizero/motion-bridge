"""Create replayable FBX corruption pairs only inside animator-confirmed clean training spans."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from fbxpipe.core import FbxFile, ticks_per_second, time_from_ticks, fbx_matrix_np, q_from_fbx_matrix
from fbxpipe.solver import matrices, unit
from fbxpipe.writer_full import write_pose_tracks, export_scene
from research.native_labels import TARGETS, FAULTS, accepted
from rig_v2.transfer import file_hash
from rig_v2.kneeling import runs
from rig_v2.native_evidence import measure, temporal_features
from umf.core import q_to_matrix


def turn_about(axis,radians):
    return q_to_matrix(np.r_[unit(axis)*np.sin(radians/2),np.cos(radians/2)])


def damage(scene,stack,sk,slots,source_ticks,span,side,kind,rng,chain="leg"):
    a,b=span
    # One native sample of unchanged context at each boundary.
    a0,b1=max(0,a-1),min(len(source_ticks),b+1)
    ticks=np.asarray(source_ticks[a0:b1])
    clock=(ticks-ticks[0])/ticks_per_second()
    active=np.arange(a-a0,b-a0)
    phase=np.linspace(0,np.pi,len(active))
    envelope=np.sin(phase)**2
    scene.set_stack(stack)
    driver=slots.get("motion_root",slots["Hips"])
    names=[driver]
    if kind in ("jitter","pole_flip"):
        roles=[r+"_"+side for r in (("Thigh","Calf","Foot") if chain=="leg" else ("UpperArm","LowerArm","Hand"))]
        if not all(s in slots for s in roles):
            raise ValueError(f"Missing {side} {chain} chain")
        names=[slots[s] for s in roles]
    elif kind=="terminal_axis":
        names=[slots[("Foot_" if chain=="leg" else "Hand_")+side]]
    elif kind=="rhythm":
        names=list(sk.names)
    raw={}
    for name in names:
        node=scene.bone_by_name[name].node
        poses=[]
        for t in ticks:
            m=node.EvaluateGlobalTransform(time_from_ticks(int(t)))
            pose=fbx_matrix_np(m)
            pose[:3,:3]=matrices(q_from_fbx_matrix(m))
            poses.append(pose)
        raw[name]=(node,np.array(poses))
    axis=scene.axis_to_canonical()
    strength=float(rng.uniform(.02,.07))
    if kind in ("slide","penetration"):
        direction=axis[0] if kind=="slide" else -axis[1]
        raw[driver][1][active,:3,3]+=strength*envelope[:,None]*direction/scene.meters_per_unit
    elif kind=="rhythm":
        for node,poses in raw.values():
            for j in active[1::3]:
                poses[j]=poses[j-1]
    elif kind=="terminal_axis":
        for j,w in zip(active,envelope):
            turn=turn_about(axis[1],w*2.4)
            raw[names[0]][1][j,:3,:3]=turn@raw[names[0]][1][j,:3,:3]
    else:
        hip,knee,foot=[raw[n][1] for n in names]
        for j,w in zip(active,envelope):
            direction=unit(foot[j,:3,3]-hip[j,:3,3])
            if np.linalg.norm(direction)<.9:
                raise ValueError("Degenerate leg chord")
            turn_angle=(np.pi if j==active[len(active)//2] else 0.) if kind=="pole_flip" else (
                       .10*w*np.sin(2*np.pi*min(9.,.35/np.median(np.diff(clock)))*clock[j]))
            rot=turn_about(direction,turn_angle)
            knee[j,:3,3]=hip[j,:3,3]+rot@(knee[j,:3,3]-hip[j,:3,3])
            hip[j,:3,:3]=rot@hip[j,:3,:3]
            knee[j,:3,:3]=rot@knee[j,:3,:3]
    write_pose_tracks(scene.scene,stack.GetMember(0),ticks,raw,replace_interval=True,
                      translation_nodes=set(names) if kind=="rhythm" else {driver} if kind in ("slide","penetration") else set())
    if kind in ("slide","penetration"):
        return dict(peak_displacement_m=strength)
    if kind=="rhythm":
        return dict(repeat_every_n_samples=3,held_samples=1)
    if kind=="jitter":
        return dict(peak_angle_rad=.10,hz=min(9.,.35/np.median(np.diff(clock))))
    return dict(peak_angle_rad=2.4 if kind=="terminal_axis" else np.pi)


def generate(folder,seed):
    folder=folder.resolve()
    manifest=json.loads((folder/"manifest.json").read_bytes())
    library=Path(manifest["library"])
    # Consume the complete iterator before writing, to validate all known recording/actor links.
    reviews=list(accepted(folder))
    out=folder/"fault-pairs"
    out.mkdir(exist_ok=True)
    records=[]
    for row,label,values in reviews:
        if row["split"]!="train" or not row.get("motion_representative",True):
            continue
        source=library/row["source"]
        if file_hash(source)!=row["sha256"]:
            raise ValueError("Clean target hash changed")
        slots={v:k for k,v in label["skeleton"]["confirmed_mapping"].items()}
        for kind in FAULTS:
            options=[]
            for s in (0,1):
                sides=[0,1] if kind in ("slide","penetration","rhythm") else [s]
                valid=(values[:,sides,TARGETS.index("clean")]==1).all(axis=1)
                valid &= (values[:,sides,TARGETS.index("protected_event")]==0).all(axis=1)
                if kind=="slide":
                    valid &= (values[:,s,0]==2)&(values[:,s,TARGETS.index("allow_sliding")]==0)
                chains=["body"]
                if kind in ("jitter","pole_flip","terminal_axis"):
                    chains=[part for part,roles in (("leg",("Thigh","Calf","Foot")),("arm",("UpperArm","LowerArm","Hand")))
                            if all(r+"_"+"LR"[s] in slots for r in (roles[-1:] if kind=="terminal_axis" else roles))]
                options.extend((s,a,b,chain) for a,b in runs(valid) if b-a>=7 for chain in chains)
            if not options:
                continue
            draw_seed=seed+int(row["sha256"][:8],16)+FAULTS.index(kind)
            rng=np.random.default_rng(draw_seed)
            s,a,b,chain=options[int(rng.integers(len(options)))]
            stop=min(int(b),int(a)+max(7,round(0.6/np.median(np.diff(row["ticks"])/ticks_per_second()))))
            name=row["sha256"]+"-"+kind+".fbx"
            with FbxFile(source) as file, TemporaryDirectory(dir=out) as tmp:
                if len(file.stacks)!=1 or file.take().GetMemberCount()!=1:
                    continue
                sk=file.canonical_rest_skeleton()
                params=damage(file,file.take(),sk,slots,row["ticks"],(int(a),stop),"LR"[s],kind,rng,chain)
                stage=Path(tmp)/name
                export_scene(file.manager,file.ios,file.scene,stage)
                with FbxFile(stage) as result:
                    if file.sample_ticks()!=result.sample_ticks() or result.stack_names()!=file.stack_names():
                        raise ValueError("Injected sample changed take or timing")
                    packet=measure(result,result.take(),result.canonical_rest_skeleton(),
                                   label["skeleton"]["confirmed_mapping"])
                    features=temporal_features(packet)
                    with np.load(folder/"reviewed"/(row["sha256"]+".npz"),allow_pickle=False) as clean:
                        difference=np.max(abs(clean["features"]-features),axis=-1)
                    changed=difference>1e-4
                    changed[:a]=False
                    changed[stop:]=False
                    if kind=="pole_flip":
                        selected=int(a)+(stop-int(a))//2
                        changed[:selected]=False
                        changed[selected+1:]=False
                    if not changed[:,s].any():
                        continue
                    y=np.full_like(values,-1.)
                    y[:,:,TARGETS.index(kind)][changed]=1.
                    # Only the selected, annotated support side is known to slide.
                    if kind in ("slide","pole_flip","terminal_axis","jitter"):
                        y[:,1-s]=-1.
                    sample=name[:-4]+".npz"
                    np.savez_compressed(Path(tmp)/sample,features=features,timestamps=packet["timestamps"],
                                        labels=y,clean_sha256=row["sha256"],feature_version="native-evidence@2")
                checksum=file_hash(stage)
                stage.replace(out/name)
                (Path(tmp)/sample).replace(out/sample)
            records.append(dict(clean_source=row["source"],clean_sha256=row["sha256"],damaged=name,
                                damaged_sha256=checksum,seed=seed,draw_seed=draw_seed,side="LR"[s],chain=chain,start=int(a),end=stop,
                                kind=kind,parameters=params,group=row["group"],split=row["split"],features=sample,
                                features_sha256=file_hash(out/sample)))
    (out/"index.json").write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding="utf8")
    print("Created",len(records),"confirmed clean / corrupted pairs")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--seed",type=int,default=20261202)
    args=parser.parse_args()
    generate(args.folder,args.seed)

