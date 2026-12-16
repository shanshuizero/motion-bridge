"""Generate new pose intervals between complete, same-rig FF clips, then verify the exported take."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import warnings

import numpy as np
from scipy.spatial.transform import Rotation
from fbxpipe.alignment import two_bone_ik
from fbxpipe.core import FbxFile, ticks_per_second, time_from_ticks
from fbxpipe.writer_full import create_take, export_scene, write_curves
from product import workflow as work
from research.compose_posture_test import FEET, edge, sample


RATE = 30
SUB = 4
TITLE = "FF_Inbetween_Sequence"
SELECTION = ["Crouch_Idle", "Crouch_To_Crawl", "Crawl_F", "Crawl_To_Stand"]


def xyz(rotation):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected")
        return rotation.as_euler("xyz", degrees=True)


def rot(values):
    return Rotation.from_euler("xyz", values, degrees=True)


def limit(vectors, maximum):
    return vectors * np.minimum(1., maximum / np.maximum(1e-10, np.linalg.norm(vectors, axis=-1, keepdims=True)))


def geodesic(a, b, u):
    return a * Rotation.from_rotvec(u * (a.inv() * b).as_rotvec())


def read(path, names):
    with FbxFile(path, motion_only=True) as f:
        nodes = {n.GetName(): n for n in f.nodes if n != f.root}
        if set(nodes) != set(names) or f.fps_fraction != RATE or f.meters_per_unit != .01 or len(f.stacks) != 1:
            raise ValueError(f"Expected one compatible FF centimeter take: {path}")
        ticks = f.sample_ticks(f.stack)
        times = [time_from_ticks(round(v)) for v in np.interp(
            np.arange((len(ticks)-1)*SUB+1)/SUB, np.arange(len(ticks)), ticks)]
        values = np.empty((len(times), len(names), 3, 3))
        for j, name in enumerate(names):
            node = nodes[name]
            for k, func in enumerate((node.EvaluateLocalTranslation, node.EvaluateLocalRotation, node.EvaluateLocalScaling)):
                values[:, j, k] = [tuple(func(t))[:3] for t in times]
        if not np.isfinite(values).all():
            raise ValueError("Non-finite source channels")
        return values


def rhythm(a, b, e):
    # A body-space distance divided by a nearby movement speed gives a duration in seconds.
    speeds = [np.sqrt(np.mean(np.sum((np.diff(p,axis=0)*RATE)**2,axis=-1),axis=-1)) for p in
              (a["xyz"][-10:], b["xyz"][:10])]
    pace = float(np.clip(np.percentile(np.concatenate(speeds),75), .6, 2.4))
    seconds = max(1.45*e["pose_rms_mm"]*.001/pace, e["max_angle_deg"]/280)
    return int(np.clip(np.ceil(seconds*RATE), 6, 18)), pace


def bridge(a, b, duration, e, skeleton):
    names, parents, pre, post = skeleton
    start, end = a[-1], b[0]
    # Source endpoint velocities are sampled one original frame apart.
    q0, q3 = rot(start[:,1]), rot(end[:,1])
    v0 = (rot(a[-1-SUB,:,1]).inv()*q0).as_rotvec()
    v1 = (q3.inv()*rot(b[SUB,:,1])).as_rotvec()
    q1 = q0 * Rotation.from_rotvec(limit(v0*duration/3, .65))
    q2 = q3 * Rotation.from_rotvec(limit(-v1*duration/3, .65))
    t0, t1 = start[:,0], end[:,0]
    bound = .6*np.linalg.norm(t1-t0,axis=1,keepdims=True)+.25
    m0 = limit((t0-a[-1-SUB,:,0])*duration, bound*3)
    m1 = limit((b[SUB,:,0]-t1)*duration, bound*3)
    leg_ids = [[names.index("bone_"+side+part) for part in ("LegUpper","Leg","Ankle","Toe")] for side in ("Left","Right")]
    anchors = [(gap<15 and (s or t)) for gap,s,t in zip(e["toe_gap_mm"],e["outgoing_contact"],e["incoming_contact"])]
    def fk(channels, local):
        world_r, pos = local.copy(), channels[:,0].copy()
        for j, parent in enumerate(parents):
            if parent>=0:
                pos[j] = pos[parent] + world_r[parent] @ pos[j]
                world_r[j] = world_r[parent] @ local[j]
        return world_r,pos

    def local_mats(q):
        return pre @ q.as_matrix() @ post.transpose(0,2,1)
    _,p0 = fk(start,local_mats(q0))
    _,p1 = fk(end,local_mats(q3))
    generated = []
    for step in range(1, duration*SUB):
        u = step/(duration*SUB)
        w = u*u*(3-2*u)
        channels = start*(1-w)+end*w
        channels[:,0] = (1-w)*t0+w*t1+u*(1-u)**2*m0-u*u*(1-u)*m1
        qa,qb,qc = geodesic(q0,q1,u),geodesic(q1,q2,u),geodesic(q2,q3,u)
        q = geodesic(geodesic(qa,qb,u),geodesic(qb,qc,u),u)
        local = local_mats(q)
        wr,pos = fk(channels,local)
        for ids,anchor in zip(leg_ids,anchors):
            hip,knee,ankle,toe = ids
            desired = pos[toe].copy()
            if anchor:
                desired = (1-w)*p0[toe]+w*p1[toe]
            else:
                desired[1] = max(desired[1],min(0.,p0[toe,1],p1[toe,1]))
            delta = desired-pos[toe]
            if np.linalg.norm(delta)<1.e-7:
                continue
            goal = pos[ankle]+delta
            chord = goal-pos[hip]
            axis = chord/max(np.linalg.norm(chord),1e-8)
            thigh,shin = pos[knee]-pos[hip],pos[ankle]-pos[knee]
            pole = thigh-axis*(axis@thigh)
            if np.linalg.norm(pole)<1e-7:
                raise ValueError("Unobservable knee bend")
            mid,tip = two_bone_ik(pos[hip],goal,[np.linalg.norm(thigh),np.linalg.norm(shin)],pole/np.linalg.norm(pole))
            # Preserve the ankle's interpolated world orientation while placing the support point.
            # Both FF shins lock Euler X and Y. Solve the signed local Z hinge,
            # then orient the thigh so the two segments reproduce the IK plane.
            u0=channels[knee,0]/np.linalg.norm(channels[knee,0])
            u1=channels[ankle,0]/np.linalg.norm(channels[ankle,0])
            ref=pre[knee].T@u0
            child=post[knee].T@u1
            ca=ref[0]*child[0]+ref[1]*child[1]
            sa=ref[1]*child[0]-ref[0]*child[1]
            first=(mid-pos[hip])/np.linalg.norm(thigh)
            second=(tip-mid)/np.linalg.norm(shin)
            phase=np.arctan2(sa,ca)
            opening=np.arccos(np.clip((first@second-ref[2]*child[2])/np.hypot(ca,sa),-1,1))
            z=np.array([phase+opening,phase-opening])
            current=xyz(q[knee])[2]*np.pi/180
            best=z[np.argmin(np.abs(np.angle(np.exp(1j*(z-current)))))]
            hinge=pre[knee]@Rotation.from_rotvec([0,0,best]).as_matrix()@post[knee].T
            upper=Rotation.align_vectors([first,second],[u0,hinge@u1])[0].as_matrix()
            local[hip],local[knee],local[ankle] = wr[parents[hip]].T@upper,hinge,(upper@hinge).T@wr[ankle]
        channels[:,1] = xyz(Rotation.from_matrix(pre.transpose(0,2,1) @ local @ post))
        generated.append(channels)
    return np.asarray(generated),anchors


def continuous_angles(euler):
    # Pick the closest equivalent XYZ branch for every node of the FBX rig.
    for i in range(1,len(euler)):
        current = euler[i]
        alt = current + 180
        alt[:,1] = 180-current[:,1]
        options = np.stack([current,alt])
        options += 360*np.rint((euler[i-1]-options)/360)
        euler[i] = options[np.argmin(np.linalg.norm(options-euler[i-1],axis=-1),axis=0),np.arange(len(current))]


def run(paths, out):
    out.mkdir(parents=True,exist_ok=True)
    with np.load(work.MODELS/"joint-ranker-quality-v2.npz") as models:
        clips = [sample(p,models["all_families"]) for p in paths]
    with FbxFile(paths[0]) as f:
        nodes = [n for n in f.nodes if n!=f.root]
        names = [n.GetName() for n in nodes]
        parents = [names.index(n.GetParent().GetName()) if n.GetParent()!=f.root else -1 for n in nodes]
        basis = []
        for n in nodes:
            p = n.EPivotSet.eSourcePivot
            if not str(n.GetRotationOrder(p)).endswith("eEulerXYZ"):
                raise ValueError("This FF fixture uses XYZ channels")
            basis.append([tuple(func(p))[:3] if n.GetRotationActive() else [0,0,0] for func in (n.GetPreRotation,n.GetPostRotation)])
        pre,post = [rot(group).as_matrix() for group in np.array(basis).transpose(1,0,2)]
        data = [read(p,names) for p in paths]
        chunks, pieces, seams = [],[],[]
        at = 0
        for i,(clip,channels) in enumerate(zip(clips,data)):
            if clip["family"]!=clips[0]["family"]:
                raise ValueError("Skeleton hierarchy differs")
            if i:
                e = edge(clips[i-1],clip)
                duration,pace = rhythm(clips[i-1],clip,e)
                middle,anchors = bridge(data[i-1],channels,duration,e,(names,parents,pre,post))
                chunks.append(middle)
                seams.append(dict(previous=paths[i-1].stem,next=paths[i].stem,first=at,last=at+duration-2,
                                  new_frames=duration-1,endpoint=e,pace_mps=pace,toe_anchored_lr=anchors))
                at += duration-1
            pieces.append(dict(source=str(paths[i]),name=paths[i].name,take=clip["take"],sha256=work.file_hash(paths[i]),
                               first=at,last=at+clip["frames"]-1))
            chunks.append(channels)
            at+=clip["frames"]
        curves = np.concatenate(chunks)
        assert len(curves)==(at-1)*SUB+1
        continuous_angles(curves[:,:,1])
        for old in f.stacks:
            old.Destroy()
        times=[time_from_ticks(round(i*ticks_per_second()/(SUB*RATE))) for i in range(len(curves))]
        stack,layer=create_take(f.scene,TITLE,[times[0].Get(),times[-1].Get()])
        f.scene.ActiveAnimStackName.Set(TITLE)
        f.scene.GetGlobalSettings().SetTimelineDefaultTimeSpan(stack.GetLocalTimeSpan())
        for i,node in enumerate(nodes):
            for j,prop in enumerate((node.LclTranslation,node.LclRotation,node.LclScaling)):
                write_curves(layer,prop,times,curves[:,i,j])
        target=out/(TITLE+".fbx")
        export_scene(f.manager,f.ios,f.scene,target)
    with FbxFile(target,motion_only=True) as f:
        assert f.stack_names()==[TITLE] and f.fps_fraction==RATE and len(f.sample_ticks(f.stack))==at
        actual,_=f.sample_world()
        mm=deg=0.
        for path,piece in zip(paths,pieces):
            with FbxFile(path,motion_only=True) as src:
                world,_=src.sample_world()
                assert world.keys()==actual.keys()
                for name,w in world.items():
                    track=actual[name]
                    frame=slice(piece["first"],piece["last"]+1)
                    mm=max(mm,float(np.linalg.norm(track["p"][frame]-w["p"],axis=1).max())*10)
                    dot=np.abs((track["q"][frame]*w["q"]).sum(axis=1))
                    deg=max(deg,float(np.degrees(2*np.arccos(dot.clip(0,1))).max()))
        if mm>1 or deg>1:
            raise ValueError(f"Source replay mismatch: {mm} mm / {deg} deg")
    with np.load(work.MODELS/"joint-ranker-quality-v2.npz") as models:
        xyz_m = sample(target,models["all_families"])["xyz"]
    for s in seams:
        lo,hi=s["first"]-1,s["last"]+1
        pts=xyz_m[lo:hi+1]
        rms=lambda v: np.sqrt(np.mean(np.sum(v*v,axis=-1),axis=-1))
        hard=pts[-1]-pts[0]
        s["hard_step_mm"]=float(rms(hard)*1000)
        s["peak_step_mm"]=float(rms(np.diff(pts,axis=0)).max()*1000)
        velocity=np.diff(xyz_m[lo-1:hi+2],axis=0)*RATE
        jumps=rms(np.diff(velocity,axis=0))
        s["velocity_jump_mps"]=[float(jumps[0]),float(jumps[-1])]
        s["hard_velocity_jump_mps"]=[float(rms(hard*RATE-velocity[0])),float(rms(velocity[-1]-hard*RATE))]
        s["toe_min_y_mm"]=(pts[:,FEET,1].min(axis=0)*1000).tolist()
        s["toe_max_displacement_mm"]=(np.linalg.norm(pts[:,FEET]-pts[0,FEET],axis=-1).max(axis=0)*1000).tolist()
        u=np.linspace(0,1,len(pts))[:,None,None]
        anchor_path=pts[0,FEET]+u*u*(3-2*u)*(pts[-1,FEET]-pts[0,FEET])
        err=np.linalg.norm(pts[:,FEET]-anchor_path,axis=-1).max(axis=0)*1000
        s["toe_anchor_error_mm"]=[float(v) if on else None for v,on in zip(err,s["toe_anchored_lr"])]
        if any(v is not None and v>2 for v in s["toe_anchor_error_mm"]):
            raise ValueError("SDK support-point readback exceeded 2 mm")
    for p,row in zip(paths,pieces):
        shutil.copy2(p,out/p.name)
        assert work.file_hash(out/p.name)==row["sha256"]
    report=dict(take=TITLE,fps=RATE,frames=at,source_frames=sum(c["frames"] for c in clips),
                bones=len(actual),source_position_error_mm=mm,source_rotation_error_deg=deg,
                sources=pieces,transitions=seams)
    work.write_json(out/"checks.json",report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    dest=args.output.resolve()
    if dest.exists():
        raise FileExistsError("Choose a new output folder")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage=Path(temp)/"result"
        report=run([(args.library/(name+".FBX")).resolve(strict=True) for name in SELECTION],stage)
        stage.rename(dest)
    print(dest,report["frames"],[s["new_frames"] for s in report["transitions"]])


if __name__=="__main__":
    main()
