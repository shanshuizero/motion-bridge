"""Machine observations and synchronized SDK joint previews for the native-repair cohort."""
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from fbxpipe.alignment import body_basis
from fbxpipe.solver import angle
from fbxpipe.core import FbxFile
from product.native_repair import diagnose_frames
from research.cohort_delivery import CASES, ROOT, DEST, VERSION, identity, wf, file_hash
from rig_v2.kneeling import runs
from rig_v2.native_evidence import measure


def observations(row, path, e):
    clock=e["timestamps"]
    if e["source_sha256"].item()!=row["sha256"] or e["take"].item()!=row["take"] or list(e["ticks"])!=row["ticks"]:
        raise ValueError("冻结观测、源指纹或 take 不一致")
    names=list(e["points"])
    valid=e["point_valid"]
    pos=e["position_m"]
    metric=.15<=float(e["leg_length_m"])<=2.3
    detections=diagnose_frames(e)
    labels=[]
    stats={}
    events=[]
    motion_summary={}
    for s,side in enumerate("LR"):
        # Every frame has a row segment. None means inconclusive, not a negative training label.
        frames=[dict(phase=None,slide=None,penetration=None,jitter=None,pole_flip=None,terminal_axis=None,
                     rhythm=None,protected_event=None,clean=None,allow_sliding=None) for _ in clock]
        foot=[names.index(n) for n in ("Heel","Ball","Toe","Foot") if valid[s,names.index(n)]]
        sole=[j for j in foot if names[j]!="Foot"]
        scale=float(e["feature_scale_m"])
        summary=motion_summary[side]={"bend":{},"limb_trajectory":{},"relative_foot_intervals":[]}
        for j,chain in enumerate(("knee","elbow","head_neck_chest","wrist_shoulder_pelvis",
                                  "ankle_thigh_chest","head_pelvis_ankle","toe_ankle_knee")):
            ids=np.flatnonzero(e["angle_valid"][:,s,j])
            vals=e["angles_deg"][ids,s,j]
            summary["bend"][chain]=dict(samples=len(ids),p05_p50_p95_deg=np.percentile(vals,[5,50,95]).tolist(),
                min_frame=int(ids[np.argmin(vals)]),max_frame=int(ids[np.argmax(vals)])) if len(ids) else None
        for n in ("Foot","Calf","Hand","LowerArm"):
            j=names.index(n)
            if not valid[s,j] or scale<=0:
                continue
            speeds=np.linalg.norm(e["velocity"][:,s,j],axis=1)/scale
            jerk=np.linalg.norm(e["jerk"][:,s,j]-e["jerk"][:,s,0],axis=1)/scale
            summary["limb_trajectory"][n]=dict(speed_p95_per_s=float(np.percentile(speeds,95)),
                peak_speed_frame=int(speeds.argmax()),relative_jerk_p95_per_s3=float(np.percentile(jerk,95)),
                peak_jerk_frame=int(jerk.argmax()))
        if foot and scale>0:
            witness=sole or foot
            heights=pos[:,s,witness,1].min(axis=1)
            low_ref=float(np.percentile(heights,5))
            h=(heights-low_ref)/scale
            vy=np.gradient(h,clock)
            states=np.select([h>.12,(h<.055)&(abs(vy)<.35),vy>.35,vy<-.35],
                             ["elevated","low_quiet_vertical","rising","descending"],default="transition")
            for a,b in zip(np.r_[0,np.flatnonzero(states[1:]!=states[:-1])+1],
                           np.r_[np.flatnonzero(states[1:]!=states[:-1])+1,len(states)]):
                summary["relative_foot_intervals"].append(dict(start=int(a),end=int(b),state=str(states[a])))
            summary["relative_foot_basis"]=dict(nodes=[names[j] for j in witness],height_p05_m=low_ref,
                                                normalization_length_m=scale,meaning="relative trajectory only")
        if foot:
            low=pos[:,s,foot,1].min(axis=1)
            stats[side]={"points":[names[j] for j in foot],"lowest_observed_joint_y_m":float(low.min()),
                         "lowest_frame":int(low.argmin()),"ground_height_source":"world_y_zero_hypothesis"}
            if metric:
                for t in np.flatnonzero(low < -.02):
                    frames[t]["penetration"]="below_assumed_floor"
        if metric and sole:
            for j in sole:
                speeds=np.linalg.norm(e["velocity"][:,s,j][:,[0,2]],axis=1)
                near=np.abs(pos[:,s,j,1])<.035
                stable=near & (np.abs(e["velocity"][:,s,j,1])<.12)
                for a,b in runs(stable):
                    if clock[b-1]-clock[a]<.09:
                        continue
                    for t in range(a,b):
                        frames[t]["phase"]="support_candidate"
                        if speeds[t]>.05:
                            frames[t]["slide"]="moving_low_contact_candidate"
        for h in detections:
            if not h["chain"].endswith("_"+side):
                continue
            key={"poles":"pole_flip","forward":"terminal_axis","repeated_reversal":"jitter"}[h["evidence"]]
            for t in range(h.get("start",h["frame"]),h.get("end",h["frame"]+1)):
                frames[t][key]="candidate"
        # A repeated sampled body pose between moving samples is a hold to inspect, including authored holds.
        pts=pos[:,s,valid[s]]
        delta=np.linalg.norm(np.diff(pts,axis=0),axis=-1).max(axis=1)/max(float(e["feature_scale_m"]),1e-7)
        for a,b in runs(delta<1e-6):
            if 0<a<b<len(delta) and delta[a-1]>.008 and delta[b]>.008:
                for t in range(a,b+1):
                    frames[t]["rhythm"]="hold_between_moving_samples"
        a=0
        for t in range(1,len(frames)+1):
            if t==len(frames) or frames[t]!=frames[a]:
                labels.append(dict(start=a,end=t,side=side,values=frames[a]))
                a=t
        for j,name in enumerate(("knee","elbow")):
            events.append(dict(side=side,chain=name,measurable_frames=int(e["pole_valid"][:,s,j].sum()),
                               coverage=float(e["pole_valid"][:,s,j].mean())))
    return dict(schema="motion-bridge.machine-source-review@1",reviewer="Codex / Motion Bridge",status="automatic",
        source=str(path),relative_source=row["source"],source_sha256=row["sha256"],take=row["take"],fps=row["fps"],
        frames=row["frames"],frame_convention="zero-based [start,end)",clock_ticks=row["ticks"],
        ticks_per_second=row["ticks_per_second"],split=row["split"],group=row["group"],category=row["category"],
        family=row["family"],skeleton_fingerprint=row["fingerprint"],topology=row["topology"],mapping=row["mapping"],
        mapping_origin="frozen automatic profile",axis_methods=e["axis_sources"].tolist(),axis_valid=e["axis_valid"].tolist(),
        foot_points=stats, leg_length_m=float(e["leg_length_m"]),metric_contact_eligible=metric,
        pole_observability=events,observations=detections,intervals=labels,motion_summary=motion_summary,
        metadata=dict(action={"value":row["category"],"source":"selection_stratum"},age=None,gender=None,
                      body_state=None,emotion=None,style=None,actor=row["identity"].get("actor")),
        assumptions=["世界 Y=0 为试算平面。接触意图、滑行许可、情绪和保护事件需要场景或人工证据。",
                     "低点距假定平面 3.5 cm 内且竖直速度小于 0.12 m/s 持续至少 90 ms，标记可能支撑。水平速度超过 0.05 m/s 标记可能滑动。",
                     "可观测骨点低于假定平面 2 cm 标记下探。量纲异常时仅报告坐标。相邻姿势反复和空间方向反转为筛查结果。"])


def read_pose(path,mapping,take,row,known=None):
    with FbxFile(path,motion_only=True) as sdk:
        sk=sdk.canonical_rest_skeleton()
        _,rest=sk.fk()
        axis=body_basis(sk,{s:n for n,s in mapping.items()},rest)
        if known is None:
            e=measure(sdk,sdk.take(take),sk,mapping)
        else:
            with np.load(known,allow_pickle=False) as archive:
                e={k:archive[k] for k in ("ticks","position_m","point_valid","angles_deg","angle_valid","feature_scale_m",
                                            "points","forward","normal","axis_valid","poles","pole_valid")}
        if list(e["ticks"])!=row["ticks"]:
            raise ValueError("对比回读时钟不一致")
    positions=e["position_m"] @ axis
    e["body_basis"]=axis
    scale=max(.00001,float(e["feature_scale_m"]))
    origin=positions[0,0,0].copy()
    origin[1]=0
    positions=(positions-origin)/scale
    # Only preview coordinates are quantized. Angle comparisons use float evidence.
    quant=max(float(np.max(abs(positions[:,e["point_valid"]])))/32000,1e-5)
    packed=np.clip(np.rint(positions/quant),-32767,32767).astype("<i2")
    preview=dict(p=base64.b64encode(packed.tobytes()).decode(),q=quant,mask=e["point_valid"].tolist(),
                 scale_m=scale)
    return e,preview


def compare(src,dst):
    rows=[]
    for s,side in enumerate("LR"):
        for j,chain in enumerate(("knee","elbow","head_neck_chest","wrist_shoulder_pelvis",
                                  "ankle_thigh_chest","head_pelvis_ankle","toe_ankle_knee")):
            mask=src["angle_valid"][:,s,j]&dst["angle_valid"][:,s,j]
            ids=np.flatnonzero(mask)
            if not len(ids):
                rows.append(dict(side=side,chain=chain,samples=0))
                continue
            a,b=(e["angles_deg"][ids,s,j] for e in (src,dst))
            err=np.abs(a-b)
            corr=float(np.corrcoef(a,b)[0,1]) if min(np.std(a),np.std(b))>2 else None
            rows.append(dict(side=side,chain=chain,samples=len(a),mae_deg=float(err.mean()),
                p95_deg=float(np.percentile(err,95)),worst_frame=int(ids[err.argmax()]),correlation=corr))
    return rows


def compare_axes_and_points(src,dst):
    axes=[]
    points=[]
    for s,side in enumerate("LR"):
        for key,name,mask,j,k in (("forward","foot_forward","axis_valid",0,0),("normal","foot_normal","axis_valid",0,1),
                     ("forward","palm_forward","axis_valid",1,0),("normal","palm_normal","axis_valid",1,1),
                     ("poles","knee_pole","pole_valid",0,None),("poles","elbow_pole","pole_valid",1,None)):
            if k is None:
                use=src[mask][:,s,j]&dst[mask][:,s,j]
            else:
                use=np.full(len(src["ticks"]),bool(src[mask][s,j,k] and dst[mask][s,j,k]))
            a,b=(e[key][use,s,j]@e["body_basis"] for e in (src,dst))
            ids=np.flatnonzero(use)
            err=angle(a,b)
            axes.append(dict(side=side,axis=name,samples=len(ids),p95_deg=float(np.percentile(err,95)) if len(ids) else None,
                             worst_frame=int(ids[err.argmax()]) if len(ids) else None))
        for j,name in enumerate(src["points"]):
            if not (src["point_valid"][s,[0,j]].all() and dst["point_valid"][s,[0,j]].all()):
                continue
            # Pelvis uses displacement from its initial sample. Other joints use their pelvis-relative position.
            a,b=((e["position_m"][:,s,j]-(e["position_m"][0,s,0] if j==0 else e["position_m"][:,s,0]))@
                 e["body_basis"]/e["feature_scale_m"] for e in (src,dst))
            err=np.linalg.norm(a-b,axis=1)
            points.append(dict(side=side,point=str(name),rms_leg_units=float(np.sqrt(np.mean(err**2))),
                               p95_leg_units=float(np.percentile(err,95)),worst_frame=int(err.argmax())))
    return axes,points


def annotate(i):
    row,prefix=identity(i)
    folder=DEST/"records"/prefix
    folder.mkdir(exist_ok=True,parents=True)
    srcpath=Path(CASES["library"])/row["source"]
    if file_hash(srcpath)!=row["sha256"]:
        raise ValueError(f"源指纹发生变化 {srcpath}")
    evidence=ROOT/"evidence"/(row["sha256"]+".npz")
    if not (folder/"source-annotation.json").exists() or "motion_summary" not in wf.read_json(folder/"source-annotation.json"):
        with np.load(evidence,allow_pickle=False) as e:
            annotation=observations(row,srcpath,dict(e))
        wf.write_json(folder/"source-annotation.json",annotation)
    if not (folder/"delivery.json").exists() or ((folder/"approval.json").exists() and
            "axis_comparison" in wf.read_json(folder/"approval.json")):
        return
    delivery=wf.read_json(folder/"delivery.json")
    source_q,target_q=(wf.read_json(folder/d/"quality.json") for d in ("source","target"))
    target_map=wf.read_json(folder/"target/profile.json")["mapping"]
    sources=[DEST/f for f in delivery["files"]]
    retarget=folder/"retarget/motion.m.fbx"
    stages=[(sources[0],row["mapping"],evidence),(sources[1],row["mapping"],None),
            (retarget,target_map,folder/"target/evidence.npz"),(sources[2],target_map,None)]
    cache={}
    pose=[]
    packets=[]
    for path,mapping,known in stages:
        digest=file_hash(path)
        if digest in cache:
            packet,preview=cache[digest]
            pose.append(dict(reuse=next(j for j,p in enumerate(packets) if p is packet)))
        else:
            packet,preview=read_pose(path,mapping,row["take"],row,known if known and known.exists() else None)
            cache[digest]=packet,preview
            pose.append(preview)
        packets.append(packet)
    angles=compare(packets[0],packets[-1])
    axes,points=compare_axes_and_points(packets[0],packets[-1])
    warnings=list(delivery["retarget_flags"])
    for q in (source_q,target_q):
        if q["decision"]=="review":
            warnings.append(q.get("reason","求解器要求复核"))
    fidelity=[r["side"]+" "+r["chain"] for r in angles if r["chain"] in ("knee","elbow") and
              (not r["samples"] or r["mae_deg"]>12 or r.get("correlation") is not None and r["correlation"]<.75)]
    if fidelity:
        warnings.append("肢体屈曲曲线需复核 "+", ".join(fidelity))
    for item in axes:
        if item["p95_deg"] is not None and item["p95_deg"]>90:
            warnings.append(f"{item['side']} {item['axis']} 共同有效帧 P95 偏差超过 90°")
    if row["category"] in ("滑行及特殊步态","地面支撑","腾空及手撑") and any(q["decision"]=="repaired" for q in (source_q,target_q)):
        warnings.append("需核对主动滑行、腾空或非足支撑的动作意图")
    target_after=target_q if target_q["decision"]!="repaired" else next(
        c["quality"]["after"] for c in target_q["candidates"] if c.get("accepted"))
    ref=wf.read_json(folder/"retarget/quality.json")["fbx_readback"]["m"][0]
    audit=dict(schema="motion-bridge.machine-delivery-review@1",source=str(srcpath),source_sha256=row["sha256"],
        take=row["take"],decision="review" if warnings else "pass_measured",reasons=warnings,
        source_decision=source_q["decision"],target_decision=target_q["decision"],files=delivery["files"],
        hashes=delivery["file_sha256"],standard_version=VERSION,pose_angles_original_to_final=angles,
        axis_comparison=axes,trajectory_comparison=points,
        retarget_readback={k:ref[k] for k in ("frames","max_position_m","max_rotation_deg","worst_frame")},
        source_quality="source/quality.json",target_quality="target/quality.json",
        degree_gate={"limb_mae_deg":12,"dynamic_curve_min_r":.75,"min_dynamic_sd_deg":2},
        target_readback_contact=target_after if target_q["decision"]=="repaired" else None)
    contents=dict(frames=row["frames"],points=list(packets[0]["points"]),clock=np.round(
        (np.asarray(row["ticks"])-row["ticks"][0])/row["ticks_per_second"],8).tolist(),pose=pose)
    (folder/"preview.js").write_text("window.showPose("+json.dumps(contents,separators=(",",":"))+");",encoding="utf8")
    wf.write_json(folder/"approval.json",audit)


def publish():
    index=[]
    annotations=[]
    for i in range(1,len(CASES["cases"])+1):
        row,prefix=identity(i)
        folder=DEST/"records"/prefix
        path=Path(CASES["library"])/row["source"]
        review=wf.read_json(folder/"source-annotation.json")
        (folder/"annotation.js").write_text("window.showIntervals("+json.dumps(dict(faults=review["intervals"],
            motion={s:v["relative_foot_intervals"] for s,v in review["motion_summary"].items()}),
            ensure_ascii=False,separators=(",",":"))+");",encoding="utf8")
        annotations.append(review)
        ap=wf.read_json(folder/"approval.json") if (folder/"approval.json").exists() else {}
        source_q=wf.read_json(folder/"source/quality.json") if (folder/"source/quality.json").exists() else {}
        target_q=wf.read_json(folder/"target/quality.json") if (folder/"target/quality.json").exists() else {}
        index.append(dict(id=i,prefix=prefix,source=str(path),href=path.as_uri(),category=row["category"],
            family=row["family"],fps=row["fps"],frames=row["frames"],take=row["take"],split=row["split"],
            approval=ap.get("decision","incomplete"),reasons=ap.get("reasons",[]),src=source_q.get("decision"),
            dst=target_q.get("decision"),src_reason=source_q.get("reason"),dst_reason=target_q.get("reason"),
            files=ap.get("files",[]),candidates=[p.name for p in DEST.glob(prefix+".*candidate*.fbx")],
            labels=len(review["intervals"]),axes=review["axis_methods"],length=review["leg_length_m"],
            curves=ap.get("pose_angles_original_to_final",[]),axes_error=ap.get("axis_comparison",[]),
            trajectories=ap.get("trajectory_comparison",[])))
    wf.write_json(DEST/"index.json",index)
    with (DEST/"source-annotations.jsonl").open("w",encoding="utf8") as fh:
        for label in annotations:
            fh.write(json.dumps(label,ensure_ascii=False,separators=(",",":"))+"\n")
    with (DEST/"approval.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["编号","库源 FBX 绝对路径","take","fps","帧数","源修复","目标修复","自动审批","原因","原件","源阶段交付","统一骨架交付"])
        for r in index:
            w.writerow([r[k] for k in ("id","source","take","fps","frames","src","dst","approval")]+
                       [" | ".join(r["reasons"]),*[str(DEST/n) for n in r["files"]]])
    (DEST/"catalog.js").write_text("const catalog="+json.dumps(index,ensure_ascii=False)+";",encoding="utf8")
    shutil.copyfile(Path(__file__).with_name("cohort_comparison.html"),DEST/"index.html")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--publish",action="store_true")
    args=p.parse_args()
    if args.publish:
        publish()
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(annotate,range(1,241)))
