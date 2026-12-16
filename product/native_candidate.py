"""Replay a supervised contact proposal next to the rule result on fixed reviewed support windows."""
import json
from pathlib import Path

import numpy as np
from fbxpipe.core import FbxFile
from rig_v2 import native_cleanup as native
from rig_v2.kneeling import runs
from rig_v2.native_evidence import temporal_features
from rig_v2.native_forecast import clock_indices
from rig_v2.transfer import file_hash


def predict(packet, folder, runtime_dir):
    import sys
    if runtime_dir.is_dir():
        sys.path.insert(0,str(runtime_dir))
    try:
        import onnxruntime as ort
    finally:
        if runtime_dir.is_dir():
            sys.path.pop(0)
    card=json.loads((folder/"native-evidence-candidate.json").read_bytes())
    weights=folder/"native-evidence-candidate.onnx"
    normalization=folder/"feature-normalization.npz"
    if (card["schema"]!="native-repair-supervised@1" or file_hash(weights)!=card["onnx_sha256"]
            or file_hash(normalization)!=card["normalization_sha256"]
            or card["faults"]!=["slide","penetration","jitter","pole_flip","terminal_axis","rhythm"]):
        raise ValueError("Incompatible supervised candidate")
    clock=packet["timestamps"]
    indices=clock_indices(clock)
    x=temporal_features(packet)[indices]
    with np.load(normalization,allow_pickle=False) as norm:
        x=np.clip((x-norm["center"])/norm["scale"],-8,8).astype("f").transpose(1,0,2)
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    session=ort.InferenceSession(str(weights),sess_options=options,providers=["CPUExecutionProvider"])
    logits=session.run(None,{"normalized_features":x})[0].transpose(1,0,2)
    if logits.shape!=(len(indices),2,13) or not np.isfinite(logits).all():
        raise ValueError("Invalid per-side evidence logits")
    logits=logits[np.rint((clock-clock[0])*30).astype(int).clip(0,len(indices)-1)]
    phase=np.exp(logits[:,:,:4]-logits[:,:,:4].max(axis=2,keepdims=True))
    phase/=phase.sum(axis=2,keepdims=True)
    return phase,1/(1+np.exp(-np.clip(logits[:,:,4:],-60,60))),card["onnx_sha256"]


def contact_plan(phase,heads,clock,rig,world):
    # Conservative engineering settings for comparing candidates before calibration.
    available=(heads[:,:,7]>=.80)&(heads[:,:,6]<.20)&(heads[:,:,:2].max(axis=2)>=.80)&(heads[:,:,8]>0)
    windows=[]
    allowed=np.zeros(available.shape,bool)
    for col,side in enumerate("LR"):
        for i,label in enumerate(("heel","flat","forefoot"),1):
            for a,b in runs(available[:,col]&(phase[:,col,i]>=.80)):
                if b-a<2 or clock[b-1]-clock[a]<.06:
                    continue
                j=rig.ids[("Foot_" if i==1 else "Ball_")+side]
                windows.append((side,a,b,j,world[a,j,:3,3].copy(),"predicted_"+label))
                allowed[a:b,col]=True
    return sorted(windows,key=lambda row:(row[0],row[1])),allowed


def trial(data, output, rule):
    from .native_repair import confirmed_support, check_protected
    from .workflow import ASSETS
    if not data.get("annotation") or not data.get("profile") or data.get("ground_y_m") is None:
        raise ValueError("Candidate comparison requires a confirmed profile, fixed support annotation and floor")
    source=Path(data["source"])
    dest=output/"model-candidate"
    dest.mkdir()
    mapping=data["profile"]["mapping"]
    take=rule["take"]
    with np.load(output/"evidence.npz",allow_pickle=False) as obs:
        phase,heads,sha=predict(obs,Path(data["candidate_model"]),ASSETS/"ort-runtime")
        clock,ticks=obs["timestamps"],obs["ticks"]
        scale=float(obs["leg_length_m"])
    result=dict(model_sha256=sha,decision="review",usage="shadow_contact_trial",
                phase_names=["air","heel","flat","forefoot"],head_names=["slide","penetration","jitter","pole_flip",
                "terminal_axis","rhythm","protected_event","confidence","strength_cap"])
    with FbxFile(source,motion_only=True) as file:
        rig=native.mapped_source_rig(file,file.canonical_rest_skeleton(),mapping)
        rig.ground_y_m=float(data["ground_y_m"])
        st=file.take(take)
        original=native.sample(file,st,rig,ticks)
        spec=native.foot_shapes(rig,original)
        shoes,_=native.bind_profile(data.get("reference"),rig)
        if shoes:
            spec["proxy_meshes"]=shoes
        geo=native.geometry(spec,rig)
        fixed=confirmed_support(data["annotation"],rule,rig,original)
        windows,allowed=contact_plan(phase,heads,clock,rig,original)
        np.savez_compressed(dest/"proposal.npz",ticks=ticks,phase=phase,heads=heads,allowed=allowed)
        if not fixed or not windows or scale<=0:
            return dict(result,reason="No common evaluation support, measurable leg or eligible model proposal")
        result["source_fixed_windows"]=native.metrics(file,st,rig,geo,fixed,ticks,original,64)
    def read_metrics(path):
        with FbxFile(path,motion_only=True) as fb:
            st=fb.take(take)
            w=native.sample(fb,st,rig,ticks)
            return w,native.metrics(fb,st,rig,geo,fixed,ticks,w,64)
    if (output/"repaired.fbx").exists():
        _,result["rule_fixed_windows"]=read_metrics(output/"repaired.fbx")
    path=dest/"review-candidate.fbx"
    try:
        verification=native.render(source,path,data.get("reference"),mapping=mapping,take=take,support=windows,
                                   ground_y_m=rig.ground_y_m)
    except (ValueError,RuntimeError) as exc:
        if path.is_file():
            _,result["model_fixed_windows"]=read_metrics(path)
            result["candidate_file"]="model-candidate/"+path.name
        return dict(result,reason=str(exc))
    after,q=read_metrics(path)
    result["model_fixed_windows"]=q
    result["candidate_file"]="model-candidate/"+path.name
    # A shared pelvis correction also moves the opposite side. Measure each side
    # independently and accept only within the predicted region and strength.
    for col,side in enumerate("LR"):
        joints=[j for slot,j in rig.ids.items() if slot.endswith("_"+side) or slot=="Hips"]
        before=original[:,joints]
        pose=after[:,joints]
        distance=np.linalg.norm(pose[:,:,:3,3]-before[:,:,:3,3],axis=2).max(axis=1)
        dot=np.einsum("tjkl,tjkl->tj",before[:,:,:3,:3],pose[:,:,:3,:3])
        degrees=np.rad2deg(np.arccos(((dot-1)*.5).clip(-1,1))).max(axis=1)
        cap=heads[:,col,8]*allowed[:,col]
        fail=(distance>.001+cap*.10*scale)|(degrees>1.+cap*30.)
        if fail.any():
            return dict(result,reason="Predicted editable interval or strength exceeded",side=side,
                        frame=int(np.flatnonzero(fail)[0]))
    if any(r["rms_mps"]>.05 or r["max_clearance_mm"]>5 for r in q["windows"]):
        return dict(result,reason="Failed fixed human support windows")
    protected=check_protected(source,path,take,data["annotation"],mapping)
    return dict(result,decision="candidate_for_review",quality=verification,protected_joint_samples=protected)
