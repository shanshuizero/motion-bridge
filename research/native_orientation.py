"""Signed direction labels and original-clock observability for the native repair cohort."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np


AXES=("knee_pole","elbow_pole","sole_forward","sole_normal","palm_forward","palm_normal")


def directions(label,frames):
    samples={}
    for row in label.get("directions",[]):
        frame=row["frame"]
        if type(frame)!=int or not 0<=frame<frames or row["side"] not in ("L","R") or row["axis"] not in AXES:
            raise ValueError("Invalid original frame, side or direction role")
        if not isinstance(row.get("basis"),str) or not row["basis"].strip():
            raise ValueError("Direction label requires an independent observation basis")
        value=np.asarray(row["xyz"],dtype=float)
        length=np.linalg.norm(value)
        if value.shape!=(3,) or not np.isfinite(length) or length<1e-8:
            raise ValueError("Direction requires three finite nonzero-vector components")
        key=(frame,"LR".index(row["side"]),AXES.index(row["axis"]))
        if key in samples:
            raise ValueError("Duplicate direction label at this frame, side and role")
        samples[key]=value/length
    return samples


def consensus(labels,frames):
    readers=[directions(label,frames) for label in labels]
    keys=set.intersection(*(set(r) for r in readers))
    result=np.zeros((frames,2,len(AXES),3),dtype="f")
    disagreement=0
    for key in keys:
        vectors=[r[key] for r in readers]
        if len(vectors)==2 and np.dot(*vectors)<np.cos(np.deg2rad(10)):
            disagreement+=1
            continue
        v=np.mean(vectors,axis=0)
        result[key]=v/np.linalg.norm(v)
    return result,disagreement


def measurements(packet):
    valid=np.asarray(packet["pole_valid"])
    mask=packet["axis_valid"]
    terminal=np.stack((mask[:,0,0],mask[:,0,1],mask[:,1,0],mask[:,1,1]),axis=1)
    available=np.concatenate((valid,np.broadcast_to(terminal,(len(valid),*terminal.shape))),axis=2)
    observed=np.concatenate((packet["poles"],np.stack((packet["forward"][:,:,0],packet["normal"][:,:,0],
                             packet["forward"][:,:,1],packet["normal"][:,:,1]),axis=2)),axis=2)
    available &= np.isfinite(observed).all(axis=-1)&(np.linalg.norm(observed,axis=-1)>.5)
    near=np.asarray(packet["angle_valid"][:,:,:2])&(packet["angles_deg"][:,:,:2]>=170)
    return observed,available,near


def score(rows):
    result={}
    for j,key in enumerate(AXES):
        errors=[]
        known=near_count=near_valid=pairs=jumps=0
        for r in rows:
            truth=r["direction_truth"][:,:,j]
            observed=r["direction_observed"][:,:,j]
            labeled=np.linalg.norm(truth,axis=-1)>.5
            available=r["direction_valid"][:,:,j]
            valid=labeled&available
            if j<2:
                near=r["near_extension"][:,:,j]
                near_count+=int(near.sum())
                near_valid+=int((near&available).sum())
            def angle(a,b):
                dot=np.einsum("...i,...i->...",a,b)
                return np.rad2deg(np.arccos(np.clip(dot,-1,1)))
            known+=int(labeled.sum())
            errors.extend(angle(truth[valid],observed[valid]).tolist())
            adjacent=valid[1:]&valid[:-1]
            pairs+=int(adjacent.sum())
            jumps+=int((adjacent&(angle(truth[1:],truth[:-1])<30)&(angle(observed[1:],observed[:-1])>60)).sum())
        result[key]=dict(labeled_side_frames=known,common_valid=len(errors),error_p95_degrees=float(np.percentile(errors,95)) if errors else None,
                         common_adjacent_pairs=pairs,extra_jumps_per_10000_pairs=10000*jumps/pairs if pairs else None)
        if j<2:
            result[key].update(near_extension_side_frames=near_count,observable_near=near_valid,
                               near_extension_coverage=near_valid/near_count if near_count else None)
    return result


def coverage(folder):
    manifest=json.loads((folder/"manifest.json").read_bytes())
    total=Counter()
    rows=[]
    for case in manifest["cases"]:
        with np.load(folder/"evidence"/(case["sha256"]+".npz"),allow_pickle=False) as packet:
            if str(packet["source_sha256"])!=case["sha256"] or not np.array_equal(packet["ticks"],case["ticks"]):
                raise ValueError("Evidence / source clock mismatch")
            _,valid,near=measurements(packet)
            counts=dict(zip(AXES,map(int,valid.sum(axis=(0,1)))))
            counts["side_frames"]=2*len(valid)
            for j,key in enumerate(AXES[:2]):
                counts[key+"_near"]=int(near[:,:,j].sum())
                counts[key+"_near_observed"]=int((near[:,:,j]&valid[:,:,j]).sum())
            total.update(counts)
            rows.append(dict(source=case["source"],sha256=case["sha256"],split=case["split"],counts=counts))
    (folder/"direction-coverage.json").write_text(json.dumps(dict(near_extension_degrees=170,
            totals=dict(total),cases=rows),ensure_ascii=False,indent=2),encoding="utf8")
    print(dict(total))


def compare_repairs(folder):
    from fbxpipe.core import FbxFile
    from rig_v2.native_evidence import measure
    from rig_v2.transfer import file_hash
    def load(path):
        return json.loads(path.read_bytes())
    pkg=load(folder/"windows-preview/verification.json")
    batch_dir=folder/"rule-training-regression"/pkg["installer_sha256"][:12]
    batch=load(batch_dir/"index.json")
    archive=load(folder/"manifest.json")
    cases={r["sha256"]:r for r in archive["cases"]}
    reviewed={r["sha256"]:r for r in load(folder/"reviewed/index.json")["cases"]}
    rows=[]
    for case in batch["cases"]:
        if case["decision"]!="repaired":
            continue
        qpath=folder/case["quality"]
        q=load(qpath)
        original=Path(q["source"])
        repaired=qpath.with_name("repaired.fbx")
        sha=case["sha256"]
        if file_hash(repaired)!=q["output_sha256"] or file_hash(original)!=sha:
            raise ValueError("Repair output or original source changed")
        mapping=load(qpath.with_name("profile.json"))["mapping"]
        gold=None
        if sha in reviewed:
            path=folder/"reviewed"/(sha+".npz")
            if file_hash(path)!=reviewed[sha]["reviewed_sha256"]:
                raise ValueError("Reviewed directions changed")
            with np.load(path,allow_pickle=False) as truth:
                mapping=json.loads(str(truth["confirmed_mapping"]))
                gold=truth["direction_truth"]
        tracks=[]
        for path in (original,repaired):
            with FbxFile(path,motion_only=True) as file:
                packet=measure(file,file.take(q["take"]),file.canonical_rest_skeleton(),mapping)
                if not np.array_equal(packet["ticks"],cases[sha]["ticks"]):
                    raise ValueError("Repair / source samples differ")
                tracks.append(measurements(packet))
        (raw,rv,near),(final,fv,_)=tracks
        common=rv&fv
        metrics={}
        for j,key in enumerate(AXES):
            ok=common[:,:,j]
            degrees=np.rad2deg(np.arccos(np.clip((raw[:,:,j]*final[:,:,j]).sum(axis=-1),-1,1)))
            pair=ok[:-1]&ok[1:]
            def turns(v):
                return np.rad2deg(np.arccos(np.clip((v[:-1,:,j]*v[1:,:,j]).sum(axis=-1),-1,1)))
            jumps=np.argwhere(pair&(turns(final)>60)&(turns(raw)<30))
            worst=None
            if ok.any():
                i,s=np.unravel_index(np.where(ok,degrees,-1).argmax(),ok.shape)
                worst=dict(frame=int(i),side="LR"[s],degrees=float(degrees[i,s]))
            metrics[key]=dict(common_valid=int(ok.sum()),common_adjacent_pairs=int(pair.sum()),
                              source_to_written_p95_deg=float(np.percentile(degrees[ok],95)) if ok.any() else None,
                              worst=worst,new_fast_turns=[dict(frame=int(i+1),side="LR"[s]) for i,s in jumps])
        result=dict(source=case["source"],source_sha256=sha,output_sha256=q["output_sha256"],take=q["take"],directions=metrics)
        if gold is not None:
            result["human_comparison"]={mode:score([dict(direction_truth=gold,direction_observed=v,
                                       direction_valid=common,near_extension=near)]) for mode,v in (("source",raw),("repaired",final))}
        rows.append(result)
    result=dict(installer_sha256=pkg["installer_sha256"],subset="accepted_training_rule_outputs",cases=rows)
    (batch_dir/"direction-readback.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print("Measured paired FBX readback on",len(rows),"accepted clips.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--compare-repairs",action="store_true")
    args=parser.parse_args()
    if args.compare_repairs:
        compare_repairs(args.folder)
    else:
        coverage(args.folder)
