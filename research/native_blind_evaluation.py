"""Evaluate a frozen evidence candidate against original-clock human labels and the native rules."""
import argparse
import json
from pathlib import Path
import numpy as np
from product.evaluation import contact_metrics
from product.native_candidate import contact_plan
from research.native_labels import TARGETS, FAULTS
from research.native_orientation import score
from rig_v2.native_forecast import clock_indices
from rig_v2.transfer import file_hash


def evaluate(root, model_dir):
    import onnxruntime as ort
    index=json.loads((root/"reviewed/index.json").read_bytes())
    if len(index["cases"])!=240:
        raise ValueError("Independent evaluation requires the completed review cohort")
    card=json.loads((model_dir/"native-evidence-candidate.json").read_bytes())
    candidate=model_dir/"native-evidence-candidate.onnx"
    if (file_hash(candidate)!=card["onnx_sha256"] or
            file_hash(model_dir/"feature-normalization.npz")!=card["normalization_sha256"] or
            file_hash(root/"manifest.json")!=card["source_manifest_sha256"] or
            file_hash(root/"reviewed/index.json")!=card["reviewed_index_sha256"]):
        raise ValueError("Model, cohort or reviewed inputs changed since calibration")
    archive=json.loads((root/"manifest.json").read_bytes())
    by_sha={r["sha256"]:r for r in archive["cases"]}
    norm=np.load(model_dir/"feature-normalization.npz",allow_pickle=False)
    runtime=ort.InferenceSession(str(candidate),providers=["CPUExecutionProvider"])
    train_families={r["family"] for r in index["cases"] if r["split"]=="train"}
    train_actions={a for r in index["cases"] if r["split"]=="train" for a in r.get("actions",[])}
    groups={}
    for r in index["cases"]:
        for field in ("group","recording","actor"):
            identity=r.get(field)
            if identity and groups.setdefault((field,identity),r["split"])!=r["split"]:
                raise ValueError("Actor or recording leaks across splits")
    rows=[]
    from fbxpipe.core import FbxFile
    from rig_v2 import native_cleanup as native
    for case in index["cases"]:
        if case["split"]!="blind" or not case.get("motion_representative",True):
            continue
        sha=case["sha256"]
        record=by_sha[sha]
        source=Path(archive["library"])/record["source"]
        if file_hash(source)!=sha:
            raise ValueError("Source changed")
        reviewed=root/"reviewed"/(sha+".npz")
        if file_hash(reviewed)!=case["reviewed_sha256"]:
            raise ValueError("Reviewed clip changed after cohort freeze")
        with np.load(reviewed,allow_pickle=False) as sample:
            clock=sample["timestamps"]
            ids=clock_indices(clock)
            x=np.clip((sample["features"][ids]-norm["center"])/norm["scale"],-8,8).transpose(1,0,2)
            scores=runtime.run(None,{"normalized_features":x.astype("f")})[0].transpose(1,0,2)
            # Restore predictions to each original timestamp, including a fractional final frame.
            idx=np.rint((clock-clock[0])*30).astype(int).clip(0,len(ids)-1)
            scores=scores[idx]
            truth=sample["labels"]
            mapping=json.loads(str(sample["confirmed_mapping"]))
            direction_data={key:sample[key] for key in ("direction_truth","direction_observed","direction_valid","near_extension")}
        base=np.zeros(truth.shape[:2],int)
        proposed=np.zeros_like(base,dtype=bool)
        available=True
        with FbxFile(source,motion_only=True) as fb:
            sk=fb.canonical_rest_skeleton()
            try:
                rig=native.mapped_source_rig(fb,sk,mapping)
            except ValueError:
                available=False
            if available:
                stack=fb.take(record["take"])
                world=native.sample(fb,stack,rig,record["ticks"])
                geo=native.geometry(native.foot_shapes(rig,world),rig)
                for side,a,b,*_ in native.low_motion_windows(world,rig,geo,clock):
                    base[a:b,"LR".index(side)]=2
                phase=np.exp(scores[:,:,:4]-scores[:,:,:4].max(axis=2,keepdims=True))
                phase/=phase.sum(axis=2,keepdims=True)
                heads=1/(1+np.exp(-np.clip(scores[:,:,4:],-60,60)))
                _,proposed=contact_plan(phase,heads,clock,rig,world)
        rows.append(dict(sha256=sha,recording=case["recording"],family=case["family"],category=case["category"],clock=clock,
                         phase=truth[:,:,0].astype(int),candidate=scores[:,:,:4].argmax(axis=2),baseline=base,
                         baseline_available=available,out_of_family=case["family"] not in train_families,
                         out_of_action=bool(case.get("actions") and train_actions and train_actions.isdisjoint(case["actions"])),
                         labels=truth,scores=scores,proposed_lock=proposed,**direction_data))
    def metrics(sample):
        paired=[r for r in sample if r["baseline_available"]]
        result={"clips":len(sample),"paired_clips":len(paired),
                "measured_source_directions":score(sample),
                "candidate_all":contact_metrics(sample,"candidate"),
                "paired":{k:contact_metrics(paired,k) for k in ("candidate","baseline")}}
        for j,name in enumerate((*FAULTS,"protected_event"),1):
            tp=fp=fn=known=0
            for r in sample:
                actual=r["labels"][:,:,j]
                pred=r["scores"][:,:,3+j]>=0
                tp+=int(((actual==1)&pred).sum())
                fp+=int(((actual==0)&pred).sum())
                fn+=int(((actual==1)&~pred).sum())
                known+=int((actual>=0).sum())
            result[name]=dict(labeled=known,tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None)
        n=incorrect=eligible=rule_locks=model_locks=0
        for r in sample:
            sliding=r["labels"][:,:,TARGETS.index("allow_sliding")]==1
            n+=int(sliding.sum())
            incorrect+=int((sliding&(r["candidate"]==2)).sum())
            if r["baseline_available"]:
                eligible+=int(sliding.sum())
                rule_locks+=int((sliding&(r["baseline"]==2)).sum())
                model_locks+=int((sliding&r["proposed_lock"]).sum())
        result["intentional_sliding_frames"]=n
        result["incorrect_flat_calls_on_slide"]=incorrect
        result["proposed_lock_on_intentional_slide"]=dict(eligible_side_frames=eligible,rule=rule_locks,model=model_locks,
                rule_rate=rule_locks/eligible if eligible else None,model_rate=model_locks/eligible if eligible else None)
        return result
    output=dict(candidate_sha256=card["onnx_sha256"],all=metrics(rows),
                unfamiliar_families=metrics([r for r in rows if r["out_of_family"]]),
                unfamiliar_actions=metrics([r for r in rows if r["out_of_action"]]),
                unfamiliar_family_and_action=metrics([r for r in rows if r["out_of_family"] and r["out_of_action"]]),
                by_category={k:metrics([r for r in rows if r["category"]==k]) for k in sorted({r["category"] for r in rows})},
                by_family={k:metrics([r for r in rows if r["family"]==k]) for k in sorted({r["family"] for r in rows})})
    # Resample independent recordings, not frames, for the paired metric difference.
    recs=sorted({r["recording"] for r in rows if r["baseline_available"]})
    advantages=[]
    if len(recs)>=2:
        rng=np.random.default_rng(20261202)
        for _ in range(400):
            subset=[r for name in rng.choice(recs,len(recs),replace=True) for r in rows
                    if r["baseline_available"] and r["recording"]==name]
            f=[contact_metrics(subset,k)["macro_f1"] for k in ("candidate","baseline")]
            if None not in f:
                advantages.append(f[0]-f[1])
    output["paired_f1_delta_recording_ci95"]=np.percentile(advantages,[2.5,97.5]).tolist() if advantages else None
    output["paired_inputs"]=[dict(sha256=r["sha256"],recording=r["recording"],family=r["family"],category=r["category"],
                                  candidate=contact_metrics([r],"candidate"),baseline_available=r["baseline_available"],
                                  baseline=contact_metrics([r],"baseline") if r["baseline_available"] else None) for r in rows]
    path=model_dir/"blind-evidence-report.json"
    if path.exists():
        raise FileExistsError("Archive this blind evaluation before recording a new model version")
    path.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("model_dir",type=Path)
    args=parser.parse_args()
    evaluate(args.root,args.model_dir)

