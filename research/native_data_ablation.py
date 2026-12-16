"""Compare the three frozen evidence-training arms on identical annotated recordings."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from research.native_release_evaluation import digest,load,write


ARMS=("local","real","real-generated")
CONTROLS=("source_manifest_sha256","reviewed_index_sha256","pretrained_sha256","normalization_sha256",
          "injected_index_sha256","parameters","epochs","optimizer_updates","steps_per_epoch_budget","seed")


def macro(confusion):
    n=confusion.sum(axis=-1)+confusion.sum(axis=-2)
    f=np.divide(2*np.diagonal(confusion,axis1=-2,axis2=-1),n,out=np.zeros(n.shape),where=n>0)
    count=(n>0).sum(axis=-1)
    return np.divide(f.sum(axis=-1),count,out=np.full(count.shape,np.nan),where=count>0)


def paired(records):
    groups=defaultdict(lambda:np.zeros((3,4,4),dtype=np.int64))
    for row in records:
        groups[row["recording"]]+=np.array(row["confusions"])
    matrices=np.stack(list(groups.values()))
    totals=matrices.sum(axis=0)
    f=macro(totals)
    scores={a:float(v) if np.isfinite(v) else None for a,v in zip(ARMS,f)}
    diffs={}
    sampled=None
    if len(groups)>=2:
        weights=np.random.default_rng(20261202).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=1000)
        sampled=macro(np.einsum("br,rijk->bijk",weights,matrices))
    for i,j in ((0,1),(1,2),(0,2)):
        delta=sampled[:,j]-sampled[:,i] if sampled is not None else np.array([])
        valid=delta[np.isfinite(delta)]
        diffs[ARMS[j]+"_minus_"+ARMS[i]]=dict(delta=float(f[j]-f[i]) if np.isfinite(f[[i,j]]).all() else None,
                  recording_bootstrap_ci95=np.percentile(valid,[2.5,97.5]).tolist() if len(valid) else None,
                  valid_resamples=len(valid))
    return dict(clips=len(records),independent_recordings=len(groups),phase_macro_f1=scores,paired_differences=diffs)


def compare(root,output):
    if output.exists():
        raise FileExistsError("Use a fresh report for each ablation")
    cards=[]
    blind=[]
    reports={}
    cohort=load(root/"reviewed/index.json")
    expected={r["sha256"]:(r["recording"],r["family"],r["category"]) for r in cohort["cases"]
              if r["split"]=="blind" and r.get("motion_representative",True)}
    if not expected or len(cohort["cases"])!=240:
        raise ValueError("A completed independent cohort is required")
    for i,arm in enumerate(ARMS):
        folder=root/"models"/("supervised-"+arm)
        card=load(folder/"native-evidence-candidate.json")
        report=load(folder/"blind-evidence-report.json")
        if (card["arm"]!=arm or digest(folder/"native-evidence-candidate.onnx")!=card["onnx_sha256"]
                or card["onnx_sha256"]!=report["candidate_sha256"] or digest(root/"reviewed/index.json")!=card["reviewed_index_sha256"]
                or digest(root/"manifest.json")!=card["source_manifest_sha256"]
                or digest(folder/"feature-normalization.npz")!=card["normalization_sha256"]):
            raise ValueError("Weights, dataset or report fingerprint mismatch")
        if i and any(card[k]!=cards[0][k] for k in CONTROLS):
            raise ValueError("Unequal training budgets, input snapshots or initial weights")
        pools={k for k,v in card["selected_updates_by_pool"].items() if v and k in ("real_soma","generated_soma")}
        if pools!=set(("real_soma","generated_soma")[:i]):
            raise ValueError("Selected model did not learn from its declared training pools")
        seen={}
        for r in report["paired_inputs"]:
            key=r["sha256"]
            if key in seen or expected.get(key)!=(r["recording"],r["family"],r["category"]):
                raise ValueError("Duplicate or incompatible blind recording")
            matrix=np.asarray(r["candidate"]["confusion"])
            if matrix.shape!=(4,4) or matrix.dtype.kind not in "iu" or (matrix<0).any():
                raise ValueError("Invalid phase confusion matrix")
            if i and (not np.array_equal(matrix.sum(axis=1),blind[0][key].sum(axis=1))):
                raise ValueError("Models were scored on different human phase labels")
            seen[key]=matrix
        if set(seen)!=set(expected):
            raise ValueError("Missing blind cases in comparison")
        cards.append(card)
        blind.append(seen)
        reports[arm]=dict(onnx_sha256=card["onnx_sha256"],blind_report_sha256=digest(folder/"blind-evidence-report.json"),
                          selected_epoch=card["selected_epoch"],training_updates=card["updates_by_pool"],
                          selected_updates=card["selected_updates_by_pool"],evidence_metrics=report["all"])
    real=lambda card:sorted((r["recording"],r["source_sha256"],r["features_sha256"]) for r in card["external_sources"]["real_soma"])
    if not real(cards[1]) or real(cards[1])!=real(cards[2]):
        raise ValueError("Real SOMA cohort differs across external arms")
    rows=[dict(recording=r,family=f,category=c,confusions=[b[k] for b in blind]) for k,(r,f,c) in sorted(expected.items())]
    grouped={key:{v:paired([r for r in rows if r[key]==v]) for v in sorted({r[key] for r in rows})} for key in ("family","category")}
    write(output,dict(controls={k:cards[0][k] for k in CONTROLS},models=reports,all=paired(rows),groups=grouped,
                      unit="paired independent recording",bootstrap_seed=20261202))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    compare(args.root,args.output)
