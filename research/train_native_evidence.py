"""Fine-tune the pretrained chain encoder on independently reviewed native-clock annotations."""
import argparse
from pathlib import Path
import hashlib
import json
import shutil
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F
from research.native_labels import FAULTS, TARGETS
from research.native_motion_model import ChainTCN, clock_indices


def loss_on_labels(logits, truth):
    losses = []
    known = truth[:,:,0]>=0
    if known.any():
        losses.append(F.cross_entropy(logits[:,:,:4][known],truth[:,:,0][known].long()))
    for j in range(1,10):
        y = truth[:,:,j]
        known = y>=0
        if known.any():
            losses.append(F.binary_cross_entropy_with_logits(logits[:,:,j+3][known],y[known]))
    return torch.stack(losses).mean() if losses else None


def train(folder,epochs,external=None,arm="local"):
    if epochs<1:
        raise ValueError("Need a positive training budget")
    root = folder/"reviewed"
    labels = json.loads((root/"index.json").read_bytes())
    cases = labels["cases"]
    if len(cases)!=240 or len({r["sha256"] for r in cases})!=len(cases):
        raise ValueError(f"Reviewed recordings: {len(cases)}/240. Complete and reconcile the review queue first.")
    manifest=folder/"manifest.json"
    forecast=json.loads((folder/"models/forecast-report.json").read_bytes())
    if forecast["source_manifest_sha256"]!=hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("Rebuild the pretrained encoder after a cohort or split change")
    expected={r["sha256"]:(r["split"],r.get("motion_representative",True)) for r in json.loads(manifest.read_bytes())["cases"]}
    if expected!={r["sha256"]:(r["split"],r.get("motion_representative",True)) for r in cases}:
        raise ValueError("Reviewed inputs differ from the frozen recording splits")
    groups = {}
    for row in cases:
        path=root/(row["sha256"]+".npz")
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row["reviewed_sha256"]:
            raise ValueError("Reviewed evidence changed after adjudication")
        for key in ("recording","actor","group"):
            value = row.get(key)
            if value and groups.setdefault((key,value),row["split"])!=row["split"]:
                raise ValueError("Reviewed identity spans multiple splits")
    pretrained=folder/"models"/"chain-dynamics.pt"
    state=torch.load(pretrained,map_location="cpu",weights_only=True)
    torch.manual_seed(state["seed"])
    torch.set_num_threads(4)
    rng=np.random.default_rng(state["seed"])
    model=ChainTCN(state["features"],13)
    weights={k:v for k,v in state["weights"].items() if not k.startswith("head.")}
    model.load_state_dict(weights,strict=False)
    data={"train":[],"calibration":[]}
    samples=[(r["split"],root/(r["sha256"]+".npz")) for r in cases if r.get("motion_representative",True)]
    pools={}
    fingerprints={"real_soma":[],"generated_soma":[]}
    pair_index=folder/"fault-pairs/index.json"
    if pair_index.is_file():
        train_groups={r["sha256"]:r["group"] for r in cases if r["split"]=="train" and r.get("motion_representative",True)}
        for pair in json.loads(pair_index.read_bytes()):
            if pair["split"]!="train" or train_groups.get(pair["clean_sha256"])!=pair["group"]:
                raise ValueError("Injected pair crosses a recording split")
            sample=pair_index.parent/pair["features"]
            if hashlib.sha256(sample.read_bytes()).hexdigest()!=pair["features_sha256"]:
                raise ValueError("Corrupted training pair changed since injection")
            samples.append(("train",sample))
            pools[sample]="local_injected"
    local_budget=sum(s=="train" for s,_ in samples)
    if arm!="local":
        if external is None:
            raise ValueError("This ablation requires a reviewed SOMA training manifest")
        pool={"real_soma"} if arm=="real" else {"real_soma","generated_soma"}
        rows=[r for r in json.loads(external.read_bytes())["cases"] if r["pool"] in pool]
        if {r["pool"] for r in rows}!=pool:
            raise ValueError("The requested SOMA pool is empty")
        present=set()
        for r in rows:
            if r["split"]!="train" or not r.get("reviewer") or not r.get("recording"):
                raise ValueError("External features require reviewed independent training takes")
            sample=external.parent/r["features"]
            ref=json.loads((external.parent/r["reference"]).read_bytes())
            if ref["pool"]!=r["pool"] or ref["recording"]!=r["recording"] or ref["source_sha256"] in present:
                raise ValueError("Mismatched external pool or duplicate source")
            if ref["source_sha256"] in expected or ref["reference_sha256"] in expected:
                raise ValueError("External take duplicates a frozen local input")
            if groups.get(("recording",r["recording"]),"train")!="train" or groups.get(("actor",r.get("actor")),"train")!="train":
                raise ValueError("External training identity overlaps local evaluation")
            if hashlib.sha256(sample.read_bytes()).hexdigest()!=r["features_sha256"]:
                raise ValueError("External evidence archive changed")
            present.add(ref["source_sha256"])
            samples.append(("train",sample))
            pools[sample]=r["pool"]
            fingerprints[r["pool"]].append(dict(recording=r["recording"],source_sha256=ref["source_sha256"],
                                                features_sha256=r["features_sha256"]))
    for split,path in samples:
        if split not in data:
            continue
        with np.load(path,allow_pickle=False) as sample:
            if str(sample["feature_version"])!="native-evidence@2":
                raise ValueError("Incompatible native features")
            idx=clock_indices(sample["timestamps"])
            x=torch.from_numpy(sample["features"][idx].transpose(1,0,2).copy())
            y=torch.from_numpy(sample["labels"][idx].transpose(1,0,2).copy())
            data[split].append((((x-state["center"])/state["scale"]).clamp(-8,8),y))
    train_values = np.concatenate([y.reshape(-1,y.shape[-1]).numpy() for _,y in data["train"]])
    for j,name in enumerate(TARGETS[:10]):
        vals = np.unique(train_values[:,j])
        known = vals[vals>=0]
        if (j==0 and set(known)!={0,1,2,3}) or (j>0 and len(known)<2):
            raise ValueError(f"Insufficient reviewed training examples for {name}")
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4)
    # Precompute windows with at least one supervised target. Each arm then takes
    # the same number of gradient steps even if its annotations are sparse.
    windows={}
    for i,(_,y) in enumerate(data["train"]):
        observed=(y[:,:,:10]>=0).any(dim=(0,2)).numpy()
        length=min(len(observed),180)
        prefix=np.r_[0,np.cumsum(observed)]
        starts=np.flatnonzero(prefix[length:]>prefix[:-length])
        if len(starts):
            windows[i]=starts
    if not windows:
        raise ValueError("Missing annotated training windows")
    best=float("inf")
    best_state=None
    train_pools=[pools.get(path,"local_recorded") for split,path in samples if split=="train"]
    exposure=Counter()
    for epoch in range(epochs):
        model.train()
        order=[]
        while len(order)<local_budget:
            order.extend(rng.permutation(list(windows)))
        for i in order[:local_budget]:
            x,y=data["train"][i]
            start=int(rng.choice(windows[i]))
            stop=start+180
            loss=loss_on_labels(model(x[:,start:stop]),y[:,start:stop])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            exposure[train_pools[i]]+=1
        model.eval()
        with torch.no_grad():
            losses=[loss_on_labels(model(x),y) for x,y in data["calibration"]]
            observed=[float(loss) for loss in losses if loss is not None]
        if observed and np.mean(observed)<best:
            best=float(np.mean(observed))
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
            best_epoch=epoch+1
            best_exposure=dict(exposure)
    if best_state is None:
        raise ValueError("Missing usable calibration labels")
    model.load_state_dict(best_state)
    model.eval()
    destination=folder/"models"/("supervised-"+arm)
    destination.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(folder/"models/feature-normalization.npz",destination/"feature-normalization.npz")
    path=destination/"native-evidence-candidate.onnx"
    x=data["calibration"][0][0]
    torch.onnx.export(model,x,path,input_names=["normalized_features"],output_names=["logits"],
                      dynamic_axes={"normalized_features":{0:"batch",1:"frames"},"logits":{0:"batch",1:"frames"}},
                      opset_version=17,dynamo=False)
    import onnxruntime as ort
    with torch.no_grad():
        actual=ort.InferenceSession(str(path),providers=["CPUExecutionProvider"]).run(None,{"normalized_features":x.numpy()})[0]
        gap=float(np.max(abs(actual-model(x).numpy())))
    if gap>1e-4:
        raise ValueError(f"ONNX CPU mismatch: {gap}")
    report=dict(schema="native-repair-supervised@1",phase_logits=[0,4],faults=FAULTS,arm=arm,
                pretrained_sha256=hashlib.sha256(pretrained.read_bytes()).hexdigest(),parameters=sum(p.numel() for p in model.parameters()),
                injected_index_sha256=hashlib.sha256(pair_index.read_bytes()).hexdigest() if pair_index.is_file() else None,
                external_sources=fingerprints,updates_by_pool=dict(exposure),selected_epoch=best_epoch,
                selected_updates_by_pool=best_exposure,
                normalization_sha256=hashlib.sha256((destination/"feature-normalization.npz").read_bytes()).hexdigest(),
                source_manifest_sha256=forecast["source_manifest_sha256"],steps_per_epoch_budget=local_budget,
                optimizer_updates=local_budget*epochs,epochs=epochs,seed=state["seed"],
                reviewed_index_sha256=hashlib.sha256((root/"index.json").read_bytes()).hexdigest(),
                protected_event=10,confidence=11,strength_cap=12,calibration_loss=best,
                approved_for_automatic_repair=False,onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                cpu_export_max_abs=gap)
    path.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--epochs",type=int,default=30)
    parser.add_argument("--external",type=Path)
    parser.add_argument("--arm",choices=("local","real","real-generated"),default="local")
    args=parser.parse_args()
    train(args.folder,args.epochs,args.external,args.arm)

