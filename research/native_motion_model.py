"""Learn native-chain dynamics from training recordings; evaluate forecasts on calibration only."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


RATE = 30
LOOKAHEAD = 3
CONTEXT = 63


class ChainTCN(nn.Module):
    def __init__(self, features, outputs, width=176):
        super().__init__()
        self.embed = nn.Conv1d(features, width, 1)
        self.blocks = nn.ModuleList(nn.Conv1d(width,width,3,dilation=d) for d in (1,2,4,8,16))
        self.head = nn.Conv1d(width,outputs,1)

    def forward(self, x):
        x = self.embed(x.transpose(1,2))
        for layer in self.blocks:
            x = x + F.gelu(layer(F.pad(x,(2*layer.dilation[0],0))))
        return self.head(x).transpose(1,2)


def clock_indices(clock):
    grid = np.arange(int(np.floor((clock[-1]-clock[0])*RATE+1e-7))+1)/RATE+clock[0]
    hi = np.searchsorted(clock,grid).clip(0,len(clock)-1)
    lo = np.maximum(hi-1,0)
    return np.where(grid-clock[lo] <= clock[hi]-grid,lo,hi)


def load_case(base, row):
    with np.load(base/"evidence"/(row["sha256"]+".npz"),allow_pickle=False) as data:
        if str(data["source_sha256"]) != row["sha256"] or str(data["feature_version"]) != "native-evidence@2":
            raise ValueError("Evidence provenance mismatch")
        index = clock_indices(data["timestamps"])
        x = data["features"][index].transpose(1,0,2).copy()
        pts = data["points"].tolist()
        joints = [pts.index(n) for n in ("Foot","Hand")]
        positions = data["relative_m"][index][:,:,joints].reshape(len(index),2,6)/float(data["feature_scale_m"])
        angles = data["angles_deg"][index,:,:2]/180.
        signal = np.concatenate((positions,angles),axis=-1)
        delta = signal[LOOKAHEAD:]-signal[:-LOOKAHEAD]
        mask = data["point_valid"][:,joints] & data["point_valid"][:,[0]]
        known = np.broadcast_to(np.repeat(mask,3,axis=-1),positions.shape)
        valid = np.concatenate((known,data["angle_valid"][index,:,:2]),axis=-1)
        return x[:,:-LOOKAHEAD],delta.transpose(1,0,2).copy(),(valid[:-LOOKAHEAD]&valid[LOOKAHEAD:]).transpose(1,0,2).copy()


def train(folder, epochs, seed):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest_path = folder/"manifest.json"
    cases = json.loads(manifest_path.read_bytes())["cases"]
    groups = {}
    for row in cases:
        if groups.setdefault(row["group"],row["split"]) != row["split"]:
            raise ValueError("Recording group crosses splits")
    splits = {}
    for split in ("train","calibration"):
        splits[split] = [load_case(folder,r) for r in cases if r["split"]==split and r.get("motion_representative",True)]
    train_rows = splits["train"]
    feature_bank = np.concatenate([x.reshape(-1,x.shape[-1]) for x,_,_ in train_rows])
    center = feature_bank.mean(0,dtype="d").astype("f")
    scale = np.maximum(feature_bank.std(0,dtype="d"),.001).astype("f")
    model = ChainTCN(len(center),8).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0005)
    batches = {}
    for split, rows in splits.items():
        batches[split] = [(torch.from_numpy(np.clip((x-center)/scale,-8,8)).to(device),
                           torch.tensor(y,device=device),torch.tensor(valid,device=device))
                          for x,y,valid in rows]
    def validate():
        score = np.zeros(8)
        baseline = np.zeros(8)
        count = np.zeros(8)
        with torch.no_grad():
            for x,y,valid in batches["calibration"]:
                prediction = model(x)
                score += ((prediction-y).abs()*valid).sum((0,1)).cpu().numpy()
                baseline += (y.abs()*valid).sum((0,1)).cpu().numpy()
                count += valid.sum((0,1)).cpu().numpy()
        return dict(samples=count.astype(int).tolist(),mae=(score/count.clip(1)).tolist(),
                    persistence_mae=(baseline/count.clip(1)).tolist())
    # Every recording contributes equally to the candidate updates.
    for _ in range(epochs):
        for batch in np.array_split(rng.permutation(len(train_rows)),max(1,len(train_rows)//8)):
            xs,ys,ms = [],[],[]
            for ix in batch:
                x,y,m = batches["train"][ix]
                start = rng.integers(max(1,x.shape[1]-128+1))
                end = min(x.shape[1], start+128)
                pad = 128-(end-start)
                xs.append(F.pad(x[:,start:end],(0,0,0,pad)))
                ys.append(F.pad(y[:,start:end],(0,0,0,pad)))
                ms.append(F.pad(m[:,start:end],(0,0,0,pad)))
            pred = model(torch.cat(xs))
            truth, valid = torch.cat(ys),torch.cat(ms)
            loss = (F.smooth_l1_loss(pred,truth,reduction="none",beta=.02)*valid).sum()/valid.sum().clamp_min(1)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
    model.eval()
    measured = validate()
    output = folder/"models"
    output.mkdir(exist_ok=True)
    state = {"weights":model.cpu().state_dict(),"center":torch.from_numpy(center),"scale":torch.from_numpy(scale),
             "features":len(center),"outputs":8,"rate":RATE,"lookahead":LOOKAHEAD,"seed":seed}
    torch.save(state,output/"chain-dynamics.pt")
    torch.onnx.export(model,torch.zeros(1,128,len(center)),str(output/"chain-dynamics.onnx"),
                      input_names=["normalized_features"],output_names=["delta_100ms"],opset_version=17,
                      dynamic_axes={"normalized_features":{0:"batch",1:"frames"},"delta_100ms":{0:"batch",1:"frames"}},
                      dynamo=False)
    import onnxruntime as ort
    runtime = ort.InferenceSession(str(output/"chain-dynamics.onnx"),providers=["CPUExecutionProvider"])
    test = batches["calibration"][0][0].cpu()
    with torch.no_grad():
        start = time.perf_counter()
        output_cpu = runtime.run(None,{"normalized_features":test.numpy()})[0]
        elapsed = time.perf_counter()-start
        error = float(np.max(abs(output_cpu-model(test).numpy())))
    if error > 1e-4:
        raise ValueError(f"CPU export mismatch: {error}")
    np.savez(output/"feature-normalization.npz",center=center,scale=scale)
    report = dict(stage="self_supervised_forecast",usage="encoder_initialization",
                  feature_version="native-evidence@2",position_unit="observed leg length or pelvis-ankle chord P90",
                  outputs=["ankle_dx","ankle_dy","ankle_dz","wrist_dx","wrist_dy","wrist_dz",
                           "knee_delta_halfturn","elbow_delta_halfturn"],
                  split_counts=dict(Counter(r["split"] for r in cases)),blind_evaluated=False,
                  representative_counts=dict(Counter(r["split"] for r in cases if r.get("motion_representative",True))),
                  source_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  parameters=sum(p.numel() for p in model.parameters()),rate=RATE,epochs=epochs,seed=seed,
                  calibration=measured,onnx_cpu_max_abs_difference=error,cpu_seconds=elapsed,cpu_frames=test.shape[1],
                  onnx_sha256=hashlib.sha256((output/"chain-dynamics.onnx").read_bytes()).hexdigest(),
                  normalization_sha256=hashlib.sha256((output/"feature-normalization.npz").read_bytes()).hexdigest(),
                  supervised_repair_ready=False)
    (output/"forecast-report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--epochs",type=int,default=30)
    parser.add_argument("--seed",type=int,default=20261202)
    args = parser.parse_args()
    train(args.folder,args.epochs,args.seed)

