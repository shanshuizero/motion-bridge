"""Run the local dynamics encoder in ONNX Runtime CPU at the training clock."""
from pathlib import Path
import sys
import time
import json
import numpy as np

from rig_v2.native_evidence import temporal_features
from rig_v2.transfer import file_hash


def clock_indices(clock,rate=30):
    grid=np.arange(int(np.floor((clock[-1]-clock[0])*rate+1e-7))+1)/rate+clock[0]
    hi=np.searchsorted(clock,grid).clip(0,len(clock)-1)
    lo=np.maximum(hi-1,0)
    return np.where(grid-clock[lo]<=clock[hi]-grid,lo,hi)


def infer_motion(packet, folder, destination, runtime=None):
    if runtime:
        sys.path.insert(0,str(runtime))
    try:
        import onnxruntime as ort
    finally:
        if runtime:
            sys.path.pop(0)
    card=json.loads((folder/"forecast-report.json").read_bytes())
    model=folder/"chain-dynamics.onnx"
    norm=folder/"feature-normalization.npz"
    if (card.get("feature_version")!="native-evidence@2" or card["onnx_sha256"]!=file_hash(model)
            or card["normalization_sha256"]!=file_hash(norm)):
        raise ValueError("Dynamics model / feature normalization fingerprint mismatch")
    x=temporal_features(packet)
    clock=packet["timestamps"]
    ids=clock_indices(clock,card["rate"])
    with np.load(norm,allow_pickle=False) as weights:
        normalized=np.clip((x[ids]-weights["center"])/weights["scale"],-8,8).transpose(1,0,2).copy()
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    runtime=ort.InferenceSession(str(model),sess_options=options,providers=["CPUExecutionProvider"])
    started=time.perf_counter()
    chunks=[]
    for start in range(0,len(ids),1024):
        # The causal TCN uses 63 samples of context including the current one.
        lo=max(0,start-62)
        window=normalized[:,lo:start+1024]
        chunks.append(runtime.run(None,{"normalized_features":window})[0][:,start-lo:])
    delta=np.concatenate(chunks,axis=1).transpose(1,0,2)
    pts=list(packet["points"])
    endpoints=[pts.index(k) for k in ("Foot","Hand")]
    relative=packet["relative_m"][ids][:,:,endpoints].reshape(len(ids),2,6)/float(packet["feature_scale_m"])
    angles=packet["angles_deg"][ids,:,:2]/180.
    signal=np.concatenate((relative,angles),axis=-1)
    offset=3
    valid=np.zeros_like(delta,dtype=bool)
    known=packet["point_valid"][:,endpoints]&packet["point_valid"][:,[0]]
    valid[:-offset,:,:6]=np.repeat(known,3,axis=1)
    valid[:-offset,:,6:]=packet["angle_valid"][ids[:-offset],:,:2]&packet["angle_valid"][ids[offset:],:,:2]
    residual=np.zeros_like(delta)
    residual[:-offset]=(signal[offset:]-signal[:-offset])-delta[:-offset]
    np.savez_compressed(destination,source_tick_indices=ids,ticks=packet["ticks"][ids],delta_100ms=delta,
                        residual=residual,observed_valid=valid,position_scale_m=packet["feature_scale_m"])
    return dict(usage="motion_forecast_for_review",model_sha256=card["onnx_sha256"],horizon_ms=100,
                seconds=time.perf_counter()-started,valid_values=int(valid.sum()),file=destination.name)

