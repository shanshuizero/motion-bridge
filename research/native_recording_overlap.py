"""Screen frozen splits for motion overlap before independent human recording identification."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def landmarks(packet):
    # Distances are invariant to rigid transforms. Swapping the two side blocks
    # also handles mirrored motion without assuming a particular FBX up axis.
    points=packet["points"].tolist()
    hip,hand,foot=[points.index(k) for k in ("Hips","Hand","Foot")]
    scale=float(packet["feature_scale_m"])
    if not (packet["point_valid"][:,[hip,hand,foot]].all() and scale>1e-6):
        return None
    p=packet["position_m"].astype("d")
    arms=p[:,:,hand];legs=p[:,:,foot]
    norm=lambda x:np.linalg.norm(x,axis=-1)/scale
    dist=np.stack((norm(arms-p[:,:,hip]),norm(legs-p[:,:,hip]),norm(arms-legs),norm(arms-legs[:,::-1])),axis=-1)
    # Bilateral distances help reject similar wrist-hip lengths on different poses.
    extra=np.stack((norm(arms[:,0]-arms[:,1]),norm(legs[:,0]-legs[:,1])),axis=-1)
    return np.column_stack((dist.reshape(len(p),8),extra))


def resample(clock,values,t):
    return np.column_stack([np.interp(t,clock,v) for v in values.T])


def scan(root,output,all_splits=False):
    manifest=json.loads((root/"manifest.json").read_bytes())
    cases=manifest["cases"]
    streams={}
    keys=[]
    vectors=[]
    for i,row in enumerate(cases):
        with np.load(root/"evidence"/(row["sha256"]+".npz"),allow_pickle=False) as packet:
            if str(packet["source_sha256"])!=row["sha256"] or not np.array_equal(packet["ticks"],row["ticks"]):
                raise ValueError("Incorrect source evidence")
            x=landmarks(packet)
            clock=packet["timestamps"]-packet["timestamps"][0]
        if x is None:
            continue
        streams[i]=(clock,x)
        spans=[(0.,clock[-1])]
        for duration in (1.5,2.,3.):
            spans.extend((float(t),duration) for t in np.arange(0,clock[-1]-duration+.000001,.25))
        for start,duration in spans:
            if duration<.8:
                continue
            y=resample(clock,x,start+np.linspace(0,duration,6))
            if np.sqrt(np.mean(y.var(axis=0)))<.025:
                continue
            for mirror in (False,True):
                z=y[:,[4,5,6,7,0,1,2,3,8,9]] if mirror else y
                keys.append((i,start,duration,mirror))
                vectors.append(z.ravel())
    # Enumerate neighbours within the coarse radius. Keep only the three closest
    # window hypotheses per clip pair, then check them at much higher resolution.
    vec=np.asarray(vectors)
    best=defaultdict(list)
    if len(vec):
        tree=cKDTree(vec)
        for j,(i,a,d,flip) in enumerate(keys):
            if flip:
                continue
            for k in tree.query_ball_point(vec[j],.018*np.sqrt(vec.shape[1])):
                h,b,e,m=keys[k]
                if h<=i or (not all_splits and cases[i]["split"]==cases[h]["split"]):
                    continue
                values=best[i,h]
                err=float(np.mean((vec[j]-vec[k])**2))
                item=(err,a,d,b,e,m)
                if len(values)<3 or item<values[-1]:
                    values.append(item);values.sort()
                    del values[3:]
    pairs=[]
    for (i,h),hypotheses in best.items():
        ca,xa=streams[i]
        cb,xb=streams[h]
        verified=[]
        for _,a,d,b,e,mirror in hypotheses:
            speed=e/d
            start=max(0.,a-b/speed)
            end=min(ca[-1],a+(cb[-1]-b)/speed)
            t=np.linspace(start,end,max(2,round((end-start)*30)+1))
            y=resample(ca,xa,t)
            z=resample(cb,xb,b+(t-a)*speed)
            if mirror:
                z=z[:,[4,5,6,7,0,1,2,3,8,9]]
            # Locate the actual shared passage, rather than comparing stationary
            # lead-in/out or treating a small matching window as an entire take.
            good=np.sqrt(np.mean((y-z)**2,axis=1))<=.025
            edges=np.flatnonzero(np.diff(np.r_[False,good,False]))
            for lo,hi in edges.reshape(-1,2):
                duration=t[hi-1]-t[lo]
                if duration<.8 or np.sqrt(np.mean(y[lo:hi].var(axis=0)))<.025:
                    continue
                rms=float(np.sqrt(np.mean((y[lo:hi]-z[lo:hi])**2)))
                fraction=duration/min(ca[-1],cb[-1]/speed)
                if rms>.015 or (fraction<.8 and duration<1.5):
                    continue
                verified.append(dict(start_a_s=float(t[lo]),end_a_s=float(t[hi-1]),start_b_s=float(b+(t[lo]-a)*speed),
                                     end_b_s=float(b+(t[hi-1]-a)*speed),speed_ratio=float(speed),mirror=mirror,
                                     overlap_fraction_of_shorter=float(fraction),normalized_rms=rms))
        if verified:
            trace=max(verified,key=lambda s:(s["overlap_fraction_of_shorter"],-s["normalized_rms"]))
            pairs.append(dict(a=cases[i]["source"],b=cases[h]["source"],sha_a=cases[i]["sha256"],sha_b=cases[h]["sha256"],
                              split_a=cases[i]["split"],split_b=cases[h]["split"],**trace))
    report=dict(schema="native-recording-overlap-screen@1",source_count=len(cases),measurable_landmarks=len(streams),
                coarse_descriptors=len(vec),coarse_pairs=len(best),include_within_split=all_splits,review_candidates=pairs,
                role="identity_review_only",blind_metrics_computed=False)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print({k:v for k,v in report.items() if k!="review_candidates"},"candidates",len(pairs))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--all-splits",action="store_true")
    args=parser.parse_args()
    scan(args.root,args.output,args.all_splits)
