"""Fit an offline, recording-disjoint human rating baseline. No automatic labels."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np

FEATURES = ["p95", "root", "depth_mm", "log_jerk", "pole_jump_rate", "slip", "missing_support",
            "pad", "slide", "roll", "level", "lower_unknown"]


def vector(row, version):
    v = row["versions"][version]
    d = v["rigid"]
    values = [d["p95"], d["root"], d["depth_mm"], np.log1p(v["jerk"]), v["extra"]/row["frames"],
              v["slip"] or 0., float(v["slip"] is None)]
    for kind in FEATURES[7:]:
        spans = [e for e in row["events"] if e["kind"]==kind]
        mask = np.zeros(row["frames"],bool)
        for e in spans:
            mask[int(e["start"]):int(e["stop"])+1] = True
        values.append(mask.mean())
    return np.array(values)


def prepare(rows, labels):
    ratings = {}
    groups = {}
    seen = set()
    for tag in labels:
        if tag.get("status")!="confirmed":
            continue
        row = rows[tag["name"]]
        version = tag["version"]
        v = row["versions"][version]
        reviewer = tag["reviewer"].strip().casefold()
        recording = tag["recording"].strip().casefold()
        if (not reviewer or not recording or tag["sha"]!=v["sha"] or row["sha256"]!=tag["source_sha"]
                or type(tag["score"]) is not int or tag["score"] not in range(1,6)
                or not 0<=tag["start"]<=tag["end"]<row["frames"]):
            raise ValueError("Invalid or outdated human annotation: "+row["name"])
        for digest in (row["sha256"],v["sha"]):
            if groups.setdefault(digest,recording)!=recording:
                raise ValueError("Duplicate motion across recording groups")
        key = (v["sha"],reviewer)
        if key in seen:
            raise ValueError("Duplicate rating by the same reviewer: "+row["name"])
        seen.add(key)
        data = ratings.setdefault(v["sha"],[recording,vector(row,version),[]])
        data[2].append(tag["score"])
    return [v for _,v in sorted(ratings.items())]


def fit(samples):
    groups = sorted({s[0] for s in samples},key=lambda g:hashlib.sha256(g.encode()).digest())
    report = dict(samples=len(samples),recordings=len(groups),status="waiting",features=FEATURES)
    if len(groups)<10 or len(samples)<20:
        return report
    test = set(groups[:max(2,len(groups)//5)])
    x = np.stack([s[1] for s in samples])
    y = np.array([np.mean(s[2]) for s in samples])
    train = np.array([s[0] not in test for s in samples])
    if np.ptp(y[train])<.01:
        return report
    mu,scale = x[train].mean(0),x[train].std(0)
    scale[scale<1e-6]=1.
    z = (x-mu)/scale
    avg = y[train].mean()
    coef = np.linalg.solve(z[train].T@z[train]+5*np.eye(x.shape[1]),z[train].T@(y[train]-avg))
    estimates = np.clip(avg+z[~train]@coef,1.,5.)
    error = lambda v:float(np.mean(np.abs(v-y[~train])))
    return dict(report,status="experimental",test_groups=sorted(test),test_size=int(sum(~train)),
                mean=mu.tolist(),scale=scale.tolist(),intercept=float(avg),weights=coef.tolist(),
                mae=error(estimates),baseline_mae=error(avg))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("labels",type=Path,nargs="*")
    args=parser.parse_args()
    read=lambda p:json.loads(p.read_text(encoding="utf-8-sig"))
    rows={p.stem:read(p) for p in (args.out/"rigid").glob("*.json") if p.stem!="profile"}
    labels=[a for p in args.labels for a in read(p)]
    report=fit(prepare(rows,labels))
    target=args.out/("rating-model.json" if "weights" in report else "rating-waiting.json")
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    print(target,report["status"],report["samples"])


if __name__=="__main__":
    main()
