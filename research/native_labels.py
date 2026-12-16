"""Adjudicate independent animator annotations into original-clock, masked training targets."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from research.native_orientation import directions, consensus, measurements

PHASES = ("air","heel","flat","forefoot")
FAULTS = ("slide","penetration","jitter","pole_flip","terminal_axis","rhythm")
TARGETS = ("phase",*FAULTS,"protected_event","confidence","strength_cap","clean","allow_sliding")
TAG_KEYS = ("age","gender","played_age","body_state","emotion","style","action")
SOURCES = ("performer_record","supplier","performance_instruction","observed","generated_prompt")
READERS = ("A","B")


def expand(label, row):
    if label["sha256"] != row["sha256"] or label["take"] != row["take"] or label["source"] != row["source"]:
        raise ValueError("Annotation belongs to another source or take")
    if label.get("status") != "confirmed" or not str(label.get("reviewer") or "").strip():
        return None
    if not label.get("recording") or not label["skeleton"].get("confirmed_mapping"):
        raise ValueError("Confirmed reviews require a recording identity and a reviewed mapping")
    directions(label,row["frames"])
    for name in TAG_KEYS:
        for tag in label["metadata"][name]:
            if tag["source"] not in SOURCES or not tag.get("value") or not tag.get("status"):
                raise ValueError(f"Incomplete {name} tag provenance")
            if name in ("age","gender") and tag["source"] not in ("supplier","performer_record"):
                raise ValueError("Actor demographics require performer or supplier records")
            a,b=tag.get("start",0),tag.get("end",row["frames"])
            if type(a)!=int or type(b)!=int or not 0<=a<b<=row["frames"]:
                raise ValueError("Invalid metadata time interval")
    values = np.full((row["frames"],2,len(TARGETS)),-1,dtype="f")
    for interval in label["intervals"]:
        a,b = interval["start"],interval["end"]
        if not (type(a) is int and type(b) is int and 0<=a<b<=row["frames"]):
            raise ValueError("Invalid zero-based half-open interval")
        side = interval["side"]
        if side not in ("L","R","both"):
            raise ValueError("Side must be L, R or both")
        for name,val in interval["values"].items():
            if name=="phase":
                val = PHASES.index(val)
            elif name in ("confidence","strength_cap"):
                if not np.isfinite(val) or not 0<=val<=1:
                    raise ValueError("Expected probability in [0,1]")
            elif name not in TARGETS or val not in (0,1):
                raise ValueError(f"Unsupported label {name}={val}")
            for s in (range(2) if side=="both" else ["LR".index(side)]):
                span = values[a:b,s,TARGETS.index(name)]
                if np.any((span>=0) & (span!=val)):
                    raise ValueError("Overlapping incompatible annotations from the same reviewer")
                span[:] = val
    return values


def accepted(folder):
    manifest = json.loads((folder/"manifest.json").read_bytes())
    queue = json.loads((folder/"review-queue.json").read_bytes())
    assignments = Counter(item["sha256"] for item in queue)
    summary = Counter()
    agreement = Counter()
    timing_errors=[]
    groups = {}
    for row in manifest["cases"]:
        labels = []
        tracks = []
        for reader in READERS[:assignments[row["sha256"]]]:
            path = folder/"annotations"/reader/(row["sha256"]+".json")
            label = json.loads(path.read_bytes())
            values = expand(label,row)
            if values is not None:
                labels.append(label)
                tracks.append(values)
        if len(tracks)!=assignments[row["sha256"]]:
            summary["pending"] += 1
            continue
        if len({l["reviewer"].strip().casefold() for l in labels})!=len(labels):
            raise ValueError("Double review requires two distinct reviewers")
        if any(l["recording"]!=labels[0]["recording"] or l.get("actor")!=labels[0].get("actor")
               or l["skeleton"]!=labels[0]["skeleton"] for l in labels):
            summary["identity_or_mapping_disagreement"] += 1
            continue
        values = tracks[0].copy()
        if len(tracks)==2:
            both = (values>=0)&(tracks[1]>=0)
            matches = values==tracks[1]
            agreement["common_phase"] += int(both[:,:,0].sum())
            agreement["matching_phase"] += int((matches[:,:,0]&both[:,:,0]).sum())
            from product.evaluation import match_event_times
            clock=np.asarray(row["ticks"])/row["ticks_per_second"]
            for side in range(2):
                edges=np.flatnonzero(np.diff(np.r_[False,both[:,side,0],False]))
                for a,b in edges.reshape(-1,2):
                    for sign in (-1,1):
                        events=[clock[a+1:b][np.diff((t[a:b,side,0]>0).astype(int))==sign] for t in tracks]
                        errors=match_event_times(*events)
                        timing_errors.extend(errors)
                        agreement["events_A"]+=len(events[0])
                        agreement["events_B"]+=len(events[1])
                        agreement["matched_events"]+=len(errors)
            values[~matches] = -1
        for name in ("recording","actor"):
            key = labels[0].get(name)
            if key and groups.setdefault((name,key),row["split"])!=row["split"]:
                raise ValueError(f"Reviewed {name} crosses split. Re-freeze the cohort with identities before training.")
        summary["reviewed"] += 1
        truth,conflicts=consensus(labels,row["frames"])
        agreement["direction_disagreement_side_frames"]+=conflicts
        yield row, dict(labels[0],direction_truth=truth,reviewers=[r["reviewer"] for r in labels]), values
    agreement["paired_event_median_ms"]=float(np.median(timing_errors)*1000) if timing_errors else None
    return summary, agreement


def prepare(folder):
    dest = folder/"reviewed"
    dest.mkdir(exist_ok=True)
    cases = []
    iterator = accepted(folder)
    while True:
        try:
            row, label, values = next(iterator)
        except StopIteration as end:
            summary, agreement = end.value
            break
        path = dest/(row["sha256"]+".npz")
        with np.load(folder/"evidence"/path.name,allow_pickle=False) as packet:
            if row["mapping"] != label["skeleton"]["confirmed_mapping"]:
                from fbxpipe.core import FbxFile
                from product.workflow import validate_mapping
                from rig_v2.native_evidence import measure, temporal_features
                from rig_v2.transfer import file_hash
                base = Path(json.loads((folder/"manifest.json").read_bytes())["library"])
                fbx = base/row["source"]
                if file_hash(fbx)!=row["sha256"]:
                    raise ValueError("Source changed since annotation")
                with FbxFile(fbx,motion_only=True) as file:
                    sk=file.canonical_rest_skeleton()
                    mapping=label["skeleton"]["confirmed_mapping"]
                    validate_mapping(sk,mapping)
                    controls=measure(file,file.take(row["take"]),sk,mapping)
                    x=temporal_features(controls)
            else:
                controls=packet
                x=packet["features"]
            obs,mask,near=measurements(controls)
            np.savez_compressed(path,labels=values,timestamps=packet["timestamps"],features=x,
                                direction_truth=label["direction_truth"],direction_observed=obs,
                                reviewers=np.asarray(label["reviewers"]),
                                direction_valid=mask,near_extension=near,confirmed_mapping=json.dumps(label["skeleton"]["confirmed_mapping"]),
                                feature_version=packet["feature_version"],sha256=row["sha256"])
        actions=sorted({t["value"] for t in label["metadata"]["action"] if t["status"]=="confirmed"})
        cases.append({k:row[k] for k in ("source","sha256","category","family","split","group")} |
                     {"recording":label["recording"],"actor":label.get("actor"),"actions":actions,
                      "motion_representative":row.get("motion_representative",True),
                      "reviewed_sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    report = dict(cases=cases,counts=dict(summary),agreement=dict(agreement),targets=TARGETS)
    (dest/"index.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    print(prepare(parser.parse_args().folder)["counts"])

