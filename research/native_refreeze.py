"""Create a distinct corpus version that isolates shared motion without inferring actor identity."""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from research.native_release_evaluation import digest,load,write


def isolate(cases,pairs):
    by_sha={r["sha256"]:r for r in cases}
    links={sha:sha for sha in by_sha}
    def root(k):
        while links[k]!=k:
            links[k]=links[links[k]]
            k=links[k]
        return k
    for row in pairs:
        a,b=row["sha_a"],row["sha_b"]
        if by_sha[a]["source"]!=row["a"] or by_sha[b]["source"]!=row["b"]:
            raise ValueError("Overlap does not identify the frozen clips")
        links[root(a)]=root(b)
    overlaps={}
    for k in links:
        overlaps.setdefault(root(k),[]).append(k)
    previous={}
    for sha,r in by_sha.items():
        other=previous.setdefault(r["group"],sha)
        links[root(sha)]=root(other)
    groups={}
    for k in links:
        groups.setdefault(root(k),[]).append(k)
    order={"train":0,"calibration":1,"blind":2}
    # Preserve all earlier held-out examples. Never move a held-out example to training.
    for members in overlaps.values():
        if len(members)>1:
            anchor=min(members,key=lambda k:(-order[by_sha[k]["split"]],k))
            for k in members:
                by_sha[k]["motion_representative"]=k==anchor
                by_sha[k]["shared_motion_anchor"]=anchor
    for members in groups.values():
        split=max((by_sha[k]["split"] for k in members),key=order.get)
        group=hashlib.sha256("\n".join(sorted(members)).encode()).hexdigest()
        for k in members:
            by_sha[k].update(group=group,split=split)


def build(prior,overlap,destination):
    if destination.exists():
        raise FileExistsError("Choose a new corpus version")
    manifest=load(prior/"manifest.json")
    overlap_data=load(overlap)
    if not overlap_data["include_within_split"] or overlap_data["measurable_landmarks"]!=len(manifest["cases"]):
        raise ValueError("Use the complete overlap screen for this cohort")
    original={r["sha256"]:r["split"] for r in manifest["cases"]}
    isolate(manifest["cases"],overlap_data["review_candidates"])
    manifest.update(schema="native-repair-cohort@2",parent_manifest_sha256=digest(prior/"manifest.json"),
                    overlap_screen_sha256=digest(overlap))
    counts=Counter(r["split"] for r in manifest["cases"])
    used=Counter(r["split"] for r in manifest["cases"] if r.get("motion_representative",True))
    with TemporaryDirectory(dir=destination.parent) as temp:
        folder=Path(temp)/"result";folder.mkdir()
        write(folder/"manifest.json",manifest)
        inv=load(prior/"inventory.json")
        inv["split_counts"]={s:dict(Counter(r["category"] for r in manifest["cases"] if r["split"]==s)) for s in counts}
        write(folder/"inventory.json",inv)
        write(folder/"split-revision.json",dict(parent_manifest_sha256=manifest["parent_manifest_sha256"],all_counts=dict(counts),
              representative_counts=dict(used),moves=[dict(source=r["source"],before=original[r["sha256"]],after=r["split"])
              for r in manifest["cases"] if original[r["sha256"]]!=r["split"]]))
        # Copy mutable reviews. Link immutable observations, so both versions can be reproduced.
        for sub in ("annotations","review-history"):
            if (prior/sub).is_dir():
                shutil.copytree(prior/sub,folder/sub)
        for sub in ("evidence","baseline","bbk-baseline","bbk-pole-validation"):
            if (prior/sub).is_dir():
                shutil.copytree(prior/sub,folder/sub,copy_function=os.link)
        for name in ("review-queue.json","evidence-report.json","direction-coverage.json"):
            shutil.copyfile(prior/name,folder/name)
        shutil.copyfile(overlap,folder/"overlap-all-splits.json")
        (folder/"models").mkdir()
        for name in ("graph-ranker-candidate.npz","graph-comparison.json"):
            shutil.copyfile(prior/"models"/name,folder/"models"/name)
        folder.rename(destination)
    print("All cases",dict(counts),"independent motion representatives",dict(used))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("prior","overlap","destination"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    build(args.prior.resolve(),args.overlap.resolve(),args.destination.resolve())
