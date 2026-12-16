"""Run a frozen package on the adjudicated blind recordings and score real production outcomes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
from research.native_labels import FAULTS, PHASES, TARGETS


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")


def cohort(root):
    manifest=load(root/"manifest.json")
    index=load(root/"reviewed/index.json")
    cases={r["sha256"]:r for r in manifest["cases"]}
    by_sha={r["sha256"]:r for r in index["cases"]}
    if len(cases)!=240 or len(by_sha)!=240 or len(index["cases"])!=240 or cases.keys()!=by_sha.keys():
        raise ValueError(f"需要完整人工签核；当前审定 {len(by_sha)} / 240")
    identities={}
    blind=[]
    for sha,gold in by_sha.items():
        row=cases[sha]
        if any(row[k]!=gold[k] for k in ("group","source","category","family","split")) or not gold.get("recording"):
            raise ValueError("Reviewed recording differs from frozen cohort")
        for key in ("group","actor","recording"):
            value=gold.get(key)
            if value and identities.setdefault((key,value),row["split"])!=row["split"]:
                raise ValueError("Actor or recording crosses evaluation splits")
        if row["split"]=="blind" and row.get("motion_representative",True):
            archive=root/"reviewed"/(sha+".npz")
            if digest(archive)!=gold["reviewed_sha256"]:
                raise ValueError("Blind labels changed")
            blind.append((row,gold))
    if not blind:
        raise ValueError("No independent blind recordings")
    return Path(manifest["library"]),blind


def inspected_ranges(labels):
    """Keep faults separated by side and contiguous native frames. Unknown frames split events."""
    events=[]
    for kind in FAULTS:
        for side in range(2):
            active=labels[:,side,TARGETS.index(kind)]==1
            bounds=np.flatnonzero(np.diff(np.r_[False,active,False]))
            for a,b in bounds.reshape(-1,2):
                events.append(dict(kind=kind,side="LR"[side],start=int(a),end=int(b)))
    clean=bool((labels[:,:,TARGETS.index("clean")]==1).all())
    if np.any((labels[:,:,TARGETS.index("clean")]==1)&(labels[:,:,1:1+len(FAULTS)]==1).any(axis=2)):
        raise ValueError("A reviewed side-frame is marked both clean and faulty")
    return events,clean


def fixed_inputs(archive,row,mode):
    if mode=="automatic":
        return {}
    if mode not in ("fixed-mapping","fixed-mapping-evidence"):
        raise ValueError("Unknown upstream input condition")
    profile=dict(confirmed=True,mapping=json.loads(str(archive["confirmed_mapping"])),fingerprint=row["fingerprint"])
    if mode=="fixed-mapping":
        return dict(profile=profile)
    # Pass only support and protection evidence to the math solver. Fault answers
    # and external repaired references never enter its input.
    labels=archive["labels"]
    intervals=[]
    def add(mask,side,values):
        edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
        intervals.extend(dict(side=side,start=int(a),end=int(b),values=values) for a,b in edges.reshape(-1,2))
    for s,side in enumerate("LR"):
        for p in range(1,len(PHASES)):
            add((labels[:,s,0]==p)&(labels[:,s,TARGETS.index("allow_sliding")]==0),side,dict(phase=PHASES[p],allow_sliding=0))
    for key in ("clean","allow_sliding","protected_event"):
        requested=labels[:,:,TARGETS.index(key)]==1
        both=requested.all(axis=1)
        add(both,"both",{key:1})
        for s,side in enumerate("LR"):
            add(requested[:,s]&~both,side,{key:1})
    return dict(profile=profile,annotation=dict(sha256=row["sha256"],take=row["take"],status="confirmed",
                reviewer=" / ".join(archive["reviewers"].tolist()),intervals=intervals))


def run(root,package_record,destination,ground,mode="automatic"):
    library,blind=cohort(root)
    if destination.exists():
        raise FileExistsError("Choose a fresh output to preserve blind history")
    if ground is not None and not np.isfinite(ground):
        raise ValueError("Invalid ground height")
    package=load(package_record)
    installer=package_record.parent/package["installer"]
    engine=Path(package["engine"]).resolve(strict=True)
    interpreter=engine/"python/python.exe"
    if digest(installer)!=package["installer_sha256"]:
        raise ValueError("Installer changed")
    files=[p for p in engine.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix!=".pyc"]
    engine_identity=hashlib.sha256()
    for p in sorted(files):
        engine_identity.update((p.relative_to(engine).as_posix()+"\0"+digest(p)+"\n").encode())
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        folder=Path(tmp)/"result"
        folder.mkdir()
        cases=[]
        reviews=[]
        for row,gold in blind:
            sha=row["sha256"]
            source=(library/row["source"]).resolve(strict=True)
            if digest(source)!=sha:
                raise ValueError("Source FBX differs from frozen recording")
            job=folder/sha
            stage=job/"staging"
            stage.mkdir(parents=True)
            inputs=dict(source=str(source),take=row["take"],ground_y_m=ground)
            with np.load(root/"reviewed"/(sha+".npz"),allow_pickle=False) as labels:
                if not np.allclose(labels["timestamps"],np.asarray(row["ticks"])/row["ticks_per_second"],rtol=0,atol=1e-9):
                    raise ValueError("Review timestamps differ from native recording")
                faults,clean=inspected_ranges(labels["labels"])
                inputs.update(fixed_inputs(labels,row,mode))
            write(job/"request.json",dict(action="native_repair",inputs=inputs))
            started=time.monotonic()
            with (job/"worker.log").open("wb") as log:
                result=subprocess.run([str(interpreter),"-s","-E","-B","-m","product.service","worker",str(job)],
                                      cwd=engine,stdout=log,stderr=subprocess.STDOUT)
            elapsed=time.monotonic()-started
            outcome=load(stage/"quality.json") if result.returncode==0 else {}
            decision=outcome.get("decision","worker_error")
            if decision not in ("review","repaired","unchanged","worker_error"):
                raise ValueError("Unknown worker decision")
            output=stage/"repaired.fbx"
            saved=decision in ("repaired","unchanged")
            if output.is_file()!=saved or (saved and (digest(output)!=outcome["output_sha256"] or outcome.get("take")!=row["take"])):
                raise ValueError("Published output, take or hash does not match decision")
            if (outcome and outcome.get("source_sha256")!=sha) or (decision=="unchanged" and digest(output)!=sha):
                raise ValueError("Worker used another input or changed a byte-identical result")
            candidate=outcome.get("output_sha256")
            change=saved and candidate!=sha
            tasks=[]
            if change:
                for item in faults+([dict(kind="clean_clip",side="both",start=0,end=row["frames"])] if clean else []):
                    key=f"{sha}/{candidate}/{item['kind']}/{item['side']}/{item['start']}/{item['end']}"
                    task_id=hashlib.sha256(key.encode()).hexdigest()
                    tasks.append(dict(id=task_id,**item))
                    reviews.append(dict(id=task_id,source=str(source),candidate=str(output.relative_to(folder)),take=row["take"],
                                        **item,reviewer=None,verdict="unknown",basis=None))
            cases.append(dict(source=str(source),sha256=sha,take=row["take"],family=row["family"],
                              recording=gold["recording"],category=row["category"],decision=decision,seconds=elapsed,
                              output_sha256=candidate,faults=faults,clean=clean,tasks=tasks,
                              reason=outcome.get("reason") or (load(job/"failure.json").get("error") if (job/"failure.json").exists() else None)))
        frozen=dict(schema="native-real-outcomes@1",installer_sha256=digest(installer),engine_sha256=engine_identity.hexdigest(),
                    manifest_sha256=digest(root/"manifest.json"),reviewed_sha256=digest(root/"reviewed/index.json"),
                    ground_y_m=ground,upstream_inputs=mode,cases=cases)
        write(folder/"frozen.json",frozen)
        write(folder/"outcome-review.json",dict(frozen_sha256=digest(folder/"frozen.json"),items=reviews))
        folder.rename(destination)


def summarize(rows):
    counts=Counter(r["decision"] for r in rows)
    recordings={r["recording"] for r in rows}
    kinds={}
    events=[v for r in rows for v in r["outcomes"]]
    for kind in FAULTS:
        marked=Counter(v["verdict"] for v in events if v["kind"]==kind)
        total=sum(marked.values())
        kinds[kind]=dict(confirmed_source_defects=total,confirmed_fixed=marked["fixed"],still_present=marked["present"],
                         worse=marked["worse"],pending=marked["unknown"],no_published_fix=marked["no_published_fix"],
                         success_bounds=[marked["fixed"]/total,(marked["fixed"]+marked["unknown"])/total] if total else None)
    clean=[r for r in rows if r["clean"]]
    changed=sum(r["clean_verdict"]=="mis_edit" for r in clean)
    pending=sum(r["clean_verdict"]=="unknown" for r in clean)
    return dict(clips=len(rows),independent_recordings=len(recordings),decisions=dict(counts),
                manual_review_rate=counts["review"]/len(rows) if rows else None,
                faults=kinds,fully_clean_clips=len(clean),clean_clips_with_changed_bytes=sum(r["output_sha256"] not in (None,r["sha256"]) for r in clean),
                confirmed_clean_mis_edits=changed,unknown_clean_outcomes=pending,
                clean_mis_edit_bounds=[changed/len(clean),(changed+pending)/len(clean)] if clean else None)


def recording_intervals(rows):
    names=sorted({r["recording"] for r in rows})
    if len(names)<2:
        return dict(independent_recordings=len(names),ci95=None)
    # Keep all takes and all annotated events from each sampled recording together.
    stats=[summarize([r for r in rows if r["recording"]==n]) for n in names]
    weights=np.random.default_rng(20261202).multinomial(len(names),np.full(len(names),1/len(names)),size=1000)
    def ratio(numerators,denominators):
        n=weights@np.array(numerators)
        d=weights@np.array(denominators)
        valid=d>0
        return dict(valid_resamples=int(valid.sum()),ci95=np.percentile(n[valid]/d[valid],[2.5,97.5]).tolist() if valid.any() else None)
    faults={}
    for kind in FAULTS:
        counts=[s["faults"][kind] for s in stats]
        faults[kind]=ratio([c["confirmed_fixed"] for c in counts],[c["confirmed_source_defects"] for c in counts])
    return dict(independent_recordings=len(names),draws=len(weights),seed=20261202,
                manual_review_rate=ratio([s["decisions"].get("review",0) for s in stats],[s["clips"] for s in stats]),
                confirmed_clean_mis_edit_rate=ratio([s["confirmed_clean_mis_edits"] for s in stats],[s["fully_clean_clips"] for s in stats]),
                confirmed_fixed_fraction=faults)


def score(folder,destination):
    if destination.exists():
        raise FileExistsError("Archive outcome revisions in a new report")
    frozen=load(folder/"frozen.json")
    sheet=load(folder/"outcome-review.json")
    if sheet["frozen_sha256"]!=digest(folder/"frozen.json"):
        raise ValueError("Outcome sheet belongs to a different frozen trial")
    indexed={i["id"]:i for i in sheet["items"]}
    tasks={t["id"] for r in frozen["cases"] for t in r["tasks"]}
    if indexed.keys()!=tasks or len(indexed)!=len(sheet["items"]):
        raise ValueError("Missing, duplicate or unexpected outcome task")
    rows=[]
    for row in frozen["cases"]:
        sha=row["sha256"]
        path=folder/sha/"staging/repaired.fbx"
        if digest(Path(row["source"]))!=sha or (digest(path) if path.is_file() else None)!=row["output_sha256"]:
            raise ValueError("Source or candidate changed after review")
        outcomes=[]
        clean_verdict="no_published_edit"
        if row["tasks"]:
            for task in row["tasks"]:
                item=indexed[task["id"]]
                if (any(item[k]!=v for k,v in task.items()) or item["take"]!=row["take"]
                        or item["source"]!=row["source"] or item["candidate"]!=str(path.relative_to(folder))):
                    raise ValueError("Review no longer identifies frozen take and frame interval")
                v=item["verdict"]
                if v!="unknown" and (not str(item.get("reviewer") or "").strip() or not str(item.get("basis") or "").strip()):
                    raise ValueError("A verdict requires a named reviewer and observed basis")
                if task["kind"]=="clean_clip":
                    if v not in ("acceptable","mis_edit","unknown"):
                        raise ValueError("Invalid clean clip verdict")
                    clean_verdict=v
                else:
                    if v not in ("fixed","present","worse","unknown"):
                        raise ValueError("Invalid fault verdict")
                    outcomes.append(dict(**task,verdict=v))
        else:
            outcomes=[dict(**fault,verdict="no_published_fix") for fault in row["faults"]]
        rows.append(dict(row,outcomes=outcomes,clean_verdict=clean_verdict))
    groups={}
    for key in ("family","category","recording"):
        groups[key]={v:summarize([r for r in rows if r[key]==v]) for v in sorted({r[key] for r in rows})}
    write(destination,dict(frozen_sha256=sheet["frozen_sha256"],review_sha256=digest(folder/"outcome-review.json"),
                           upstream_inputs=frozen["upstream_inputs"],
                           all=summarize(rows),recording_bootstrap=recording_intervals(rows),groups=groups,cases=rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="action",required=True)
    run_cmd=commands.add_parser("run")
    for key in ("root","package_record","output"):
        run_cmd.add_argument(key,type=Path)
    run_cmd.add_argument("--ground-y-m",type=float)
    run_cmd.add_argument("--mode",choices=("automatic","fixed-mapping","fixed-mapping-evidence"),default="automatic")
    score_cmd=commands.add_parser("score")
    score_cmd.add_argument("folder",type=Path)
    score_cmd.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.action=="run":
        run(args.root.resolve(),args.package_record.resolve(),args.output.resolve(),args.ground_y_m,args.mode)
    else:
        score(args.folder.resolve(),args.output.resolve())
