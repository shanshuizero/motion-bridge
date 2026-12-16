"""Train the local V2 mapper and publish aligned library/Blaze packages."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from fbxpipe.core import FbxFile
from fbxpipe.library import file_hash
from .cli import write_json
from .mapping import family, train
from .standard_asset import FILES, FOLDER, standard_version
from .transfer import PIPELINE, prepare_blaze, transfer


def select(library, previous, count, minimum, maximum, include):
    with (previous/"comparison.csv").open(encoding="utf-8-sig",newline="") as stream:
        rows = list(csv.DictReader(stream))
    eligible = [r for r in rows if r["status"]=="exported" and (r["id"] in include or
                        minimum<=float(r["seconds"])<=maximum)]
    if not set(include) <= {r["id"] for r in eligible}:
        raise ValueError("Requested --include clip is absent from the previously validated index")
    eligible.sort(key=lambda r:-float(r["seconds"]))
    families, selected = set(), []
    seen = {}
    for row in eligible:
        tag = row["topology"]
        if tag not in seen:
            with FbxFile(library/row["file"]) as file:
                seen[tag] = family(file.canonical_rest_skeleton())
        group = row["family"] = seen[tag]
        if group not in families:
            selected.append(row)
            families.add(group)
    selected = [r for r in eligible if r["id"] in include] + [r for r in selected if r["id"] not in include]
    for row in eligible:
        if row not in selected and len(selected)<count:
            selected.append(row)
    return selected[:count]


def batch(library, previous, out, count, minimum, maximum, workers, include):
    rows = select(library,previous,count,minimum,maximum,include)
    out.mkdir(parents=True,exist_ok=True)
    table = []
    write_json(out/"selection.json",[{"case":r["id"],"file":r["file"],"family":r["family"],
                                       "seconds":float(r["seconds"]),"topology":r["topology"]} for r in rows])
    model_sha = file_hash(out/"joint-ranker.npz")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {}
        for r in rows:
            case = out/"cases"/r["id"]
            if (case/"quality.json").is_file():
                quality = json.loads((case/"quality.json").read_text(encoding="utf-8"))
                if quality.get("pipeline")!=PIPELINE or quality.get("v2_rig_hash")!=standard_version() or quality["model_sha256"]!=model_sha or (
                        quality["source_sha256"]!=file_hash(library/r["file"])):
                    raise ValueError(f"Published package is stale. Use a new output directory: {case}")
                table.append(row_result(r,quality))
            else:
                job = pool.submit(transfer,library/r["file"],case,out/"joint-ranker.npz",family_holdout=True)
                tasks[job] = r
        for result in as_completed(tasks):
            r = tasks[result]
            try:
                row = row_result(r,result.result())
            except (RuntimeError,ValueError,KeyError,TypeError,OSError,ArithmeticError) as error:
                row = {"case":r["id"],"file":r["file"],"family":r["family"],"error":str(error)}
            table.append(row)
            print(r["id"],row.get("error") or f"{row['seconds']:.2f} s / {row['frames']} frames",flush=True)
    table.sort(key=lambda r:r["case"])
    success = [r for r in table if "error" not in r]
    write_json(out/"summary.json",{"requested":len(rows),"exported":len(success),
                "families":sorted({r["family"] for r in success}),
                "total_seconds":sum(r["seconds"] for r in success),"total_frames":sum(r["frames"] for r in success),
                "cases":table})
    if success:
        with (out/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(success[0]))
            writer.writeheader()
            writer.writerows(success)
    return int(len(success)!=len(rows))


def row_result(row, quality):
    return {"case":row["id"],"file":row["file"],"family":quality["family"],"model":quality["model"],
            "topology":row["topology"],"source_joints":quality["source_joints"],
            "seconds":quality["seconds"],"frames":quality["frames"],
            "learned_slots":quality["model_resolved_body_slots"],
            "max_sdk_position_m":max(r["max_position_m"] for r in quality["sdk_readback"]),
            "max_sdk_rotation_deg":max(r["max_rotation_deg"] for r in quality["sdk_readback"]),
            "max_attachment_error_m":max(t["max_attachment_error_m"] for t in quality["takes"]),
            "contact_windows":sum(len(t["pose"]["contact_windows"]) for t in quality["takes"]),
            "review_flags":"|".join(sorted({flag for t in quality["takes"] for flag in t["review_flags"]})),
            "folder":f"cases/{row['id']}"}


def prepare_batch(directory, rig, workers):
    batch = json.loads((directory/"summary.json").read_text(encoding="utf-8"))
    rows = [r for r in batch["cases"] if "folder" in r]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(prepare_blaze,directory/r["folder"],rig,directory/"blaze-ready"/r["case"]):r
                 for r in rows}
        for future in as_completed(tasks):
            row = tasks[future]
            try:
                tracks = future.result()
                result = {"case":row["case"],"takes":len(tracks),"frames":sum(t["frames"] for t in tracks),
                          "controllers":max(len(t["controllers"]) for t in tracks),
                          "source_review_flags":row["review_flags"],
                          "report":f"blaze-ready/{row['case']}/blaze.json"}
            except (ValueError,RuntimeError,KeyError,TypeError,OSError,ArithmeticError) as error:
                result = {"case":row["case"],"error":str(error)}
            results.append(result)
            print(row["case"],result.get("error","Blaze tracks verified"),flush=True)
    results.sort(key=lambda r:r["case"])
    write_json(directory/"blaze-ready"/"summary.json",{"prepared":sum("error" not in r for r in results),
                    "requested":len(rows),"cases":results})
    return int(any("error" in r for r in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    for name in ("train","batch"):
        cmd = commands.add_parser(name)
        cmd.add_argument("library",type=Path)
        cmd.add_argument("previous",type=Path)
        cmd.add_argument("output",type=Path)
    cmd.add_argument("--count",type=int,default=12)
    cmd.add_argument("--min-seconds",type=float,default=5.)
    cmd.add_argument("--max-seconds",type=float,default=100.)
    cmd.add_argument("--workers",type=int,default=6)
    cmd.add_argument("--include",action="append",default=[])
    job = commands.add_parser("transfer")
    job.add_argument("source",type=Path)
    job.add_argument("model",type=Path)
    job.add_argument("output",type=Path)
    job.add_argument("--take")
    job.add_argument("--reference-fbx",type=Path,default=FOLDER / FILES["m"])
    job.add_argument("--orientation-model",type=Path)
    job.add_argument("--family-holdout",action="store_true")
    blaze = commands.add_parser("prepare-blaze")
    blaze.add_argument("case",type=Path)
    blaze.add_argument("rig",type=Path)
    blaze.add_argument("output",type=Path)
    prep = commands.add_parser("prepare-batch")
    prep.add_argument("directory",type=Path)
    prep.add_argument("rig",type=Path)
    prep.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    if args.command=="train":
        training = train(args.library.resolve(),args.previous.resolve(),args.output)
        write_json(args.output/"training.json",training)
        print(training["totals"])
    elif args.command=="batch":
        return batch(args.library.resolve(),args.previous.resolve(),args.output.resolve(),
                     args.count,args.min_seconds,args.max_seconds,args.workers,args.include)
    elif args.command=="transfer":
        result = transfer(args.source,args.output,args.model,take=args.take,family_holdout=args.family_holdout,
                          reference_fbx=args.reference_fbx,orientation_model=args.orientation_model)
        print(f"{result['family']}: {result['frames']} frames at {args.output.resolve()}")
    elif args.command=="prepare-blaze":
        target = prepare_blaze(args.case,args.rig,args.output)
        print(f"Prepared {len(target)} take(s) for Blaze at {args.output.resolve()}")
    else:
        return prepare_batch(args.directory.resolve(),args.rig.resolve(),args.workers)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
