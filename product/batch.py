"""Resumable product replay for a reviewed profile library or the frozen Q3 cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from .workflow import FK_INTENT_RECIPE, LOCOMOTION_POLICY, file_hash, inspect, publish_directory, read_json, solve, write_json
from . import standards
from .tpose import RECIPE as MAPPING_REFERENCE_RECIPE


def run_case(args):
    source,relative,output,profiles,benchmark,frozen,version = args
    folder = standards.package(version)
    refs = {k:file_hash(folder/name) for k,name in standards.reference_files(folder).items()}
    if not source.is_file():
        return {"state":"failed","source":relative,"reason":"源动画不存在","takes":[]}
    sha = file_hash(source)
    name = source.stem + "-" + sha256(relative.encode()).hexdigest()[:12]
    result = output/name
    if (result/"case.json").is_file():
        prior = read_json(result/"case.json")
        if (prior["sha256"]!=sha or prior["references"]!=refs or prior.get("standard_version","builtin")!=version
                or prior.get("locomotion_policy") != LOCOMOTION_POLICY
                or prior.get("solver_recipe") != FK_INTENT_RECIPE
                or prior.get("mapping_reference_recipe") != MAPPING_REFERENCE_RECIPE):
            raise ValueError(f"历史产物版本或输入指纹变化，请使用新的批次目录：{relative}")
        return prior
    stage = output/(name+".pending-"+uuid4().hex[:8])
    stage.mkdir()
    summary = {"source":relative,"sha256":sha,"references":refs,"standard_version":version,
               "takes":[],"case":stage.name,"locomotion_policy":LOCOMOTION_POLICY,"solver_recipe":FK_INTENT_RECIPE,
               "mapping_reference_recipe":MAPPING_REFERENCE_RECIPE}
    try:
        inputs = {"source":str(source),"standard_version":version}
        if frozen:
            record = read_json(frozen)
            if record["source_sha256"] != sha:
                raise ValueError("固定回归映射的源动画指纹变化")
            inputs.update(root=record["source_root"],confirm_mapping=record["map"])
            summary["frozen_mapping_sha256"] = file_hash(frozen)
        if profiles:
            inputs["profile_cache"] = str(profiles)
        match = inspect(inputs,stage,lambda *_: None)
        profile = match.get("profile")
        if not match["takes"] and not match.get("requires_root"):
            summary.update(state="no_animation",reason="静态参考骨架")
        elif profile is None or match["diagnostics"].get("requires_review") and not profile["confirmed"] or not (profile["confirmed"] or benchmark):
            summary.update(state="needs_review",reason="需要确认源 Profile 或所选骨架")
        else:
            was_confirmed = profile["confirmed"] and not frozen
            profile["confirmed"] = True
            for i,take in enumerate(match["takes"]):
                directory = stage / f"{i:03d}"
                directory.mkdir()
                solve({"source":str(source),"profile":profile,"take":take["name"]},directory,lambda *_: None)
                quality = read_json(directory/"quality.json")
                summary["takes"].append({"take":take["name"],"frames":quality["fit"]["frames"],
                    "fbx_readback":quality["fbx_readback"],"review_flags":quality["fit"]["review_flags"],
                    "physical":quality["fit"]["pose"]["contact_after"],"root_lock_contacts":quality["root_lock_contacts"],
                    "quality":f"{i:03d}/quality.json"})
            summary.update(state="verified" if was_confirmed else "benchmark",case=name)
            write_json(stage/"case.json",summary)
            publish_directory(stage,result)
            return summary
    except Exception as error:
        reason = str(error)
        summary.update(state="no_animation" if "没有有效动画" in reason else "failed",reason=reason,case=stage.name)
    write_json(stage/"case.json",summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--profiles",type=Path)
    parser.add_argument("--standard-version",help="已发布的指纹，或 builtin")
    parser.add_argument("--q3",type=Path,help="Frozen motion-quality-v2-comparison.json")
    parser.add_argument("--include",action="append",default=[])
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--benchmark-suggestions",action="store_true")
    options = parser.parse_args()
    library = options.library.resolve(strict=True)
    output = options.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    relative = {p.relative_to(library).as_posix() for p in library.rglob("*.fbx")} if not (
        options.q3 or options.include) else set()
    frozen = {}
    if options.q3:
        for row in read_json(options.q3)["paired"]:
            name = row["source"].replace("\\","/")
            relative.add(name)
            prefix = row["fixed"].rsplit(".t",1)[0]
            mapping = options.q3.parent/(prefix+".mapping.json")
            if mapping.is_file():
                frozen[name] = mapping.resolve()
    relative.update(options.include)
    paths = [(library/name).resolve() for name in sorted(relative)]
    if not paths or any(not path.is_relative_to(library) for path in paths):
        raise ValueError("样例必须位于所选动画库下")
    db=standards.database()
    try:
        version=options.standard_version or standards.active(db)
    finally:
        db.close()
    tasks = [(path,n,output,options.profiles,options.benchmark_suggestions,frozen.get(n),version)
             for path in paths if (n := path.relative_to(library).as_posix())]
    rows = []
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        for row in pool.map(run_case,tasks):
            rows.append(row)
            print(f"{row['state']} {row['source']}",flush=True)
    states = sorted({r["state"] for r in rows})
    write_json(output/"batch.json",{"counts":{state:sum(r["state"]==state for r in rows) for state in states},
              "standard_version":version,"standard_sha256":file_hash(standards.package(version)/"rig.json"),"cases":rows})


if __name__ == "__main__":
    main()
