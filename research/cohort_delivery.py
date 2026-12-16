"""Run the frozen source-review cohort through both native repair passes and the product retarget."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

from fbxpipe.core import FbxFile
from product import workflow as wf
from product.native_repair import repair_job
from rig_v2.standard_asset import standard_version
from rig_v2.transfer import file_hash

ROOT = wf.WORKSPACE / "umf-data/native-repair-training-v2"
DEST = wf.WORKSPACE / "umf-data/native-repair-240-comparison"
CASES = wf.read_json(ROOT / "manifest.json")
VERSION = standard_version()


def identity(i):
    row = CASES["cases"][i-1]
    name = re.sub(r'[^\w.-]+', '_', Path(row["source"]).stem)[:70]
    return row, f"{i:03d}_{name}"


def copy_checked(src, dst):
    expected = file_hash(src)
    if not dst.exists() or file_hash(dst) != expected:
        tmp = dst.with_suffix(".tmp")
        shutil.copyfile(src, tmp)
        if file_hash(tmp) != expected:
            raise OSError(f"复制校验失败 {dst}")
        tmp.replace(dst)
    return expected


def run_repair(stage, source, take, profile=None):
    stage.mkdir(exist_ok=True)
    data = dict(source=str(source), take=take, ground_y_m=0., forecast=str(ROOT/"models"))
    if profile:
        data["profile"] = profile
    if (stage/"quality.json").is_file():
        q = wf.read_json(stage/"quality.json")
        if q["source_sha256"] != file_hash(source) or q.get("take",take) != take:
            raise ValueError("修复缓存与输入不匹配")
    else:
        q = repair_job(data, stage, lambda *_: None)
    if q["decision"] in ("unchanged","repaired"):
        path = stage/"repaired.fbx"
        if file_hash(path) != q["output_sha256"]:
            raise ValueError("修复结果指纹错误")
        return q, path
    return q, None


def verified_profile(path, mapping, take, row, origin):
    with FbxFile(path, motion_only=True) as file:
        sk = file.canonical_rest_skeleton()
        if file.sample_ticks(file.take(take)) != row["ticks"] or str(file.fps_fraction) != row["fps"]:
            raise ValueError("SDK 回读时钟或帧率与清单不一致")
        root = sk.chain(next(n for n,s in mapping.items() if s=="Hips"))[0]
        branch = wf.select_fbx_branch(sk,root)[0]
        selected = {n:s for n,s in mapping.items() if n in branch.index}
        if len(selected)!=len(mapping):
            raise ValueError("映射跨越不同骨架分支")
        wf.validate_mapping(branch,selected)
        return dict(root=root, mapping=selected, fingerprint=wf.fingerprint(branch), confirmed=True,
                    confirmation_origin=origin, standard_version=VERSION)


def process(i):
    row, prefix = identity(i)
    folder = DEST/"records"/prefix
    folder.mkdir(parents=True,exist_ok=True)
    original = Path(CASES["library"])/row["source"]
    if file_hash(original) != row["sha256"]:
        raise ValueError("原文件与冻结清单的指纹不匹配")
    original_copy = DEST/(prefix+".01-source.fbx")
    copy_checked(original, original_copy)
    take = row["take"]
    profile = verified_profile(original, row["mapping"], take, row,"frozen_machine_mapping")
    src_q, fixed = run_repair(folder/"source", original, take, profile)
    if fixed is None:
        candidate = folder/"source/rule-candidate/review-candidate.fbx"
        if candidate.is_file():
            copy_checked(candidate,DEST/(prefix+".02-source-candidate-review.fbx"))
    source_stage = DEST/(prefix+(".02-source-verified.fbx" if fixed else ".02-source-retained-review.fbx"))
    copy_checked(fixed or original,source_stage)
    retarget = folder/"retarget"
    retarget.mkdir(exist_ok=True)
    if not (retarget/"quality.json").is_file():
        if (retarget/"take.umf/quality.json").is_file():
            # Resume after a rejected interpolation pass, from the existing solved sample matrices.
            fit = wf.read_json(retarget/"take.umf/quality.json")
            spec, rig = wf.get_reference(VERSION)
            with np.load(retarget/"take.umf/v2.npz") as data:
                poses = data["world_m"]
                names = data["names"].tolist()
            if names != rig.skeleton.names[:len(names)] or len(poses)!=row["frames"]:
                raise ValueError("目标缓存骨架或时间范围错误")
            world = np.broadcast_to(np.eye(4),(len(poses),len(rig.parents),4,4)).copy()
            world[:,:len(names)] = poses
            for j in range(len(names),len(rig.parents)):
                parent = rig.parents[j]
                world[:,j] = world[:,parent] @ (np.linalg.inv(rig.bind[parent]) @ rig.bind[j])
            with FbxFile(source_stage,motion_only=True) as f:
                mode, fps = f.time_mode().value, float(f.fps_fraction)
            warnings = []
            checked = wf.export_pose(retarget,rig,world,row["ticks"],take,mode,fps,set(fit["fk_intent"]["held"]),
                fit["pose"]["contact_windows"],units=["m"],review_warnings=warnings)
            fit["review_flags"].extend(warnings)
            wf.write_json(retarget/"quality.json",dict(fit=fit,fbx_readback=checked))
        else:
            if (retarget/"take.umf").exists():
                from uuid import uuid4
                (retarget/"take.umf").rename(retarget/("partial-"+uuid4().hex[:8]))
            details = wf.inspect(dict(source=str(source_stage),take=take,standard_version=VERSION,
                                      root=profile["root"],suggest_mapping=profile["mapping"]),retarget,lambda *_:None)
            pr = details["profile"]
            pr.update(confirmed=True,confirmation_origin="validated_frozen_machine_mapping")
            wf.solve(dict(source=str(source_stage),take=take,profile=pr),retarget,lambda *_:None,
                     export_units=("m",),export_review_candidate=True)
    retfile = retarget/"motion.m.fbx"
    spec = wf.read_json(wf.STANDARDS/"rig.json")
    mapping = {("mark_"+n if n in spec["markers"] else spec["joints"][n].get("fbx_name",n)):s
               for n,s in spec["semantic_slots"].items()}
    target_pr = verified_profile(retfile,mapping,take,row,"authored_standard_slots")
    dst_q, final = run_repair(folder/"target", retfile,take,target_pr)
    final_stage = DEST/(prefix+(".03-unified-verified.fbx" if final else ".03-unified-retained-review.fbx"))
    copy_checked(final or retfile,final_stage)
    verified_profile(final_stage,mapping,take,row,"authored_standard_slots")
    candidate = folder/"target/rule-candidate/review-candidate.fbx"
    if not final and candidate.is_file():
        copy_checked(candidate,DEST/(prefix+".04-unified-candidate-review.fbx"))
    fit = wf.read_json(retarget/"quality.json")
    result = dict(source=str(original), take=take, frames=row["frames"], fps=row["fps"],
                  source_decision=src_q["decision"], target_decision=dst_q["decision"],
                  retarget_flags=fit["fit"]["review_flags"], standard_version=VERSION,
                  files=[p.name for p in (original_copy,source_stage,final_stage)],
                  file_sha256=[file_hash(p) for p in (original_copy,source_stage,final_stage)])
    wf.write_json(folder/"delivery.json",result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--one",type=int)
    p.add_argument("--workers",type=int,default=14)
    p.add_argument("--ids",nargs="+",type=int)
    args = p.parse_args()
    if args.one:
        process(args.one)
        return
    def worker(i):
        _, prefix = identity(i)
        folder = DEST/"records"/prefix
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/"delivery.json").is_file():
            return prefix, "cached"
        with (folder/"batch.log").open("w",encoding="utf8") as fh:
            run = subprocess.run([sys.executable,"-u","-m","research.cohort_delivery","--one",str(i)],
                                 cwd=wf.PACKAGE,stdout=fh,stderr=subprocess.STDOUT)
        return prefix,run.returncode
    ids = args.ids or list(range(1,len(CASES["cases"])+1))
    with ThreadPoolExecutor(args.workers) as pool:
        for future in as_completed([pool.submit(worker,i) for i in ids]):
            print(*future.result(),flush=True)


if __name__ == "__main__":
    main()
