"""Independently verify the published comparison folder against the original clock and standard FBX."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from fbxpipe.core import FbxFile, fbx_matrix_np, time_from_ticks
from research.cohort_delivery import CASES, DEST, ROOT, VERSION, identity, file_hash, wf


def tree(file):
    return [(j.name,j.parent) for j in file.bones]


def verify(i):
    row,prefix=identity(i)
    folder=DEST/"records"/prefix
    if not (folder/"approval.json").is_file():
        return None
    qa=wf.read_json(folder/"approval.json")
    delivery=wf.read_json(folder/"delivery.json")
    if len(qa["files"])!=3 or len(set(qa["files"]))!=3 or delivery["files"]!=qa["files"]:
        raise ValueError(f"交付文件不完整 {prefix}")
    paths=[DEST/f for f in qa["files"]]
    digests=[file_hash(p) for p in paths]
    if digests!=qa["hashes"] or digests[0]!=row["sha256"] or file_hash(Path(qa["source"]))!=digests[0]:
        raise ValueError(f"输出文件的指纹不匹配 {prefix}")
    src,target=(wf.read_json(folder/n/"quality.json") for n in ("source","target"))
    if src["source_sha256"]!=digests[0] or (src.get("output_sha256") or digests[0])!=digests[1]:
        raise ValueError(f"源修复输入输出错误 {prefix}")
    if file_hash(folder/"retarget/motion.m.fbx")!=target["source_sha256"] or (target.get("output_sha256") or target["source_sha256"])!=digests[2]:
        raise ValueError(f"二次修复输入输出错误 {prefix}")
    plan=wf.read_json(folder/"retarget/profile.json")
    if Path(plan["source"])!=paths[1] or plan["standard_version"]!=VERSION:
        raise ValueError(f"重定向输入或标准不匹配 {prefix}")
    labels=wf.read_json(folder/"source-annotation.json")
    if not (labels["clock_ticks"]==row["ticks"] and labels["source_sha256"]==digests[0] and
            Path(labels["source"])==Path(qa["source"]) and labels["take"]==row["take"]):
        raise ValueError(f"标注与实际文件不匹配 {prefix}")
    for side in "LR":
        intervals=[v for v in labels["intervals"] if v["side"]==side]
        if (intervals[0]["start"]!=0 or intervals[-1]["end"]!=row["frames"] or
            any(v["end"]<=v["start"] for v in intervals) or any(a["end"]!=b["start"] for a,b in zip(intervals,intervals[1:]))):
            raise ValueError(f"帧段标注不连续 {prefix} {side}")
    refpath=wf.STANDARDS/wf.STANDARD_FILES["m"]
    with FbxFile(refpath,motion_only=True) as ref:
        reference_tree=tree(ref)
        default=fbx_matrix_np(ref.bone_by_name["motion_root"].node.EvaluateGlobalTransform())
    src_tree=None
    for k,path in enumerate(paths):
        with FbxFile(path,motion_only=True) as sdk:
            stack=sdk.take(row["take"])
            sdk.set_stack(stack)
            ticks=sdk.sample_ticks(stack)
            if ticks!=row["ticks"] or str(sdk.fps_fraction)!=row["fps"]:
                raise ValueError(f"时钟不匹配 {path}")
            if k<2 and (sdk.stack_names()!=row["takes"] or sdk.meters_per_unit!=row["meters_per_unit"]):
                raise ValueError(f"源动画 take 或单位发生变化 {path}")
            if k==0:
                src_tree=tree(sdk)
            elif k==1 and tree(sdk)!=src_tree:
                raise ValueError(f"源骨架挂接发生变化 {path}")
            elif k==2:
                if tree(sdk)!=reference_tree or not np.isclose(sdk.meters_per_unit,1.):
                    raise ValueError(f"目标骨架或单位不匹配 {path}")
                root=sdk.bone_by_name["motion_root"].node
                diff=max(float(np.max(np.abs(fbx_matrix_np(root.EvaluateGlobalTransform(time_from_ticks(t)))-default))) for t in ticks)
                if diff>1e-6:
                    raise ValueError(f"目标根骨偏离参考姿态 {path}: {diff}")
    proof=dict(source=qa["source"],take=row["take"],frames=row["frames"],fps=row["fps"],hashes=digests,
               same_source_takes=True,source_hierarchy_preserved=True,target_matches_meter_standard=True,
               final_root_max_matrix_error=diff,intervals_cover_both_sides=True,source_to_target_lineage_verified=True)
    wf.write_json(folder/"file-verification.json",proof)
    return proof


def finish():
    with ProcessPoolExecutor(4) as pool:
        verified=list(pool.map(verify,range(1,len(CASES["cases"])+1)))
    if not all(verified):
        raise ValueError(f"完整交付 {sum(r is not None for r in verified)} / {len(verified)}")
    catalog=wf.read_json(DEST/"index.json")
    if len(catalog)!=240 or any(r["approval"]=="incomplete" for r in catalog):
        raise ValueError("网页索引需重新发布")
    for r in catalog:
        folder=DEST/"records"/r["prefix"]
        for file in ("preview.js","annotation.js","source-annotation.json","approval.json","file-verification.json"):
            if not (folder/file).is_file() or (folder/file).stat().st_size==0:
                raise ValueError(f"对比页面缺少数据 {folder/file}")
    sample_status=Counter("leg_chain_missing_or_unmeasurable" if r["length"]<=0 else
                          "outside_metric_leg_range" if not .15<=r["length"]<=2.3 else
                          "inside_metric_leg_range" for r in catalog)
    integrity=dict(schema="motion-bridge.cohort-validation@1",count=len(verified),frames=sum(r["frames"] for r in verified),
        unique_sources=len({r["hashes"][0] for r in verified}),standard=str(wf.STANDARDS/wf.STANDARD_FILES["m"]),
        standard_sha256=file_hash(wf.STANDARDS/wf.STANDARD_FILES["m"]),standard_version=VERSION,
        manifest_sha256=file_hash(ROOT/"manifest.json"),forecast_sha256=file_hash(ROOT/"models/chain-dynamics.onnx"),
        decisions=dict(Counter(r["approval"] for r in catalog)),source_repair=dict(Counter(r["src"] for r in catalog)),
        target_repair=dict(Counter(r["dst"] for r in catalog)),candidate_fbx=sum(len(r["candidates"]) for r in catalog),
        parent_tree_count=len({r["parent_tree"] for r in CASES["cases"]}),source_annotation_intervals=sum(r["labels"] for r in catalog),
        source_leg_observability=dict(sample_status),zero_based_exclusive_end=True,
        max_root_error=max(r["final_root_max_matrix_error"] for r in verified))
    wf.write_json(DEST/"validation.json",integrity)
    print(json.dumps(integrity,ensure_ascii=False,indent=2))


if __name__=="__main__":
    finish()
