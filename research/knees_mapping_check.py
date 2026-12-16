"""Replay mapping and measure SDK-exported limb motion on the Maya run/knees corpus."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
from html import escape
from pathlib import Path
from urllib.parse import quote

import numpy as np
from fbxpipe.core import FbxFile
from fbxpipe.solver import angle
from product import workflow as w
from rig_v2.mapping import infer, profile_match, signature
from rig_v2.native_evidence import measure
from rig_v2.standard_asset import standard_version


DEST = w.WORKSPACE / "umf-data/knees-mapping-audit"
LIBRARY = w.WORKSPACE / "new_animation_lib/maya_motion_library/run/knees"


def native_roles():
    # Independent name/parent reference for this corpus, including intentionally unmapped effectors.
    roles = {"skel_hips":"Hips","skel_chest":"Spine1","skel_neck":"Neck","skel_head":"Head"}
    for side in "lr":
        for name,role in (("shoulder_","Clavicle"),("arm_u","UpperArm"),("arm_l","LowerArm"),("hand_","Hand"),
                          ("leg_u","Thigh"),("leg_l","Calf"),("foot_","Foot")):
            roles["skel_"+name+side]=role+"_"+side.upper()
    return roles


def baseline():
    from rig_v2.mapping import family
    rows=[]
    with np.load(w.MODELS/"joint-ranker-quality-v2.npz") as weights:
        for p in sorted(LIBRARY.rglob("*.fbx")):
            with FbxFile(p,motion_only=True) as f:
                sk=f.canonical_rest_skeleton()
                m=profile_match(sk,weights)
                m,d=infer(sk,weights["all_families"],allow_partial=True) if m is None else (m,{"family":family(sk)})
                rows.append(dict(path=str(p),sha=w.file_hash(p),fingerprint=w.fingerprint(sk),topology=signature(sk),
                    mapping=m,trace=d,bones=len(sk.names),unit_m=f.meters_per_unit,
                    takes={s.GetName():len(f.sample_ticks(s)) for s in f.stacks},fps=str(f.fps_fraction)))
    if (DEST/"before-mapping.json").exists():
        raise FileExistsError("已有冻结的旧版基线")
    DEST.mkdir(exist_ok=True)
    w.write_json(DEST/"before-mapping.json",rows)


def sdk_measure(path,take,mapping):
    with FbxFile(path,motion_only=True) as f:
        sk=f.canonical_rest_skeleton()
        stack=f.take(take)
        data=measure(f,stack,sk,mapping)
        return data,str(f.fps_fraction)


def score(src,dst):
    rows={}
    for s,side in enumerate("LR"):
        for j,limb in enumerate(("knee","elbow")):
            valid=src["angle_valid"][:,s,j]&dst["angle_valid"][:,s,j]
            a,b=(e["angles_deg"][:,s,j] for e in (src,dst))
            err=np.abs(a-b)
            moving=np.r_[False,np.abs(np.diff(a))>.25]|np.r_[np.abs(np.diff(a))>.25,False]
            use=valid & moving
            def metric(mask):
                return dict(n=int(mask.sum()),abs_error_sum=float(err[mask].sum()),
                    mae=float(err[mask].mean()) if mask.any() else None,
                    p95=float(np.percentile(err[mask],95)) if mask.any() else None)
            ids=np.flatnonzero(valid)
            rows[limb+"_"+side]=dict(all=metric(valid),moving=metric(use),worst_frame=int(ids[err[ids].argmax()]),
                source_range=np.percentile(a[valid],[0,100]).tolist(),target_range=np.percentile(b[valid],[0,100]).tolist(),
                source_pole_frames=int(src["pole_valid"][:,s,j].sum()),
                target_pole_frames=int(dst["pole_valid"][:,s,j].sum()))
    return rows


def run(item):
    row,version=item
    path=Path(row["path"])
    folder=DEST/path.stem/version
    folder.mkdir(parents=True,exist_ok=True)
    if w.file_hash(path)!=row["sha"]:
        raise ValueError("Source FBX has changed")
    if (folder/"detection.json").exists():
        return
    take,=row["takes"]
    standard=standard_version()
    inputs=dict(source=str(path),take=take,standard_version=standard)
    if version=="before":
        inputs["suggest_mapping"]=row["mapping"]
    match=w.inspect(inputs,folder,lambda *_:None)
    profile=match["profile"]
    if profile["fingerprint"]!=row["fingerprint"]:
        raise ValueError("Source fingerprint mismatch")
    expected=native_roles()
    missing=[n for n in expected if n not in profile["mapping"]]
    wrong={n:s for n,s in profile["mapping"].items() if expected.get(n)!=s}
    if version=="after" and (missing or wrong or match["diagnostics"].get("unresolved_chains")):
        raise ValueError((missing,wrong))
    profile.update(confirmed=True,confirmation_origin="automated_topology_validation")
    if not (folder/"quality.json").exists():
        w.solve({**inputs,"profile":profile},folder,lambda *_:None,export_units=("m",),export_review_candidate=True)
    ref=w.read_json(w.STANDARDS/"rig.json")
    destmap={(("mark_"+n) if n in ref["markers"] else ref["joints"][n].get("fbx_name",n)):s for n,s in ref["semantic_slots"].items()}
    src,fps=sdk_measure(path,take,expected)
    dst,out_fps=sdk_measure(folder/"motion.m.fbx",take,destmap)
    if fps!=out_fps or not np.array_equal(src["ticks"],dst["ticks"]):
        raise ValueError("SDK timestamps or frame rate changed")
    quality=w.read_json(folder/"quality.json")
    fit=quality["fit"]
    limbslots=[{a+"_"+s for a in parts} for s in "LR" for parts in (("Thigh","Calf","Foot"),("UpperArm","LowerArm","Hand"))]
    w.write_json(folder/"detection.json",dict(source=str(path),sha256=row["sha"],fbx=str(folder/"motion.m.fbx"),
        take=take,fps=fps,clock_preserved=True,frames=len(src["ticks"]),mapping=profile["mapping"],missing=missing,wrong=wrong,
        complete_chains=sum(ls<=set(profile["mapping"].values()) for ls in limbslots),
        leg_length_m=float(src["leg_length_m"]),scale=fit["root_scale_by_leg"],pose=score(src,dst),
        retarget_flags=fit["review_flags"],readback={k:v for k,v in quality["fbx_readback"]["m"][0].items()
                                                    if k!="interpolation_clearance_m"}))


def report():
    original=w.read_json(DEST/"before-mapping.json")
    pairs=[tuple(w.read_json(DEST/Path(r["path"]).stem/v/"detection.json") for v in ("before","after")) for r in original]
    assert not w.read_json(DEST/"failures.json") and len(pairs)==len(list(LIBRARY.glob("*.fbx")))
    def pooled(rows,part,subset):
        vals=[r["pose"][part+"_"+s][subset] for r in rows for s in "LR"]
        return sum(v["abs_error_sum"] for v in vals)/sum(v["n"] for v in vals)
    metrics={}
    for i,version in enumerate(("before","after")):
        rows=[p[i] for p in pairs]
        metrics[version]={part+"_"+subset:pooled(rows,part,subset) for part in ("knee","elbow") for subset in ("all","moving")}
    def peak(r):
        return max(r["pose"]["knee_"+s]["all"]["mae"] for s in "LR")
    review=sum(peak(b)>12 for _,b in pairs)
    regress=w.read_json(DEST/"mapping-regression-240.json")
    installed=w.read_json(DEST/"installed-verification.json")
    summary=dict(metrics=metrics,count=len(pairs),frames=sum(b["frames"] for _,b in pairs),unique_topologies=len({r["topology"] for r in original}),
        unique_reference_fingerprints=len({r["fingerprint"] for r in original}),mapping_matches=sum(not b["missing"] and not b["wrong"] for _,b in pairs),
        left_or_right_knee_mae_gt_12=review,installed_validations=len(installed["verified"]),
        unchanged_other_families=sum(not r["changed"] and r["family"]!="skel_short" for r in regress),
        max_sdk_position_mm=max(b["readback"]["max_position_m"] for _,b in pairs)*1000,
        max_sdk_rotation_deg=max(b["readback"]["max_rotation_deg"] for _,b in pairs))
    w.write_json(DEST/"summary.json",summary)
    def link(text,href):
        return f'<a href="{escape(href,quote=True)}">{escape(text)}</a>'
    def err(row,side,subset="all"):
        return row["pose"]["knee_"+side][subset]["mae"]
    table=[]
    with (DEST/"per-file.csv").open("w",encoding="utf-8-sig",newline="") as fh:
        writer=csv.writer(fh)
        writer.writerow(["源文件","take","fps","帧","映射前","映射后","旧左膝MAE","新左膝MAE","旧右膝MAE","新右膝MAE","新版最差膝侧","最差样本","膝角复核","新版FBX","检测JSON"])
        for a,b in pairs:
            p=Path(b["source"])
            side=max("LR",key=lambda s:err(b,s))
            worst=b["pose"]["knee_"+side]["worst_frame"]
            flag="复核" if peak(b)>12 else "阈值内"
            file=Path(b["fbx"])
            writer.writerow([str(p),b["take"],b["fps"],b["frames"],len(a["mapping"]),len(b["mapping"]),
                err(a,"L"),err(b,"L"),err(a,"R"),err(b,"R"),side,worst,flag,str(file),str(file.with_name("detection.json"))])
            table.append("<tr>"+"".join("<td>"+c+"</td>" for c in (link(p.stem,p.as_uri()),f'{err(a,"L"):.2f} → {err(b,"L"):.2f}',
                f'{err(a,"R"):.2f} → {err(b,"R"):.2f}',f"{side} · {worst}",flag,link("旧版",p.stem+"/before/motion.m.fbx"),
                link("新版",p.stem+"/after/motion.m.fbx"),link("检测",p.stem+"/after/detection.json")))+"</tr>")
    worst=max((b for _,b in pairs),key=peak)
    stem=Path(worst["source"]).stem
    side=max("LR",key=lambda s:err(worst,s))
    spec=w.read_json(w.STANDARDS/"rig.json")
    target_map={("mark_"+n if n in spec["markers"] else n):s for n,s in spec["semantic_slots"].items()}
    curves=[]
    for path,mapping in ((Path(worst["source"]),native_roles()),(DEST/stem/"before/motion.m.fbx",target_map),
                         (DEST/stem/"after/motion.m.fbx",target_map)):
        packet,_=sdk_measure(path,worst["take"],mapping)
        curves.append(packet["angles_deg"][:,"LR".index(side),0])
    with np.load(DEST/stem/"after/take.umf/fk-ik-stages.npz") as stages:
        ids=[stages["names"].tolist().index(n+"_"+side.lower()) for n in ("thigh","shin","ankle")]
        def phase_angle(key,frame):
            pts=stages[key][frame,ids,:3,3]
            return angle(pts[0]-pts[1],pts[2]-pts[1])
        frame=worst["pose"]["knee_"+side]["worst_frame"]
        fk,ik=[phase_angle(k,frame) for k in ("fk_world_m","ik_world_m")]
    q=w.read_json(DEST/stem/"after/quality.json")["fit"]["pose"]
    spans=[v for v in q["contact_windows"] if v["foot"]==side and v["start"]<=frame<=v["end"]]
    lines=[]
    for vals,color in zip(curves,("#171c23","#b06640","#187b94")):
        pts=" ".join(f"{42+i*720/(len(vals)-1):.2f},{172-v*.86:.2f}" for i,v in enumerate(vals))
        lines.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    sample=original[0]
    ref=next(p[1] for p in pairs if Path(p[1]["source"]).stem=="00000314")
    out=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Motion Bridge · knees 骨架匹配检测</title><style>
body{{margin:32px auto;max-width:1080px;padding:0 20px;color:#172b34;font:16px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}}h1,h2{{line-height:1.3}}h2{{margin-top:30px}}small{{color:#526973}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{text-align:left;border-bottom:1px solid #dbe2e4;padding:6px}}thead{{background:#edf4f5}}a{{color:#126780}}code{{overflow-wrap:anywhere}}figure{{margin:12px 0}}svg{{width:min(800px,100%);height:auto}}.scroll{{overflow-x:auto}}.summary{{padding:14px;background:#edf5f4}}</style>
<h1>run/knees 骨架映射与重定向检测</h1><p class="summary">{summary["count"]} 个源 FBX，{summary["frames"]:,} 个采样帧。四肢完整链从每条 0/4 提升至 4/4。每条均核对了左右侧、父子挂接与可观测骨点。</p>
<p>{link("逐文件 CSV","per-file.csv")} · {link("汇总 JSON","summary.json")} · {link("修改前映射","before-mapping.json")} · {link("240 条跨家族回归","mapping-regression-240.json")} · {link("已安装工作台检测","installed-verification.json")}</p>
<h2>偏差从哪里开始</h2><p>所有文件具有一种 23 骨父子拓扑，却有 {summary["unique_reference_fingerprints"]} 种参考骨架指纹。每条含 Take 001、120 帧、24 fps。匹配复用命名和挂接关系，每个动作独立校准参考姿态。</p>
<p>旧模型认识手腕和脚踝。局部匹配要求已知末端所在链的其他关节也有名称证据。旧词表缺少 arm_ul、leg_lr 等组合，整链候选因此空缺。锁骨的验证还依赖上臂祖先关系，进一步丢失两侧锁骨。旧版每个动作得到 8 个槽位。</p>
<p>新版将第一个字母 U/L 解作近端上段或远端下段，第二个字母 L/R 解作左右侧。只有唯一的同名候选并满足连续父子挂接，才给排序器增加命名证据。人工显式覆盖仍有优先权。</p>
<h2>源骨架对应关系</h2><p>左右臂依次经过 <code>skel_shoulder_[l/r] → skel_arm_u[l/r] → skel_arm_l[l/r] → skel_hand_[l/r]</code>，对应锁骨、大臂、前臂和腕。双腿从 <code>skel_hips</code> 分叉，经 <code>skel_leg_u[l/r] → skel_leg_l[l/r] → skel_foot_[l/r]</code>，对应大腿、小腿和踝。中轴为 <code>skel_hips → skel_chest → skel_neck → skel_head</code>，对应 Hips、Spine1、Neck、Head。单段躯干由现有脊柱求解器按可用胸部代理点处理。</p>
<p>18 个实体槽位参与匹配。其余 5 个节点分别位于头、双手和双脚末端，名称均带 effector。源文件缺少独立趾跟和掌指平面证据，足底法向、掌面滚转和真实支撑相位仍有不确定性。源骨盆是根节点，目标运动根使用标准骨架的固定根策略。</p>
<h2>尺度及运动实测</h2><p>FBX 单位为每单位 {sample["unit_m"]:.2f} 米。依据实际股骨和小腿段，源单腿合长约 {ref["leg_length_m"]*100:.2f} 厘米。旧版没有完整肢体链，位移缩放回退至 1。新版按目标与源腿长比使用 {ref["scale"]:.4f}。这个值只用于目标重定向。</p>
<p>使用同一源文件、take、当前求解及米制标准骨架，分别输入冻结旧映射与自动新映射。独立从两版输出 FBX 回读关节。以髋–膝–踝、肩–肘–腕三点的中间点为顶点，按左右侧和共同帧汇总绝对误差。运动样本要求该侧源关节在相邻采样至少变化 0.25°，用于区分片尾保持姿势对均值的影响。</p>
<table><thead><tr><th>误差口径</th><th>旧版</th><th>新版</th></tr></thead><tbody>'''
    for metric,label in (("knee_all","双膝 · 全时段"),("knee_moving","双膝 · 运动样本"),("elbow_all","双肘 · 全时段"),("elbow_moving","双肘 · 运动样本")):
        out+=f'<tr><td>{label}</td><td>{metrics["before"][metric]:.2f}°</td><td>{metrics["after"][metric]:.2f}°</td></tr>'
    out+=f'''</tbody></table><p>63 个新版 FBX 的采样时刻和帧率都与源片一致。各文件最大 SDK 写回位置误差的上界为 {summary["max_sdk_position_mm"]:.4f} mm，最大旋转误差为 {summary["max_sdk_rotation_deg"]:.5f}°。这些数值衡量文件写回忠实度。上表的角度误差衡量动作还原。</p>
<h2>仍需复核的支撑腿</h2><p>沿用此前机器筛查的单侧屈膝平均误差 12° 门槛，有 {review} 条触发复核。最差片段为 {stem} 的 {side} 膝。最差样本 {frame} 的源内角为 {curves[0][frame]:.2f}°，新版 FK 为 {fk:.2f}°，中间 IK 为 {ik:.2f}°，最终 FBX 为 {curves[2][frame]:.2f}°。</p>
<p>该样本的支撑记录为 {escape(str([(v["start"],v["end"],v.get("source")) for v in spans]))}（两端均含）。阶段记录把主要偏差定位到初始 FK 之后的接触与姿势校准。此类踝点推定的支撑仍需结合场景核对。</p>
<figure><svg viewBox="0 0 790 200" role="img" aria-label="源片与新旧输出的膝角随时间变化"><text x="0" y="20">180°</text><text x="0" y="175">0°</text><path d="M42 18V172H762" fill="none" stroke="#adbabd"/>{''.join(lines)}<text x="42" y="195">样本 0</text><text x="680" y="195">样本 {len(curves[0])-1}</text></svg><figcaption>黑色为源动作，棕色为旧版，蓝色为新版。曲线来自实际 FBX。</figcaption></figure>
<h2>使用与回归</h2><p>本机已安装引擎已通过 {len(installed["verified"])} 个文件的映射核对，另从工作台后端完整导出了 00000314 的米制和厘米制 FBX。重新打开源文件并重新运行自动映射即可查看新版。已保存的人工映射可能继续优先，应在映射窗口检查后再求解。</p>
<p>在此前 240 条选材上，变化涉及 {sum(r["changed"] for r in regress)} 条相同命名家族的动作。其他 {summary["unchanged_other_families"]} 条的映射逐项一致。排序器沿用现有 NumPy 权重。</p>
<h2>逐文件对照</h2><p>点击编号打开动画库原件。膝角列给出旧版至新版的全片平均绝对误差。最差样本采用零基序号，位于平均误差较大的一侧。</p>
<div class="scroll"><table><thead><tr><th>源 FBX</th><th>左膝 °</th><th>右膝 °</th><th>侧别 · 样本</th><th>膝角筛查</th><th colspan="3">文件</th></tr></thead><tbody>{''.join(table)}</tbody></table></div></html>'''
    (DEST/"index.html").write_text(out,encoding="utf8")
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--capture-before",action="store_true")
    p.add_argument("--report",action="store_true")
    p.add_argument("--workers",type=int,default=14)
    args=p.parse_args()
    if args.report:
        report()
    elif args.capture_before:
        baseline()
    else:
        rows=w.read_json(DEST/"before-mapping.json")
        with ProcessPoolExecutor(args.workers) as pool:
            tasks={pool.submit(run,(r,v)):(Path(r["path"]).stem,v) for r in rows for v in ("before","after")}
            failed=[]
            for f in as_completed(tasks):
                try:
                    f.result()
                except Exception as exc:
                    failed.append([*tasks[f],repr(exc)])
                print(*tasks[f],flush=True)
        w.write_json(DEST/"failures.json",failed)
        if failed:
            raise SystemExit(f"{len(failed)} runs require diagnosis")
