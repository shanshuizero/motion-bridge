"""Summarize real readbacks, with matching clocks and frozen Q3 windows."""
from collections import defaultdict
from html import escape
from itertools import zip_longest
from pathlib import Path
import sys
from urllib.parse import quote

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from product import standards
from product.workflow import WORKSPACE,read_json,write_json,file_hash
from fbxpipe.readers import read_fbx


def angles(a,b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),np.sum(a*b,axis=-1)))


def motion_checks(folder,windows):
    with np.load(folder/"pose.npz",allow_pickle=False) as z:
        clock=z["clock"]
        xyz=z["world"][...,:3,3]
    names=read_json(folder/"preview.json")["views"]["v2"]["names"]
    speeds=[]
    for w in windows:
        a,b=w["start"],w["end"]+1
        if 0<=a<b<=len(clock) and w["joint"] in names:
            p=xyz[a:b,names.index(w["joint"])][:,[0,2]]
            speeds.extend(np.linalg.norm(np.diff(p,axis=0),axis=1)/np.diff(clock[a:b]))
    poles={}
    with np.load(folder/"take.umf/motion.npz",allow_pickle=False) as z:
        for limb in ("leg_L","leg_R","arm_L","arm_R"):
            u,v=(z[k+"_"+limb+"_pole"] for k in ("source","v2"))
            common=(z["source_"+limb+"_plane_valid"]&z["v2_"+limb+"_plane_valid"]).astype(bool)
            pair=common[:-1]&common[1:]
            src,dst=angles(u[:-1],u[1:]),angles(v[:-1],v[1:])
            worst=np.flatnonzero(common)
            err=angles(u[common],v[common])
            poles[limb]={"common_frames":int(common.sum()),"frame_pairs":int(pair.sum()),
                         "additional_jumps":int(((dst>60)&(src<30)&pair).sum()),
                         "pole_p95_deg":float(np.percentile(err,95)) if len(err) else None,
                         "worst_frame":int(worst[err.argmax()]) if len(err) else None}
    return {"old_window_speed_rms_mps":float(np.sqrt(np.mean(np.square(speeds)))) if speeds else None,
            "speed_samples":len(speeds),"poles":poles}


def review_queue(output,bank,actors):
    candidates=read_json(bank/"joint-ranker-evaluation.json")["holdout"]
    queue=[{"source":str(WORKSPACE/"new_animation_lib"/r["source"]),"family":r["family"],"named_topology":r["topology"],
            "label_source":"historical_candidate","reviewer":None} for r in candidates]
    queue.extend({"source":str(p),"family":"mixamo","label_source":"user_supplied_reference","reviewer":None} for p in actors)
    groups=defaultdict(list)
    for p in sorted((WORKSPACE/"new_animation_lib").rglob("*.fbx")):
        groups[p.parent.relative_to(WORKSPACE/"new_animation_lib").as_posix()].append(p)
    clips=[]
    for row in zip_longest(*(ps for ps in groups.values())):
        for path in (p for p in row if p is not None):
            clips.append({"source":str(path),"category":path.parent.name,"take":None,"reviewer":None,
                          "phase_labels":None})
            if len(clips)==240:
                break
        if len(clips)==240:
            break
    write_json(output/"annotation-queue.json",{"status":"awaiting_independent_review","mapping_candidates":queue,
        "motion_candidates":clips,"phase_classes":["air","heel","flat","forefoot","unknown"],
        "instructions":"审查源骨架并标注 take 和区间。按骨架家族分组；标注人确认后导入 evaluate 清单。"})


def run(output):
    bank=WORKSPACE/"retarget_anims"
    baseline=bank/"motion-quality-v2-comparison.json"
    old={r["source"]:r for r in read_json(baseline)["paired"]}
    maya=read_json(output/"maya-default-import.json")
    assets={str(v):file_hash(v) for v in [baseline,*(standards.package("builtin")/n for n in (*standards.FILES.values(),"rig.json")),
                                    bank/"orientation-policy-quality-v2.npz",bank/"joint-ranker-quality-v2.npz"]}
    rows=[]; actor_rows=[]; actors=[]
    for path in sorted(output.glob("*/case.json")):
        d=read_json(path);folder=path.parent
        if d["status"]!="verified":
            rows.append({"name":folder.name,"error":d["error"]})
            continue
        src=Path(d["source"])
        if d["mode"]=="target":
            q=read_json(folder/"quality.json")
            takes=[]
            for c in read_fbx(src):
                takes.append({"take":c.name,"frames":len(c.time),"max_translation_change_m":
                              float(np.linalg.norm(c.positions-c.positions[:1],axis=-1).max()),
                              "max_rotation_change_deg":float(np.degrees(2*np.arccos(np.clip(abs((c.rotations*c.rotations[:1]).sum(axis=-1)),0,1))).max())})
            actors.append(src)
            actor_rows.append({"name":src.stem,"directory":folder.name,"joints":d["joints"],"source_sha256":d["sha256"],
                               "source_takes":takes,"readback":q["readback"][0],"skin":q["skin"],
                               "maya":maya[folder.name],"support_readback":q["support_readback"],
                               "anchors":[[e["source_slot"],e["slot"]] for e in q["metrics"]["contact_windows"]]})
            continue
        source=src.relative_to(WORKSPACE/"new_animation_lib").as_posix()
        paired=old.get(source)
        windows=[]
        if paired:
            previous=read_json(bank/(paired["fixed"].rsplit(".t",1)[0]+".report.json"))
            prior=next((t for t in previous["takes"] if t["prefix"]==paired["fixed"]),None)
            current=read_json(folder/"v2/quality.json")["fit"]
            if (prior and previous["source_sha256"]==d["sha256"] and
                all(prior["fit"][key]==current[key] for key in ("take","frames","fps","start_s","end_s"))):
                windows=prior["fit"]["pose"]["contact_windows"]
        rows.append({"name":source,"directory":folder.name,"sha256":d["sha256"],"frames":d["frames"],
                     "held":d["held"],"q3":bool(paired),"readback":d["readback"],"requested_windows":len(windows),
                     "old_report_rms_mps":paired["contact"][-1]["plant_sliding_rms_mps"] if paired else None,
                     "current_windows_contact":d["contact"],**motion_checks(folder/"v2",windows)})
    review_queue(output,bank,actors)
    prop=read_json(output/"long_arms_short_legs/quality.json")
    write_json(output/"audit.json",{"assets":assets,"motions":rows,"mixamo":actor_rows,"proportions":prop["readback"],
                                     "independent_blind_release":"pending","standard_approval":"pending"})
    def link(folder,file,label):
        return '<a href="'+quote(folder+"/"+file)+'">'+escape(label)+'</a>'
    def fmt(x):
        return "—" if x is None else f"{x:.4f}"
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Motion Bridge 标准审定与回归</title>',
          '<style>body{font:16px/1.65 system-ui;color:#20303d;max-width:1200px;margin:40px auto;padding:0 24px}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:7px;border-bottom:1px solid #ccd5da}th{background:#edf2f4}a{color:#125b85}small{color:#576975}</style>',
          '<h1>统一骨架与 Mixamo 回归报告</h1><p>35 组 Q3 动作与倒走样例完成双单位 FBX 回读。默认标准等待技术美术审定。</p>',
          '<h2>Mixamo 目标绑定</h2><p>三个角色的五个源 take 在所测精度内均为静态。测试使用 run_stop 的 101 帧驱动角色。目标缺少脚跟标记时，求解器沿用支撑时段并约束脚踝。</p>',
          '<table><tr><th>角色</th><th>关节</th><th>蒙皮网格 / 簇</th><th>SDK 最大位置误差（mm）</th><th>Maya 默认 FBXImport</th><th>输出</th></tr>']
    for r in actor_rows:
        html.append(f'<tr><td>{escape(r["name"])}</td><td>{r["joints"]}</td><td>{r["skin"]["skinned_meshes"]} / {r["skin"]["skin_clusters"]}</td><td>{r["readback"]["max_position_m"]*1000:.6f}</td><td>{("通过" if r["maya"]["default_take_verified"] else "复核")}</td><td>'+link(r["directory"],"target.fbx","单 take FBX")+" · "+link(r["directory"],"target.all-takes.fbx","全部 takes")+' · '+link(r["directory"],"quality.json","逐窗测量")+'</td></tr>')
    html+=['</table><h2>源到 V2</h2><p>历史支撑窗固定使用同 take、同起止时刻和采样率的旧版足部节点。滑移为水平速度 RMS。极向量只统计双方共同有效的相邻帧对。额外跳变指目标转角超过 60° 且源转角小于 30°。自动支撑窗与自动方向测量需要人工盲测复核。</p>',
           '<table><tr><th>动作</th><th>帧数</th><th>旧报告滑移（m/s）</th><th>新版在旧窗滑移（m/s）</th><th>四肢额外跳变 / 有效帧对</th><th>质量记录</th></tr>']
    for r in rows:
        if "error" in r:
            html.append('<tr><td>'+escape(r["name"])+'</td><td colspan="5">失败</td></tr>')
            continue
        poles=r["poles"].values()
        html.append(f'<tr><td>{escape(r["name"])}</td><td>{r["frames"]}</td><td>{fmt(r["old_report_rms_mps"])}</td><td>{fmt(r["old_window_speed_rms_mps"])}</td><td>{sum(p["additional_jumps"] for p in poles)} / {sum(p["frame_pairs"] for p in poles)}</td><td>'+link(r["directory"],"v2/quality.json","报告")+"</td></tr>")
    html+=['</table><h2>发布条件</h2><p>工作台支持修改全局草案、审查 FBX 差异、确认指纹和回滚。当前参考骨架为 28 个实体关节。120 个独立拓扑与 240 条人工相位标注仍待完成。现有模型继续用于生成候选。</p>',
           '<p><a href="audit.json">完整测量与指纹</a> · <a href="annotation-queue.json">待标注清单</a> · <a href="maya-default-import.json">Maya 实测</a> · <a href="long_arms_short_legs/quality.json">长臂短腿夹具</a></p></html>']
    (output/"index.html").write_text("\n".join(html),encoding="utf-8")


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
