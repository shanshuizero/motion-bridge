"""Generate the offline audit from recorded SDK results, model artifacts and annotation counts."""
import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
from urllib.parse import quote


def write_report(folder):
    def load(name):
        return json.loads((folder/name).read_bytes())

    inventory=load("inventory.json")
    evidence=load("evidence-report.json")
    graph=load("models/graph-comparison.json")
    forecast=load("models/forecast-report.json")
    reviews=load("reviewed/index.json")
    regression=load("bbk-baseline/quality.json")
    cases=load("manifest.json")["cases"]
    splits=Counter(r["split"] for r in cases)
    counts=Counter(r["category"] for r in cases)

    def link(path,label):
        return f'<a href="{quote(str(path).replace(chr(92),"/"),safe="/")}">{escape(str(label))}</a>'

    def table(labels,items):
        return "<table><thead><tr>"+"".join(f"<th>{s}</th>" for s in labels)+"</tr></thead><tbody>"+ "".join(
            "<tr>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for row in items)+"</tbody></table>"

    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Motion Bridge 源动画修复验收</title>',
          '<style>body{font:16px/1.65 "Microsoft YaHei",sans-serif;max-width:1160px;margin:44px auto;padding:0 20px;color:#182a34}h2{margin-top:2em}td,th{border-bottom:1px solid #ccd5da;padding:7px;text-align:left}table{border-collapse:collapse;width:100%}a{color:#005b85}code{word-break:break-all}</style>',
          '<h1>Motion Bridge 源动画修复验收</h1>',
          f'<p>SDK 读取了 {len(evidence)} 条源动作，共 {inventory["frames"]:,} 帧。当前结果供研发校验。</p>',
          '<h2>原骨架与观测</h2>',
          table(("数据","实测"),[
              ("内容互异的源文件",inventory["unique_content"]),("带名拓扑 / 无名父子树",f'{inventory["named_topologies"]} / {inventory["trees"]}'),
              ("旧 Biped 识别通过",inventory["legacy_mapping_pass"]),("通用映射通过结构检查",inventory["mapping_validation_pass"]),
              ("通过原骨架接触求解所需的链检查",sum(r.get("error") is None and r.get("contact_rig_issue") is None for r in evidence)),
              ("完整屈膝链可测",sum(r.get("leg_length_m",0)>0 for r in evidence)),
              ("训练 / 校准 / 封存",f'{splits["train"]} / {splits["calibration"]} / {splits["blind"]}'),
              ("待动画师审定",reviews["counts"].get("pending",0)),("分配双人独立复核的文件",inventory["double_review"])]),
          '<p>'+link("manifest.json","源路径、哈希、关节候选及逐帧 ticks")+' · '+link("review-queue.json","动画师审查队列")+' · '+link("evidence-report.json","每条片段的测量范围")+'</p>',
          '<h2>本地模型</h2><p>骨架图网络使用历史 SDK 映射作为弱标签。每次留出整个家族，并从训练集合中排除同形父子树。</p>',
          table(("候选", "正确 / 输出 / 参考槽位", "正确完整链"),[
              (label,f'{d["correct"]} / {d["emitted"]} / {d["labels"]}',d["whole_chains"]) for label,d in graph["totals"].items()]),
          f'<p>时序编码器有 {forecast["parameters"]:,} 个参数。它从源动作预测 100 ms 后的腕、踝相对位移及膝、肘角变化。位移以每条动作的可测腿长或髋踝跨度归一化。下表使用校准集。角度已换算为度。</p>',
          table(("预测量","保持当前值 MAE","模型 MAE"),[
              (escape(name),f'{base*(180 if i>5 else 1):.4f}',f'{value*(180 if i>5 else 1):.4f}')
              for i,(name,base,value) in enumerate(zip(forecast["outputs"],forecast["calibration"]["persistence_mae"],forecast["calibration"]["mae"]))]),
          '<p>'+link("models/forecast-report.json","CPU ONNX 对照与模型指纹")+' · '+link("models/graph-comparison.json","骨架家族留出明细")+'</p>',
          '<h2>BBK 原片回归</h2>',
          table(("输出 FBX","帧","估计支撑窗","最差窗 RMS（m/s）","写回最大误差（mm）"),[
              (link(Path("bbk-baseline")/r["filename"],r["filename"]),r["frames"],len(r["after"]["windows"]),
               f'{max(w["rms_mps"] for w in r["after"]["windows"]):.5f}',f'{max(t["max_position_m"] for t in r["fbx_readback"])*1000:.5f}') for r in regression]),
          '<h2>原骨架任务记录</h2><p>规则推定的支撑窗用于工程回归。独立落脚真值由动画师复核后另行计分。</p>']
    jobs=[]
    for group in ("native-jobs","sole-refit","clean-replay","verified-jobs","preservation"):
        for path in sorted((folder/group).glob("*/quality.json")):
            entry=json.loads(path.read_bytes())
            rel=path.parent.relative_to(folder)
            fb=path.parent/"repaired.fbx"
            jobs.append((escape(Path(entry["source"]).name),escape(group),escape(entry["decision"]),
                         escape(entry.get("reason","逐帧回读通过")[:240]),link(rel/path.name,"质量报告")+
                         (" · "+link(rel/fb.name,"FBX") if fb.exists() else "")))
    if jobs:
        html.append(table(("输入","试验","结果","判据","产物"),jobs))
    if (folder/"split-revision.json").exists():
        revision=load("split-revision.json")
        used=revision["representative_counts"]
        html+=['<h2>训练与校准的动作重合检查</h2>',
               f'<p>重新分组后，{used["train"]} 条参加趋势模型训练，{used["calibration"]} 条独立动作代表参加校准。'
               f'另有 {used["blind"]} 条预留给独立盲测。重复运动只贡献一次校准计分。仍需核实原录制与演员身份。</p>',
               table(("动作 A","动作 B","重合时间（秒）","归一化距离 RMS"),[
                   (escape(r["a"]),escape(r["b"]),f'{r["end_a_s"]-r["start_a_s"]:.2f}',f'{r["normalized_rms"]:.6f}')
                   for r in load("overlap-all-splits.json")["review_candidates"]]),
               '<p>'+link("overlap-all-splits.json","原清单重合区间")+' · '+link("split-revision.json","分组修订")+
               ' · '+link("recording-overlap.json","重新分组后的跨集复查")+'</p>']
        if (folder/"cohort-verification.json").exists():
            html+=['<p>'+link("cohort-verification.json","同一校准清单的训练前后误差、权重与包内推理核对")+'</p>']
    probe=folder/"pole-frame56-comparison.json"
    if probe.exists():
        sample=load(probe.name)
        html+=['<h2>第 56 帧右膝回归</h2><p>接球片段在足底拟合后重新平滑膝关节。旧版使用平滑后的中间骨点确定弯曲方向，'
               '端点移动时会改变膝盖所处的平面。新版先将可测弯曲平面转到新髋踝连线，再限制平滑带来的偏转。</p>',
               table(("右膝","55→56 帧世界极向量转角","第 56 帧屈曲角","最差支撑窗 RMS（m/s）"),
                     [(name,f'{r["turn_deg"]:.2f}°',f'{r["flexion_deg"]:.2f}°',
                       f'{sample[key]["support_worst_rms_mps"]:.5f}' if key!="source" else "—")
                      for key,name in (("source","源 FBX"),("before","0.1.2 回读"),("after","0.1.3 回读"))
                      for r in sample[key]["sample"] if r["frame"]==56]),
               '<p>'+link(probe.name,"源片、两版输出与逐帧读数")+' · '+
               link(Path(sample["after"]["file"]).relative_to(folder.resolve()),"修复 FBX")+'</p>']
    if (folder/"direction-coverage.json").exists():
        counts=load("direction-coverage.json")["totals"]
        names={"knee_pole":"膝极向量","elbow_pole":"肘极向量","sole_forward":"脚掌前向","sole_normal":"足底法向",
               "palm_forward":"手掌前向","palm_normal":"手掌法向"}
        html+=['<h2>源片逐帧方向的可测范围</h2><p>每帧左右侧分别计数。夹角达到 170° 时进入近伸直统计。方向能从当前骨点测得时计入覆盖率。方向是否正确仍需独立标注。</p>',
               table(("方向","可测侧帧 / 全部侧帧","覆盖率","近伸直侧帧覆盖率"),[
                   (name,f'{counts[k]:,} / {counts["side_frames"]:,}',f'{counts[k]/counts["side_frames"]:.1%}',
                    f'{counts[k+"_near_observed"]:,} / {counts[k+"_near"]:,}' if k+"_near" in counts else "—")
                   for k,name in names.items()]),'<p>'+link("direction-coverage.json","逐片段原始计数")+'</p>']
    verification=folder/"windows-preview/verification.json"
    if verification.exists():
        package=load("windows-preview/verification.json")
        html+=['<h2>Windows 离线候选版</h2><p>以下数据来自安装包解包后的后台。每个进程均使用包内 Python、FBX SDK、NumPy 和 ONNX Runtime CPU。工作集每 100 ms 采样。长片进入复核时，耗时只覆盖实际执行的阶段。</p>',
               table(("源文件","帧数","决定","耗时（秒）","峰值工作集（MiB）","记录"),[
                   (escape(Path(c["source"]).name),c["frames"],escape(c["decision"]),f'{c["wall_seconds"]:.2f}',
                    f'{c["peak_working_set_sampled_bytes"]/1048576:.1f}',link(Path(c["quality"]).relative_to(folder.resolve()),"质量报告"))
                   for c in package["cases"]]),
               '<p>'+link(Path("windows-preview")/package["installer"],"Windows 安装包")+' · '+
               link("windows-preview/verification.json","包指纹与测量明细")+'</p>']
        index=Path("rule-training-regression")/package["installer_sha256"][:12]/"index.json"
        if (folder/index).exists():
            batch=load(index)
            reason_counts=Counter((r.get("reason") or "").split(":")[0] for r in batch["cases"] if r["decision"]=="review")
            html+=['<h2>训练划分内的原骨架工程回归</h2>',
                   f'<p>按腿链完整度和米制尺寸选择 {len(batch["cases"])} 条。地面统一假定为世界 Y=0 米。'
                   f'求解通过 {batch["decisions"].get("repaired",0)} 条，转人工 {batch["decisions"].get("review",0)} 条，'
                   f'进程错误 {batch["decisions"].get("worker_error",0)} 条。独立录制真值仍待审定。</p>',
                   table(("转人工的首个原因","文件数"),[(escape(reason),count) for reason,count in reason_counts.most_common()]),
                   table(("源文件","家族","决定","依据"),[(escape(r["source"]),escape(str(r["family"])),escape(r["decision"]),
                         link(r["quality"],r.get("reason","")[:125] if r.get("reason") else "SDK 回读通过") if r.get("quality")
                         else escape(r["reason"][:125])) for r in batch["cases"]]),'<p>'+link(index,"完整回归索引")+'</p>']
            readback=index.with_name("direction-readback.json")
            if (folder/readback).exists():
                tracked=load(readback)["cases"]
                html+=['<p>已写回的 '+str(len(tracked))+' 条 FBX 逐帧测量源与输出的膝肘极向量、掌足前向及法向。'
                       '源侧相邻帧转向低于 30° 且输出超过 60° 时记录一次新增快速转向。仅计共同可测帧对。</p>',
                       '<p>'+link(readback,"逐链 SDK 回读、最差帧和新增快速转向")+'</p>']
        html+=['<h2>训练与人工验收</h2><p>'+link("review/A.html","动画师初审（240 条）")+
               ' · '+link("review/B.html","独立复审（48 条）")+'</p>',
               '<p>现有时序权重用于运动趋势预测。监督分类器和真实故障修复率需要独立帧段标签；当前训练、校准、盲测划分须经录制组和演员身份复核。</p>']
        for name,label in (("windows-preview/shadow-fixture.json","错误接触模型的隔离验证"),
                           ("models/supervised-pipeline-fixture.json","监督训练与 ONNX 导出的程序夹具")):
            if (folder/name).exists():
                html+=['<p>'+link(name,label)+'</p>']
    html += ['<h2>发布门槛</h2>',
             '<p>逐帧监督分类、主动滑行误锁率、人工触地事件误差和真实故障修复率仍需审定标签。历史 BBK、预测误差和规则窗各有独立用途。SOMA 外部对照等待授权小样和独立录制元数据。</p></html>']
    (folder/"audit.html").write_text("\n".join(html),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    write_report(parser.parse_args().folder)

