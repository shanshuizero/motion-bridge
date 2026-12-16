"""maya_align_guides.py — 把 mGear Biped guide 吸附到 CST 参考关节。

用法（Maya Script Editor）：
  import sys; sys.path.append(r"...\\motion-bridge\\examples\\tools")
  import maya_align_guides as g
  g.dump("..." )                       # 1) 打印/导出所有疑似 guide 节点
  g.plan(joints_json, "plan.json")    # 2) 生成映射建议（关键词 + 最近邻）
  g.apply("plan.json")                # 3) 按 plan 移动 guide

说明：
  - 只移动 guide（黄色 position 节点），不动 root、不动 rig；
  - 先 plan 再人工检查，再 apply；plan 里会写出每个 guide 的目标关节与距离(米)；
  - 坐标统一按米处理，Maya 内部按 cm 换算（unit_scale）。
"""
import json
import os
import re

import maya.cmds as cmds

KEYWORDS = [
    ("heel", ["heel"]),
    ("ankle", ["ankle", "ankl"]),
    ("knee", ["knee"]),
    ("ball", ["ball", "pivot", "metatars"]),
    ("toe_tip", ["toe"]),
    ("hip", ["hip", "thigh"]),
    ("elbow", ["elbow"]),
    ("wrist", ["wrist"]),
    ("hand", ["hand"]),
    ("shoulder", ["shoulder", "clavicle"]),
    ("neck", ["neck"]),
    ("head", ["head"]),
    ("spine3", ["spine", "chest", "torso"]),
    ("hips", ["pelvis", "hip", "root"]),
]

SIDE_RE = re.compile(r"[._]([LR])(\d*)(?=[._]|$)")


def _maya_name(key):
    return key.replace(".", "_")


def _ref_positions(joints_json, unit_scale=100.0, prefix="CST_"):
    """JSON（Blender Z-up, 米）-> Maya 坐标（Y-up, 场景单位）。"""
    with open(joints_json, encoding="utf-8") as f:
        data = json.load(f)
    return {prefix + _maya_name(k): [p[0] * unit_scale, p[2] * unit_scale, -p[1] * unit_scale]
            for k, p in data["joints"].items()}


def _side(name):
    m = SIDE_RE.search(name)
    if not m:
        return None
    return "L" if m.group(1) == "L" else "R"


def _is_guide(name):
    low = name.lower()
    if any(x in low for x in ("rig", "cst_reference", "animlayer", "blendshape")):
        return False
    return any(k in low for pair in KEYWORDS for k in pair[1]) or "guide" in low


def dump():
    nodes = []
    for n in cmds.ls(type="transform", long=True) or []:
        short = n.split("|")[-1]
        # 只找 guide（非 joint、非参考骨架/绑定组内的节点）
        if cmds.nodeType(n) == "joint":
            continue
        if any(x in n for x in ("CST_reference_grp", "|rig|", "|rig_grp|", "|metarig|")):
            continue
        if not _is_guide(short):
            continue
        p = cmds.xform(n, q=True, ws=True, t=True)
        nodes.append({"node": n, "short": short, "pos_cm": [round(v, 2) for v in p],
                      "type": cmds.nodeType(n)})
    print("[maya_align_guides] candidates=%d" % len(nodes))
    for x in nodes:
        print("  %-40s %s" % (x["short"], x["pos_cm"]))
    return nodes


def plan(joints_json, plan_json, unit_scale=100.0, max_dist_cm=40.0, prefix="CST_"):
    ref = _ref_positions(joints_json, unit_scale, prefix)
    nodes = dump()
    plan = []
    used = set()
    for node in sorted(nodes, key=lambda x: x["short"]):
        short = node["short"]
        side = _side(short) or None
        best = None
        matched_keyword = False
        low = short.lower()
        for joint_key, kws in KEYWORDS:
            if not any(k in low for k in kws):
                continue
            matched_keyword = True
            cands = []
            for k in ref:
                base = k[len(prefix):] if k.startswith(prefix) else k
                if base.split("_")[0] == joint_key or base.startswith(joint_key):
                    cands.append(k)
            if side:
                cands = [k for k in cands if k.endswith("_" + side)] or cands
            for k in cands:
                d = sum((node["pos_cm"][i] - ref[k][i]) ** 2 for i in range(3)) ** 0.5
                if best is None or d < best[1]:
                    best = (k, d)
            break
        if not matched_keyword:
            # 没有关键词命中时才用"最近邻"兜底
            for k, p in ref.items():
                d = sum((node["pos_cm"][i] - p[i]) ** 2 for i in range(3)) ** 0.5
                if best is None or d < best[1]:
                    best = (k, d)
        if best and best[1] <= max_dist_cm and best[0] not in used:
            used.add(best[0])
            plan.append({"guide": node["node"], "joint": best[0],
                         "distance_m": round(best[1] / unit_scale, 4)})
        else:
            plan.append({"guide": node["node"], "joint": None,
                         "distance_m": round(best[1] / unit_scale, 4) if best else None})
    with open(plan_json, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
    mapped = [p for p in plan if p["joint"]]
    print("[maya_align_guides] plan written %s  mapped=%d unmapped=%d"
          % (plan_json, len(mapped), len(plan) - len(mapped)))
    for p in plan:
        print("  %-45s -> %-18s  d=%.3fm" % (p["guide"].split("|")[-1], p["joint"], p["distance_m"] or -1))
    return plan


def apply(plan_json):
    with open(plan_json, encoding="utf-8") as f:
        plan = json.load(f)
    cmds.undoInfo(openChunk=True)
    moved = 0
    try:
        for item in plan:
            if not item.get("joint"):
                continue
            guide = item["guide"]
            if not cmds.objExists(guide):
                print("  MISS guide %s" % guide)
                continue
            if not cmds.objExists(item["joint"]):
                print("  MISS joint %s" % item["joint"])
                continue
            p = cmds.xform(item["joint"], q=True, ws=True, t=True)
            cmds.xform(guide, ws=True, t=p)
            moved += 1
            print("  moved %s -> %s" % (guide.split("|")[-1], item["joint"]))
    finally:
        cmds.undoInfo(closeChunk=True)
    print("[maya_align_guides] moved %d guide node(s)" % moved)
    return moved


if __name__ == "__main__":
    print("import this module and call dump() / plan(joints_json, plan_json) / apply(plan_json)")
