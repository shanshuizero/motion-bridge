"""discover_maya_rig.py — 枚举 Maya 绑定中的层级/控制器/自定义属性/动画层。

用法：
    mayapy discover_maya_rig.py -- out.json
    或在 Maya Script Editor 中把 OUT_PATH 改为绝对路径后执行。

输出：JSON，供 mapping 向导与 RigProfile 回填使用。
"""
import json
import re
import sys

import maya.cmds as cmds

OUT_PATH = "rig_discovery.json"
if "--" in sys.argv:
    args = sys.argv[sys.argv.index("--") + 1:]
    if args:
        OUT_PATH = args[0]

CTRL_PATTERNS = {
    "ik": re.compile(r"(^|_)(ik)(_|$)", re.I),
    "fk": re.compile(r"(^|_)(fk\d*)(_|$)", re.I),
    "pole": re.compile(r"(pole|knee|elbow|upv)", re.I),
    "roll": re.compile(r"(roll|bank|pivot)", re.I),
    "root": re.compile(r"(^|_)(root|cog|main)(_|$)", re.I),
}
SIDE_PATTERN = re.compile(r"[._]([LlRr])\d*(?=[._]|$)")


def classify(name):
    tags = [k for k, rx in CTRL_PATTERNS.items() if rx.search(name)]
    m = SIDE_PATTERN.search(name)
    side = None
    if m:
        side = "left" if m.group(1).lower() == "l" else "right"
    return {"tags": tags, "side": side}


def safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def inspect_node(name):
    typ = cmds.nodeType(name)
    is_joint = typ == "joint"
    is_transform = typ == "transform"
    attrs = safe(lambda: cmds.listAttr(name, keyable=True), []) or []
    user_attrs = safe(lambda: cmds.listAttr(name, userDefined=True), []) or []
    parent = safe(lambda: cmds.listRelatives(name, parent=True, fullPath=True), None)
    children = safe(lambda: cmds.listRelatives(name, children=True, type="transform"), []) or []
    cons = safe(lambda: cmds.listConnections(name, type="constraint"), []) or []
    world_t = safe(lambda: cmds.xform(name, q=True, ws=True, t=True), None)
    world_m = safe(lambda: cmds.xform(name, q=True, ws=True, m=True), None)
    return {
        "name": name,
        "short_name": name.split("|")[-1],
        "type": typ,
        "is_joint": is_joint,
        "is_transform": is_transform,
        "parent": parent[0] if parent else None,
        "children_count": len(children),
        "world_translation": world_t,
        "world_matrix": [world_m[i * 4:(i + 1) * 4] for i in range(4)] if world_m else None,
        "keyable_attrs": attrs,
        "user_attrs": user_attrs,
        "constraints": cons,
        "classification": classify(name.split("|")[-1]),
    }


def main():
    scene_units = safe(lambda: cmds.currentUnit(q=True, linear=True))
    nodes = []
    for n in (safe(lambda: cmds.ls(type="transform", long=True), []) or []):
        nodes.append(inspect_node(n))
    joints = [n for n in nodes if n["is_joint"]]

    layers = safe(lambda: cmds.ls(type="animLayer"), []) or []
    layer_info = []
    for lay in layers:
        layer_info.append({
            "name": lay,
            "override": safe(lambda: cmds.animLayer(lay, q=True, override=True)),
            "weight": safe(lambda: cmds.animLayer(lay, q=True, weight=True)),
            "mute": safe(lambda: cmds.animLayer(lay, q=True, mute=True)),
            "attrs": safe(lambda: cmds.animLayer(lay, q=True, attribute=True), []) or [],
        })

    candidates = {"ik": [], "fk": [], "pole": [], "roll": [], "root": []}
    for n in nodes:
        for tag in n["classification"]["tags"]:
            candidates.setdefault(tag, []).append(n["name"])

    data = {
        "dcc": "maya",
        "maya_version": safe(lambda: cmds.about(v=True)),
        "units": {"linear": scene_units, "angle": safe(lambda: cmds.currentUnit(q=True, angle=True))},
        "fps": safe(lambda: cmds.currentUnit(q=True, time=True)),
        "node_count": len(nodes),
        "joint_count": len(joints),
        "nodes": nodes,
        "anim_layers": layer_info,
        "controller_candidates": candidates,
        "hints": [
            "Biped 的写入必须用 biped.setTransform / biped.addNewKey，通用 addNewKey 无效。",
            "Maya setKeyframe(animLayer=...) 前必须先把属性加入 animLayer，否则被静默忽略。",
            "foot_control 需要 *_roll_ctl / *_bank_ctl / *_ik_ctl / *_knee_ctl 的真实名字。",
            "单位默认 cm；位移通道换算 = 米 × 100。",
        ],
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[discover_maya_rig] wrote {OUT_PATH}: {len(nodes)} transforms, {len(joints)} joints, "
          f"{len(layers)} animLayer(s)")


if __name__ == "__main__":
    main()
