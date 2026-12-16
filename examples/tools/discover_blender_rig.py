"""discover_blender_rig.py — 枚举 Blender 绑定中的骨架/控制器/层/自定义属性。

用法（headless）：
    blender -b path/to/rig.blend -P discover_blender_rig.py -- out.json
或在 Blender 的 Scripting 面板里把 OUT_PATH 改成绝对路径后运行。

输出：JSON，供 mapping 向导与 RigProfile 回填使用。
注意：无法自动判断“哪个骨是控制器”，只做几何/命名分类并给出候选。
"""
import bpy
import json
import re
import sys
from mathutils import Matrix

OUT_PATH = None
if "--" in sys.argv:
    args = sys.argv[sys.argv.index("--") + 1:]
    if args:
        OUT_PATH = args[0]
if OUT_PATH is None:
    OUT_PATH = "//rig_discovery.json"

CTRL_PATTERNS = {
    "ik": re.compile(r"(^|[._])ik([._]|$)", re.I),
    "pole": re.compile(r"(pole|knee|elbow)", re.I),
    "roll": re.compile(r"(roll|bank|pivot)", re.I),
    "fk": re.compile(r"(^|[._])fk(\d*)([._]|$)", re.I),
    "root": re.compile(r"^(root|rig|torso|cog)$", re.I),
}
SIDE_PATTERN = re.compile(r"[._]([LlRr])([._]|$)")

def matrix_to_list(m: Matrix):
    return [list(row) for row in m]

def classify(name: str):
    tags = [k for k, rx in CTRL_PATTERNS.items() if rx.search(name)]
    m = SIDE_PATTERN.search(name)
    side = None
    if m:
        side = "left" if m.group(1).lower() == "l" else "right"
    return {"tags": tags, "side": side}

def inspect_armature(obj):
    bones = []
    for pb in obj.pose.bones:
        b = pb.bone
        props = {}
        for k in pb.keys():
            if k in ("_RNA_UI",):
                continue
            try:
                v = pb[k]
                props[k] = v if isinstance(v, (int, float, str, bool)) else str(type(v))
            except Exception:
                pass
        bones.append({
            "name": pb.name,
            "parent": pb.parent.name if pb.parent else None,
            "use_deform": b.use_deform,
            "head": list(b.head_local),
            "tail": list(b.tail_local),
            "world_head": list(obj.matrix_world @ b.head_local),
            "world_tail": list(obj.matrix_world @ b.tail_local),
            "rest_matrix": matrix_to_list(b.matrix_local),
            "world_matrix": matrix_to_list(obj.matrix_world @ b.matrix_local),
            "rotation_mode": pb.rotation_mode,
            "custom_props": props,
            "constraints": [{"type": c.type, "name": c.name, "target": getattr(c, "target", None) and c.target.name}
                            for c in pb.constraints],
            "classification": classify(pb.name),
        })
    ad = obj.animation_data
    nla = []
    if ad:
        for tr in ad.nla_tracks:
            nla.append({
                "name": tr.name,
                "mute": tr.mute,
                "solo": tr.is_solo,
                "strips": [{"name": s.name, "action": s.action.name if s.action else None,
                            "blend_type": s.blend_type, "influence": s.influence,
                            "frame_start": s.frame_start, "frame_end": s.frame_end} for s in tr.strips],
            })
    return {
        "object": obj.name,
        "type": obj.type,
        "location": list(obj.location),
        "scale": list(obj.scale),
        "bones": bones,
        "nla_tracks": nla,
        "action": ad.action.name if ad and ad.action else None,
    }

def main():
    armatures = [inspect_armature(o) for o in bpy.data.objects if o.type == "ARMATURE"]
    ctrl_candidates = {
        "ik": [], "pole": [], "roll": [], "root": [], "deform_like": [],
    }
    for arm in armatures:
        for b in arm["bones"]:
            for tag in b["classification"]["tags"]:
                ctrl_candidates.setdefault(tag, []).append(f"{arm['object']}:{b['name']}")
            if b["use_deform"] and not b["classification"]["tags"]:
                ctrl_candidates["deform_like"].append(f"{arm['object']}:{b['name']}")
    data = {
        "dcc": "blender",
        "blender_version": bpy.app.version_string,
        "file": bpy.data.filepath,
        "unit_scale": bpy.context.scene.unit_settings.scale_length,
        "fps": bpy.context.scene.render.fps,
        "armatures": armatures,
        "controller_candidates": ctrl_candidates,
        "hints": [
            "DEF-/MCH- 骨由约束驱动，不可直接 key；写回目标应是 FK/IK 控制骨。",
            "检查 foot_ik/foot_roll/toe_ik 是否存在，用于 foot_control 映射。",
            "确认脚部 roll 属性（自定义属性）名称与范围。",
        ],
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[discover_blender_rig] wrote {OUT_PATH}: {sum(len(a['bones']) for a in armatures)} bones, "
          f"{len(armatures)} armature(s)")

if __name__ == "__main__":
    main()
