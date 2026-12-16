"""rig_control_inventory.py — 枚举 Rigify 生成绑定的控制骨/属性，供 RigProfile 回填。

用法：
  blender -b work/reference_rigify_rigged.blend -P rig_control_inventory.py -- <out.json>

分类规则：
  DEF-*  DEFORM（蒙皮）
  ORG-*  原始骨（约束中间层）
  MCH-*  机制骨（不可 key）
  其他   控制骨（可 key，写层目标）
"""
import bpy
import json
import sys

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = argv[0] if argv else "rig_control_inventory.json"

RIG = "rig"
PREFIXES = ("DEF-", "ORG-", "MCH-", "VIS-")

rig = bpy.data.objects.get(RIG)
if rig is None:
    raise RuntimeError(f"找不到绑定: {RIG}")


def bone_kind(name):
    for p in PREFIXES:
        if name.startswith(p):
            return p[:-1]
    return "CTRL"


bones = []
for b in rig.data.bones:
    pb = rig.pose.bones.get(b.name)
    kind = bone_kind(b.name)
    props = {}
    if pb is not None:
        for k in pb.keys():
            if k in ("_RNA_UI",):
                continue
            try:
                v = pb[k]
                if isinstance(v, (int, float, str, bool)):
                    props[k] = v
            except Exception:  # noqa: BLE001
                pass
    bones.append({
        "name": b.name,
        "kind": kind,
        "parent": b.parent.name if b.parent else None,
        "head": [round(v, 4) for v in b.head_local],
        "tail": [round(v, 4) for v in b.tail_local],
        "use_deform": b.use_deform,
        "custom_props": props,
    })

ctrls = [b["name"] for b in bones if b["kind"] == "CTRL"]
foot_ctrls = [n for n in ctrls if any(k in n.lower() for k in ("foot", "toe", "heel", "roll"))]
ikfk = {b["name"]: b["custom_props"] for b in bones if b["custom_props"]}
ik_controls = [n for n in ctrls if n.endswith("_ik") or "ik" in n.lower()]

report = {
    "rig": RIG,
    "bone_count": len(bones),
    "counts": {k: sum(1 for b in bones if b["kind"] == k) for k in ("DEF", "ORG", "MCH", "VIS", "CTRL")},
    "controls": ctrls,
    "foot_controls": foot_ctrls,
    "ik_controls": ik_controls,
    "controls_with_props": ikfk,
    "all_bones": bones,
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print("INV_COUNTS " + json.dumps(report["counts"]))
print("INV_CTRLS " + json.dumps(ctrls, ensure_ascii=False))
print("INV_FOOT " + json.dumps(foot_ctrls, ensure_ascii=False))
print("INV_PROPS " + json.dumps(list(ikfk.keys()), ensure_ascii=False))
print("INV_SAVED " + OUT)
