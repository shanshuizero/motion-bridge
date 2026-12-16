"""verify_cst_fbx.py — 回导 CST FBX，校验骨骼数/层级/位置与 JSON 清单一致。

用法：
  blender -b --factory-startup -P verify_cst_fbx.py -- <fbx> <json>
"""
import json
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
fbx, jpath = argv[0], argv[1]
spec = json.loads(open(jpath, encoding="utf-8").read())

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=fbx)
arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
assert arms, "no armature imported"
arm = arms[0]
bones = arm.data.bones
names = [b.name for b in bones]


def has(n, keys):
    return any(k in n for k in keys)


groups = {
    "fingers": [n for n in names if has(n, ("Thumb", "Index", "Middle", "Ring", "Pinky"))],
    "eyes": [n for n in names if n.startswith("Eye")],
    "jaw": [n for n in names if n == "Jaw"],
    "feet": [n for n in names if has(n, ("Foot_", "Ball_", "Toe_", "Heel_"))],
    "spine": [n for n in names if has(n, ("Hips", "Spine", "Neck", "Head"))],
}

mn = Vector((1e9, 1e9, 1e9))
mx = Vector((-1e9, -1e9, -1e9))
hmn, hmx = 1e9, -1e9
top = []
for b in bones:
    for v in (b.head_local, b.tail_local):
        for i in range(3):
            mn[i] = min(mn[i], v[i])
            mx[i] = max(mx[i], v[i])
    hmn = min(hmn, b.head_local.z)
    hmx = max(hmx, b.head_local.z)
    top.append((round(float(b.tail_local.z), 4), b.name))
top.sort(reverse=True)

# 与 JSON（UMF Y-up）比对：blender = (x, -z, y)
err = 0.0
missing = []
for j in spec["joints"]:
    b = bones.get(j["name"])
    if b is None:
        missing.append(j["name"])
        continue
    expect = Vector((j["world"][0], -j["world"][2], j["world"][1]))
    err = max(err, (b.head_local - expect).length)

samples = {}
for n in ("motion_root", "Hips", "Spine3", "Neck", "Head", "Eye_L", "Jaw",
          "Hand_L", "Thumb1_L", "Index1_L", "Pinky3_R", "Thigh_L", "Foot_L", "Toe_L", "Heel_L"):
    b = bones.get(n)
    if b:
        samples[n] = {
            "parent": b.parent.name if b.parent else None,
            "head": [round(float(v), 4) for v in b.head_local],
            "tail": [round(float(v), 4) for v in b.tail_local],
        }

report = {
    "imported_armature": arm.name,
    "bone_count": len(bones),
    "expected_count": spec["joint_count"],
    "counts": {k: len(v) for k, v in groups.items()},
    "bbox_min": [round(float(v), 4) for v in mn],
    "bbox_max": [round(float(v), 4) for v in mx],
    "height_m": round(float(mx.z - mn.z), 4),
    "joint_height_m": round(float(hmx - hmn), 4),
    "top_tails": top[:3],
    "max_head_error_m": round(float(err), 6),
    "missing": missing,
    "samples": samples,
    "armature_matrix": [[round(float(v), 3) for v in row] for row in arm.matrix_world],
}
print("VERIFY_CST " + json.dumps(report, ensure_ascii=False))
