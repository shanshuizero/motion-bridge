"""verify_rig.py — 验证 Rigify 绑定：权重覆盖、DEF 骨与关节误差、姿态测试渲染。

用法：
  blender -b work/reference_rigify_rigged.blend -P verify_rig.py -- <joints.json> <out_dir>
"""
import bpy
import json
import os
import sys

import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
jpath = argv[0] if len(argv) > 0 else "skeleton_joints.json"
outdir = argv[1] if len(argv) > 1 else "."
os.makedirs(outdir, exist_ok=True)

BODY = "BodyMale_170"
RIG = "rig"

with open(jpath, encoding="utf-8") as f:
    J = {k: Vector(v) for k, v in json.load(f)["joints"].items()}

body = bpy.data.objects[BODY]
rig = bpy.data.objects.get(RIG)
report = {}

# 1) 权重覆盖
mesh = body.data
zero = low = 0
for v in mesh.vertices:
    s = sum(g.weight for g in v.groups)
    if s < 1e-6:
        zero += 1
    elif s < 0.5:
        low += 1
report["vertices"] = len(mesh.vertices)
report["zero_weight_vertices"] = zero
report["low_weight_vertices"] = low
report["vertex_groups"] = len(body.vertex_groups)
report["modifiers"] = [m.type for m in body.modifiers]
report["rig_bones"] = len(rig.data.bones) if rig else 0

# 2) DEF 骨与解算关节的位置误差（DEF 骨 head 应在关节处）
checks = {
    "DEF-spine": "hips",
    "DEF-thigh.L": "hip.L",
    "DEF-thigh.R": "hip.R",
    "DEF-shin.L": "knee.L",
    "DEF-shin.R": "knee.R",
    "DEF-foot.L": "ankle.L",
    "DEF-foot.R": "ankle.R",
    "DEF-toe.L": "ball.L",
    "DEF-toe.R": "ball.R",
    "DEF-upper_arm.L": "shoulder.L",
    "DEF-forearm.L": "elbow.L",
    "DEF-hand.L": "wrist.L",
    "DEF-upper_arm.R": "shoulder.R",
    "DEF-forearm.R": "elbow.R",
    "DEF-hand.R": "wrist.R",
}
errs = {}
for bone_name, key in checks.items():
    b = rig.data.bones.get(bone_name) if rig else None
    if b is None:
        errs[bone_name] = None
        continue
    errs[bone_name] = round((b.head_local - J[key]).length, 5)
report["def_head_errors_m"] = errs
vals = [v for v in errs.values() if v is not None]
report["def_max_error_m"] = max(vals) if vals else None

# 3) 姿态测试：旋转 torso 控制，渲染检查蒙皮是否跟随
bpy.ops.object.select_all(action="DESELECT")
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="POSE")
torso = rig.pose.bones.get("torso") or rig.pose.bones.get("hips")
if torso:
    torso.rotation_mode = "XYZ"
    torso.rotation_euler = (0.10, 0.0, 0.35)  # 前倾 + 侧转
    report["posed_bone"] = torso.name
bpy.ops.object.mode_set(mode="OBJECT")
bpy.context.view_layer.update()

# 4) 渲染
sc = bpy.context.scene
cam_data = bpy.data.cameras.new("VerifyCam")
cam = bpy.data.objects.new("VerifyCam", cam_data)
sc.collection.objects.link(cam)
cam.location = (2.6, -3.6, 1.35)
target = Vector((0.0, 0.0, 0.95))
cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
cam_data.lens = 55
sc.camera = cam
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"
sc.display.shading.show_cavity = True
sc.display.shading.show_shadows = True
sc.render.resolution_x = 700
sc.render.resolution_y = 900
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
out_png = os.path.join(outdir, "verify_rig_posed.png")
sc.render.filepath = out_png
bpy.ops.render.render(write_still=True)
report["render"] = out_png

print("VERIFY_REPORT " + json.dumps(report, ensure_ascii=False))
