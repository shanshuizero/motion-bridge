"""export_for_maya.py — 导出给 Maya 的 FBX：静态网格 + CST 参考骨架。

用法：
  blender -b work/reference_rigify_rigged.blend -P export_for_maya.py -- \
      work/skeleton_joints.json work/export

要点：
  - 网格导出前移除 ARMATURE 修改器（Rigify 绑定不跨 DCC，Maya 侧重新蒙皮）；
  - Multires 降到 level 1（保留轮廓、控制体积）；
  - 同时生成一套按 CST 语义命名的参考骨架（mGear guide 点吸附用）；
  - FBX：Y-up、Forward -Z、米制、无动画、无叶子骨。
"""
import bpy
import json
import os
import sys

from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
jpath = argv[0] if len(argv) > 0 else "skeleton_joints.json"
outdir = argv[1] if len(argv) > 1 else "export"
os.makedirs(outdir, exist_ok=True)

BODY = "BodyMale_170"
RIG = "rig"
REF_NAME = "CST_reference"

with open(jpath, encoding="utf-8") as f:
    J = {k: Vector(v) for k, v in json.load(f)["joints"].items()}

body = bpy.data.objects[BODY]
rig = bpy.data.objects.get(RIG)

# --- 1) 复位姿态 ---
if rig:
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()
    bpy.ops.object.mode_set(mode="OBJECT")

# --- 2) 构建 CST 参考骨架 ---
PARENTS = {
    "motion_root": None,
    "hips": "motion_root",
    "spine1": "hips",
    "spine2": "spine1",
    "spine3": "spine2",
    "neck_base": "spine3",
    "neck_mid": "neck_base",
    "head_base": "neck_mid",
    "head_top": "head_base",
}
for s in ("L", "R"):
    PARENTS[f"shoulder_head.{s}"] = "spine3"
    PARENTS[f"shoulder.{s}"] = f"shoulder_head.{s}"
    PARENTS[f"elbow.{s}"] = f"shoulder.{s}"
    PARENTS[f"wrist.{s}"] = f"elbow.{s}"
    PARENTS[f"hand_tail.{s}"] = f"wrist.{s}"
    PARENTS[f"hip.{s}"] = "hips"
    PARENTS[f"knee.{s}"] = f"hip.{s}"
    PARENTS[f"ankle.{s}"] = f"knee.{s}"
    PARENTS[f"ball.{s}"] = f"ankle.{s}"
    PARENTS[f"toe_tip.{s}"] = f"ball.{s}"
    PARENTS[f"heel.{s}"] = f"ankle.{s}"

arm_data = bpy.data.armatures.new(REF_NAME)
ref = bpy.data.objects.new(REF_NAME, arm_data)
bpy.context.scene.collection.objects.link(ref)
ref.show_in_front = True
bpy.context.view_layer.objects.active = ref
bpy.ops.object.mode_set(mode="EDIT")

J["motion_root"] = Vector((0.0, 0.0, 0.0))
spine2 = ["hips", "spine1", "spine2", "spine3", "neck_base", "neck_mid", "head_base", "head_top"]
for name, parent in PARENTS.items():
    eb = arm_data.edit_bones.new(name)
    eb.head = J[name]
    eb.tail = J[parent] if parent else J["hips"]
    if parent:
        eb.parent = arm_data.edit_bones[parent]

# 参考骨要"有长度"：父级 tail 指向子关节，末端骨 tail 沿原方向延长
for name, parent in PARENTS.items():
    eb = arm_data.edit_bones[name]
    if (eb.tail - eb.head).length < 1e-4:
        eb.tail = eb.head + Vector((0.0, 0.0, 0.03))
# 与 metarig 一致：位置相接但不强制连接（除链内）
for name in ("spine1", "spine2", "spine3", "neck_mid", "head_base", "head_top"):
    eb = arm_data.edit_bones[name]
    if eb.parent and (eb.head - eb.parent.tail).length < 1e-5:
        eb.use_connect = True
for s in ("L", "R"):
    for name in (f"elbow.{s}", f"wrist.{s}", f"hand_tail.{s}",
                 f"knee.{s}", f"ankle.{s}", f"ball.{s}", f"toe_tip.{s}"):
        eb = arm_data.edit_bones[name]
        if eb.parent and (eb.head - eb.parent.tail).length < 1e-5:
            eb.use_connect = True
bpy.ops.object.mode_set(mode="OBJECT")

# --- 3) 网格：降 multires、移除 armature 修改器（仅内存操作，不回存） ---
for m in body.modifiers:
    if m.type == "MULTIRES":
        m.levels = 1
        m.render_levels = 1
    elif m.type == "ARMATURE":
        body.modifiers.remove(m)
body.vertex_groups.clear()

# --- 4) 导出 FBX（网格 + 参考骨架） ---
fbx = os.path.join(outdir, "reference_body_male_170_with_cst.fbx")
bpy.ops.object.select_all(action="DESELECT")
body.select_set(True)
ref.select_set(True)
bpy.context.view_layer.objects.active = ref
bpy.ops.export_scene.fbx(
    filepath=fbx,
    use_selection=True,
    object_types={"ARMATURE", "MESH"},
    apply_unit_scale=True,
    apply_scale_options="FBX_SCALE_UNITS",
    axis_forward="-Z",
    axis_up="Y",
    bake_space_transform=False,
    add_leaf_bones=False,
    primary_bone_axis="Y",
    secondary_bone_axis="X",
    bake_anim=False,
    use_armature_deform_only=False,
    use_mesh_modifiers=True,
    use_custom_props=True,
)

report = {
    "fbx": fbx,
    "mesh": BODY,
    "mesh_vertices_base": len(body.data.vertices),
    "reference_armature": REF_NAME,
    "reference_bones": len(ref.data.bones),
    "joints": {k: [round(v, 4) for v in val] for k, val in J.items() if k != "motion_root"},
    "note": "参考骨架用于在 Maya 中对齐 mGear guide；网格为静态（无蒙皮），Maya 侧重新绑定",
}
with open(os.path.join(outdir, "export_report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("EXPORT_REPORT " + json.dumps({k: report[k] for k in ("fbx", "reference_bones", "mesh_vertices_base")}, ensure_ascii=False))
