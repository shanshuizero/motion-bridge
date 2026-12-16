"""build_cst_from_metahuman.py — 用 MetaHuman 分析得到的 CST 姿态生成 CST 骨架 FBX + 预览。

用法：
  blender -b --factory-startup -P build_cst_from_metahuman.py -- <analysis.json> <out_dir>
"""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
analysis_path, out_dir = argv[0], Path(argv[1])
out_dir.mkdir(parents=True, exist_ok=True)

ROOT = __file__.replace("\\", "/").split("/examples/tools/")[0]
sys.path.insert(0, ROOT)
from umf.core import load_cst_template  # noqa: E402

data = json.loads(open(analysis_path, encoding="utf-8").read())
tpl = load_cst_template("full", include_markers=True)
children = {j.name: [] for j in tpl.joints}
for j in tpl.joints:
    if j.parent:
        children[j.parent].append(j.name)


def to_blender(p):
    # UMF(x, y, z) -> Blender(x, -z, y)
    return Vector((float(p[0]), -float(p[2]), float(p[1])))


def build_armature(name, pose_positions):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    arm_data = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, arm_data)
    scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.show_in_front = True
    arm.data.display_type = "OCTAHEDRAL"
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = {}
    heads = {j.name: to_blender(pose_positions[j.name]) for j in tpl.joints}
    for j in tpl.joints:
        eb = arm_data.edit_bones.new(j.name)
        eb.head = heads[j.name]
        eb.use_deform = j.role == "deform"
        eb["semantic"] = j.semantic
        eb["side"] = j.side
        eb["tier"] = j.tier
        eb["role"] = j.role
        ebs[j.name] = eb
    for j in tpl.joints:
        eb = ebs[j.name]
        kids = children[j.name]
        if kids:
            eb.tail = heads[kids[0]]
        else:
            d = Vector((0, 0, 0.02))
            if j.semantic in ("head_end",):
                d = Vector((0, 0.05, 0))
            eb.tail = eb.head + d
        if j.parent:
            eb.parent = ebs[j.parent]
        # 连接：head 与父级 tail 重合时连接（用父级首个子骨作为 tail 时通常重合）
        if j.parent and (eb.head - ebs[j.parent].tail).length < 1e-5:
            eb.use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def export(arm, fbx_path, blend_path):
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.export_scene.fbx(
        filepath=str(fbx_path), use_selection=True, object_types={"ARMATURE"},
        apply_unit_scale=True, apply_scale_options="FBX_SCALE_UNITS",
        axis_forward="-Z", axis_up="Y", add_leaf_bones=False,
        primary_bone_axis="Y", secondary_bone_axis="X", bake_anim=False,
        use_armature_deform_only=False, use_custom_props=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))


# T-pose
arm_t = build_armature("CST_metahuman_tpose", data["cst"]["t_pose"])
export(arm_t, out_dir / "CST_metahuman_tpose.fbx", out_dir / "CST_metahuman_tpose.blend")
print("EXPORTED", out_dir / "CST_metahuman_tpose.fbx")

# A-pose
arm_a = build_armature("CST_metahuman_apose", data["cst"]["a_pose"])
export(arm_a, out_dir / "CST_metahuman_apose.fbx", out_dir / "CST_metahuman_apose.blend")
print("EXPORTED", out_dir / "CST_metahuman_apose.fbx")

# 预览：T-pose 骨架（球+杆）
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
tpl2 = load_cst_template("full", include_markers=True)
positions = {j.name: to_blender(data["cst"]["t_pose"][j.name]) for j in tpl2.joints}
children2 = {j.name: [] for j in tpl2.joints}
for j in tpl2.joints:
    if j.parent:
        children2[j.parent].append(j.name)
for j in tpl2.joints:
    if j.parent:
        a, b = positions[j.parent], positions[j.name]
        if (b - a).length > 1e-6:
            bpy.ops.mesh.primitive_cylinder_add(radius=0.006, depth=(b - a).length, location=(a + b) / 2)
            o = bpy.context.object
            o.rotation_mode = "QUATERNION"
            o.rotation_quaternion = (b - a).to_track_quat("Z", "Y")
    if j.role in ("deform", "tip", "root"):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.018 if j.role == "deform" else 0.012, location=positions[j.name])
pts = [positions[j.name] for j in tpl2.joints]
mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
center = (mn + mx) / 2
size = max((mx - mn).x, (mx - mn).y, (mx - mn).z)
for name, off in (("front", (center.x, center.y - size * 2.0, center.z)),
                  ("side", (center.x + size * 2.0, center.y, center.z))):
    cd = bpy.data.cameras.new("C" + name)
    cam = bpy.data.objects.new("C" + name, cd)
    scene.collection.objects.link(cam)
    cam.location = off
    cam.rotation_euler = (center - Vector(off)).to_track_quat("-Z", "Y").to_euler()
    cd.lens = 55
    scene.camera = cam
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.show_cavity = True
    scene.render.resolution_x = 640
    scene.render.resolution_y = 900
    scene.render.filepath = str(out_dir / f"CST_metahuman_tpose_{name}.png")
    bpy.ops.render.render(write_still=True)
    print("RENDERED", name)
