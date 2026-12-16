"""build_cst_fbx.py — 从 CST 模板生成完整骨架（默认 full 级：63 关节）并导出 FBX。

用法：
  blender -b --factory-startup -P build_cst_fbx.py -- <out_dir> [tier]

输出：
  <out_dir>/CST_full_63.blend         骨架文件（可编辑）
  <out_dir>/CST_full_63.fbx           FBX 骨架（Y-up、米、无动画、无叶子骨）
  <out_dir>/CST_full_63.json          关节清单（名字/父子/世界坐标/语义/tier）
  <out_dir>/CST_full_63_preview.png   骨架可视化预览

说明：
  - head = 关节 bind 世界位置；tail = 子关节位置（末端骨按方向延长一小段）；
  - motion_root / 标记点不参与蒙皮（use_deform=False）；
  - 骨骼 custom properties 写入 semantic/side/tier/role，导出 FBX 时随自定义属性携带。
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]   # motion-bridge
sys.path.insert(0, str(ROOT))
from umf.core import load_cst_template  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out_dir = Path(argv[0]) if argv else Path("cst_export")
tier = argv[1] if len(argv) > 1 else "full"
out_dir.mkdir(parents=True, exist_ok=True)

skel = load_cst_template(tier, include_markers=True)
worlds, pos = skel.fk()
N = len(skel.joints)
name_to_i = {j.name: i for i, j in enumerate(skel.joints)}


def to_blender(p):
    """UMF(Y-up) -> Blender(Z-up)： (x, y, z)_umf -> (x, -z, y)_blender"""
    return Vector((float(p[0]), -float(p[2]), float(p[1])))


pos_b = {j.name: to_blender(pos[name_to_i[j.name]]) for j in skel.joints}
children = {j.name: [] for j in skel.joints}
for j in skel.joints:
    if j.parent:
        children[j.parent].append(j.name)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1.0
scene.render.fps = 30

arm_data = bpy.data.armatures.new("CST_full")
arm = bpy.data.objects.new("CST_full", arm_data)
scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
arm.show_in_front = True
arm.data.display_type = "OCTAHEDRAL"

bpy.ops.object.mode_set(mode="EDIT")
ebs = {}
for j in skel.joints:
    eb = arm_data.edit_bones.new(j.name)
    ebs[j.name] = eb
    eb.head = pos_b[j.name]
    eb.use_deform = not (j.role in ("root", "tip") or j.name.startswith("Eye")
                         or j.name == "Jaw") or j.role == "deform"
    # 标记点/根不参与蒙皮；眼、颌保留 deform
    if j.role in ("root", "tip"):
        eb.use_deform = False
    eb["semantic"] = j.semantic
    eb["side"] = j.side
    eb["tier"] = j.tier
    eb["role"] = j.role

for j in skel.joints:
    eb = ebs[j.name]
    kids = children[j.name]
    if kids:
        eb.tail = pos_b[kids[0]]
    else:
        d = to_blender(j.rest_t)
        if d.length < 1e-6:
            d = Vector((0.0, 0.02, 0.0))
        d = d.normalized()
        length = 0.02
        if j.semantic == "head_end":
            length = 0.05
        elif j.semantic == "hand_end":
            length = 0.02
        elif j.semantic in ("toe_end", "heel", "jaw"):
            length = 0.025
        elif j.semantic == "eye":
            length = 0.015
        eb.tail = eb.head + d * length
    if j.parent:
        eb.parent = ebs[j.parent]

# 连接：head 与父级 tail 重合时连接（保持链式结构）
for j in skel.joints:
    if j.parent:
        eb = ebs[j.name]
        if (eb.head - ebs[j.parent].tail).length < 1e-5:
            eb.use_connect = True

# 统一 roll，便于后续消费
bpy.ops.armature.select_all(action="SELECT")
try:
    bpy.ops.armature.calculate_roll(type="GLOBAL_POS_Z")
except Exception as exc:  # noqa: BLE001
    print("ROLL_WARN", exc)

bpy.ops.object.mode_set(mode="OBJECT")

blend_path = out_dir / f"CST_{tier}.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

fbx_path = out_dir / f"CST_{tier}.fbx"
bpy.ops.object.select_all(action="DESELECT")
arm.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.fbx(
    filepath=str(fbx_path),
    use_selection=True,
    object_types={"ARMATURE"},
    apply_unit_scale=True,
    apply_scale_options="FBX_SCALE_UNITS",
    axis_forward="-Z",
    axis_up="Y",
    add_leaf_bones=False,
    primary_bone_axis="Y",
    secondary_bone_axis="X",
    bake_anim=False,
    use_armature_deform_only=False,
    use_custom_props=True,
)

# 关节清单
joints = []
for j in skel.joints:
    i = name_to_i[j.name]
    joints.append({
        "name": j.name, "parent": j.parent, "semantic": j.semantic, "side": j.side,
        "role": j.role, "tier": j.tier, "skinning": j.skinning,
        "rest_t": [round(float(v), 6) for v in j.rest_t],
        "rest_q": [round(float(v), 6) for v in j.rest_q],
        "world": [round(float(v), 6) for v in pos[i]],
    })
report = {
    "template_id": skel.template_id, "tier": tier, "joint_count": N,
    "counts": {
        "deform": sum(1 for j in skel.joints if j.role == "deform"),
        "tip": sum(1 for j in skel.joints if j.role == "tip"),
        "root": sum(1 for j in skel.joints if j.role == "root"),
    },
    "bones": {
        "root": [j.name for j in skel.joints if j.role == "root"],
        "deform": [j.name for j in skel.joints if j.role == "deform"],
        "markers": [j.name for j in skel.joints if j.role == "tip"],
    },
    "files": {"blend": str(blend_path), "fbx": str(fbx_path)},
    "joints": joints,
}
(out_dir / f"CST_{tier}.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------------------------------------------------------------------------
# 可视化预览（用球+杆拼一个骨架示意；不影响已保存的 blend/fbx）
# ---------------------------------------------------------------------------
def add_sphere(p, r=0.010):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=r, location=p)


def add_rod(a, b, r=0.0035):
    a, b = Vector(a), Vector(b)
    d = b - a
    if d.length < 1e-6:
        return
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=d.length,
                                        location=(a + b) / 2)
    obj = bpy.context.object
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = d.to_track_quat("Z", "Y")


for j in skel.joints:
    p = pos_b[j.name]
    add_sphere(p, 0.011 if j.role == "deform" else 0.007)
for j in skel.joints:
    if j.parent:
        add_rod(pos_b[j.parent], pos_b[j.name])

cam_data = bpy.data.cameras.new("Cam")
cam = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam)
cam.location = (2.2, -2.9, 1.35)
target = Vector((0.0, 0.0, 0.90))
cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
cam_data.lens = 55
scene.camera = cam
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.show_cavity = True
scene.display.shading.show_shadows = True
scene.render.resolution_x = 760
scene.render.resolution_y = 1000
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(out_dir / f"CST_{tier}_preview.png")
bpy.ops.render.render(write_still=True)

print("CST_FBX_REPORT " + json.dumps({
    "fbx": str(fbx_path), "blend": str(blend_path),
    "joints": N, "counts": report["counts"],
    "markers": report["bones"]["markers"],
}, ensure_ascii=False))
