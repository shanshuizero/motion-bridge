"""export_fbx_for_maya.py — 从 Blender 导出给 Maya 的参考 FBX（网格 + 骨架）。

用法：
    blender -b reference_rigify.blend -P export_fbx_for_maya.py -- out_dir

约束：
  - 只导出选中的 Armature + Mesh（在文件里先选好，或用 --objects 列表）；
  - Y-up、Forward -Z、单位米（FBX Units Scale）；
  - 不导出动画、不加叶子骨、不烘焙空间变换（让 Maya 按单位/轴解释）。
导出后会写 out_dir/export_settings.json 供溯源。
"""
import bpy
import json
import os
import sys

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out_dir = argv[0] if argv else bpy.path.abspath("//")
os.makedirs(out_dir, exist_ok=True)
fbx_path = os.path.join(out_dir, "reference_rigify_for_maya.fbx")
settings_path = os.path.join(out_dir, "export_settings.json")

# 选择要导出的对象：所有 Armature + 其关联的 Mesh
bpy.ops.object.select_all(action="DESELECT")
selected = []
for arm in [o for o in bpy.data.objects if o.type == "ARMATURE"]:
    arm.select_set(True)
    selected.append(arm.name)
    for child in arm.children:
        if child.type == "MESH":
            child.select_set(True)
            selected.append(child.name)
if not selected:
    raise RuntimeError("没有找到 Armature（先建 Rigify 绑定）")

# 统一：应用缩放/旋转，确保导出 1:1
for name in selected:
    obj = bpy.data.objects[name]
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

settings = dict(
    filepath=fbx_path,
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
    use_anim=False,
    use_mesh_modifiers=True,
    use_custom_props=True,
)
bpy.ops.export_scene.fbx(**settings)

report = {
    "blender_version": bpy.app.version_string,
    "exported_objects": selected,
    "fbx_path": fbx_path,
    "settings": {k: (list(v) if isinstance(v, set) else v) for k, v in settings.items()},
    "next_steps": [
        "Maya: Windows > Settings/Preferences > Preferences > Settings > Working Units, Linear = cm",
        "Maya: File > Import 导入 FBX；量身高应为 170 cm",
        "Maya: 检查角色朝向（+Z 前）与脚底 Y=0",
        "Maya: 用 mGear Shifter Biped Template 建 guide，并用点吸附对齐到本 FBX 的关节",
    ],
}
with open(settings_path, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print(f"[export_fbx_for_maya] {fbx_path}\n[export_fbx_for_maya] {settings_path}")
