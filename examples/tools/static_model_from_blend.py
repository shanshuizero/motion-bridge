"""static_model_from_blend.py — 把带坏绑定的 FBX 场景烘成纯静态模型 .blend。

用途：模型显示正常但骨架在几十米外、Home 查看时视角被拉远。
行为：
  - 打开输入 .blend；
  - 跳到一个动画帧（默认 2）；
  - 对每个 mesh 应用 Armature 修改器（烘焙当前姿态）；
  - 删除 armature 与空物体，网格保持世界位置（清父级 keep transform）；
  - 保存输出 .blend。

用法：
  blender -b <in.blend> -P static_model_from_blend.py -- <out.blend> [frame]
"""
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out_blend = argv[0]
frame = int(argv[1]) if len(argv) > 1 else 2

scene = bpy.context.scene
scene.frame_set(frame)
bpy.context.view_layer.update()

meshes = [o for o in bpy.data.objects if o.type == "MESH"]

# 1) 应用 Armature 修改器（烘焙当前帧姿态）
for o in meshes:
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    for m in list(o.modifiers):
        if m.type == "ARMATURE":
            try:
                bpy.ops.object.modifier_apply(modifier=m.name)
            except Exception as exc:  # noqa: BLE001
                print("APPLY_WARN", o.name, m.name, repr(exc))

# 2) 网格清父级并保持世界位置
for o in meshes:
    world = o.matrix_world.copy()
    o.parent = None
    o.matrix_world = world

# 3) 删除 armature / empty / 其他非网格
for o in list(bpy.data.objects):
    if o.type != "MESH":
        bpy.data.objects.remove(o, do_unlink=True)

# 4) 清掉 mesh 上的动画数据，避免打开时又被带动
for o in meshes:
    if o.animation_data:
        o.animation_data_clear()

bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
if meshes:
    bpy.context.view_layer.objects.active = meshes[0]

bpy.ops.wm.save_as_mainfile(filepath=out_blend)
print("STATIC_MODEL_SAVED", out_blend, "meshes", len(meshes))
