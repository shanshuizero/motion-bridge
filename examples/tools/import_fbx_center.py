"""import_fbx_center.py — 导入 FBX，把模型居中到原点/地面，保存为 .blend。

用途：解决“FBX 导入后看不到模型”的常见原因——模型离原点很远、或缩放异常。
用法：
  blender -b --factory-startup -P import_fbx_center.py -- <in.fbx> <out.blend>

行为：
  - 导入 FBX；
  - 计算所有 mesh 的世界包围盒；
  - 平移所有顶层对象，使模型水平居中、最低点落在 z=0（Blender Z-up）；
  - 从 Action 推导帧范围并写入 scene；
  - 选中全部 mesh 并保存 .blend（打开后按 Numpad . 即可框选查看）。
"""
import json
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
src, out_blend = argv[0], argv[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src)
scene = bpy.context.scene


def eval_bbox():
    """评估后（含 armature 变形）的全局包围盒。"""
    dg = bpy.context.evaluated_depsgraph_get()
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    found = False
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        if me.vertices:
            mw = ev.matrix_world
            for v in me.vertices:
                p = mw @ v.co
                mn.x, mn.y, mn.z = min(mn.x, p.x), min(mn.y, p.y), min(mn.z, p.z)
                mx.x, mx.y, mx.z = max(mx.x, p.x), max(mx.y, p.y), max(mx.z, p.z)
                found = True
        ev.to_mesh_clear()
    return (mn, mx) if found else (None, None)


# 先确定帧范围并跳到起始帧（有些资产在 frame 1 姿态是错的/离位）
start, end = scene.frame_start, scene.frame_end
if bpy.data.actions:
    fr = [a.frame_range for a in bpy.data.actions]
    start = min(int(r[0]) for r in fr)
    end = max(int(r[1]) for r in fr)
scene.frame_start, scene.frame_end = start, end
scene.frame_set(start)
bpy.context.view_layer.update()

mn0, mx0 = eval_bbox()
roots = [o for o in bpy.data.objects if o.parent is None]
delta = Vector((0.0, 0.0, 0.0))
if mn0 is not None:
    center = (mn0 + mx0) / 2.0
    delta = Vector((-center.x, -center.y, -mn0.z))
    # 用一个偏移父级来移动整个资产：避免顶层对象被动画/驱动覆盖 location
    offset = bpy.data.objects.new("CENTER_OFFSET", None)
    scene.collection.objects.link(offset)
    for r in roots:
        world = r.matrix_world.copy()
        r.parent = offset
        r.matrix_parent_inverse = offset.matrix_world.inverted()
        r.matrix_world = world
    offset.location = delta
    bpy.context.view_layer.update()

mn1, mx1 = eval_bbox()

# 帧范围已在上方确定
scene.frame_set(start)

# 选中所有 mesh，方便打开后直接 Numpad .
bpy.ops.object.select_all(action="DESELECT")
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
for o in meshes:
    o.select_set(True)
if meshes:
    bpy.context.view_layer.objects.active = meshes[0]

bpy.ops.wm.save_as_mainfile(filepath=out_blend)
print("CENTER_REPORT " + json.dumps({
    "src": src, "saved": out_blend,
    "root_objects": [r.name for r in roots],
    "delta_applied": [round(float(v), 3) for v in delta],
    "bbox_before": [round(float(v), 3) for v in (*mn0, *mx0)] if mn0 else None,
    "bbox_after": [round(float(v), 3) for v in (*mn1, *mx1)] if mn1 else None,
    "size_after": [round(float(mx1[i] - mn1[i]), 3) for i in range(3)] if mn1 else None,
    "frame_range": [start, end],
    "meshes": len(meshes),
}, ensure_ascii=False))
