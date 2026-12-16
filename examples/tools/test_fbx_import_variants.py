"""test_fbx_import_variants.py — 对比 FBX 导入参数对“骨骼与网格是否对齐”的影响。

用法：
  blender -b --factory-startup -P test_fbx_import_variants.py -- <file.fbx>
"""
import json
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
fbx = argv[0]


def bbox(points):
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    for p in points:
        for i in range(3):
            mn[i] = min(mn[i], p[i])
            mx[i] = max(mx[i], p[i])
    return mn, mx, mx - mn


def measure(label, **kwargs):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=fbx, **kwargs)
    sc = bpy.context.scene
    sc.frame_set(2)
    bpy.context.view_layer.update()
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        if me.vertices:
            pts.extend((ev.matrix_world @ v.co) for v in me.vertices)
        ev.to_mesh_clear()
    m_mn, m_mx, m_size = bbox(pts) if pts else (None, None, None)
    ainfo = []
    for a in arms:
        hp = [a.matrix_world @ pb.head for pb in a.pose.bones]
        b_mn, b_mx, b_size = bbox(hp) if hp else (None, None, None)
        ainfo.append({
            "name": a.name, "bones": len(a.data.bones),
            "arm_loc": [round(float(v), 3) for v in a.matrix_world.translation],
            "arm_scale": [round(float(v), 5) for v in a.matrix_world.to_scale()],
            "bone_bbox_min": [round(float(v), 3) for v in b_mn] if b_mn else None,
            "bone_bbox_max": [round(float(v), 3) for v in b_mx] if b_mx else None,
            "bone_size": [round(float(v), 3) for v in b_size] if b_size else None,
        })
    center_mesh = (m_mn + m_mx) / 2 if m_mn else None
    center_bone = None
    if ainfo and ainfo[0]["bone_size"]:
        center_bone = Vector(ainfo[0]["bone_bbox_min"]) + Vector(ainfo[0]["bone_size"]) / 2
    dist = round(float((center_mesh - center_bone).length), 3) if center_mesh and center_bone else None
    print("VARIANT " + json.dumps({
        "label": label, "kwargs": kwargs,
        "mesh_center": [round(float(v), 3) for v in center_mesh] if center_mesh else None,
        "mesh_size": [round(float(v), 3) for v in m_size] if m_size else None,
        "bone_center": [round(float(v), 3) for v in center_bone] if center_bone else None,
        "center_distance": dist,
        "armatures": ainfo,
    }, ensure_ascii=False))


for label, kw in [
    ("default", {}),
    ("bake_space_transform", {"bake_space_transform": True}),
    ("global_scale_100", {"global_scale": 100.0}),
    ("bake+gs100", {"bake_space_transform": True, "global_scale": 100.0}),
]:
    try:
        measure(label, **kw)
    except Exception as exc:  # noqa: BLE001
        print("VARIANT_ERROR " + label + " " + repr(exc))
