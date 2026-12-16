"""inspect_fbx.py — 检查 FBX 导入结果（对象/网格/隐藏/缩放/包围盒/材质）。

用法：
  blender -b --factory-startup -P inspect_fbx.py -- <file.fbx> [report.json]
"""
import json
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
path = argv[0]
out_json = argv[1] if len(argv) > 1 else None

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=path)
scene = bpy.context.scene

rows = []
for o in bpy.data.objects:
    info = {
        "name": o.name, "type": o.type,
        "hide_viewport": bool(o.hide_viewport),
        "hide_get": bool(o.hide_get()),
        "hide_render": bool(o.hide_render),
        "scale": [round(float(v), 4) for v in o.scale],
        "loc": [round(float(v), 3) for v in o.location],
        "dims": [round(float(v), 4) for v in o.dimensions],
        "parent": o.parent.name if o.parent else None,
        "collections": [c.name for c in o.users_collection],
    }
    if o.type == "MESH":
        info["verts"] = len(o.data.vertices)
        info["polys"] = len(o.data.polygons)
        info["materials"] = [m.name if m else None for m in o.data.materials]
        info["modifiers"] = [m.type for m in o.modifiers]
        if o.data.vertices:
            pts = [o.matrix_world @ v.co for v in o.data.vertices]
            info["bbox_min"] = [round(float(min(p[i] for p in pts)), 3) for i in range(3)]
            info["bbox_max"] = [round(float(max(p[i] for p in pts)), 3) for i in range(3)]
    rows.append(info)

report = {
    "file": path,
    "object_count": len(bpy.data.objects),
    "mesh_count": sum(1 for o in bpy.data.objects if o.type == "MESH"),
    "armature_count": sum(1 for o in bpy.data.objects if o.type == "ARMATURE"),
    "empty_count": sum(1 for o in bpy.data.objects if o.type == "EMPTY"),
    "total_mesh_vertices": sum(len(o.data.vertices) for o in bpy.data.objects if o.type == "MESH"),
    "collections": [c.name for c in bpy.data.collections],
    "units": {"system": scene.unit_settings.system,
              "scale_length": scene.unit_settings.scale_length},
    "objects": rows,
}

# 全局包围盒 + 顶层对象
mesh_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.data.vertices]
if mesh_objs:
    pts = []
    for o in mesh_objs:
        pts.extend(o.matrix_world @ v.co for v in o.data.vertices)
    mn = [min(p[i] for p in pts) for i in range(3)]
    mx = [max(p[i] for p in pts) for i in range(3)]
    report["global_bbox_min"] = [round(float(v), 3) for v in mn]
    report["global_bbox_max"] = [round(float(v), 3) for v in mx]
    report["global_size"] = [round(float(mx[i] - mn[i]), 3) for i in range(3)]
report["top_level"] = [
    {"name": o.name, "type": o.type,
     "loc": [round(float(v), 3) for v in o.location],
     "scale": [round(float(v), 4) for v in o.scale]}
    for o in bpy.data.objects if o.parent is None
]
report["frame_range"] = [scene.frame_start, scene.frame_end]
print("INSPECT_SUMMARY " + json.dumps({
    "objects": report["object_count"], "meshes": report["mesh_count"],
    "armatures": report["armature_count"], "verts": report["total_mesh_vertices"],
    "global_bbox_min": report.get("global_bbox_min"),
    "global_bbox_max": report.get("global_bbox_max"),
    "global_size": report.get("global_size"),
    "top_level": report["top_level"],
    "frame_range": report["frame_range"],
}, ensure_ascii=False))
if out_json:
    open(out_json, "w", encoding="utf-8").write(json.dumps(report, ensure_ascii=False, indent=2))
print("INSPECT_FBX " + json.dumps(report, ensure_ascii=False))
