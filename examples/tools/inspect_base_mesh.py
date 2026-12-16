"""inspect_base_mesh.py — 检查 Human Base Meshes 资产包（Blender）。

用法：
    blender -b "path/human_base_meshes_bundle.blend" -P inspect_base_mesh.py -- report.json

输出：每个网格对象的名字、顶点数、尺寸、世界包围盒、修改器、材质、顶点组、shape keys，
以及“归一化建议”（缩放到 1.70m、脚底归零、原点归位、朝向判断）。
"""
import bpy
import json
import sys
from mathutils import Vector

OUT = "inspect_report.json"
if "--" in sys.argv:
    args = sys.argv[sys.argv.index("--") + 1:]
    if args:
        OUT = args[0]

TARGET_HEIGHT = 1.70


def world_bbox(obj):
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return [list(mn), list(mx)]


def inspect(obj):
    bbox = world_bbox(obj)
    size = [bbox[1][i] - bbox[0][i] for i in range(3)]
    dims = list(obj.dimensions)
    height = max(size)  # 人形取最大轴向为身高（Z-up 时通常是 Z）
    if bpy.context.scene.unit_settings.system != "NONE":
        pass
    rec = {
        "name": obj.name,
        "type": obj.type,
        "vertex_count": len(obj.data.vertices) if obj.type == "MESH" else None,
        "poly_count": len(obj.data.polygons) if obj.type == "MESH" else None,
        "location": list(obj.location),
        "rotation_euler": list(obj.rotation_euler),
        "scale": list(obj.scale),
        "dimensions": dims,
        "world_bbox_min": bbox[0],
        "world_bbox_max": bbox[1],
        "world_size": size,
        "estimated_height_m": height,
        "modifiers": [{"type": m.type, "name": m.name,
                       "levels": getattr(m, "levels", None),
                       "render_levels": getattr(m, "render_levels", None)}
                      for m in obj.modifiers],
        "materials": [ms.material.name for ms in obj.material_slots if ms.material],
        "vertex_groups": [g.name for g in obj.vertex_groups],
        "shape_keys": [k.name for k in obj.data.shape_keys.key_blocks] if obj.type == "MESH" and obj.data.shape_keys else [],
        "parent": obj.parent.name if obj.parent else None,
        "collections": [c.name for c in obj.users_collection],
    }
    if obj.type == "MESH":
        rec["normalization"] = {
            "height_scale_to_1_70": round(TARGET_HEIGHT / height, 6) if height else None,
            "feet_z": bbox[0][2],
            "center_x": (bbox[0][0] + bbox[1][0]) / 2.0,
            "center_y": (bbox[0][1] + bbox[1][1]) / 2.0,
            "suggested_steps": [
                "应用全部变换（Object > Apply > All Transforms）",
                f"整体缩放到身高 {TARGET_HEIGHT} m",
                "原点设为世界原点（Object > Set Origin > Origin to 3D Cursor）",
                f"沿 Z 平移 {-bbox[0][2]:.4f} m 使脚底 Z=0",
                "应用变换后保存为 reference_base_mesh.blend",
            ],
        }
    return rec


def main():
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    data = {
        "file": bpy.data.filepath,
        "blender_version": bpy.app.version_string,
        "scene_units": {
            "system": bpy.context.scene.unit_settings.system,
            "scale_length": bpy.context.scene.unit_settings.scale_length,
        },
        "mesh_count": len(meshes),
        "objects": [inspect(o) for o in meshes],
        "hints": [
            "先确认要绑的对象名与实测身高（estimated_height_m）。",
            "若带 multires/subdiv，绑定前降到 level 1 或应用。",
            "人形应面朝 -Y（前视图看到正脸）；否则 R Z 180 后应用变换。",
            "脚底 Z 必须为 0；否则导出后 Maya 里会悬空/入地。",
        ],
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[inspect_base_mesh] wrote {OUT}: {len(meshes)} mesh object(s)")
    for o in data["objects"]:
        print(f"  - {o['name']}: verts={o['vertex_count']}, height={o['estimated_height_m']:.3f} m, "
              f"modifiers={[m['type'] for m in o['modifiers']]}")


if __name__ == "__main__":
    main()
