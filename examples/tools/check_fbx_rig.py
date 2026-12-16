"""check_fbx_rig.py — 检查 FBX 里骨骼是否真正驱动网格（顶点组/权重/修改器影响）。

用法：
  blender -b --factory-startup -P check_fbx_rig.py -- <file.fbx>
"""
import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
fbx = argv[0]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=fbx)
sc = bpy.context.scene
sc.frame_set(2)
bpy.context.view_layer.update()

arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
arm = arms[0] if arms else None
meshes = [o for o in bpy.data.objects if o.type == "MESH"]


def bbox(o, use_mod):
    dg = bpy.context.evaluated_depsgraph_get()
    saved = [(m, m.show_viewport) for m in o.modifiers]
    if not use_mod:
        for m, _ in saved:
            m.show_viewport = False
        dg = bpy.context.evaluated_depsgraph_get()
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    mw = ev.matrix_world
    pts = [mw @ v.co for v in me.vertices]
    ev.to_mesh_clear()
    for m, val in saved:
        m.show_viewport = val
    if not pts:
        return None
    mn = [round(float(min(p[i] for p in pts)), 3) for i in range(3)]
    mx = [round(float(max(p[i] for p in pts)), 3) for i in range(3)]
    return [mn, mx]


sample = []
for o in meshes[:8]:
    vgs = [g.name for g in o.vertex_groups]
    weighted = 0
    for v in o.data.vertices:
        weighted += sum(1 for g in v.groups if g.weight > 1e-6)
    sample.append({
        "name": o.name,
        "verts": len(o.data.vertices),
        "vertex_groups": len(vgs),
        "group_names": vgs[:6],
        "weighted_vertices": weighted,
        "modifiers": [m.type for m in o.modifiers],
        "bbox_with_modifier": bbox(o, True),
        "bbox_without_modifier": bbox(o, False),
    })

all_groups = sorted({g.name for o in meshes for g in o.vertex_groups})
report = {
    "armature": arm.name if arm else None,
    "bones": [b.name for b in arm.data.bones] if arm else [],
    "all_vertex_groups_sample": all_groups[:20],
    "mesh_count": len(meshes),
    "meshes_with_armature_modifier": sum(
        1 for o in meshes if any(m.type == "ARMATURE" for m in o.modifiers)),
    "meshes_with_weights": sum(
        1 for o in meshes if any(v.groups for v in o.data.vertices)),
    "sample": sample,
}
print("CHECK_RIG " + json.dumps(report, ensure_ascii=False))
