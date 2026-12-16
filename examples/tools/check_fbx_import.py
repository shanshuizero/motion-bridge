"""check_fbx_import.py — 回导 FBX 验证尺寸/轴向/骨架（Blender）。

用法：
  blender -b --factory-startup -P check_fbx_import.py -- <file.fbx>
"""
import bpy
import sys
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
fbx = argv[0]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=fbx)

objs = list(bpy.data.objects)
print("IMPORTED " + repr([(o.name, o.type) for o in objs]))
for m in [o for o in objs if o.type == "MESH"]:
    pts = [m.matrix_world @ Vector(c) for c in m.bound_box]
    mn = [round(min(p[i] for p in pts), 4) for i in range(3)]
    mx = [round(max(p[i] for p in pts), 4) for i in range(3)]
    print(f"MESH {m.name} verts={len(m.data.vertices)} bbox_min={mn} bbox_max={mx} "
          f"height={round(mx[2]-mn[2],4)}")
for a in [o for o in objs if o.type == "ARMATURE"]:
    print(f"ARM {a.name} bones={len(a.data.bones)} names={[b.name for b in a.data.bones][:6]}")
    print("ARM_MATRIX " + repr([[round(v, 3) for v in row] for row in a.matrix_world]))
print("SCENE_UNIT", bpy.context.scene.unit_settings.system, bpy.context.scene.unit_settings.scale_length)
