"""render_blend_preview.py — 打开 .blend，自动取景渲染一张预览图。

用法：
  blender -b <in.blend> -P render_blend_preview.py -- <out.png>
"""
import math
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out_png = argv[0] if argv else "preview.png"
scene = bpy.context.scene
bpy.context.view_layer.update()

pts = []
dg = bpy.context.evaluated_depsgraph_get()
for o in bpy.data.objects:
    if o.type != "MESH":
        continue
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    if me.vertices:
        mw = ev.matrix_world
        pts.extend(mw @ v.co for v in me.vertices)
    ev.to_mesh_clear()
if not pts:
    print("NO_MESH")
    sys.exit(1)
mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
center = (mn + mx) / 2.0
size = max((mx - mn).x, (mx - mn).y, (mx - mn).z, 0.1)
print("PREVIEW_BBOX " + repr(([round(float(v), 3) for v in mn], [round(float(v), 3) for v in mx])))

cam_data = bpy.data.cameras.new("PreviewCam")
cam = bpy.data.objects.new("PreviewCam", cam_data)
scene.collection.objects.link(cam)
dist = size * 2.4
cam.location = center + Vector((dist * 0.7, -dist * 1.0, dist * 0.55))
cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
cam_data.lens = 50
cam_data.clip_start = max(0.001, size * 0.001)
cam_data.clip_end = max(100.0, size * 100.0)
scene.camera = cam

scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.show_cavity = True
scene.display.shading.show_shadows = True
scene.render.resolution_x = 900
scene.render.resolution_y = 700
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = out_png
bpy.ops.render.render(write_still=True)
print("RENDERED " + out_png)
