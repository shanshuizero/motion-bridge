"""make_test_animation.py — 给任意 armature 加一段测试动画并另存（用于验证 FBX 动画导入）。

用法：
  blender -b --factory-startup -P make_test_animation.py -- <in.fbx> <out.blend> [frames] [fps]
"""
import math
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
in_path, out_blend = argv[0], argv[1]
frames = int(argv[2]) if len(argv) > 2 else 60
fps = int(argv[3]) if len(argv) > 3 else 30

bpy.ops.wm.read_factory_settings(use_empty=True)
if in_path.lower().endswith((".fbx", ".glb", ".gltf")):
    bpy.ops.import_scene.fbx(filepath=in_path)
else:
    bpy.ops.wm.open_mainfile(filepath=in_path)

arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
if not arms:
    raise RuntimeError("没有 Armature")
arm = arms[0]
scene = bpy.context.scene
scene.render.fps = fps
scene.frame_start = 1
scene.frame_end = frames

bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="POSE")
KEYWORDS = ("upperarm", "thigh", "calf", "spine", "collar", "clavicle",
            "shoulder", "elbow", "hip", "knee", "ankle", "wrist", "arm", "leg")
targets = [pb for pb in arm.pose.bones
           if any(k in pb.name.lower() for k in KEYWORDS)]
if not targets:
    targets = list(arm.pose.bones)[1:6]
for pb in targets:
    pb.rotation_mode = "XYZ"
for f in range(1, frames + 1):
    scene.frame_set(f)
    a = 2 * math.pi * 2 * (f - 1) / frames
    for i, pb in enumerate(targets):
        pb.rotation_euler = (0.25 * math.sin(a + i * 0.7), 0.0, 0.1 * math.sin(a * 0.5))
        pb.keyframe_insert("rotation_euler", frame=f)
bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.wm.save_as_mainfile(filepath=out_blend)
print("TEST_ANIM_SAVED " + out_blend)
