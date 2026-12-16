"""blender_export_source.py — 从 Blender 场景/FBX 导出 umf.source 目录。

用法：
  blender -b --factory-startup -P blender_export_source.py -- <in.fbx> <out_dir> [fps] [--no-anim]

输出：
  <out_dir>/skeleton.json  源骨架（name/parent/rest_t/rest_q，米，armature 空间）
  <out_dir>/motion.npz     local_rotation[T,J,4] / root_translation[T,3] / root_rotation[T,4]
  <out_dir>/meta.json      fps/来源/帧数

说明：
  - 只处理第一个 Armature；帧范围取 action 或场景；
  - rest_t/rest_q 为相对父骨的局部 bind 变换；
  - local_rotation 为 UMF 语义（world = parent_world @ T(rest_t) @ R(rest_q) @ R(local)）；
  - 节点名保留原始命名，由 umf 的 auto_map 映射到 CST。
"""
import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(argv) < 1:
    print("usage: blender_export_source.py -- <in.fbx|.blend> <out_dir> [fps] [--no-anim]")
    sys.exit(1)
in_path = argv[0]
out_dir = Path(argv[1]) if len(argv) > 1 else Path("source_export")
fps = float(argv[2]) if len(argv) > 2 and not argv[2].startswith("--") else 30.0
no_anim = "--no-anim" in argv
out_dir.mkdir(parents=True, exist_ok=True)

# 打开输入
bpy.ops.wm.read_factory_settings(use_empty=True)
if in_path.lower().endswith(".fbx"):
    bpy.ops.import_scene.fbx(filepath=in_path)
else:
    bpy.ops.wm.open_mainfile(filepath=in_path)

arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
if not arms:
    raise RuntimeError("场景中没有 Armature")
arm = arms[0]
bpy.context.view_layer.objects.active = arm
bpy.context.scene.render.fps = int(round(fps))
# 骨骼局部坐标在 armature 空间；若 armature 对象带单位缩放（常见 0.01），需乘回来得到米
ARM_SCALE = arm.matrix_world.to_scale()


def mat_local(bone: bpy.types.Bone) -> Matrix:
    if bone.parent:
        return bone.parent.matrix_local.inverted() @ bone.matrix_local
    return bone.matrix_local.copy()


bones = list(arm.data.bones)
idx = {b.name: i for i, b in enumerate(bones)}
rest_local = {b.name: mat_local(b) for b in bones}

skeleton = {
    "template_id": "source.blender",
    "world": {"up_axis": "Y", "forward_axis": "Z", "handedness": "right", "unit": "m"},
    "joints": [],
}
for b in bones:
    m = rest_local[b.name]
    t = m.to_translation()
    t = Vector((t.x * ARM_SCALE.x, t.y * ARM_SCALE.y, t.z * ARM_SCALE.z))
    q = m.to_quaternion()
    skeleton["joints"].append({
        "name": b.name,
        "parent": b.parent.name if b.parent else None,
        "rest_t": [round(float(v), 6) for v in t],
        "rest_q": [round(float(q.x), 6), round(float(q.y), 6), round(float(q.z), 6), round(float(q.w), 6)],
    })

# 帧范围
if no_anim:
    frames = [bpy.context.scene.frame_current]
elif arm.animation_data and arm.animation_data.action:
    f0, f1 = [int(round(v)) for v in arm.animation_data.action.frame_range]
    frames = list(range(f0, f1 + 1))
else:
    frames = [bpy.context.scene.frame_current]

depsgraph = bpy.context.evaluated_depsgraph_get()
T = len(frames)
J = len(bones)
local_rot = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (T, J, 1))
root_t = np.zeros((T, 3))
root_r = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (T, 1))

root_name = next((b.name for b in bones if b.parent is None), bones[0].name)
rest_world = {b.name: (arm.matrix_world @ b.matrix_local) for b in bones}

for ti, f in enumerate(frames):
    bpy.context.scene.frame_set(int(f))
    dg = bpy.context.evaluated_depsgraph_get()
    arm_eval = arm.evaluated_get(dg)
    pose_world = {}
    for pb in arm_eval.pose.bones:
        pose_world[pb.name] = arm.matrix_world @ pb.matrix
    for b in bones:
        name = b.name
        parent = b.parent.name if b.parent else None
        world = pose_world[name]
        if parent is None:
            rest_m = rest_world[name]
            local = rest_m.inverted() @ world
        else:
            parent_rest = rest_world[parent]
            parent_pose = pose_world[parent]
            local = (parent_pose @ rest_local[name]).inverted() @ world
        q = local.to_quaternion()
        local_rot[ti, idx[name]] = [q.x, q.y, q.z, q.w]
        if name == root_name:
            # UMF 的 root_translation/root_rotation 是相对 bind 的增量（rest_q 已在骨架里）
            rest_root = rest_world[root_name]
            p = world.to_translation() - rest_root.to_translation()
            root_t[ti] = [p.x, p.y, p.z]
            qr = rest_root.to_quaternion().inverted() @ world.to_quaternion()
            root_r[ti] = [qr.x, qr.y, qr.z, qr.w]

root_t = root_t * np.array([ARM_SCALE.x, ARM_SCALE.y, ARM_SCALE.z])
np.savez_compressed(out_dir / "motion.npz", local_rotation=local_rot.astype(np.float32),
                    root_translation=root_t.astype(np.float32),
                    root_rotation=root_r.astype(np.float32))

# ---------------------------------------------------------------------------
# Blender Z-up -> UMF Y-up 转换：(x, y, z) -> (x, z, -y)，旋转共轭 R_x(-90°)
# ---------------------------------------------------------------------------
QM = Quaternion((1.0, 0.0, 0.0), math.radians(-90.0))
QM_inv = QM.inverted()
M3 = QM.to_matrix()


def conv_vec(v):
    return [float(x) for x in (M3 @ Vector(v))]


def conv_quat(q):
    qq = QM @ Quaternion((q[3], q[0], q[1], q[2])) @ QM_inv
    return [round(float(qq.x), 6), round(float(qq.y), 6), round(float(qq.z), 6), round(float(qq.w), 6)]


for j in skeleton["joints"]:
    j["rest_t"] = [round(float(x), 6) for x in conv_vec(j["rest_t"])]
    j["rest_q"] = conv_quat(j["rest_q"])

local_rot2 = np.zeros_like(local_rot)
for i in range(local_rot.shape[1]):
    for t in range(local_rot.shape[0]):
        q = local_rot[t, i]
        qq = QM @ Quaternion((q[3], q[0], q[1], q[2])) @ QM_inv
        local_rot2[t, i] = [qq.x, qq.y, qq.z, qq.w]
root_t2 = np.array([conv_vec(v) for v in root_t])
root_r2 = np.zeros_like(root_r)
for t in range(root_r.shape[0]):
    qq = QM @ Quaternion((root_r[t, 3], root_r[t, 0], root_r[t, 1], root_r[t, 2])) @ QM_inv
    root_r2[t] = [qq.x, qq.y, qq.z, qq.w]
np.savez_compressed(out_dir / "motion.npz", local_rotation=local_rot2.astype(np.float32),
                    root_translation=root_t2.astype(np.float32),
                    root_rotation=root_r2.astype(np.float32))
skeleton["world"] = {"up_axis": "Y", "forward_axis": "Z", "handedness": "right", "unit": "m"}
(out_dir / "skeleton.json").write_text(json.dumps(skeleton, ensure_ascii=False, indent=2), encoding="utf-8")
meta = {"source": in_path, "format": Path(in_path).suffix.lower().lstrip("."),
        "fps": fps, "frames": T, "bones": J, "root": root_name,
        "frame_range": [int(frames[0]), int(frames[-1])]}
(out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print("SOURCE_EXPORT " + json.dumps(meta, ensure_ascii=False))
