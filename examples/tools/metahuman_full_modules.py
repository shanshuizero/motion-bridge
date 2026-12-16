"""metahuman_full_modules.py — 生成 MetaHuman 全量蒙皮骨骼的 CST 模块化记录（A/T 双姿态）。

用法（先加载 patch_fbx_light.py）：
  blender -b --factory-startup --python patch_fbx_light.py \
      --python metahuman_full_modules.py -- <in.fbx> <out.json> <out_tpose.fbx>

输出：
  - 全部骨骼（含面部/手指/辅助/控制）的模块分类、父子、蒙皮标记、镜像、CST slot
  - 每根骨骼 A-pose（默认帧）与 T-pose（手臂水平）两套局部 t/q 与世界位置
  - 生成全量 1185 骨骼的 T-pose FBX（可选）
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
fbx, out_json = argv[0], argv[1]
out_fbx = argv[2] if len(argv) > 2 else None

ROOT = __file__.replace("\\", "/").split("/examples/tools/")[0]
sys.path.insert(0, ROOT)
from umf.core import IDENTITY_Q, Joint, Skeleton, q_conj, q_from_to, q_mul, q_norm  # noqa: E402

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=fbx)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
scene = bpy.context.scene
scene.frame_set(1)
bpy.context.view_layer.update()
pose = {pb.name: pb for pb in arm.pose.bones}
names = [b.name for b in arm.data.bones]

# 收集蒙皮骨骼（顶点组引用）
skinned = set()
for o in bpy.data.objects:
    if o.type == "MESH":
        for g in o.vertex_groups:
            skinned.add(g.name)

# A-pose 局部变换（pose 帧 = 默认 A-pose bind）
def pose_local(pb):
    if pb.parent:
        m = pb.parent.matrix.inverted() @ pb.matrix
    else:
        m = pb.matrix.copy()
    t = m.to_translation() * 0.01
    q = m.to_quaternion()
    return np.array([t.x, t.y, t.z], dtype=float), np.array([q.x, q.y, q.z, q.w], dtype=float)

a_local = {n: pose_local(pose[n]) for n in names}
a_world = {n: (np.array([pose[n].head.x, pose[n].head.y, pose[n].head.z]) * 0.01) for n in names}

# 落地：把脚/脚掌/趾的最低点移到 y=0；根骨骼 local t 下移相同量
_foot_keys = [n for n in names if any(k in n.lower() for k in ("foot_", "ball_", "toe_"))]
_ground = min(a_world[n][1] for n in _foot_keys) if _foot_keys else 0.0
for n in names:
    a_world[n] = a_world[n] - np.array([0.0, _ground, 0.0])
for n in names:
    if arm.data.bones[n].parent is None:
        t, q = a_local[n]
        a_local[n] = (t - np.array([0.0, _ground, 0.0]), q)

# 构建全量 Skeleton（A-pose rest）
joints = []
for n in names:
    b = arm.data.bones[n]
    t, q = a_local[n]
    joints.append(Joint(name=n, parent=b.parent.name if b.parent else None,
                        rest_t=t, rest_q=q))
skel = Skeleton(joints, "MetaHuman-full", None)
idx = skel.index

# T-pose：把手臂主链 aim 到 ±X，其余保持 A-pose
local_rot = {n: IDENTITY_Q.copy() for n in names}


def fk_world():
    arr = np.array([local_rot[n] for n in names], dtype=float)
    return skel.fk(arr)


def aim(bone, target, child):
    worlds, pos = fk_world()
    i = idx[bone]
    b = skel.by_name[bone]
    parent = b.parent
    parent_world = (Matrix(worlds[idx[parent]][:3, :3].tolist()).to_quaternion()
                    if parent else Quaternion())
    cur_world = Matrix(worlds[i][:3, :3].tolist()).to_quaternion()
    cur_vec = Vector(pos[idx[child]] - pos[i])
    if cur_vec.length < 1e-9:
        return
    swing = q_from_to(np.array(cur_vec.normalized()), np.array(target, dtype=float))
    new_world = q_mul(swing, np.array([cur_world.x, cur_world.y, cur_world.z, cur_world.w]))
    # world = parent_world · R(rest_q) · R(local)  → local = conj(rest_q) · conj(parent_world) · new_world
    rest_q = np.asarray(b.rest_q, dtype=float)
    local_rot[bone] = q_norm(q_mul(q_conj(rest_q), q_mul(q_conj(np.array(
        [parent_world.x, parent_world.y, parent_world.z, parent_world.w])), new_world)))


for side, sign in (("l", 1.0), ("r", -1.0)):
    chain = [(f"upperarm_{side}", f"lowerarm_{side}"),
             (f"lowerarm_{side}", f"hand_{side}"),
             (f"hand_{side}", f"middle_01_{side}")]
    for bone, child in chain:
        if bone in idx and child in idx:
            aim(bone, (sign, 0.0, 0.0), child)

# T-pose world / local transforms
worlds_t, pos_t = fk_world()
t_local = {}
t_world = {}
for n in names:
    wm = Matrix(worlds_t[idx[n]].tolist())
    if arm.data.bones[n].parent:
        pm = Matrix(worlds_t[idx[arm.data.bones[n].parent.name]].tolist())
        lm = pm.inverted() @ wm
    else:
        lm = wm.copy()
    t = lm.to_translation() * 0.01
    q = lm.to_quaternion()
    t_local[n] = (np.array([t.x, t.y, t.z]), np.array([q.x, q.y, q.z, q.w]))
    t_world[n] = np.array([pos_t[idx[n]][0], pos_t[idx[n]][1], pos_t[idx[n]][2]])

# ---------------------------------------------------------------------------
# 分类 / 模块 / CST slot
# ---------------------------------------------------------------------------
import re

CST_CORE_SLOTS = {
    "Hips": "pelvis", "Spine1": "spine_01", "Spine2": "spine_03", "Spine3": "spine_05",
    "Neck": "neck_01", "Head": "head", "HeadEnd": None, "motion_root": None,
    "Clavicle_L": "clavicle_l", "UpperArm_L": "upperarm_l", "LowerArm_L": "lowerarm_l",
    "Hand_L": "hand_l", "HandEnd_L": "middle_01_l",
    "Thigh_L": "thigh_l", "Calf_L": "calf_l", "Foot_L": "foot_l", "Ball_L": "ball_l",
    "Toe_L": "middletoe_02_l", "Heel_L": None,
    "Clavicle_R": "clavicle_r", "UpperArm_R": "upperarm_r", "LowerArm_R": "lowerarm_r",
    "Hand_R": "hand_r", "HandEnd_R": "middle_01_r",
    "Thigh_R": "thigh_r", "Calf_R": "calf_r", "Foot_R": "foot_r", "Ball_R": "ball_r",
    "Toe_R": "middletoe_02_r", "Heel_R": None,
    "Eye_L": "FACIAL_L_Eye", "Eye_R": "FACIAL_R_Eye", "Jaw": "FACIAL_C_Jaw",
}
for cst_f, src_f in (("Thumb", "thumb"), ("Index", "index"), ("Middle", "middle"),
                     ("Ring", "ring"), ("Pinky", "pinky")):
    for k in (1, 2, 3):
        CST_CORE_SLOTS[f"{cst_f}{k}_L"] = f"{src_f}_{k:02d}_l"
        CST_CORE_SLOTS[f"{cst_f}{k}_R"] = f"{src_f}_{k:02d}_r"

slot_by_src = {src: cst for cst, src in CST_CORE_SLOTS.items() if src}


def classify(n):
    ln = n.lower()
    if ln.startswith("ctrl_") or ln.startswith("frm_") or ln.startswith("grp_") or ln.startswith("gui_"):
        return "controls", "control"
    if ln.startswith("facial_"):
        return "face", "facial"
    if re.match(r"^(thumb|index|middle|ring|pinky)_0[1-3]_[lr]$", ln):
        return "fingers", "core_finger"
    if re.search(r"(toe|ball)", ln):
        return "body_helpers", "toe"
    if re.search(r"(thumb|index|middle|ring|pinky|metacarpal)", ln):
        return "fingers", "finger_helper"
    if "twist" in ln:
        return "body_helpers", "twist"
    if "corrective" in ln:
        return "body_helpers", "corrective"
    if ln in ("root", "pelvis", "head", "neck_01", "neck_02") or ln.startswith("spine_") \
            or re.match(r"^(clavicle|upperarm|lowerarm|hand|thigh|calf|foot)_[lr]$", ln):
        return "core", "body_core"
    return "body_helpers", "body_helper"


bones_out = []
summary = {"core": 0, "fingers": 0, "face": 0, "body_helpers": 0, "controls": 0}
sub_summary = {}
deform_count = 0
for n in names:
    b = arm.data.bones[n]
    module, subtype = classify(n)
    summary[module] += 1
    sub_summary[subtype] = sub_summary.get(subtype, 0) + 1
    deform_count += 1 if b.use_deform else 0
    a_t, a_q = a_local[n]
    t_t, t_q = t_local[n]
    mirror = None
    if n.endswith("_l") and (n[:-2] + "_r") in idx:
        mirror = n[:-2] + "_r"
    elif n.endswith("_r") and (n[:-2] + "_l") in idx:
        mirror = n[:-2] + "_l"
    bones_out.append({
        "name": n,
        "parent": b.parent.name if b.parent else None,
        "module": module,
        "subtype": subtype,
        "deform": bool(b.use_deform),
        "skinned": n in skinned,
        "cst_slot": slot_by_src.get(n),
        "mirror": mirror,
        "a_pose": {"t": [round(float(v), 7) for v in a_t],
                   "q": [round(float(v), 7) for v in a_q],
                   "world": [round(float(v), 7) for v in a_world[n]]},
        "t_pose": {"t": [round(float(v), 7) for v in t_t],
                   "q": [round(float(v), 7) for v in t_q],
                   "world": [round(float(v), 7) for v in t_world[n]]},
    })

report = {
    "source": {"file": fbx, "armature": arm.name, "bone_count": len(names),
               "mesh_count": sum(1 for o in bpy.data.objects if o.type == "MESH"),
               "skinned_bone_count": len(skinned), "deform_bone_count": deform_count,
               "frame": scene.frame_current,
               "coordinate": {"up": "Y", "forward": "Z", "unit": "m", "source_unit": "cm",
                              "handedness": "right"},
               "ground_shift_m": round(float(_ground), 6)},
    "modules": {
        "core": {"default": True, "count": summary["core"],
                 "description": "CST 30 关节核心（1 root + 22 deform + 7 markers；CST slot 见 cst_slots）"},
        "fingers": {"default": True, "count": summary["fingers"],
                    "description": "手指主链默认开启；finger_helper 为可选细节"},
        "face": {"default": False, "count": summary["face"],
                 "description": "面部独立模块（FACIAL_*），默认不进入身体 retarget"},
        "body_helpers": {"default": False, "count": summary["body_helpers"],
                         "description": "twist/corrective/身体辅助/脚趾等可选修型骨"},
        "controls": {"default": False, "count": summary["controls"],
                     "description": "CTRL_/FRM_/GRP_ 控制或引导骨，不参与蒙皮"},
    },
    "summary": {"by_module": summary, "by_subtype": sub_summary},
    "cst_slots": {k: v for k, v in CST_CORE_SLOTS.items() if v},
    "pose_modes": {"bind": "A-pose（源默认帧 1）", "canonical": "T-pose（手臂 aim 到 ±X，其余保持 bind）"},
    "bones": bones_out,
}

Path(out_json).parent.mkdir(parents=True, exist_ok=True)
json.dump(report, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("MODULE_SUMMARY", json.dumps(summary, ensure_ascii=False),
      "SUBTYPE", json.dumps(sub_summary, ensure_ascii=False),
      "skinned", len(skinned), "deform", deform_count)
print("WROTE", out_json)

# 可选：导出全量 T-pose FBX
if out_fbx:
    bone_parent = {n: (arm.data.bones[n].parent.name if arm.data.bones[n].parent else None) for n in names}
    bone_deform = {n: bool(arm.data.bones[n].use_deform) for n in names}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    ad = bpy.data.armatures.new("MetaHuman_full_Tpose")
    ob = bpy.data.objects.new("MetaHuman_full_Tpose", ad)
    sc.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.show_in_front = True
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = {}
    heads = {n: Vector((float(t_world[n][0]), -float(t_world[n][2]), float(t_world[n][1]))) for n in names}
    children = {n: [] for n in names}
    for n in names:
        p = bone_parent[n]
        if p:
            children[p].append(n)
    for n in names:
        eb = ad.edit_bones.new(n)
        eb.head = heads[n]
        eb.use_deform = bone_deform[n]
        ebs[n] = eb
    for n in names:
        eb = ebs[n]
        kids = children[n]
        if kids:
            eb.tail = heads[kids[0]]
        else:
            eb.tail = eb.head + Vector((0, 0, 0.02))
        if bone_parent[n]:
            eb.parent = ebs[bone_parent[n]]
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.export_scene.fbx(filepath=out_fbx, use_selection=True,
                             object_types={"ARMATURE"}, apply_unit_scale=True,
                             apply_scale_options="FBX_SCALE_UNITS", axis_forward="-Z",
                             axis_up="Y", add_leaf_bones=False, primary_bone_axis="Y",
                             secondary_bone_axis="X", bake_anim=False,
                             use_armature_deform_only=False, use_custom_props=True)
    print("EXPORTED", out_fbx)
