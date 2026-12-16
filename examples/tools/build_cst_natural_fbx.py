"""build_cst_natural_fbx.py — 用实测标准角色骨架生成“自然/贴地”CST full 骨架（63 关节）。

与 build_cst_fbx.py 的区别：
  - 位置来自 work/skeleton_joints.json（标准角色实测 A-pose，脚已落地），不是模板比例；
  - 手指/眼/颌按父部位尺寸与朝向缩放挂接；
  - 默认关节加入轻微膝弯（5°），脚掌做反向补偿保持水平，整体再落地对齐；
  - 输出 FBX / blend / JSON（含关节角与贴地指标）/ 预览。

用法：
  blender -b --factory-startup -P build_cst_natural_fbx.py -- <joints.json> <out_dir>
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from umf.core import (IDENTITY_Q, Joint, Skeleton, load_cst_template,  # noqa: E402
                      q_conj, q_from_matrix, q_from_to, q_mul, q_norm,
                      q_to_matrix)

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
jp = Path(argv[0])
out_dir = Path(argv[1]) if len(argv) > 1 else Path("cst_natural")
out_dir.mkdir(parents=True, exist_ok=True)

K_STAND = {"thigh": -3.0, "knee": 6.0, "foot": -3.0}  # 自然站姿：髋微屈、膝微弯、踝背屈

# ---------------------------------------------------------------------------
# 1) 基础骨架：实测 core 关节
# ---------------------------------------------------------------------------
meas = json.loads(jp.read_text(encoding="utf-8"))["joints"]
# skeleton_joints.json 是 Blender Z-up（z=身高），转 UMF Y-up：(x, y, z) -> (x, z, -y)
M = {k: np.array([v[0], v[2], -v[1]], dtype=np.float64) for k, v in meas.items()}

CORE_MAP = {
    "Hips": "hips", "Spine1": "spine1", "Spine2": "spine2", "Spine3": "spine3",
    "Neck": "neck_base", "Head": "head_base", "HeadEnd": "head_top",
    "Clavicle_L": "shoulder_head.L", "UpperArm_L": "shoulder.L",
    "LowerArm_L": "elbow.L", "Hand_L": "wrist.L", "HandEnd_L": "hand_tail.L",
    "Clavicle_R": "shoulder_head.R", "UpperArm_R": "shoulder.R",
    "LowerArm_R": "elbow.R", "Hand_R": "wrist.R", "HandEnd_R": "hand_tail.R",
    "Thigh_L": "hip.L", "Calf_L": "knee.L", "Foot_L": "ankle.L",
    "Ball_L": "ball.L", "Toe_L": "toe_tip.L", "Heel_L": "heel.L",
    "Thigh_R": "hip.R", "Calf_R": "knee.R", "Foot_R": "ankle.R",
    "Ball_R": "ball.R", "Toe_R": "toe_tip.R", "Heel_R": "heel.R",
}

template = load_cst_template("full", include_markers=True)
tpl_world, tpl_pos = template.fk()
tpl_i = template.index
tpl_p = {j.name: tpl_pos[tpl_i[j.name]] for j in template.joints}

pos = {"motion_root": np.zeros(3)}
for cst_name, src_key in CORE_MAP.items():
    if src_key in M:
        pos[cst_name] = M[src_key].copy()

# ---------------------------------------------------------------------------
# 2) 手指：按前臂长度缩放 + 对齐真实手方向
# ---------------------------------------------------------------------------
def align_quat(src_dir, dst_dir):
    return q_from_to(np.asarray(src_dir, dtype=float), np.asarray(dst_dir, dtype=float))


FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
for side, sign in (("L", 1.0), ("R", -1.0)):
    elbow = pos[f"LowerArm_{side}"]
    wrist = pos[f"Hand_{side}"]
    forearm_len = float(np.linalg.norm(wrist - elbow))
    tpl_forearm = float(np.linalg.norm(tpl_p[f"LowerArm_{side}"] - tpl_p[f"Hand_{side}"]))
    scale = forearm_len / max(tpl_forearm, 1e-9)
    hand_dir = (wrist - elbow) / (np.linalg.norm(wrist - elbow) + 1e-12)
    tpl_hand_dir = np.array([sign, 0.0, 0.0])
    q = align_quat(tpl_hand_dir, hand_dir)
    pos[f"HandEnd_{side}"] = wrist + (q_to_matrix(q) @ np.asarray([sign * 0.03, 0.0, 0.0]))

    for finger in FINGERS:
        parent_name = f"Hand_{side}"
        parent_pos = wrist
        for k in (1, 2, 3):
            name = f"{finger}{k}_{side}"
            tpl_name = name
            tpl_parent = f"{finger}{k-1}_{side}" if k > 1 else f"Hand_{side}"
            offset_tpl = tpl_p[tpl_name] - tpl_p[tpl_parent]
            offset = q_to_matrix(q) @ (offset_tpl * scale)
            pos[name] = parent_pos + offset
            parent_name = name
            parent_pos = pos[name]

# ---------------------------------------------------------------------------
# 3) 眼/颌：按头长缩放 + 对齐头方向
# ---------------------------------------------------------------------------
head = pos["Head"]
head_end = pos["HeadEnd"]
head_len = float(np.linalg.norm(head_end - head))
tpl_head_len = float(np.linalg.norm(tpl_p["HeadEnd"] - tpl_p["Head"]))
s_head = head_len / max(tpl_head_len, 1e-9)
q_head = align_quat(np.array([0.0, 1.0, 0.0]),
                    (head_end - head) / (head_len + 1e-12))
for name in ("Eye_L", "Eye_R", "Jaw"):
    offset_tpl = tpl_p[name] - tpl_p["Head"]
    pos[name] = head + q_to_matrix(q_head) @ (offset_tpl * s_head)

# ---------------------------------------------------------------------------
# 4) 自然默认角度：膝弯 + 脚掌补偿（在 Skeleton 上做 FK 后回写）
# ---------------------------------------------------------------------------
base_joints = []
pos = {j.name: pos.get(j.name, np.zeros(3)) for j in template.joints}
pos["motion_root"] = np.zeros(3)

# 由世界位置反解局部 rest（rest_q 取 identity；方向由 head->child 定义）
def build_skeleton(world_pos):
    joints = []
    for j in template.joints:
        nj = Joint(name=j.name, parent=j.parent, semantic=j.semantic, side=j.side,
                   role=j.role, skinning=j.skinning, tier=j.tier)
        if j.parent is None:
            nj.rest_t = np.zeros(3)
        else:
            nj.rest_t = np.asarray(world_pos[j.name]) - np.asarray(world_pos[j.parent])
        nj.rest_q = IDENTITY_Q.copy()
        joints.append(nj)
    return Skeleton(joints, template.template_id, template.world)


skel = build_skeleton(pos)

# 施加自然站姿：髋 -3°、膝 +6°、踝 -3°（踝补偿，保持脚掌世界朝向不变）
def axis_x_quat(degrees):
    a = math.radians(degrees) / 2.0
    return np.array([math.sin(a), 0.0, 0.0, math.cos(a)])


local = np.tile(IDENTITY_Q, (len(skel.joints), 1))
for side in ("L", "R"):
    local[skel.index[f"Thigh_{side}"]] = axis_x_quat(K_STAND["thigh"])
    local[skel.index[f"Calf_{side}"]] = axis_x_quat(K_STAND["knee"])
    local[skel.index[f"Foot_{side}"]] = axis_x_quat(K_STAND["foot"])
worlds, pos2 = skel.fk(local)

# 落地：把最低的脚跟/脚掌/趾尖压到 y=0
foot_keys = [k for k in ("Heel_L", "Heel_R", "Ball_L", "Ball_R", "Toe_L", "Toe_R") if k in skel.index]
min_y = min(float(pos2[skel.index[k]][1]) for k in foot_keys)
pos3 = {j.name: np.array(pos2[skel.index[j.name]]) for j in skel.joints}
for n in pos3:
    pos3[n][1] -= min_y
skel2 = build_skeleton(pos3)

# 脚掌水平检查（heel->ball 向量与水平面夹角）
def sole_angle(s):
    out = {}
    _, p = s.fk()
    for side in ("L", "R"):
        v = p[s.index[f"Ball_{side}"]] - p[s.index[f"Heel_{side}"]]
        out[side] = round(float(math.degrees(math.asin(max(-1, min(1, v[1] / (np.linalg.norm(v) + 1e-12)))))), 2)
    return out

sole = sole_angle(skel2)
# 若有明显倾斜，绕 Foot 再补一次（简单迭代一次）
if max(abs(v) for v in sole.values()) > 1.0:
    local2 = np.tile(IDENTITY_Q, (len(skel2.joints), 1))
    for side in ("L", "R"):
        a = math.radians(-sole[side])
        local2[skel2.index[f"Foot_{side}"]] = np.array([math.sin(a / 2), 0, 0, math.cos(a / 2)])
    w2, p2 = skel2.fk(local2)
    pos4 = {j.name: np.array(p2[skel2.index[j.name]]) for j in skel2.joints}
    min_y2 = min(float(pos4[k][1]) for k in foot_keys)
    for n in pos4:
        pos4[n][1] -= min_y2
    skel2 = build_skeleton(pos4)
    sole = sole_angle(skel2)

# ---------------------------------------------------------------------------
# 5) 生成 Blender 骨架并导出
# ---------------------------------------------------------------------------
def to_blender(p):
    return Vector((float(p[0]), -float(p[2]), float(p[1])))


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1.0
scene.render.fps = 30

arm_data = bpy.data.armatures.new("CST_natural")
arm = bpy.data.objects.new("CST_natural", arm_data)
scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
arm.show_in_front = True
arm.data.display_type = "OCTAHEDRAL"

children = {j.name: [] for j in skel2.joints}
for j in skel2.joints:
    if j.parent:
        children[j.parent].append(j.name)

_, world_pos = skel2.fk()
pos_b = {j.name: to_blender(world_pos[skel2.index[j.name]]) for j in skel2.joints}

bpy.ops.object.mode_set(mode="EDIT")
ebs = {}
for j in skel2.joints:
    eb = arm_data.edit_bones.new(j.name)
    eb.head = pos_b[j.name]
    eb.use_deform = j.role == "deform"
    eb["semantic"] = j.semantic
    eb["side"] = j.side
    eb["tier"] = j.tier
    eb["role"] = j.role
    ebs[j.name] = eb

for j in skel2.joints:
    eb = ebs[j.name]
    kids = children[j.name]
    if kids:
        eb.tail = pos_b[kids[0]]
    else:
        d = to_blender(j.rest_t)
        if d.length < 1e-6:
            d = Vector((0.0, 0.02, 0.0))
        d = d.normalized()
        length = {"head_end": 0.05, "hand_end": 0.02, "toe_end": 0.025,
                  "heel": 0.025, "jaw": 0.025, "eye": 0.015}.get(j.semantic, 0.02)
        eb.tail = eb.head + d * length
    if j.parent:
        eb.parent = ebs[j.parent]

for j in skel2.joints:
    if j.parent:
        eb = ebs[j.name]
        if (eb.head - ebs[j.parent].tail).length < 1e-5:
            eb.use_connect = True

bpy.ops.armature.select_all(action="SELECT")
try:
    bpy.ops.armature.calculate_roll(type="GLOBAL_POS_Z")
except Exception:  # noqa: BLE001
    pass
bpy.ops.object.mode_set(mode="OBJECT")

blend_path = out_dir / "CST_full_natural.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

fbx_path = out_dir / "CST_full_natural.fbx"
bpy.ops.object.select_all(action="DESELECT")
arm.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.fbx(
    filepath=str(fbx_path), use_selection=True, object_types={"ARMATURE"},
    apply_unit_scale=True, apply_scale_options="FBX_SCALE_UNITS",
    axis_forward="-Z", axis_up="Y", add_leaf_bones=False,
    primary_bone_axis="Y", secondary_bone_axis="X", bake_anim=False,
    use_armature_deform_only=False, use_custom_props=True)

# ---------------------------------------------------------------------------
# 6) 报告与预览
# ---------------------------------------------------------------------------
def joint_angle(a, b, c):
    v1 = np.asarray(a) - np.asarray(b)
    v2 = np.asarray(c) - np.asarray(b)
    cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12))
    return round(180.0 - math.degrees(math.acos(max(-1, min(1, cos)))), 2)


fkp = {j.name: world_pos[skel2.index[j.name]] for j in skel2.joints}
report = {
    "source": str(jp), "template": "CST-1.0", "tier": "full",
    "joint_count": len(skel2.joints),
    "height_m": round(float(fkp["HeadEnd"][1]), 4),
    "ground_min_y": round(float(min(fkp[k][1] for k in foot_keys)), 5),
    "sole_angle_deg": sole,
    "default_angles_deg": {
        "knee_L": joint_angle(fkp["Thigh_L"], fkp["Calf_L"], fkp["Foot_L"]),
        "knee_R": joint_angle(fkp["Thigh_R"], fkp["Calf_R"], fkp["Foot_R"]),
        "elbow_L": joint_angle(fkp["UpperArm_L"], fkp["LowerArm_L"], fkp["Hand_L"]),
        "elbow_R": joint_angle(fkp["UpperArm_R"], fkp["LowerArm_R"], fkp["Hand_R"]),
        "hip_L": joint_angle(fkp["Hips"], fkp["Thigh_L"], fkp["Calf_L"]),
        "hip_R": joint_angle(fkp["Hips"], fkp["Thigh_R"], fkp["Calf_R"]),
    },
    "extra_knee_flex_deg": K_STAND,
    "joints": [{
        "name": j.name, "parent": j.parent, "semantic": j.semantic, "side": j.side,
        "role": j.role, "tier": j.tier,
        "rest_t": [round(float(v), 6) for v in j.rest_t],
        "world": [round(float(v), 6) for v in fkp[j.name]],
    } for j in skel2.joints],
    "files": {"blend": str(blend_path), "fbx": str(fbx_path)},
}
(out_dir / "CST_full_natural.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

# 预览：球+杆
def add_sphere(p, r):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=r, location=p)


def add_rod(a, b, r=0.0035):
    a, b = Vector(a), Vector(b)
    d = b - a
    if d.length < 1e-6:
        return
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=d.length, location=(a + b) / 2)
    bpy.context.object.rotation_mode = "QUATERNION"
    bpy.context.object.rotation_quaternion = d.to_track_quat("Z", "Y")


for j in skel2.joints:
    add_sphere(pos_b[j.name], 0.011 if j.role == "deform" else 0.007)
for j in skel2.joints:
    if j.parent:
        add_rod(pos_b[j.parent], pos_b[j.name])

cam_data = bpy.data.cameras.new("Cam")
cam = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam)
cam.location = (2.2, -2.9, 1.35)
cam.rotation_euler = (Vector((0, 0, 0.9)) - cam.location).to_track_quat("-Z", "Y").to_euler()
cam_data.lens = 55
scene.camera = cam
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.show_cavity = True
scene.display.shading.show_shadows = True
scene.render.resolution_x = 760
scene.render.resolution_y = 1000
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(out_dir / "CST_full_natural_preview.png")
bpy.ops.render.render(write_still=True)

print("CST_NATURAL_REPORT " + json.dumps({
    "fbx": str(fbx_path), "joints": len(skel2.joints),
    "height": report["height_m"], "ground_min_y": report["ground_min_y"],
    "angles": report["default_angles_deg"], "sole": sole,
}, ensure_ascii=False))
