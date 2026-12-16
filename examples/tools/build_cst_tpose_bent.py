"""build_cst_tpose_bent.py — T-pose + 自然微屈 + 贴地 的 CST full 骨架（63 关节）。

与 build_cst_fbx.py 的区别：
  - 身体比例来自实测标准角色（work/skeleton_joints.json，1.695 m，脚在 y=0）；
  - 手臂拉平成真正的 T-pose（水平），腿保持垂直；
  - 关节加入自然微屈，避免“笔直”：
      膝 -6°（微屈）、踝 +6°（保持脚掌朝向）+ 脚掌找平、
      肘 ±6°（前臂略向前）、手指 4°/节微屈、脊柱 ±1°；
  - 最后整体落地对齐（脚底最低点 y=0），脚掌水平；
  - 输出 FBX / blend / JSON（含角度与贴地指标）/ 预览。

用法：
  blender -b --factory-startup -P build_cst_tpose_bent.py -- <joints.json> <out_dir>
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from umf.core import (IDENTITY_Q, Joint, Skeleton, load_cst_template,  # noqa: E402
                      q_conj, q_from_matrix, q_from_to, q_mul, q_to_matrix)

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
jp = Path(argv[0])
out_dir = Path(argv[1]) if len(argv) > 1 else Path("cst_tpose_bent")
out_dir.mkdir(parents=True, exist_ok=True)

# 默认微屈参数（度）
KNEE = -6.0
ANKLE_COMP = 6.0
ELBOW = 6.0
FINGER = 4.0
SPINE = 1.0

# ---------------------------------------------------------------------------
# 1) 实测 core 关节（Blender Z-up -> UMF Y-up）
# ---------------------------------------------------------------------------
src = json.loads(jp.read_text(encoding="utf-8"))["joints"]
M = {k: np.array([v[0], v[2], -v[1]], dtype=np.float64) for k, v in src.items()}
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
tpl_p = {j.name: tpl_pos[template.index[j.name]] for j in template.joints}

pos = {"motion_root": np.zeros(3)}
for cst_name, src_key in CORE_MAP.items():
    pos[cst_name] = M[src_key].copy()

# ---------------------------------------------------------------------------
# 2) 手臂重建为水平 T-pose（保留实测骨长）
# ---------------------------------------------------------------------------
def arm_tpose(side, sign):
    sh = pos[f"UpperArm_{side}"]
    upper_len = float(np.linalg.norm(pos[f"LowerArm_{side}"] - sh))
    fore_len = float(np.linalg.norm(pos[f"Hand_{side}"] - pos[f"LowerArm_{side}"]))
    hand_len = float(np.linalg.norm(pos[f"HandEnd_{side}"] - pos[f"Hand_{side}"]))
    ua = sh.copy()
    la = ua + np.array([sign * upper_len, 0.0, 0.0])
    hd = la + np.array([sign * fore_len, 0.0, 0.0])
    he = hd + np.array([sign * hand_len, 0.0, 0.0])
    pos[f"UpperArm_{side}"] = ua
    pos[f"LowerArm_{side}"] = la
    pos[f"Hand_{side}"] = hd
    pos[f"HandEnd_{side}"] = he


arm_tpose("L", 1.0)
arm_tpose("R", -1.0)

# 手指：按前臂比例缩放，沿 ±X 展开
FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
for side, sign in (("L", 1.0), ("R", -1.0)):
    fore_len = float(np.linalg.norm(pos[f"Hand_{side}"] - pos[f"LowerArm_{side}"]))
    tpl_fore = float(np.linalg.norm(tpl_p[f"Hand_{side}"] - tpl_p[f"LowerArm_{side}"]))
    scale = fore_len / max(tpl_fore, 1e-9)
    for finger in FINGERS:
        parent = f"Hand_{side}"
        for k in (1, 2, 3):
            name = f"{finger}{k}_{side}"
            tpl_parent = f"{finger}{k-1}_{side}" if k > 1 else f"Hand_{side}"
            off = (tpl_p[name] - tpl_p[tpl_parent]) * scale
            pos[name] = pos[parent] + off
            parent = name

# 眼/颌：按头长缩放、沿头方向
head, head_end = pos["Head"], pos["HeadEnd"]
head_len = float(np.linalg.norm(head_end - head))
tpl_head_len = float(np.linalg.norm(tpl_p["HeadEnd"] - tpl_p["Head"]))
s_head = head_len / max(tpl_head_len, 1e-9)
q_head = q_from_to(np.array([0.0, 1.0, 0.0]), (head_end - head) / (head_len + 1e-12))
for name in ("Eye_L", "Eye_R", "Jaw"):
    pos[name] = head + q_to_matrix(q_head) @ ((tpl_p[name] - tpl_p["Head"]) * s_head)

# 填补所有模板关节（理论上已齐全）
pos = {j.name: pos.get(j.name, np.zeros(3)) for j in template.joints}
pos["motion_root"] = np.zeros(3)


def build_skeleton(world_pos):
    joints = []
    for j in template.joints:
        nj = Joint(name=j.name, parent=j.parent, semantic=j.semantic, side=j.side,
                   role=j.role, skinning=j.skinning, tier=j.tier)
        nj.rest_t = np.zeros(3) if j.parent is None else np.asarray(world_pos[j.name]) - np.asarray(world_pos[j.parent])
        nj.rest_q = IDENTITY_Q.copy()
        joints.append(nj)
    return Skeleton(joints, template.template_id, template.world)


base = build_skeleton(pos)

# ---------------------------------------------------------------------------
# 3) 微屈：在 base 上施加局部旋转，最后把结果烘焙成新的 bind pose
# ---------------------------------------------------------------------------
def ax(deg):
    a = math.radians(deg) / 2.0
    return np.array([math.sin(a), 0.0, 0.0, math.cos(a)])


def ay(deg):
    a = math.radians(deg) / 2.0
    return np.array([0.0, math.sin(a), 0.0, math.cos(a)])


def az(deg):
    a = math.radians(deg) / 2.0
    return np.array([0.0, 0.0, math.sin(a), math.cos(a)])


local = {j.name: IDENTITY_Q.copy() for j in base.joints}
for side in ("L", "R"):
    local[f"Calf_{side}"] = ax(KNEE)
    local[f"Foot_{side}"] = ax(ANKLE_COMP)
# 肘：前臂略向前（+Z）；左右绕 Y 的符号相反
local["LowerArm_L"] = q_mul(local["LowerArm_L"], ay(-ELBOW))
local["LowerArm_R"] = q_mul(local["LowerArm_R"], ay(ELBOW))
# 手指微屈（朝下）
for side, sign in (("L", 1.0), ("R", -1.0)):
    for finger in FINGERS:
        for k in (1, 2, 3):
            local[f"{finger}{k}_{side}"] = q_mul(local[f"{finger}{k}_{side}"], az(-FINGER * sign))
# 脊柱轻微曲率（保持 T-pose 轮廓，不改变整体竖直）
local["Spine2"] = q_mul(local["Spine2"], ax(SPINE))
local["Spine3"] = q_mul(local["Spine3"], ax(-SPINE))

def fk_world(local_rot):
    arr = np.array([local_rot[j.name] for j in base.joints], dtype=np.float64)
    return base.fk(arr)


# 脚掌找平：在世界空间绕 X 轴补偿（避免局部轴随膝关节旋转导致不收敛）
for _ in range(3):
    w, p = fk_world(local)
    for side in ("L", "R"):
        heel = p[base.index[f"Heel_{side}"]]
        ball = p[base.index[f"Ball_{side}"]]
        v = ball - heel
        # 绕世界 X 轴旋转 δ 使 v_y=0：tanδ = v_y / v_z
        delta = math.atan2(float(v[1]), float(v[2]))
        if abs(delta) < 1e-4:
            continue
        q_delta = np.array([math.sin(delta / 2), 0.0, 0.0, math.cos(delta / 2)])
        foot_world = q_from_matrix(w[base.index[f"Foot_{side}"]][:3, :3])
        new_world = q_mul(q_delta, foot_world)
        parent_world = q_from_matrix(w[base.index[f"Calf_{side}"]][:3, :3])
        local[f"Foot_{side}"] = q_mul(q_conj(parent_world), new_world)

w, p = fk_world(local)
grounded = {j.name: np.array(p[base.index[j.name]]) for j in base.joints}
skel = build_skeleton(grounded)
_, wpos = skel.fk()

# 精确落地：用 Hips 的 rest_t 把整体下移，直到脚底最低点 = 0
foot_keys = ["Heel_L", "Heel_R", "Ball_L", "Ball_R", "Toe_L", "Toe_R"]
for _ in range(2):
    min_y = min(float(wpos[skel.index[k]][1]) for k in foot_keys)
    if abs(min_y) < 1e-6:
        break
    skel.by_name["Hips"].rest_t[1] -= min_y
    _, wpos = skel.fk()

# ---------------------------------------------------------------------------
# 4) Blender 骨架 + 导出
# ---------------------------------------------------------------------------
def to_blender(v):
    return Vector((float(v[0]), -float(v[2]), float(v[1])))


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1.0
scene.render.fps = 30

arm_data = bpy.data.armatures.new("CST_tpose_bent")
arm = bpy.data.objects.new("CST_tpose_bent", arm_data)
scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
arm.show_in_front = True
arm.data.display_type = "OCTAHEDRAL"

children = {j.name: [] for j in skel.joints}
for j in skel.joints:
    if j.parent:
        children[j.parent].append(j.name)
pos_b = {j.name: to_blender(wpos[skel.index[j.name]]) for j in skel.joints}

bpy.ops.object.mode_set(mode="EDIT")
ebs = {}
for j in skel.joints:
    eb = arm_data.edit_bones.new(j.name)
    eb.head = pos_b[j.name]
    eb.use_deform = j.role == "deform"
    eb["semantic"] = j.semantic
    eb["side"] = j.side
    eb["tier"] = j.tier
    eb["role"] = j.role
    ebs[j.name] = eb

for j in skel.joints:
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
for j in skel.joints:
    if j.parent and (ebs[j.name].head - ebs[j.parent].tail).length < 1e-5:
        ebs[j.name].use_connect = True

bpy.ops.armature.select_all(action="SELECT")
try:
    bpy.ops.armature.calculate_roll(type="GLOBAL_POS_Z")
except Exception:  # noqa: BLE001
    pass
bpy.ops.object.mode_set(mode="OBJECT")

blend_path = out_dir / "CST_full_tpose_bent.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
fbx_path = out_dir / "CST_full_tpose_bent.fbx"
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
# 5) 指标与预览
# ---------------------------------------------------------------------------
def angle(a, b, c):
    v1 = np.asarray(a) - np.asarray(b)
    v2 = np.asarray(c) - np.asarray(b)
    cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12))
    return round(180.0 - math.degrees(math.acos(max(-1.0, min(1.0, cos)))), 2)


fkp = {j.name: wpos[skel.index[j.name]] for j in skel.joints}
arm_horizontal = {
    "L": round(float(abs(fkp["HandEnd_L"][1] - fkp["UpperArm_L"][1])), 4),
    "R": round(float(abs(fkp["HandEnd_R"][1] - fkp["UpperArm_R"][1])), 4),
}
sole = {}
for side in ("L", "R"):
    v = fkp[f"Ball_{side}"] - fkp[f"Heel_{side}"]
    sole[side] = round(float(math.degrees(math.asin(max(-1.0, min(1.0, v[1] / (np.linalg.norm(v) + 1e-12)))))), 2)

report = {
    "source": str(jp), "template": "CST-1.0", "tier": "full",
    "joint_count": len(skel.joints),
    "height_m": round(float(fkp["HeadEnd"][1]), 4),
    "ground_min_y": round(float(min(fkp[k][1] for k in foot_keys)), 5),
    "sole_angle_deg": sole,
    "arm_horizontal_dy_m": arm_horizontal,
    "default_angles_deg": {
        "knee_L": angle(fkp["Thigh_L"], fkp["Calf_L"], fkp["Foot_L"]),
        "knee_R": angle(fkp["Thigh_R"], fkp["Calf_R"], fkp["Foot_R"]),
        "elbow_L": angle(fkp["UpperArm_L"], fkp["LowerArm_L"], fkp["Hand_L"]),
        "elbow_R": angle(fkp["UpperArm_R"], fkp["LowerArm_R"], fkp["Hand_R"]),
        "ankle_L": angle(fkp["Calf_L"], fkp["Foot_L"], fkp["Ball_L"]),
        "ankle_R": angle(fkp["Calf_R"], fkp["Foot_R"], fkp["Ball_R"]),
        "spine": angle(fkp["Hips"], fkp["Spine2"], fkp["Spine3"]),
    },
    "bend_params_deg": {"knee": KNEE, "ankle_comp": ANKLE_COMP, "elbow": ELBOW,
                        "finger": FINGER, "spine": SPINE},
    "joints": [{
        "name": j.name, "parent": j.parent, "semantic": j.semantic, "side": j.side,
        "role": j.role, "tier": j.tier,
        "rest_t": [round(float(v), 6) for v in j.rest_t],
        "world": [round(float(v), 6) for v in fkp[j.name]],
    } for j in skel.joints],
    "files": {"blend": str(blend_path), "fbx": str(fbx_path)},
}
(out_dir / "CST_full_tpose_bent.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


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


for j in skel.joints:
    add_sphere(pos_b[j.name], 0.011 if j.role == "deform" else 0.007)
for j in skel.joints:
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
scene.render.filepath = str(out_dir / "CST_full_tpose_bent_preview.png")
bpy.ops.render.render(write_still=True)

print("CST_BENT_REPORT " + json.dumps({
    "fbx": str(fbx_path), "joints": len(skel.joints),
    "height": report["height_m"], "ground_min_y": report["ground_min_y"],
    "angles": report["default_angles_deg"], "arm_dy": arm_horizontal, "sole": sole,
}, ensure_ascii=False))
