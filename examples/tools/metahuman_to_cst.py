"""metahuman_to_cst.py — MetaHuman base joints FBX -> CST 标准骨架 + 多维度分析。

用法（先加载 patch_fbx_light.py 修补 Blender 5.1 灯光导入 bug）：
  blender -b --factory-startup --python patch_fbx_light.py \
      --python metahuman_to_cst.py -- <in.fbx> <out.json>

输出：
  - 源骨架统计（层级/分类/长度/角度/对称性）
  - CST core(30)/std(+30 手指)/full(+3 面部) 映射与位置
  - CST A-pose 与 T-pose 两套骨架、逐关节旋转差
  - 体形测量（身高/四肢/躯干/颈/头等）
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector, Quaternion

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
fbx, out_json = argv[0], argv[1]

ROOT = __file__.replace("\\", "/").split("/examples/tools/")[0]
sys.path.insert(0, ROOT)
from umf.core import (IDENTITY_Q, Joint, Skeleton, derive_tpose,  # noqa: E402
                      load_cst_template, measure_morphology, q_conj,
                      q_from_to, q_mul, q_to_matrix, q_norm)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=fbx)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
bpy.context.scene.frame_set(1)
bpy.context.view_layer.update()
bones = arm.data.bones
by = {b.name: b for b in bones}
pose = {pb.name: pb for pb in arm.pose.bones}
names = list(by)
print("SOURCE_FRAME", bpy.context.scene.frame_current,
      "action", arm.animation_data.action.name if arm.animation_data and arm.animation_data.action else None)

# ---------------------------------------------------------------------------
# 1) 坐标转换：骨骼 armature 局部坐标（cm，Y-up，Z-forward）
#    -> UMF（m，Y-up，+Z forward），并把脚底移到 y=0
# ---------------------------------------------------------------------------
def umf(p):
    return Vector((p.x * 0.01, p.y * 0.01, p.z * 0.01))


# 使用 pose（默认姿态）坐标；该 FBX 的 rest 绑定空间有约 1.6m 偏移，不能直接用
local_head = {n: umf(pose[n].head) for n in names if n in pose}
local_tail = {n: umf(pose[n].tail) for n in names if n in pose}

foot_keys = [n for n in names if any(k in n.lower() for k in (
    "foot_", "ball_", "toe_"))]
ground = min(local_head[n].y for n in foot_keys) if foot_keys else 0.0
shift = -ground
for n in names:
    local_head[n] = local_head[n] + Vector((0, shift, 0))
    local_tail[n] = local_tail[n] + Vector((0, shift, 0))

# 头顶参考：优先用 FACIAL_C_Skull（头骨顶点），否则用 head + 0.18m
skull_pos = local_head.get("FACIAL_C_Skull")
head_pos = local_head.get("head")
if skull_pos is not None:
    mesh_top = float(skull_pos.y)
elif head_pos is not None:
    mesh_top = float(head_pos.y + 0.18)
else:
    mesh_top = None
mesh_h = None

# ---------------------------------------------------------------------------
# 2) 分类与层级
# ---------------------------------------------------------------------------
import re

def category(n):
    ln = n.lower()
    if ln.startswith("facial_"):
        return "facial"
    if ln.startswith("ctrl_"):
        return "ctrl"
    if re.match(r"^(thumb|index|middle|ring|pinky)_0[1-3]_[lr]$", ln):
        return "finger_core"
    if re.search(r"(thumb|index|middle|ring|pinky|metacarpal)", ln):
        return "finger_helper"
    if "twist" in ln:
        return "twist"
    if "corrective" in ln:
        return "corrective"
    if re.search(r"(toe|ball)", ln):
        return "toe"
    if ln in ("root", "pelvis", "head", "neck_01", "neck_02") or ln.startswith("spine_") \
            or re.match(r"^(clavicle|upperarm|lowerarm|hand|thigh|calf|foot)_[lr]$", ln):
        return "body_core"
    return "body_helper"

cats = {}
for n in names:
    cats.setdefault(category(n), []).append(n)

children = {n: [] for n in names}
for n in names:
    p = by[n].parent.name if by[n].parent else None
    if p:
        children[p].append(n)

def tree(n, depth=0, maxdepth=6):
    lines = ["  " * depth + n]
    if depth < maxdepth:
        for c in children.get(n, [])[:12]:
            lines.extend(tree(c, depth + 1, maxdepth))
    return lines


# ---------------------------------------------------------------------------
# 3) 关键关节与角度/长度
# ---------------------------------------------------------------------------
def head(n):
    return local_head[n]

def vec(a, b):
    return local_head[b] - local_head[a]

def ang_between(v1, v2):
    if v1.length < 1e-9 or v2.length < 1e-9:
        return None
    c = max(-1.0, min(1.0, v1.normalized().dot(v2.normalized())))
    return round(math.degrees(math.acos(c)), 2)

def below_horizontal(v):
    if v.length < 1e-9:
        return None
    return round(math.degrees(math.atan2(-v.y, math.hypot(v.x, v.z))), 2)

angles = {}
for side in ("l", "r"):
    ua, la, hd = f"upperarm_{side}", f"lowerarm_{side}", f"hand_{side}"
    th, ca, ft = f"thigh_{side}", f"calf_{side}", f"foot_{side}"
    cl = f"clavicle_{side}"
    if all(n in by for n in (ua, la, hd)):
        angles[f"shoulder_down_{side}"] = below_horizontal(vec(ua, la))
        angles[f"upperarm_len_{side}"] = round((head(la) - head(ua)).length, 5)
        angles[f"forearm_len_{side}"] = round((head(hd) - head(la)).length, 5)
        angles[f"elbow_bend_{side}"] = ang_between(vec(ua, la), vec(la, hd))
    if all(n in by for n in (th, ca, ft)):
        angles[f"thigh_len_{side}"] = round((head(ca) - head(th)).length, 5)
        angles[f"shin_len_{side}"] = round((head(ft) - head(ca)).length, 5)
        angles[f"knee_bend_{side}"] = ang_between(vec(th, ca), vec(ca, ft))
    if all(n in by for n in (cl, ua)):
        angles[f"clavicle_len_{side}"] = round((head(ua) - head(cl)).length, 5)
        angles[f"clavicle_vs_horizontal_{side}"] = below_horizontal(vec(cl, ua))

angles["spine_total_vs_vertical"] = ang_between(
    vec("pelvis", "spine_05"), Vector((0, 1, 0))) if all(n in by for n in ("pelvis", "spine_05")) else None
angles["neck_vs_vertical"] = ang_between(
    vec("neck_01", "neck_02"), Vector((0, 1, 0))) if all(n in by for n in ("neck_01", "neck_02")) else None
if all(n in by for n in ("foot_l", "ball_l")):
    angles["foot_vs_horizontal_l"] = round(math.degrees(math.asin(
        max(-1, min(1, vec("foot_l", "ball_l").normalized().y)))), 2)
if all(n in by for n in ("foot_r", "ball_r")):
    angles["foot_vs_horizontal_r"] = round(math.degrees(math.asin(
        max(-1, min(1, vec("foot_r", "ball_r").normalized().y)))), 2)

# 对称性
sym = []
for n in names:
    if n.endswith("_l"):
        r = n[:-2] + "_r"
        if r in by:
            hl, hr = head(n), head(r)
            sym.append((n, r, round(float(hl.x + hr.x), 4), round(float(hl.y - hr.y), 4),
                        round(float(hl.z - hr.z), 4)))

# ---------------------------------------------------------------------------
# 4) 映射到 CST（core 30 + std 30 手指 + full 3 面部）
# ---------------------------------------------------------------------------
cst_template = load_cst_template("full", include_markers=True)
tpl_names = [j.name for j in cst_template.joints]
pos = {}

# core
pos["motion_root"] = Vector((0, 0, 0))
pos["Hips"] = head("pelvis")
pos["Spine1"] = head("spine_01")
pos["Spine2"] = head("spine_03")
pos["Spine3"] = head("spine_05")
pos["Neck"] = head("neck_01")
pos["Head"] = head("head")
head_top = (mesh_top if mesh_top else head("head").y + 0.18)
pos["HeadEnd"] = Vector((head("head").x, head_top, head("head").z))
for side, S in (("l", "L"), ("r", "R")):
    pos[f"Clavicle_{S}"] = head(f"clavicle_{side}")
    pos[f"UpperArm_{S}"] = head(f"upperarm_{side}")
    pos[f"LowerArm_{S}"] = head(f"lowerarm_{side}")
    pos[f"Hand_{S}"] = head(f"hand_{side}")
    # HandEnd：掌指关节（finger base）作为手掌末端
    if f"middle_01_{side}" in by:
        pos[f"HandEnd_{S}"] = head(f"middle_01_{side}")
    else:
        pos[f"HandEnd_{S}"] = head(f"hand_{side}") + Vector((0, -0.09 if side == "l" else 0.09, 0))
    pos[f"Thigh_{S}"] = head(f"thigh_{side}")
    pos[f"Calf_{S}"] = head(f"calf_{side}")
    pos[f"Foot_{S}"] = head(f"foot_{side}")
    pos[f"Ball_{S}"] = head(f"ball_{side}")
    # Toe：中趾末端
    toe = f"middletoe_02_{side}"
    if toe in by:
        pos[f"Toe_{S}"] = local_tail[toe]
    elif f"bigtoe_02_{side}" in by:
        pos[f"Toe_{S}"] = local_tail[f"bigtoe_02_{side}"]
    else:
        pos[f"Toe_{S}"] = head(f"ball_{side}") + Vector((0, 0, -0.05))
    # Heel：脚踝向后 7cm、贴地
    fwd = head(f"ball_{side}") - head(f"foot_{side}")
    fwd.y = 0
    if fwd.length > 1e-6:
        fwd.normalize()
    pos[f"Heel_{S}"] = head(f"foot_{side}") - fwd * 0.07
    pos[f"Heel_{S}"].y = 0.0

# fingers
FINGER_MAP = [("Thumb", "thumb"), ("Index", "index"), ("Middle", "middle"),
              ("Ring", "ring"), ("Pinky", "pinky")]
for side, S in (("l", "L"), ("r", "R")):
    for cst_f, src_f in FINGER_MAP:
        for k in (1, 2, 3):
            src = f"{src_f}_{k:02d}_{side}"
            if src in by:
                pos[f"{cst_f}{k}_{S}"] = head(src)
            else:
                # 缺失时按父级方向延长 0.03
                parent = f"{cst_f}{k-1}_{S}" if k > 1 else f"Hand_{S}"
                pos[f"{cst_f}{k}_{S}"] = pos[parent] + Vector((0, 0.03, 0)) * (1 if side == "l" else -1)

# face
pos["Eye_L"] = head("FACIAL_L_Eye") if "FACIAL_L_Eye" in by else head("head")
pos["Eye_R"] = head("FACIAL_R_Eye") if "FACIAL_R_Eye" in by else head("head")
pos["Jaw"] = head("FACIAL_C_Jaw") if "FACIAL_C_Jaw" in by else head("head")

unmapped = [n for n in tpl_names if n not in pos]
missing_src = {}
for j in cst_template.joints:
    if j.name not in pos:
        missing_src[j.name] = None

# 构建 CST A-pose 骨架（rest_q = identity，位置真实）
def skeleton_from_positions(world_pos):
    js = []
    for j in cst_template.joints:
        nj = Joint(name=j.name, parent=j.parent, semantic=j.semantic,
                   side=j.side, role=j.role, skinning=j.skinning, tier=j.tier)
        if j.parent is None:
            nj.rest_t = Vector((0, 0, 0))
        else:
            nj.rest_t = world_pos[j.name] - world_pos[j.parent]
        nj.rest_q = IDENTITY_Q.copy()
        js.append(nj)
    return Skeleton(js, "CST-1.0", cst_template.world)

cst_a = skeleton_from_positions(pos)
worlds_a, pos_a = cst_a.fk()

# 6) T-pose：把手臂旋转到水平（±X）
tpose_local = derive_tpose(cst_a)
arr = [tpose_local[j.name].copy() for j in cst_a.joints]
worlds_t, pos_t = cst_a.fk(np.array(arr))
pos_t_map = {j.name: pos_t[cst_a.index[j.name]] for j in cst_a.joints}
cst_t = skeleton_from_positions(pos_t_map)
_, fk_t = cst_t.fk()

# T-pose 局部旋转角
def quat_angle_deg(q):
    w = max(-1.0, min(1.0, abs(float(q[3]))))
    return round(math.degrees(2 * math.acos(w)), 3)

tpose_rot_deg = {n: quat_angle_deg(q) for n, q in tpose_local.items()
                 if quat_angle_deg(q) > 0.01}

# 世界空间 A->T 的角度（每根核心骨骼）
def world_rot(skel, idx, local_rots):
    q = IDENTITY_Q.copy()
    chain = []
    j = skel.joints[idx]
    while j is not None:
        chain.append(j.name)
        j = skel.by_name[j.parent] if j.parent else None
    for n in reversed(chain):
        q = q_mul(q, skel.by_name[n].rest_q)
        q = q_mul(q, local_rots[n])
    return q

a_rot = {n: world_rot(cst_a, cst_a.index[n], {j.name: IDENTITY_Q.copy() for j in cst_a.joints}) for n in cst_a.names}
t_rot = {}
for n in cst_a.names:
    t_rot[n] = world_rot(cst_a, cst_a.index[n], tpose_local)

delta_deg = {}
for n in tpl_names:
    d = quat_angle_deg(q_mul(q_conj(a_rot[n]), t_rot[n]))
    if d > 0.01:
        delta_deg[n] = d

# 7) 体形测量
mob = measure_morphology(cst_a)
mob_t = measure_morphology(cst_t)

# 8) 分类统计 & 映射
report = {
    "source": {
        "file": fbx,
        "armature": arm.name,
        "bone_count": len(bones),
        "mesh_count": sum(1 for o in bpy.data.objects if o.type == "MESH"),
        "height_m": round(float(mesh_top), 4) if mesh_top else None,
        "armature_scale": [round(float(v), 5) for v in arm.matrix_world.to_scale()],
        "categories": {k: len(v) for k, v in sorted(cats.items())},
        "roots": [n for n in names if by[n].parent is None],
        "tree": tree("root", 0, 5),
    },
    "angles_deg": angles,
    "symmetry": {
        "pair_count": len(sym),
        "max_abs_x_sum": round(max(abs(s[2]) for s in sym), 5) if sym else None,
        "samples": [{"l": s[0], "r": s[1], "x_sum": s[2]} for s in sym[:12]],
    },
    "cst": {
        "template_joints": len(tpl_names),
        "mapped_joints": len(pos),
        "mapping": {name: None for name in tpl_names},
        "a_pose": {n: [round(float(v), 5) for v in pos_a[cst_a.index[n]]] for n in tpl_names},
        "t_pose": {n: [round(float(v), 5) for v in fk_t[cst_t.index[n]]] for n in tpl_names},
        "tpose_local_rot_deg": tpose_rot_deg,
        "a_to_t_world_delta_deg": delta_deg,
    },
    "morphology_a_pose": mob,
    "morphology_t_pose": mob_t,
}
# 映射来源（CST -> MetaHuman）
MAP_SRC = {
    "motion_root": None, "Hips": "pelvis",
    "Spine1": "spine_01", "Spine2": "spine_03", "Spine3": "spine_05",
    "Neck": "neck_01", "Head": "head", "HeadEnd": "mesh_top",
    "Clavicle_L": "clavicle_l", "UpperArm_L": "upperarm_l",
    "LowerArm_L": "lowerarm_l", "Hand_L": "hand_l", "HandEnd_L": "middle_01_l",
    "Thigh_L": "thigh_l", "Calf_L": "calf_l", "Foot_L": "foot_l",
    "Ball_L": "ball_l", "Toe_L": "middletoe_02_l.tail", "Heel_L": "synthetic",
    "Clavicle_R": "clavicle_r", "UpperArm_R": "upperarm_r",
    "LowerArm_R": "lowerarm_r", "Hand_R": "hand_r", "HandEnd_R": "middle_01_r",
    "Thigh_R": "thigh_r", "Calf_R": "calf_r", "Foot_R": "foot_r",
    "Ball_R": "ball_r", "Toe_R": "middletoe_02_r.tail", "Heel_R": "synthetic",
    "Eye_L": "FACIAL_L_Eye", "Eye_R": "FACIAL_R_Eye", "Jaw": "FACIAL_C_Jaw",
}
for cst_f, src_f in FINGER_MAP:
    for k in (1, 2, 3):
        MAP_SRC[f"{cst_f}{k}_L"] = f"{src_f}_{k:02d}_l"
        MAP_SRC[f"{cst_f}{k}_R"] = f"{src_f}_{k:02d}_r"
report["cst"]["mapping"] = {n: MAP_SRC.get(n) for n in tpl_names}

with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(report, fh, ensure_ascii=False, indent=2)

print("SOURCE bones", len(bones), "meshes", report["source"]["mesh_count"],
      "height_m", report["source"]["height_m"])
print("CATEGORIES", json.dumps(report["source"]["categories"], ensure_ascii=False))
print("ANGLES", json.dumps(angles, ensure_ascii=False))
print("SYMMETRY pairs", len(sym), "max_x_sum", report["symmetry"]["max_abs_x_sum"])
print("CST mapped", len(pos), "/", len(tpl_names), "unmapped", unmapped)
print("MORPH", json.dumps({k: mob[k] for k in ("height_m", "gender", "body_type", "has_fingers", "has_toes", "has_face")}, ensure_ascii=False))
print("LIMBS", json.dumps(mob["limb_lengths_m"], ensure_ascii=False))
print("TPOSE_DELTA_DEG", json.dumps(delta_deg, ensure_ascii=False))
print("WROTE", out_json)
