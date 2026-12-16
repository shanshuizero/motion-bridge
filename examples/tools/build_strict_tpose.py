"""build_strict_tpose.py — 从 MetaHuman 模块记录生成“严格 T-pose”（腿竖直、手臂水平、脚贴地）。

输入：umf-data/metahuman/metahuman_cst_modules.json
输出：
  - MetaHuman_strict_Tpose.fbx      全量 1185 骨骼严格 T-pose
  - CST_metahuman_strict_Tpose.fbx  CST 63 关节严格 T-pose
  - strict_tpose.json               指标/位置/局部变换

用法：
  blender -b --factory-startup -P build_strict_tpose.py -- <modules.json> <out_dir>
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
                      q_conj, q_from_matrix, q_from_to, q_mul, q_norm, q_to_matrix)

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
modules_path, out_dir = Path(argv[0]), Path(argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
rec = json.loads(modules_path.read_text(encoding="utf-8"))
bones = {b["name"]: b for b in rec["bones"]}
names = [b["name"] for b in rec["bones"]]


def build_skel(pose: str) -> Skeleton:
    joints = []
    for n in names:
        b = bones[n]
        tq = b[f"{pose}_pose"]
        joints.append(Joint(name=n, parent=b["parent"],
                            rest_t=np.array(tq["t"], dtype=float),
                            rest_q=np.array(tq["q"], dtype=float)))
    return Skeleton(joints, "MetaHuman-full", None)


def fk(skel: Skeleton, local_rot: dict):
    arr = np.array([local_rot[n] for n in skel.names], dtype=float)
    return skel.fk(arr)


def aim(skel: Skeleton, local_rot: dict, bone: str, target, child: str) -> None:
    worlds, pos = fk(skel, local_rot)
    i = skel.index[bone]
    b = skel.by_name[bone]
    parent = b.parent
    p_world = q_from_matrix(worlds[skel.index[parent]][:3, :3]) if parent else IDENTITY_Q
    cur_world = q_from_matrix(worlds[i][:3, :3])
    cur = Vector(pos[skel.index[child]] - pos[i])
    if cur.length < 1e-9:
        return
    swing = q_from_to(np.array(cur.normalized()), np.array(target, dtype=float))
    new_world = q_mul(swing, cur_world)
    rest_q = np.asarray(b.rest_q, dtype=float)
    local_rot[bone] = q_norm(q_mul(q_conj(rest_q), q_mul(q_conj(np.array(p_world)), new_world)))


def skel_from_world(positions: dict, rotations: dict) -> Skeleton:
    joints = []
    for n in names:
        b = bones[n]
        parent = b["parent"]
        rq = np.asarray(rotations[n], dtype=float)
        if parent is None:
            rt = np.asarray(positions[n], dtype=float)
        else:
            prq = np.asarray(rotations[parent], dtype=float)
            d = np.asarray(positions[n], dtype=float) - np.asarray(positions[parent], dtype=float)
            rt = q_to_matrix(q_conj(prq)) @ d
        joints.append(Joint(name=n, parent=parent, rest_t=rt, rest_q=rq))
    return Skeleton(joints, "MetaHuman-strict-T", None)


# 1) A-pose -> 严格 T-pose
skel_a = build_skel("a")
local = {n: IDENTITY_Q.copy() for n in names}

# 脊柱/颈：竖直向上
for bone, child in [("spine_01", "spine_02"), ("spine_02", "spine_03"),
                    ("spine_03", "spine_04"), ("spine_04", "spine_05"),
                    ("spine_05", "neck_01"), ("neck_01", "neck_02"),
                    ("neck_02", "head")]:
    if bone in skel_a.index and child in skel_a.index:
        aim(skel_a, local, bone, (0, 1, 0), child)

# 手臂：水平 ±X
for side, sign in (("l", 1.0), ("r", -1.0)):
    for bone, child in [(f"upperarm_{side}", f"lowerarm_{side}"),
                        (f"lowerarm_{side}", f"hand_{side}"),
                        (f"hand_{side}", f"middle_01_{side}")]:
        if bone in skel_a.index and child in skel_a.index:
            aim(skel_a, local, bone, (sign, 0, 0), child)

# 腿：竖直向下（脚保留 bind 角，随后整体落地）
for side in ("l", "r"):
    for bone, child in [(f"thigh_{side}", f"calf_{side}"),
                        (f"calf_{side}", f"foot_{side}")]:
        if bone in skel_a.index and child in skel_a.index:
            aim(skel_a, local, bone, (0, -1, 0), child)

worlds, pos = fk(skel_a, local)
wrot = {n: q_from_matrix(worlds[skel_a.index[n]][:3, :3]) for n in names}
wpos = {n: np.array(pos[skel_a.index[n]]) for n in names}

# 2) 落地
foot_keys = [n for n in names if any(k in n.lower() for k in ("foot_", "ball_", "toe_"))]
ground = min(float(wpos[n][1]) for n in foot_keys) if foot_keys else 0.0
for n in names:
    wpos[n] = wpos[n] - np.array([0.0, ground, 0.0])

skel_t = skel_from_world(wpos, wrot)
worlds_t, pos_t = skel_t.fk()

# 3) 指标
def angle(a, b, c):
    v1 = pos_t[skel_t.index[a]] - pos_t[skel_t.index[b]]
    v2 = pos_t[skel_t.index[c]] - pos_t[skel_t.index[b]]
    return round(180.0 - math.degrees(math.acos(max(-1, min(1,
        float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)))))), 2)


def below_h(v):
    return round(math.degrees(math.atan2(-float(v[1]), float(np.hypot(v[0], v[2])))), 2)


metrics = {}
for s in ("l", "r"):
    sh = pos_t[skel_t.index[f"upperarm_{s}"]] - pos_t[skel_t.index[f"lowerarm_{s}"]]
    metrics[f"shoulder_down_{s}"] = below_h(-sh)
    metrics[f"elbow_bend_{s}"] = angle(f"upperarm_{s}", f"lowerarm_{s}", f"hand_{s}")
    thigh_v = pos_t[skel_t.index[f"calf_{s}"]] - pos_t[skel_t.index[f"thigh_{s}"]]
    metrics[f"thigh_from_vertical_{s}"] = round(math.degrees(math.acos(
        max(-1, min(1, abs(float(thigh_v[1]) / (np.linalg.norm(thigh_v) + 1e-12)))))), 2)
    metrics[f"knee_bend_{s}"] = angle(f"thigh_{s}", f"calf_{s}", f"foot_{s}")
metrics["ground_min_m"] = round(float(min(wpos[n][1] for n in foot_keys)), 6)
# 对称（核心命名 _l/_r）
sym = []
for n in names:
    if n.endswith("_l"):
        r = n[:-2] + "_r"
        if r in wpos:
            sym.append((n, r, np.array(wpos[n]), np.array(wpos[r])))
metrics["symmetry_pairs"] = len(sym)
metrics["symmetry_max_non_lateral_m"] = round(float(max(
    max(abs(a[2][i] - a[3][i]) for i in (0, 2)) for a in sym)), 6) if sym else None

# 用 wpos 重算指标（导出/评估都直接用严格 T 世界位置）
def _angle_w(a, b, c):
    v1 = np.array(wpos[a]) - np.array(wpos[b])
    v2 = np.array(wpos[c]) - np.array(wpos[b])
    return round(180.0 - math.degrees(math.acos(max(-1, min(1,
        float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)))))), 2)


def _below_h_w(a, b):
    v = np.array(wpos[b]) - np.array(wpos[a])
    return round(math.degrees(math.atan2(-float(v[1]), float(np.hypot(v[0], v[2])))), 2)


for s in ("l", "r"):
    metrics[f"shoulder_down_{s}"] = _below_h_w(f"upperarm_{s}", f"lowerarm_{s}")
    metrics[f"elbow_bend_{s}"] = _angle_w(f"upperarm_{s}", f"lowerarm_{s}", f"hand_{s}")
    metrics[f"knee_bend_{s}"] = _angle_w(f"thigh_{s}", f"calf_{s}", f"foot_{s}")
    thigh_v = np.array(wpos[f"calf_{s}"]) - np.array(wpos[f"thigh_{s}"])
    metrics[f"thigh_from_vertical_{s}"] = round(math.degrees(math.acos(
        max(-1, min(1, abs(float(thigh_v[1]) / (np.linalg.norm(thigh_v) + 1e-12)))))), 2)
if sym:
    metrics["symmetry_max_non_lateral_m"] = round(float(max(
        max(abs(a[2][1] - a[3][1]), abs(a[2][2] - a[3][2])) for a in sym)), 6)
    metrics["symmetry_max_lateral_sum_m"] = round(float(max(
        abs(a[2][0] + a[3][0]) for a in sym)), 6)

report = {
    "source": str(modules_path),
    "ground_shift_m": round(float(ground), 6),
    "metrics": metrics,
    "bones": [{"name": n, "parent": bones[n]["parent"],
               "world": [round(float(v), 6) for v in wpos[n]],
               "q": [round(float(v), 6) for v in wrot[n]]} for n in names],
}
(out_dir / "strict_tpose.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print("STRICT_METRICS", json.dumps(metrics, ensure_ascii=False))


def to_blender(p):
    return Vector((float(p[0]), -float(p[2]), float(p[1])))


def export_armature(arm_name, joints, fbx_path, blend_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    ad = bpy.data.armatures.new(arm_name)
    ob = bpy.data.objects.new(arm_name, ad)
    sc.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.show_in_front = True
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = {}
    heads = {j["name"]: to_blender(j["world"]) for j in joints}
    children = {j["name"]: [] for j in joints}
    for j in joints:
        if j["parent"]:
            children[j["parent"]].append(j["name"])
    for j in joints:
        eb = ad.edit_bones.new(j["name"])
        eb.head = heads[j["name"]]
        eb.use_deform = j.get("deform", True)
        ebs[j["name"]] = eb
    for j in joints:
        eb = ebs[j["name"]]
        kids = children[j["name"]]
        eb.tail = heads[kids[0]] if kids else eb.head + Vector((0, 0, 0.02))
        if j["parent"]:
            eb.parent = ebs[j["parent"]]
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.export_scene.fbx(filepath=str(fbx_path), use_selection=True,
                             object_types={"ARMATURE"}, apply_unit_scale=True,
                             apply_scale_options="FBX_SCALE_UNITS", axis_forward="-Z",
                             axis_up="Y", add_leaf_bones=False, primary_bone_axis="Y",
                             secondary_bone_axis="X", bake_anim=False,
                             use_armature_deform_only=False, use_custom_props=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))


# 全量 1185 骨骼
full_joints = [{"name": n, "parent": bones[n]["parent"],
                "world": [float(v) for v in wpos[n]], "deform": bones[n]["deform"]} for n in names]
export_armature("MetaHuman_strict_T", full_joints,
                out_dir / "MetaHuman_strict_Tpose.fbx", out_dir / "MetaHuman_strict_Tpose.blend")
print("EXPORTED", out_dir / "MetaHuman_strict_Tpose.fbx")

# CST 63 关节
tpl = load_cst_template("full", include_markers=True)
slots = rec["cst_slots"]
cst_pos = {}
cst_q = {}
for j in tpl.joints:
    src = slots.get(j.name)
    if src and src in wpos:
        cst_pos[j.name] = np.array(wpos[src])
        cst_q[j.name] = np.array(wrot[src])
# 合成标记
cst_pos["motion_root"] = np.zeros(3)
cst_q["motion_root"] = IDENTITY_Q.copy()
head = wpos.get("head")
skull = wpos.get("FACIAL_C_Skull")
if "HeadEnd" not in cst_pos and head is not None:
    cst_pos["HeadEnd"] = np.array([head[0], skull[1] if skull is not None else head[1] + 0.18, head[2]])
    cst_q["HeadEnd"] = IDENTITY_Q.copy()
for s, S in (("l", "L"), ("r", "R")):
    foot = wpos.get(f"foot_{s}")
    ball = wpos.get(f"ball_{s}")
    if foot is not None and ball is not None:
        fwd = ball - foot
        fwd[1] = 0
        n = np.linalg.norm(fwd)
        if n > 1e-9:
            fwd /= n
        cst_pos[f"Heel_{S}"] = np.array([foot[0] - fwd[0] * 0.07, 0.0, foot[2] - fwd[2] * 0.07])
        cst_q[f"Heel_{S}"] = IDENTITY_Q.copy()

# 构造 CST 局部变换（保持 rest_q，便于 retarget 使用）
cst_skel_joints = []
for j in tpl.joints:
    p = j.parent
    if p is None:
        rt = cst_pos[j.name]
        rq = cst_q[j.name]
    else:
        prq = cst_q[p]
        rt = q_to_matrix(q_conj(prq)) @ (cst_pos[j.name] - cst_pos[p])
        rq = q_mul(q_conj(prq), cst_q[j.name])
    cst_skel_joints.append(Joint(name=j.name, parent=p, rest_t=rt, rest_q=rq))
cst_skel = Skeleton(cst_skel_joints, "CST-1.0", tpl.world)
_, cst_fk = cst_skel.fk()
cst_export = [{"name": j.name, "parent": j.parent,
               "world": [float(v) for v in cst_fk[cst_skel.index[j.name]]],
               "deform": j.name not in ("motion_root", "HeadEnd", "HandEnd_L", "HandEnd_R",
                                        "Toe_L", "Toe_R", "Heel_L", "Heel_R")} for j in tpl.joints]
export_armature("CST_metahuman_strict_T", cst_export,
                out_dir / "CST_metahuman_strict_Tpose.fbx", out_dir / "CST_metahuman_strict_Tpose.blend")
print("EXPORTED", out_dir / "CST_metahuman_strict_Tpose.fbx")
