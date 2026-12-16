"""umf.core — CST 骨架模型、四元数数学、FK、T-pose、体形测量。

约定：
  - 坐标系：右手、Y-up、+Z 朝前、X 指向角色左侧（与 UMF 1.1 一致）
  - 单位：米
  - 四元数：xyzw，单位四元数，w = 实部
  - 局部变换：rest_t/rest_q（bind 相对父） + 动画 local_rotation（绝对局部旋转）
    world_j = world_parent @ T(rest_t) @ R(rest_q) @ R(local_rotation)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIR = REPO_ROOT / "schema"
CST_TEMPLATE_PATH = SCHEMA_DIR / "canonical-skeleton.template.json"

# ---------------------------------------------------------------------------
# 四元数 (xyzw)
# ---------------------------------------------------------------------------
IDENTITY_Q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def q_norm(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else IDENTITY_Q.copy()


def q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=np.float64)


def q_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def q_axis_angle(axis: str, angle: float) -> np.ndarray:
    h = 0.5 * angle
    s = math.sin(h)
    if axis.upper() == "X":
        return np.array([s, 0.0, 0.0, math.cos(h)])
    if axis.upper() == "Y":
        return np.array([0.0, s, 0.0, math.cos(h)])
    return np.array([0.0, 0.0, s, math.cos(h)])


def q_from_euler_channels(order: Sequence[str], angles: Sequence[float]) -> np.ndarray:
    """BVH 通道顺序：按文件列出的顺序做矩阵右乘（R = R1 @ R2 @ ...）。"""
    q = IDENTITY_Q.copy()
    for axis, ang in zip(order, angles):
        q = q_mul(q, q_axis_angle(axis, ang))
    return q_norm(q)


def q_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q_norm(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ], dtype=np.float64)


def q_from_matrix(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    if q[3] < 0:  # 统一 w>=0，便于比较/存储
        q = -q
    return q_norm(q)


def q_slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    a = q_norm(a)
    b = q_norm(b)
    d = float(np.dot(a, b))
    if d < 0:
        b = -b
        d = -d
    if d > 0.9995:
        return q_norm(a + t * (b - a))
    th = math.acos(max(-1.0, min(1.0, d)))
    s = math.sin(th)
    return q_norm(a * (math.sin((1 - t) * th) / s) + b * (math.sin(t * th) / s))


def q_from_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """最短弧：把单位向量 a 转到 b。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    d = float(np.dot(a, b))
    if d < -0.999999:
        axis = np.cross(a, np.array([0.0, 1.0, 0.0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, np.array([1.0, 0.0, 0.0]))
        axis /= np.linalg.norm(axis)
        return np.array([axis[0], axis[1], axis[2], 0.0], dtype=np.float64)
    axis = np.cross(a, b)
    q = np.array([axis[0], axis[1], axis[2], 1.0 + d], dtype=np.float64)
    return q_norm(q)


def q_swing_twist(q: np.ndarray, axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    proj = float(np.dot(q[:3], axis))
    twist = np.array([axis[0] * proj, axis[1] * proj, axis[2] * proj, q[3]], dtype=np.float64)
    twist = q_norm(twist)
    swing = q_mul(q, q_conj(twist))
    return q_norm(swing), twist


def mat4(rot: np.ndarray, trans: Sequence[float]) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = np.asarray(trans, dtype=np.float64)
    return m


def mat4_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b


# ---------------------------------------------------------------------------
# 关节 / 骨架
# ---------------------------------------------------------------------------
@dataclass
class Joint:
    name: str
    parent: Optional[str]
    semantic: str = ""
    side: str = "center"
    role: str = "deform"          # root | deform | tip | helper
    skinning: bool = True
    rest_t: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rest_q: np.ndarray = field(default_factory=lambda: IDENTITY_Q.copy())
    tier: str = "core"
    source_name: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "name": self.name, "parent": self.parent, "semantic": self.semantic,
            "side": self.side, "role": self.role, "skinning": self.skinning,
            "tier": self.tier,
            "rest": {"t": [round(float(v), 6) for v in self.rest_t],
                     "q": [round(float(v), 6) for v in self.rest_q]},
            "source_name": self.source_name,
        }


class Skeleton:
    """CST 拓扑的骨架实例（每个角色一份 rest/bind 数据）。"""

    def __init__(self, joints: List[Joint], template_id: str = "CST-1.0",
                 world: Optional[dict] = None):
        self.joints = joints
        self.template_id = template_id
        self.world = world or {"up_axis": "Y", "forward_axis": "Z",
                                "handedness": "right", "unit": "m"}
        self.index = {j.name: i for i, j in enumerate(joints)}
        self.by_name = {j.name: j for j in joints}
        for j in joints:
            if j.parent is not None and j.parent not in self.index:
                raise ValueError(f"关节 {j.name} 的父级 {j.parent} 不存在")
        self._order = self._topo_order()

    def _topo_order(self) -> List[int]:
        seen, order = set(), []

        def visit(i: int) -> None:
            if i in seen:
                return
            j = self.joints[i]
            if j.parent is not None:
                visit(self.index[j.parent])
            seen.add(i)
            order.append(i)

        for i in range(len(self.joints)):
            visit(i)
        return order

    @property
    def names(self) -> List[str]:
        return [j.name for j in self.joints]

    def children(self, name: str) -> List[str]:
        return [j.name for j in self.joints if j.parent == name]

    def chain(self, tip: str) -> List[str]:
        out = []
        cur: Optional[str] = tip
        while cur is not None:
            out.append(cur)
            cur = self.by_name[cur].parent
        return list(reversed(out))

    def fk(self, local_rotation: Optional[np.ndarray] = None,
           root_translation: Optional[np.ndarray] = None,
           root_rotation: Optional[np.ndarray] = None,
           local_translation: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """返回 (world_matrices [J,4,4], positions [J,3])。"""
        J = len(self.joints)
        if local_rotation is None:
            local_rotation = np.tile(IDENTITY_Q, (J, 1))
        local_rotation = np.asarray(local_rotation, dtype=np.float64)
        worlds = np.tile(np.eye(4), (J, 1, 1))
        for i in self._order:
            j = self.joints[i]
            q = q_mul(np.asarray(j.rest_q, dtype=np.float64), local_rotation[i])
            offset = j.rest_t if local_translation is None else j.rest_t + local_translation[i]
            local = mat4(q_to_matrix(q), offset)
            if j.parent is None:
                if root_translation is not None:
                    local[:3, 3] = np.asarray(root_translation, dtype=np.float64)
                if root_rotation is not None:
                    local[:3, :3] = q_to_matrix(root_rotation) @ local[:3, :3]
                worlds[i] = local
            else:
                worlds[i] = worlds[self.index[j.parent]] @ local
        return worlds, worlds[:, :3, 3]

    def fk_sequence(self, local_rotation: np.ndarray,
                    root_translation: Optional[np.ndarray] = None,
                    root_rotation: Optional[np.ndarray] = None,
                    local_translation: Optional[np.ndarray] = None
                    ) -> Tuple[np.ndarray, np.ndarray]:
        """批量 FK：local_rotation [T,J,4] -> (worlds [T,J,4,4], positions [T,J,3])。"""
        lr = np.asarray(local_rotation, dtype=np.float64)
        T, J = lr.shape[0], len(self.joints)
        worlds = np.zeros((T, J, 4, 4))
        pos = np.zeros((T, J, 3))
        for t in range(T):
            w, p = self.fk(lr[t],
                           None if root_translation is None else np.asarray(root_translation)[t],
                           None if root_rotation is None else np.asarray(root_rotation)[t],
                           None if local_translation is None else local_translation[t])
            worlds[t] = w
            pos[t] = p
        return worlds, pos

    def bone_lengths(self) -> Dict[str, float]:
        return {j.name: float(np.linalg.norm(j.rest_t)) for j in self.joints}

    def to_dict(self) -> dict:
        return {"template_id": self.template_id, "world": self.world,
                "joints": [j.to_dict() for j in self.joints]}

    @classmethod
    def from_dict(cls, d: dict) -> "Skeleton":
        joints = []
        for jd in d["joints"]:
            joints.append(Joint(
                name=jd["name"], parent=jd.get("parent"),
                semantic=jd.get("semantic", ""), side=jd.get("side", "center"),
                role=jd.get("role", "deform"), skinning=jd.get("skinning", True),
                tier=jd.get("tier", "core"),
                rest_t=np.array(jd["rest"]["t"], dtype=np.float64),
                rest_q=np.array(jd["rest"]["q"], dtype=np.float64),
                source_name=jd.get("source_name"),
            ))
        return cls(joints, d.get("template_id", "CST-1.0"), d.get("world"))


def load_cst_template(tier: str = "core", include_markers: bool = True) -> Skeleton:
    """从 schema/canonical-skeleton.template.json 构建 CST 骨架（默认 core 级）。"""
    data = json.loads(CST_TEMPLATE_PATH.read_text(encoding="utf-8"))
    tier_rank = {"core": 0, "std": 1, "full": 2}
    limit = tier_rank[tier]
    joints: List[Joint] = []
    for jd in data["joints"]:
        rank = tier_rank.get(jd.get("tier", "core"), 0)
        if rank > limit:
            continue
        role = jd.get("role", "deform")
        if role == "tip" and not include_markers:
            continue
        joints.append(Joint(
            name=jd["name"], parent=jd.get("parent"), semantic=jd.get("semantic", ""),
            side=jd.get("side", "center"), role=role,
            skinning=jd.get("skinning", True), tier=jd.get("tier", "core"),
            rest_t=np.array(jd["rest"]["t"], dtype=np.float64),
            rest_q=np.array(jd["rest"]["q"], dtype=np.float64),
        ))
    return Skeleton(joints, data.get("template_id", "CST-1.0"))


# ---------------------------------------------------------------------------
# T-pose 推导
# ---------------------------------------------------------------------------
ARM_CHAIN = ["Clavicle_{s}", "UpperArm_{s}", "LowerArm_{s}", "Hand_{s}"]
LEG_CHAIN = ["Thigh_{s}", "Calf_{s}", "Foot_{s}", "Ball_{s}"]


def derive_tpose(skel: Skeleton) -> Dict[str, np.ndarray]:
    """把 bind pose 的左右手臂摆成水平 T-pose（腿保持垂直）。

    返回 {joint_name: local_rotation}，其余关节为 identity。
    """
    local_rot = {j.name: IDENTITY_Q.copy() for j in skel.joints}

    def current_worlds() -> np.ndarray:
        arr = np.array([local_rot[j.name] for j in skel.joints], dtype=np.float64)
        worlds, _ = skel.fk(arr)
        return worlds

    def set_aim(name: str, target_dir: np.ndarray, roll_ref: Optional[np.ndarray] = None) -> None:
        worlds = current_worlds()
        i = skel.index[name]
        parent = skel.by_name[name].parent
        parent_world = (q_from_matrix(worlds[skel.index[parent]][:3, :3])
                        if parent else IDENTITY_Q)
        cur_world = q_from_matrix(worlds[i][:3, :3])
        # 骨骼方向 = 到子关节的 offset（不是旋转矩阵的 Y 轴）
        kids = [j for j in skel.joints if j.parent == name]
        if not kids:
            return
        child = next((j for j in kids if j.role == "deform"), kids[0])
        rest_vec = np.asarray(child.rest_t, dtype=np.float64)
        length = float(np.linalg.norm(rest_vec))
        if length < 1e-9:
            return
        cur_vec = q_to_matrix(cur_world) @ rest_vec
        swing = q_from_to(cur_vec, np.asarray(target_dir) * length)
        new_world = q_mul(swing, cur_world)
        # 注意：不做 roll 重对齐——CST 骨骼方向由子关节 offset 定义，
        # 用旋转矩阵列重建会破坏方向语义；扭转交给绑定阶段的 roll 处理。
        local_rot[name] = q_norm(q_mul(q_conj(parent_world), new_world))

    for side, sign in (("L", 1.0), ("R", -1.0)):
        arm = [n.format(s=side) for n in ARM_CHAIN]
        if not all(n in skel.by_name for n in arm):
            continue
        for bone in arm[1:]:
            set_aim(bone, np.array([sign, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    return local_rot


# ---------------------------------------------------------------------------
# 体形测量
# ---------------------------------------------------------------------------
def measure_morphology(skel: Skeleton, gender: str = "neutral",
                       height_m: Optional[float] = None) -> dict:
    """从骨架 rest 数据测量体形信息（米/比例/指趾标志）。"""
    lengths = skel.bone_lengths()
    worlds, pos = skel.fk()
    idx = skel.index
    by = skel.by_name

    def bone_seg(name: str) -> float:
        """关节 name 到其（首选变形）子关节的段长；末端关节用自身 rest_t。"""
        kids = [j for j in skel.joints if j.parent == name and j.role == "deform"]
        if not kids:
            kids = [j for j in skel.joints if j.parent == name]
        if kids:
            return float(np.linalg.norm(np.asarray(kids[0].rest_t)))
        return float(lengths.get(name, 0.0))

    def p(name: str) -> np.ndarray:
        return pos[idx[name]]

    def has(sem: str) -> bool:
        return any(j.semantic == sem or j.semantic.startswith(sem + "_") for j in skel.joints)

    # 身高：优先用户给定；否则用 HeadEnd/Head 顶端 + 头部半径估计
    if height_m is None:
        if "HeadEnd" in by:
            height_m = float(p("HeadEnd")[1] + 0.02)
        elif "Head" in by:
            height_m = float(p("Head")[1] + 0.12)
        else:
            height_m = float(np.max(pos[:, 1]))

    def side_sum(fn, suffix: str) -> float:
        return float(sum(fn(f"{suffix}_{s}") for s in ("L", "R")) / 2.0)

    thigh = side_sum(bone_seg, "Thigh")
    shin = side_sum(bone_seg, "Calf")
    upper_arm = side_sum(bone_seg, "UpperArm")
    fore_arm = side_sum(bone_seg, "LowerArm")
    leg_len = thigh + shin
    arm_len = upper_arm + fore_arm
    spine = bone_seg("Spine1") + bone_seg("Spine2") + bone_seg("Spine3")
    neck = bone_seg("Neck")
    head = bone_seg("Head")

    shoulders = (float(np.linalg.norm(p("UpperArm_L") - p("UpperArm_R")))
                 if "UpperArm_L" in by and "UpperArm_R" in by else
                 (float(np.linalg.norm(p("Clavicle_L") - p("Clavicle_R")))
                  if "Clavicle_L" in by and "Clavicle_R" in by else None))
    hips = (float(np.linalg.norm(p("Thigh_L") - p("Thigh_R")))
            if "Thigh_L" in by and "Thigh_R" in by else None)
    foot = (bone_seg("Foot_L") if "Foot_L" in by else None)

    ratios = {
        "leg": leg_len / height_m,
        "arm": arm_len / height_m,
        "torso": spine / height_m,
        "neck": neck / height_m,
        "head": head / height_m,
        "shoulder": (shoulders / height_m) if shoulders else None,
        "hip": (hips / height_m) if hips else None,
        "foot": (foot / height_m) if foot else None,
    }
    # 粗略体形分类（仅作检索/筛选，不作为风格依据）
    body_type = "unknown"
    if shoulders and hips:
        sr = shoulders / max(hips, 1e-6)
        if sr >= 1.35:
            body_type = "broad_shoulder"
        elif sr <= 1.15:
            body_type = "hip_heavy"
        else:
            body_type = "balanced"

    return {
        "height_m": round(height_m, 4),
        "gender": gender,
        "body_type": body_type,
        "has_fingers": has("finger"),
        "has_toes": has("toe"),
        "has_face": any(j.semantic in ("eye", "jaw") for j in skel.joints),
        "has_markers": any(j.role == "tip" for j in skel.joints),
        "limb_lengths_m": {
            "thigh": round(thigh, 4), "shin": round(shin, 4), "leg": round(leg_len, 4),
            "upper_arm": round(upper_arm, 4), "forearm": round(fore_arm, 4),
            "arm": round(arm_len, 4), "spine": round(spine, 4),
            "neck": round(neck, 4), "head": round(head, 4),
            "shoulder_width": round(shoulders, 4) if shoulders else None,
            "hip_width": round(hips, 4) if hips else None,
            "foot": round(foot, 4) if foot else None,
        },
        "ratios": {k: (round(v, 4) if v is not None else None) for k, v in ratios.items()},
        "measure_source": "user" if height_m and height_m != float(np.max(pos[:, 1])) else "estimated",
    }
