"""umf.mapping — 源骨架 -> CST 的语义映射与 rest-relative 旋转传递。

对外接口：
  - auto_map(source) -> (mapping: source_joint -> cst_joint, stats)
  - transfer_rotations(source, mapping, cst, src_local_rot, src_rest_q=None)
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from .core import IDENTITY_Q, Skeleton, q_conj, q_mul, q_norm

# (cst 名称前缀, 关键词) —— 顺序即优先级；越靠前越优先匹配
RULES: List[Tuple[str, List[str]]] = [
    ("motion_root", ["motion_root", "motionroot"]),
    ("HeadEnd", ["head_end", "headend", "head_top", "headtop"]),
    ("HandEnd", ["hand_end", "handend", "hand_tail", "handtail", "hand_tip"]),
    ("Toe", ["toe_end", "toeend", "toe_tip", "toetip"]),
    ("Heel", ["heel"]),
    ("Ball", ["ball", "toebase", "toe_base", "metatars", "forefoot"]),
    ("Toe", ["toe"]),
    ("Foot", ["foot", "ankle", "tarsus"]),
    ("Thigh", ["thigh", "femur", "upleg", "up_leg", "leg_upper", "upperleg", "legupper"]),
    ("Calf", ["calf", "shin", "tibia", "knee", "leg_lower", "lowerleg", "leg"]),
    ("Hand", ["hand", "wrist", "carpus"]),
    ("LowerArm", ["forearm", "fore_arm", "lowerarm", "lower_arm", "lowarm", "low_arm", "elbow", "radius", "ulna"]),
    ("UpperArm", ["upperarm", "upper_arm", "humerus", "arm"]),
    ("Clavicle", ["clavicle", "collarbone", "collar", "shoulder_head", "shoulderhead", "shoulder", "clav"]),
    ("Head", ["head"]),
    ("Neck", ["neck"]),
    ("Spine3", ["spine3", "chest", "thorax", "upperchest", "spine_03", "spine_3"]),
    ("Spine2", ["spine2", "spine_02", "spine_2"]),
    ("Spine1", ["spine1", "spine", "lumbar", "abdomen", "waist"]),
    ("Hips", ["hips", "pelvis", "hip", "root", "cog"]),
]

FINGER_KEYS = ["thumb", "index", "middle", "ring", "pinky", "finger"]
HIP_SIDE_RE = re.compile(r"^hip[._\- ]?([lr])(?:\d*)$")
SIDE_RE = re.compile(r"(?:[._\- ](?P<s>[LR])(?:\d*)(?=$|[._\- ])|(?P<w>left|right))", re.I)


def norm(name: str) -> str:
    """统一命名：去命名空间、CamelCase 拆词、非字母数字转下划线、小写。"""
    s = name.split("|")[-1].split(":")[-1].strip()
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def side_of(name: str) -> Optional[str]:
    # 先把 CamelCase 拆开，确保 LeftArm / RightShoulder 也能识别
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    m = SIDE_RE.search(" " + spaced + " ")
    if not m:
        return None
    tok = (m.group("s") or m.group("w") or "").lower()
    return "L" if tok in ("l", "left") else "R"


def _semantic_match(compact: str) -> Optional[str]:
    for prefix, keys in RULES:
        for k in keys:
            if k in compact:
                return prefix
    return None


def _spine_rank(compact: str) -> float:
    m = re.search(r"(?:spine|vertebra|chest|t|thoracic)[._]?(\d+)$", compact)
    if not m:
        return 1.0
    return float(m.group(1))


def skel_segment_roles(source):
    """Decode U/L segment and L/R side only on the corresponding SKEL parent chain."""
    from collections import defaultdict
    nodes = defaultdict(list)
    for name in source.names:
        nodes[norm(name)].append(name)
    result = {}
    for side in ("l", "r"):
        for limb, mount, end, upper, lower in (
                ("arm", "skel_shoulder_" + side, "hand", "UpperArm", "LowerArm"),
                ("leg", "skel_hips", "foot", "Thigh", "Calf")):
            labels = [mount, f"skel_{limb}_u{side}", f"skel_{limb}_l{side}", f"skel_{end}_{side}"]
            if any(len(nodes[key]) != 1 for key in labels):
                continue
            chain = [nodes[key][0] for key in labels]
            if all(source.by_name[b].parent == a for a, b in zip(chain, chain[1:])):
                result[chain[1]] = upper + "_" + side.upper()
                result[chain[2]] = lower + "_" + side.upper()
    return result


def auto_map(source: Skeleton) -> Tuple[Dict[str, str], dict]:
    """按名称/语义把源骨架映射到 CST。

    规则顺序：
      1) 参考类标记（HeadEnd/HandEnd/Toe/Heel/Ball）优先；
      2) 脊柱链按层级排序后均匀抽取到 Spine1/2/3；
      3) 其余按语义 + 左右侧分配，冲突时保留第一个。
    """
    from .cranial import facial_role
    mapping: Dict[str, str] = {}
    used_cst: Dict[str, str] = {}
    stats: dict = {}
    names = source.names
    compact_segments = skel_segment_roles(source) if any(norm(n).startswith("skel_") for n in names) else {}
    has_shoulder_head = any(any(term in norm(n) for term in ("shoulder_head", "shoulderhead", "clavicle", "collar"))
                            for n in names)

    # 1) 候选分类
    cand: Dict[str, List[Tuple[str, str]]] = {}
    for j in source.joints:
        compact = norm(j.name)
        if j.name in compact_segments:
            prefix, side = compact_segments[j.name].rsplit("_", 1)
            cand.setdefault(prefix, []).append((j.name, side))
            continue
        side = side_of(j.name)
        sem: Optional[str] = None
        if any(k in compact for k in FINGER_KEYS):
            continue  # 手指走 std 级/单独模块，不进 core 自动映射
        if "shoulder_head" in compact or "shoulderhead" in compact or "clavicle" in compact:
            sem = "Clavicle"
        elif "shoulder" in compact:
            sem = "UpperArm" if has_shoulder_head else "Clavicle"
        elif HIP_SIDE_RE.match(compact):
            sem = "Thigh"
        else:
            sem = _semantic_match(compact)
        if sem in {"Head","HeadEnd"} and (facial_role(j.name) or
                (sem=="Head" and re.search(r"(?:nub|tip|end(?:_site)?)$",compact))):
            continue
        if sem is None:
            continue
        cand.setdefault(sem, []).append((j.name, side or "center"))

    def add(src: str, cst: str) -> None:
        if cst in used_cst or src in mapping:
            return
        mapping[src] = cst
        used_cst[cst] = src

    # 2) 脊柱链：按层级排序，均匀取 3 个（不足则首尾）
    spine_candidates: List[Tuple[float, str]] = []
    for j in source.joints:
        compact = norm(j.name)
        if any(w in compact for w in ("spine", "vertebra", "lumbar", "thoracic", "chest", "abdomen", "waist")):
            if any(w in compact for w in ("neck", "head")):
                continue
            spine_candidates.append((_spine_rank(compact), j.name))
    spine_candidates.sort(key=lambda x: (x[0], source.index[x[1]]))

    def pick_spine(spine_names: List[str]) -> List[Tuple[str, str]]:
        n = len(spine_names)
        if n == 0:
            return []
        if n == 1:
            return [("Spine1", spine_names[0])]
        if n == 2:
            return [("Spine1", spine_names[0]), ("Spine3", spine_names[1])]
        picks = [0, n // 2, n - 1]
        return list(zip(("Spine1", "Spine2", "Spine3"),
                        [spine_names[i] for i in picks]))

    spine_names = [n for _, n in spine_candidates]
    for cst, src in pick_spine(spine_names):
        add(src, cst)

    # 3) 其余语义分配（优先同侧）
    for sem, items in cand.items():
        if sem.startswith("Spine"):
            continue
        for src_name, side in items:
            if sem in ("Hips", "Neck", "Head", "motion_root"):
                add(src_name, sem)
            elif sem == "HeadEnd":
                add(src_name, "HeadEnd")
            else:
                if side == "center":
                    continue
                add(src_name, f"{sem}_{side}")

    # 4) 统计
    mapped_src = set(mapping)
    stats["unmapped_source"] = [n for n in names if n not in mapped_src]
    stats["mapped_count"] = len(mapping)
    stats["fingers_detected"] = sum(1 for n in names if any(k in norm(n) for k in FINGER_KEYS))
    return mapping, stats


def transfer_rotations(source: Skeleton, mapping: Dict[str, str], cst: Skeleton,
                       src_local_rot: np.ndarray,
                       src_rest_q: Optional[np.ndarray] = None) -> np.ndarray:
    """rest-relative 旋转传递：源局部旋转 -> CST 局部旋转。

    公式：delta = conj(src_rest_q) ⊗ src_local
          cst_local = cst_rest_q ⊗ delta
    """
    src_local = np.asarray(src_local_rot, dtype=np.float64)
    T, S, _ = src_local.shape
    J = len(cst.joints)
    if src_rest_q is None:
        src_rest_q = np.tile(IDENTITY_Q, (S, 1))
    src_rest_q = np.asarray(src_rest_q, dtype=np.float64)
    out = np.tile(IDENTITY_Q, (T, J, 1))
    for src_name, cst_name in mapping.items():
        si = source.index.get(src_name)
        ci = cst.index.get(cst_name)
        if si is None or ci is None:
            continue
        cst_rest = np.asarray(cst.by_name[cst_name].rest_q, dtype=np.float64)
        for t in range(T):
            delta = q_mul(q_conj(src_rest_q[si]), src_local[t, si])
            out[t, ci] = q_norm(q_mul(cst_rest, delta))
    return out
