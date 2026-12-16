"""umf.profile — 角色 Profile：源骨架、CST 实例、映射、体形、bind/T-pose、管理。

一个 Profile 描述"某个角色/某套绑定"：
  - source_skeleton：源骨架（任意拓扑，来自 FBX/BVH）
  - cst_skeleton：按映射建立的 CST 拓扑实例（真实骨长/朝向，bind pose）
  - mapping：source joint -> CST joint
  - morphology：身高/性别/四肢/躯干/颈/指趾等
  - tpose：CST 拓扑下的 T-pose 局部旋转
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .core import (CST_TEMPLATE_PATH, IDENTITY_Q, Joint, Skeleton, derive_tpose,
                   load_cst_template, mat4, measure_morphology, q_conj, q_from_matrix,
                   q_mul, q_norm, q_to_matrix)
from .mapping import auto_map, transfer_rotations

PROFILE_VERSION = "1.0.0"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_cst_instance(source: Skeleton, mapping: Dict[str, str]) -> Skeleton:
    """按映射把源骨架的 bind 姿态投影成 CST 拓扑实例（真实比例）。"""
    template = load_cst_template(tier="core", include_markers=True)
    src_worlds, src_pos = source.fk()
    src_idx = source.index
    src_by = source.by_name

    # 源 rest 旋转（世界）
    src_world_rot: Dict[str, np.ndarray] = {}
    for j in source.joints:
        src_world_rot[j.name] = q_from_matrix(src_worlds[src_idx[j.name]][:3, :3])

    rev: Dict[str, str] = {c: s for s, c in mapping.items()}

    # 估计整体缩放：映射骨长比的中位数（模板 vs 源）
    ratios: List[float] = []
    for src_name, cst_name in mapping.items():
        cj = template.by_name.get(cst_name)
        sj = source.by_name.get(src_name)
        if cj is None or sj is None:
            continue
        tpl_len = float(np.linalg.norm(cj.rest_t))
        src_len = float(np.linalg.norm(sj.rest_t))
        if tpl_len > 1e-6 and src_len > 1e-6:
            ratios.append(src_len / tpl_len)
    scale = float(np.median(ratios)) if ratios else 1.0

    # 世界位置/朝向
    pos: Dict[str, np.ndarray] = {}
    rot: Dict[str, np.ndarray] = {}
    for cj in template.joints:
        if cj.name in rev:
            sname = rev[cj.name]
            pos[cj.name] = np.asarray(src_pos[src_idx[sname]], dtype=np.float64)
            rot[cj.name] = src_world_rot[sname]

    # 补齐缺失关节（按拓扑顺序）
    for cj in template.joints:
        if cj.name in pos:
            continue
        parent = cj.parent
        if parent is None:
            pos[cj.name] = np.zeros(3)
            rot[cj.name] = IDENTITY_Q.copy()
            continue
        if parent not in pos:
            # 父级也缺失：先按模板 rest 世界位置估算
            pos[cj.name] = np.zeros(3)
            rot[cj.name] = IDENTITY_Q.copy()
            continue
        p_pos = pos[parent]
        p_rot = rot[parent]
        local_dir = q_to_matrix(p_rot)[:, 1]
        # 特殊补齐：脚掌/脚趾/脚跟/末端
        if cj.semantic == "toe_base" and "Toe" in pos:
            foot = pos[parent]
            toe = pos["Toe"]
            pos[cj.name] = foot + (toe - foot) * 0.72
            rot[cj.name] = p_rot
            continue
        if cj.semantic == "toe_end" and "Ball" in pos:
            ball = pos["Ball"]
            foot = pos[parent]
            pos[cj.name] = ball + (ball - foot) * 0.45
            rot[cj.name] = p_rot
            continue
        if cj.semantic == "heel":
            foot = pos[parent]
            fwd = local_dir
            pos[cj.name] = foot - fwd * 0.02 * scale
            rot[cj.name] = p_rot
            continue
        pos[cj.name] = p_pos + local_dir * float(np.linalg.norm(cj.rest_t)) * scale
        rot[cj.name] = p_rot

    # 由世界 -> 局部 rest
    joints: List[Joint] = []
    for cj in template.joints:
        nj = Joint(name=cj.name, parent=cj.parent, semantic=cj.semantic, side=cj.side,
                   role=cj.role, skinning=cj.skinning, tier=cj.tier)
        if cj.parent is None:
            nj.rest_t = np.zeros(3)
            nj.rest_q = np.asarray(rot[cj.name], dtype=np.float64)
        else:
            p_pos = pos[cj.parent]
            p_rot = rot[cj.parent]
            p_rot_mat = q_to_matrix(p_rot)
            nj.rest_t = p_rot_mat.T @ (pos[cj.name] - p_pos)
            nj.rest_q = q_mul(q_conj(p_rot), rot[cj.name])
        joints.append(nj)
    return Skeleton(joints, template.template_id, template.world)


@dataclass
class CharacterProfile:
    profile_id: str
    name: str
    version: str = PROFILE_VERSION
    created_utc: str = field(default_factory=_now)
    template_id: str = "CST-1.0"
    gender: str = "neutral"
    source: dict = field(default_factory=dict)
    source_skeleton: Optional[Skeleton] = None
    cst_skeleton: Optional[Skeleton] = None
    mapping: Dict[str, str] = field(default_factory=dict)
    mapping_stats: dict = field(default_factory=dict)
    morphology: dict = field(default_factory=dict)
    tpose: Dict[str, List[float]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    fingerprint: str = ""

    # -- 便捷访问 ---------------------------------------------------------
    def tpose_local(self) -> np.ndarray:
        if self.cst_skeleton is None:
            raise ValueError("profile 缺少 cst_skeleton")
        out = np.tile(IDENTITY_Q, (len(self.cst_skeleton.joints), 1))
        for i, j in enumerate(self.cst_skeleton.joints):
            if j.name in self.tpose:
                out[i] = np.array(self.tpose[j.name], dtype=np.float64)
        return out

    def apply_animation(self, src_local_rot: np.ndarray,
                        src_rest_q: Optional[np.ndarray] = None) -> np.ndarray:
        """源动画（[T,S,4]）-> CST 局部旋转（[T,J,4]）。

        src_rest_q 缺省时使用源骨架自身的 rest_q（FBX/DCC 骨骼通常有 bind 旋转）。
        """
        if self.source_skeleton is None or self.cst_skeleton is None:
            raise ValueError("profile 缺少 source/cst skeleton")
        if src_rest_q is None:
            src_rest_q = np.array([j.rest_q for j in self.source_skeleton.joints],
                                  dtype=np.float64)
        return transfer_rotations(self.source_skeleton, self.mapping,
                                  self.cst_skeleton, src_local_rot, src_rest_q)

    # -- 序列化 -----------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "profile_id": self.profile_id, "name": self.name, "version": self.version,
            "created_utc": self.created_utc, "template_id": self.template_id,
            "gender": self.gender,
            "source": self.source,
            "fingerprint": self.fingerprint,
            "source_skeleton": self.source_skeleton.to_dict() if self.source_skeleton else None,
            "cst_skeleton": self.cst_skeleton.to_dict() if self.cst_skeleton else None,
            "mapping": self.mapping,
            "mapping_stats": self.mapping_stats,
            "morphology": self.morphology,
            "tpose": self.tpose,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CharacterProfile":
        return cls(
            profile_id=d["profile_id"], name=d["name"], version=d.get("version", PROFILE_VERSION),
            created_utc=d.get("created_utc", _now()), template_id=d.get("template_id", "CST-1.0"),
            gender=d.get("gender", "neutral"), source=d.get("source", {}),
            source_skeleton=Skeleton.from_dict(d["source_skeleton"]) if d.get("source_skeleton") else None,
            cst_skeleton=Skeleton.from_dict(d["cst_skeleton"]) if d.get("cst_skeleton") else None,
            mapping=d.get("mapping", {}), mapping_stats=d.get("mapping_stats", {}),
            morphology=d.get("morphology", {}), tpose=d.get("tpose", {}),
            notes=d.get("notes", []), fingerprint=d.get("fingerprint", ""),
        )

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "CharacterProfile":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_profile(source: Skeleton, mapping: Dict[str, str], name: str,
                  gender: str = "neutral", height_m: Optional[float] = None,
                  source_info: Optional[dict] = None,
                  notes: Optional[List[str]] = None) -> CharacterProfile:
    cst = build_cst_instance(source, mapping)
    mob = measure_morphology(cst, gender=gender, height_m=height_m)
    tpose = derive_tpose(cst)
    _, stats = auto_map(source)
    if not stats.get("fingers_detected"):
        stats["fingers_detected"] = 0
    mob["has_fingers"] = bool(stats.get("fingers_detected")) or any(
        j.semantic.startswith("finger") for j in cst.joints)
    mob["has_toes"] = bool(stats.get("toes_detected")) or any(
        j.semantic in ("toe_base", "toe_end") for j in cst.joints)
    seed = {
        "joints": [(j.name, j.parent, [round(float(v), 5) for v in j.rest_t],
                    [round(float(v), 5) for v in j.rest_q]) for j in cst.joints],
        "source": [j.name for j in source.joints],
    }
    prof = CharacterProfile(
        profile_id=f"profile.{name}.{_sha256(seed)[:8]}",
        name=name, gender=gender,
        source=source_info or {"format": "unknown", "joint_count": len(source.joints)},
        source_skeleton=source, cst_skeleton=cst,
        mapping=dict(mapping), mapping_stats=stats, morphology=mob,
        tpose={k: [float(x) for x in v] for k, v in tpose.items()},
        notes=notes or [], fingerprint=_sha256(seed),
    )
    return prof


class ProfileStore:
    """Profile 目录管理：保存、加载、列表、按源骨架匹配。"""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, profile: CharacterProfile) -> Path:
        return profile.save(self.root / f"{profile.profile_id}.json")

    def paths(self) -> List[Path]:
        return sorted(self.root.glob("*.json"))

    def list(self) -> List[CharacterProfile]:
        out = []
        for p in self.paths():
            try:
                out.append(CharacterProfile.load(p))
            except Exception as exc:  # noqa: BLE001
                print(f"[profile] skip {p.name}: {exc}")
        return out

    def get(self, profile_id: str) -> CharacterProfile:
        for p in self.paths():
            if p.stem == profile_id:
                return CharacterProfile.load(p)
        raise FileNotFoundError(f"profile 不存在: {profile_id}")

    def find_best(self, source: Skeleton) -> Tuple[Optional[CharacterProfile], float]:
        auto, _ = auto_map(source)
        best, best_score = None, -1.0
        for prof in self.list():
            inter = len(set(auto) & set(prof.mapping))
            union = len(set(auto) | set(prof.mapping)) or 1
            score = inter / union
            if score > best_score:
                best, best_score = prof, score
        return best, round(best_score, 3)
