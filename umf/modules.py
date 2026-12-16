"""umf.modules — CST 模块化骨架记录（core / fingers / face / body_helpers / controls）。

记录文件由 `examples/tools/metahuman_full_modules.py` 生成：
  - 每根源骨骼：name/parent/module/subtype/deform/skinned/cst_slot/mirror
  - 两套姿态：a_pose（源默认 bind，MetaHuman 为 A-pose）、t_pose（canonical T-pose）
  - 局部 t/q 与世界坐标（米，Y-up，+Z 前）

模块默认开关：
  core=True, fingers=True, face=False, body_helpers=False, controls=False
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from .core import IDENTITY_Q, Joint, Skeleton, load_cst_template

DEFAULT_MODULES = {
    "core": True,
    "fingers": True,
    "face": False,
    "body_helpers": False,
    "controls": False,
}


def load_record(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def module_summary(record: dict) -> dict:
    return record.get("summary", {})


def _bone_map(record: dict) -> Dict[str, dict]:
    return {b["name"]: b for b in record["bones"]}


def build_skeleton(record: dict, pose: str = "a", modules: Optional[Iterable[str]] = None,
                   include_helpers: bool = False) -> Skeleton:
    """按模块筛选构建扩展 CST 骨架。

    pose: "a" = 源默认 bind（MetaHuman A-pose）；"t" = canonical T-pose。
    modules: 启用的模块；缺省用 DEFAULT_MODULES。
    include_helpers: 默认 False，排除 subtype 为 *_helper 的细节骨（手指/身体辅助）。
    """
    enabled = dict(DEFAULT_MODULES)
    if modules:
        enabled = {m: (m in set(modules)) for m in DEFAULT_MODULES}
    bones = _bone_map(record)
    selected = []
    for n, b in bones.items():
        if not enabled.get(b["module"], False):
            continue
        if not include_helpers and b.get("subtype", "").endswith("helper"):
            continue
        selected.append(b)
    # 只保留父级也在选择集内的骨骼；父级缺失则作为根
    names = {b["name"] for b in selected}
    joints = []
    for b in selected:
        parent = b["parent"] if b["parent"] in names else None
        tq = b[f"{pose}_pose"]
        joints.append(Joint(name=b["name"], parent=parent,
                            rest_t=np.array(tq["t"], dtype=np.float64),
                            rest_q=np.array(tq["q"], dtype=np.float64),
                            tier=b["module"]))
    return Skeleton(joints, "CST-modules:" + ",".join(k for k, v in enabled.items() if v), None)


def _world_positions(record: dict, pose: str) -> Dict[str, np.ndarray]:
    bones = _bone_map(record)
    out = {}

    def get(name: str) -> np.ndarray:
        if name in out:
            return out[name]
        b = bones[name]
        local = np.array(b[f"{pose}_pose"]["world"], dtype=np.float64)
        out[name] = local
        return local

    for n in bones:
        get(n)
    return out


def cst_world_positions(record: dict, pose: str = "t") -> Dict[str, np.ndarray]:
    """CST canonical 63 关节的位置（CST slot 映射 + 合成标记）。"""
    world = _world_positions(record, pose)
    slots = record.get("cst_slots", {})
    pos = {}
    for cst_name, src in slots.items():
        if src and src in world:
            pos[cst_name] = world[src].copy()
    # 合成标记
    if "motion_root" not in pos:
        pos["motion_root"] = np.zeros(3)
    head = world.get("head")
    skull = world.get("FACIAL_C_Skull")
    if "HeadEnd" not in pos and head is not None:
        top = skull[1] if skull is not None else head[1] + 0.18
        pos["HeadEnd"] = np.array([head[0], top, head[2]])
    for side in ("L", "R"):
        foot = world.get(f"foot_{side.lower()}")
        ball = world.get(f"ball_{side.lower()}")
        if foot is not None and ball is not None:
            fwd = ball - foot
            fwd[1] = 0.0
            n = np.linalg.norm(fwd)
            if n > 1e-9:
                fwd /= n
            pos[f"Heel_{side}"] = np.array([foot[0] - fwd[0] * 0.07, 0.0, foot[2] - fwd[2] * 0.07])
    return pos


def cst_skeleton(record: dict, pose: str = "t") -> Skeleton:
    """构建 canonical CST 63 关节骨架（位置来自模块记录）。"""
    tpl = load_cst_template("full", include_markers=True)
    pos = cst_world_positions(record, pose)
    joints = []
    for j in tpl.joints:
        nj = Joint(name=j.name, parent=j.parent, semantic=j.semantic, side=j.side,
                   role=j.role, skinning=j.skinning, tier=j.tier)
        if j.parent is None:
            nj.rest_t = np.zeros(3)
        else:
            nj.rest_t = np.asarray(pos[j.name]) - np.asarray(pos[j.parent])
        nj.rest_q = IDENTITY_Q.copy()
        joints.append(nj)
    return Skeleton(joints, "CST-1.0", tpl.world)
