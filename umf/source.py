"""umf.source — 通用“源骨架 + 运动”目录格式的读取（供 FBX/其他格式桥接）。

目录格式（由 DCC 侧导出脚本生成）：
  source_dir/
    skeleton.json   {"joints":[{"name","parent","rest_t":[3],"rest_q":[4]}], "meta":{...}}
    motion.npz      local_rotation [T,J,4] xyzw（可选）、root_translation [T,3]、root_rotation [T,4]
    meta.json       可选：fps/source/file
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .core import IDENTITY_Q, Joint, Skeleton


def load_skeleton_json(path: Path) -> Skeleton:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    joints = []
    for j in d["joints"]:
        joints.append(Joint(
            name=j["name"], parent=j.get("parent"),
            semantic=j.get("semantic", ""), side=j.get("side", "center"),
            role=j.get("role", "deform"), skinning=j.get("skinning", True),
            rest_t=np.array(j.get("rest_t", [0, 0, 0]), dtype=np.float64),
            rest_q=np.array(j.get("rest_q", [0, 0, 0, 1]), dtype=np.float64),
            tier=j.get("tier", "core"),
        ))
    return Skeleton(joints, d.get("template_id", "source"), d.get("world"))


def load_skeleton_dict(d: dict) -> Skeleton:
    joints = []
    for j in d["joints"]:
        joints.append(Joint(
            name=j["name"], parent=j.get("parent"),
            semantic=j.get("semantic", ""), side=j.get("side", "center"),
            role=j.get("role", "deform"), skinning=j.get("skinning", True),
            rest_t=np.array(j.get("rest_t", [0, 0, 0]), dtype=np.float64),
            rest_q=np.array(j.get("rest_q", [0, 0, 0, 1]), dtype=np.float64),
            tier=j.get("tier", "core"),
        ))
    return Skeleton(joints, d.get("template_id", "source"), d.get("world"))


def load_source_dir(source_dir: Path) -> Tuple[Skeleton, dict, dict]:
    source_dir = Path(source_dir)
    skel = load_skeleton_json(source_dir / "skeleton.json")
    meta = {}
    if (source_dir / "meta.json").exists():
        meta = json.loads((source_dir / "meta.json").read_text(encoding="utf-8"))
    motion_path = source_dir / "motion.npz"
    if motion_path.exists():
        data = np.load(motion_path)
        T = data["local_rotation"].shape[0] if "local_rotation" in data.files else 1
        motion = {
            "local_rotation": data["local_rotation"].astype(np.float64)
            if "local_rotation" in data.files else np.tile(IDENTITY_Q, (T, len(skel.joints), 1)),
            "root_translation": data["root_translation"].astype(np.float64)
            if "root_translation" in data.files else np.zeros((T, 3)),
            "root_rotation": data["root_rotation"].astype(np.float64)
            if "root_rotation" in data.files else np.tile(IDENTITY_Q, (T, 1)),
        }
    else:
        motion = {"local_rotation": np.tile(IDENTITY_Q, (1, len(skel.joints), 1)),
                  "root_translation": np.zeros((1, 3)),
                  "root_rotation": np.tile(IDENTITY_Q, (1, 1))}
    return skel, motion, meta
