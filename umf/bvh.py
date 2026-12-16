"""umf.bvh — BVH 解析 / 写出（UMF <-> BVH 往返）。

解析约定：
  - 假定 Y-up 右手系（可通过 axis 参数转换 Z-up 源）；
  - 单位通过 unit_scale 显式给出（BVH 本身不写单位）；
  - 旋转通道按文件顺序做矩阵右乘（R = R1 @ R2 @ ...），与主流实现一致。
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .core import (IDENTITY_Q, Joint, Skeleton, q_from_euler_channels, q_norm,
                   q_to_matrix)

CHANNEL_LETTERS = {"X": "X", "Y": "Y", "Z": "Z"}


class BvhJoint:
    def __init__(self, name: str, parent: Optional[str], offset: Sequence[float],
                 channels: List[str]):
        self.name = name
        self.parent = parent
        self.offset = np.array(offset, dtype=np.float64)
        self.channels = channels


def parse_bvh(path: Path, unit_scale: float = 1.0, *, include_end_sites=False) -> dict:
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    # 注意：关节名可能包含 "motion"（如 motion_root），不能用 find("MOTION")
    m = re.search(r"(?m)^MOTION\s*$", text)
    hier_text = text[:m.start()] if m else text
    tokens: List[str] = hier_text.replace("{", " { ").replace("}", " } ").split()

    joints: List[BvhJoint] = []
    i = 0
    stack: List[str] = []

    def read_float() -> float:
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    def parse_joint(kind: str, parent: Optional[str]) -> Optional[BvhJoint]:
        nonlocal i
        if tokens[i] == "End":
            i += 2  # End Site
            i += 1  # {
            assert tokens[i] == "OFFSET"
            i += 1
            offset = [read_float() for _ in range(3)]
            assert tokens[i] == "}"
            i += 1
            if include_end_sites:
                joints.append(BvhJoint(f"{parent} End Site", parent, offset, []))
            return None
        if kind in ("ROOT", "JOINT"):
            i += 1
        name = tokens[i]
        i += 1
        assert tokens[i] == "{"
        i += 1
        assert tokens[i] == "OFFSET"
        i += 1
        offset = [read_float() for _ in range(3)]
        channels: List[str] = []
        if tokens[i] == "CHANNELS":
            i += 1
            n = int(tokens[i])
            i += 1
            channels = tokens[i:i + n]
            i += n
        joint = BvhJoint(name, parent, offset, channels)
        joints.append(joint)
        while tokens[i] != "}":
            if tokens[i] in ("JOINT", "ROOT"):
                parse_joint(tokens[i], name)
            elif tokens[i] == "End":
                parse_joint("End", name)
            else:
                i += 1
        i += 1  # }
        return joint

    assert tokens[i] == "HIERARCHY"
    i += 1
    parse_joint(tokens[i], None)

    # MOTION
    idx = text.find("Frames:")
    rest = text[idx:]
    lines = [ln.strip() for ln in rest.splitlines() if ln.strip()]
    n_frames = int(lines[0].split(":")[1])
    frame_time = float(lines[1].split(":")[1])
    data_lines = lines[2:2 + n_frames]
    values = np.array([[float(x) for x in ln.split()] for ln in data_lines], dtype=np.float64)

    n_channels = sum(len(j.channels) for j in joints)
    if values.ndim == 1:
        values = values.reshape(-1, n_channels)
    if n_frames < 1 or not np.isfinite(frame_time) or frame_time <= 0:
        raise ValueError(f"Invalid BVH timebase: {path}")
    if values.shape != (n_frames, n_channels) or not np.isfinite(values).all():
        raise ValueError(f"Invalid BVH motion channels: {path}")

    return {
        "joints": joints,
        "frames": values,
        "n_frames": n_frames,
        "fps": round(1.0 / frame_time, 6) if frame_time > 0 else 30.0,
        "frame_time": frame_time,
        "unit_scale": unit_scale,
        "n_channels": n_channels,
    }


def bvh_to_source(path: Path, unit_scale: float = 1.0) -> dict:
    """解析为源骨架 + 逐帧局部旋转/根变换（米、Y-up、xyzw）。"""
    b = parse_bvh(path, unit_scale=unit_scale)
    joints = b["joints"]
    name_to_i = {j.name: k for k, j in enumerate(joints)}
    offsets_m = [j.offset * unit_scale for j in joints]

    skel_joints = [
        Joint(name=j.name, parent=j.parent, semantic="", side="center",
              role="deform", rest_t=off, rest_q=IDENTITY_Q.copy())
        for j, off in zip(joints, offsets_m)
    ]
    src = Skeleton(skel_joints, template_id="source.bvh", world={
        "up_axis": "Y", "forward_axis": "Z", "handedness": "right", "unit": "m"})

    T = b["n_frames"]
    n_j = len(joints)
    local_rot = np.tile(IDENTITY_Q, (T, n_j, 1))
    root_t = np.zeros((T, 3), dtype=np.float64)
    root_r = np.tile(IDENTITY_Q, (T, 1))
    frames = b["frames"]

    col = 0
    for k, j in enumerate(joints):
        base = col
        rot_letters: List[str] = []
        for ch in j.channels:
            if ch.lower().endswith("rotation"):
                rot_letters.append(ch[0].upper())
        rot_cols = [base + c for c, ch in enumerate(j.channels)
                    if ch.lower().endswith("rotation")]
        pos_cols = [base + c for c, ch in enumerate(j.channels)
                    if ch.lower().endswith("position")]
        col += len(j.channels)
        if rot_letters:
            local_rot[:, k, :] = np.array([
                q_from_euler_channels(rot_letters, np.radians(frames[t, rot_cols]))
                for t in range(T)
            ])
            if j.parent is None:
                root_r = local_rot[:, k, :].copy()
        if len(pos_cols) == 3 and j.parent is None:
            root_t = frames[:, pos_cols] * unit_scale
    return {
        "source": src,
        "local_rotation": local_rot,
        "root_translation": root_t,
        "root_rotation": root_r,
        "fps": b["fps"],
        "frames": T,
        "meta": {"format": "bvh", "file": str(path), "unit_scale": unit_scale},
    }


# ---------------------------------------------------------------------------
# 写出
# ---------------------------------------------------------------------------
def q_to_euler_zxy(q: np.ndarray) -> Tuple[float, float, float]:
    """分解 R = Rz @ Rx @ Ry，返回 (rz, rx, ry) 弧度。"""
    m = q_to_matrix(q_norm(q))
    sx = max(-1.0, min(1.0, m[2, 1]))
    rx = math.asin(sx)
    if abs(m[2, 1]) > 0.9999:
        ry = 0.0
        rz = math.atan2(m[1, 0], m[0, 0])
    else:
        ry = math.atan2(-m[2, 0], m[2, 2])
        rz = math.atan2(-m[0, 1], m[1, 1])
    return rz, rx, ry


def write_bvh(path: Path, skel: Skeleton, local_rotation: np.ndarray,
              root_translation: np.ndarray, root_rotation: np.ndarray,
              fps: float = 30.0, unit_scale: float = 1.0) -> Path:
    """把 CST 骨架 + 动画写成 BVH（ZXY 通道，Y-up，根含 Xposition..）。"""
    T = local_rotation.shape[0]
    lines: List[str] = ["HIERARCHY"]
    names = [j.name for j in skel.joints]
    emit_order: List[str] = []
    children: Dict[str, List[str]] = {n: [] for n in names}
    for j in skel.joints:
        if j.parent:
            children[j.parent].append(j.name)

    def emit(name: str, indent: int):
        j = skel.by_name[name]
        emit_order.append(name)
        pad = "\t" * indent
        kind = "ROOT" if j.parent is None else "JOINT"
        lines.append(f"{pad}{kind} {name}")
        lines.append(f"{pad}{{")
        off = j.rest_t * unit_scale
        lines.append(f"{pad}\tOFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}")
        if j.parent is None:
            lines.append(f"{pad}\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
        else:
            lines.append(f"{pad}\tCHANNELS 3 Zrotation Xrotation Yrotation")
        for c in children[name]:
            emit(c, indent + 1)
        if not children[name]:
            lines.append(f"{pad}\tEnd Site")
            lines.append(f"{pad}\t{{")
            tail = np.array([0.0, 0.05 * unit_scale, 0.0])
            lines.append(f"{pad}\t\tOFFSET {tail[0]:.6f} {tail[1]:.6f} {tail[2]:.6f}")
            lines.append(f"{pad}\t}}")
        lines.append(f"{pad}}}")

    emit(names[0], 0)
    lines.append("MOTION")
    lines.append(f"Frames: {T}")
    lines.append(f"Frame Time: {1.0 / fps:.8f}")

    for t in range(T):
        vals: List[float] = []
        for jname in emit_order:
            j = skel.by_name[jname]
            i = skel.index[jname]
            if j.parent is None:
                rt = root_translation[t] * unit_scale
                rr_backup = root_rotation[t]
                # 根旋转：BVH 通道只写旋转，根平移写位置
                rz, rx, ry = q_to_euler_zxy(rr_backup)
                vals.extend([rt[0], rt[1], rt[2],
                             math.degrees(rz), math.degrees(rx), math.degrees(ry)])
            else:
                q = local_rotation[t, i]
                rz, rx, ry = q_to_euler_zxy(q)
                vals.extend([math.degrees(rz), math.degrees(rx), math.degrees(ry)])
        lines.append(" ".join(f"{v:.6f}" for v in vals))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
