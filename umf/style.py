"""umf.style — 风格特征提取（SPS-12 的可计算子集）+ 逐帧风格向量。

输出分两层：
  - clip 级参数（写进 UMF style.params）：energy / tempo / flow / bounce / lean /
    stance / impact / arm_swing / exaggeration
  - per-frame 特征（写进 UMF style.per_frame）：angular_speed / root_speed /
    root_height / com_proxy / foot_contact_L / foot_contact_R
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .core import IDENTITY_Q, Skeleton, q_conj, q_mul, q_norm


def _angle_between(qa: np.ndarray, qb: np.ndarray) -> float:
    d = abs(float(np.dot(qa, qb)))
    d = max(-1.0, min(1.0, d))
    return 2.0 * np.arccos(d)


def angular_speed(local_rot: np.ndarray, fps: float, timestamps=None) -> np.ndarray:
    T = local_rot.shape[0]
    out = np.zeros((T, local_rot.shape[1]))
    if T < 2:
        return out
    dt = np.full(T - 1, 1.0 / fps) if timestamps is None else np.diff(timestamps)
    for t in range(1, T):
        for j in range(local_rot.shape[1]):
            out[t, j] = _angle_between(local_rot[t, j], local_rot[t - 1, j]) / dt[t - 1]
    out[0] = out[1]
    return out


def analyze(skel: Skeleton, local_rot: np.ndarray, root_t: np.ndarray,
            root_r: np.ndarray, fps: float,
            contacts: dict, morphology: dict, *, timestamps=None, local_translation=None) -> Dict[str, object]:
    T = local_rot.shape[0]
    _, pos = skel.fk_sequence(local_rot, root_t, root_r, local_translation)
    idx = skel.index
    height = float(morphology.get("height_m") or 1.7)

    dt = np.full(T, 1 / fps) if timestamps is None else np.r_[1 / fps, np.diff(timestamps)]
    w = angular_speed(local_rot, fps, timestamps)
    per_frame = {
        "angular_speed": np.round(w.mean(axis=1), 5),
        "root_speed": np.round(np.linalg.norm(np.diff(root_t, axis=0, prepend=root_t[:1]), axis=1) / dt, 5),
        "root_height": np.round(root_t[:, 1], 5),
        "com_proxy": np.round(pos.mean(axis=1)[:, 1], 5),
    }
    if "probability" in contacts:
        for k, v in contacts["probability"].items():
            per_frame[f"contact_{k}"] = np.round(np.asarray(v, dtype=np.float64), 4)

    # clip 级
    energy = float(w.mean())
    accel = np.diff(w, axis=0) / dt[1:, None] if T > 1 else np.zeros_like(w)
    flow = float(np.sqrt(np.mean(accel ** 2))) if T > 1 else 0.0
    bounce = float(np.std(root_t[:, 1]) / height) if T > 1 else 0.0
    root_speed = float(np.mean(per_frame["root_speed"]) / max(height, 1e-6))

    # 前倾：Spine3 相对 Hips 的方向与竖直夹角
    lean = 0.0
    if "Spine3" in idx and "Hips" in idx:
        v = pos[:, idx["Spine3"], :] - pos[:, idx["Hips"], :]
        n = np.linalg.norm(v, axis=1) + 1e-9
        cos = np.clip(v[:, 1] / n, -1.0, 1.0)
        lean = float(np.degrees(np.arccos(cos)).mean())

    hip_height = float(np.mean(pos[:, idx["Hips"], 1])) if "Hips" in idx else height * 0.53

    # 步宽：双脚横向（X）距离 / 髋高
    stance = 0.0
    if "Foot_L" in idx and "Foot_R" in idx:
        d = np.abs(pos[:, idx["Foot_L"], 0] - pos[:, idx["Foot_R"], 0])
        stance = float(np.mean(d) / max(hip_height, 1e-6))

    # 摆臂幅度：手腕与肩的 x 距离（归一化）
    arm_swing = 0.0
    if "Hand_L" in idx and "Clavicle_L" in idx:
        d = np.abs(pos[:, idx["Hand_L"], 0] - pos[:, idx["Clavicle_L"], 0])
        arm_swing = float(np.mean(d) / height)

    # 节奏：接触状态翻转次数估计步频（优先脚级，避免关节级重复计数）
    tempo = 0.0
    bin_src = contacts.get("foot_binary") or contacts.get("binary")
    if bin_src:
        flips = 0
        for k, v in bin_src.items():
            a = np.asarray(v)
            flips += int(np.sum(np.abs(np.diff(a)) > 0.5))
        duration = float(dt.sum())
        tempo = float(flips / (2.0 * duration)) if duration > 0 else 0.0

    # 冲击：根竖直方向负加速度峰值（归一化）
    impact = 0.0
    if T > 2:
        vertical_speed = np.diff(root_t[:, 1]) / dt[1:]
        a = np.diff(vertical_speed) / ((dt[1:-1] + dt[2:]) * .5)
        impact = float(max(0.0, -np.min(a)) / (height * 9.81))

    params = {
        "energy": round(energy, 4),
        "tempo": round(tempo, 4),
        "flow": round(flow, 4),
        "bounce": round(bounce, 5),
        "lean": round(lean, 3),
        "stance": round(stance, 4),
        "impact": round(impact, 4),
        "arm_swing": round(arm_swing, 4),
        "root_speed": round(root_speed, 4),
    }
    # 归一化到 [-1,1] 的粗略 SPS 滑杆（0 = 参考中位；具体校准需 100STYLE 参考集）
    sps = {
        "energy": float(np.clip((energy - 2.0) / 4.0, -1, 1)),
        "tempo": float(np.clip((tempo - 2.0) / 2.0, -1, 1)),
        "flow": float(np.clip(-(flow - 40.0) / 40.0, -1, 1)),
        "bounce": float(np.clip((bounce - 0.02) / 0.03, -1, 1)),
        "lean": float(np.clip((lean - 5.0) / 15.0, -1, 1)),
        "stance": float(np.clip((stance - 0.15) / 0.15, -1, 1)),
        "impact": float(np.clip((impact - 0.02) / 0.05, -1, 1)),
        "arm_swing": float(np.clip((arm_swing - 0.06) / 0.06, -1, 1)),
    }
    return {"params": params, "sps": sps, "per_frame": per_frame}
