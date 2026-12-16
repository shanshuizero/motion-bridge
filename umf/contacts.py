"""umf.contacts — 足部接触检测（高度 + 速度启发式，带迟滞与窗口合并）。"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .core import Joint, Skeleton, q_conj, q_from_matrix, q_from_to, q_mul, q_to_matrix

FOOT_CANDIDATES = ["Toe_L", "Toe_R", "Ball_L", "Ball_R", "Foot_L", "Foot_R"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def detect(skel: Skeleton, pos: np.ndarray, fps: float,
           height: float = 1.7, valid_mask=None, timestamps=None, *, ground_y=None) -> dict:
    """pos: [T,J,3] 世界关节位置（米）。"""
    idx = skel.index
    names = [n for n in FOOT_CANDIDATES if n in idx and
             (valid_mask is None or np.any(valid_mask[:, idx[n]]))]
    if not names:
        return {"probability": {}, "binary": {}, "windows": []}
    ground = float(ground_y if ground_y is not None else
                   min(np.min(pos[:, idx[n], 1] if valid_mask is None else
                              pos[valid_mask[:, idx[n]].astype(bool), idx[n], 1]) for n in names))
    thr_h = 0.03 * height
    thr_v = 0.15 * height
    dt = 1.0 / fps if timestamps is None else np.r_[1.0 / fps, np.diff(timestamps)]

    prob: Dict[str, np.ndarray] = {}
    binary: Dict[str, np.ndarray] = {}
    windows: List[dict] = []
    for n in names:
        y = pos[:, idx[n], 1] - ground
        xy = pos[:, idx[n], [0, 2]]
        v = np.linalg.norm(np.diff(xy, axis=0, prepend=xy[:1]), axis=1) / dt
        p = _sigmoid((thr_h - y) / (thr_h * 0.25)) * _sigmoid((thr_v - v) / (thr_v * 0.5))
        if valid_mask is not None:
            p *= valid_mask[:, idx[n]]
        prob[n] = np.round(p, 4)
        b = (p > 0.5).astype(np.uint8)
        # 迟滞：低于 0.3 才退出
        for t in range(1, len(b)):
            if b[t - 1] == 1 and p[t] > 0.3:
                b[t] = 1
        binary[n] = b
        # Fill short gaps only when the channel is observed throughout the gap.
        i = 0
        while i < len(b):
            if b[i] == 1:
                i += 1
                continue
            j = i
            while j < len(b) and b[j] == 0:
                j += 1
            if (0 < i and j < len(b) and (j - i) <= 3 and
                    (valid_mask is None or valid_mask[i:j, idx[n]].all())):
                b[i:j] = 1
            i = j
    # 脚级接触：同侧任一关节接触即视为该脚接触（用于窗口/节奏，避免关节级碎片）
    foot_binary: Dict[str, np.ndarray] = {}
    for side in ("L", "R"):
        members = [f"Toe_{side}", f"Ball_{side}", f"Foot_{side}"]
        arrs = [binary[m] for m in members if m in binary]
        if not arrs:
            continue
        fb = np.max(np.stack(arrs), axis=0)
        foot_binary[f"Foot_{side}"] = fb
    for name, fb in foot_binary.items():
        t = 0
        while t < len(fb):
            if fb[t] == 0:
                t += 1
                continue
            s = t
            while t + 1 < len(fb) and fb[t + 1] == 1:
                t += 1
            if t - s >= 1:
                windows.append({"joint": name, "start": int(s), "end": int(t), "type": "plant"})
            t += 1
    return {"probability": prob, "binary": binary, "foot_binary": foot_binary,
            "windows": sorted(windows, key=lambda w: (w["joint"], w["start"])),
            "ground_y": round(ground, 4),
            "thresholds": {"height_m": round(thr_h, 4), "speed_mps": round(thr_v, 4)}}


def summarize(contacts):
    return {"joints": list(contacts["probability"]), "thresholds": contacts.get("thresholds", {}),
            "ground_y": contacts.get("ground_y"), "windows": contacts["windows"],
            "binary_frames": {k: int(v.sum()) for k, v in contacts["binary"].items()}}


def lock_foot_contacts(skeleton, motion, mapping, slots, fps):
    """Keep planted ankles stationary with a two-bone IK solve over contact windows."""
    inverse = {slot: node for node, slot in mapping.items()}
    legs = {}
    for side in "LR":
        wanted = [f"{n}_{side}" for n in ("Thigh", "Calf", "Foot")]
        if all(n in slots and n in inverse for n in wanted):
            h, k, a = [skeleton.index[inverse[n]] for n in wanted]
            if (skeleton.joints[k].parent == skeleton.names[h] and
                    skeleton.joints[a].parent == skeleton.names[k]):
                legs[wanted[2]] = h, k, a
    if not legs or not len(motion["timestamps"]):
        raise ValueError("Contact lock requires a selected mapped thigh, calf and foot chain")
    local = motion["local_rotation"]
    root = motion["root_translation"]
    heading = motion["root_rotation"]
    offsets = motion["local_translation"]
    _, original = skeleton.fk_sequence(local, root, heading, offsets)
    proxy = Skeleton([Joint(name, None) for name in legs])
    contacts = detect(proxy, original[:, [a for h, k, a in legs.values()]], fps,
                      timestamps=motion["timestamps"])
    metrics = []

    def fit_rotation(frame, i, correction):
        worlds, _ = skeleton.fk(local[frame], root[frame], heading[frame], offsets[frame])
        joint = skeleton.joints[i]
        p = skeleton.index[joint.parent]
        world_q = q_from_matrix(worlds[i, :3, :3])
        parent_q = q_from_matrix(worlds[p, :3, :3])
        local[frame, i] = q_mul(q_conj(joint.rest_q), q_mul(q_conj(parent_q), q_mul(correction, world_q)))

    for window in contacts["windows"]:
        h, k, a = legs[window["joint"]]
        first, last = window["start"], window["end"]
        goal = original[first, a].copy()
        corrected = 0
        for frame in range(first + 1, last + 1):
            worlds, pos = skeleton.fk(local[frame], root[frame], heading[frame], offsets[frame])
            foot_q = q_from_matrix(worlds[a, :3, :3])
            hip, knee, foot = pos[[h, k, a]]
            length1, length2 = np.linalg.norm(knee - hip), np.linalg.norm(foot - knee)
            shift = goal - hip
            distance = np.linalg.norm(shift)
            if min(length1, length2, distance) <= 1e-8:
                continue
            direction = shift / distance
            d = np.clip(distance, abs(length1 - length2) + 1e-7, length1 + length2 - 1e-7)
            knee_axis = knee - hip - direction * np.dot(knee - hip, direction)
            length_axis = np.linalg.norm(knee_axis)
            if length_axis <= 1e-8:
                continue
            along = (d*d + length1*length1 - length2*length2) / (2*d)
            knee_target = hip + along * direction + np.sqrt(max(0, length1*length1 - along*along)) * knee_axis / length_axis
            hip_swing = q_from_to(knee - hip, knee_target - hip)
            fit_rotation(frame, h, hip_swing)
            fit_rotation(frame, k, q_from_to(q_to_matrix(hip_swing) @ (foot - knee), hip + d*direction - knee_target))
            worlds, _ = skeleton.fk(local[frame], root[frame], heading[frame], offsets[frame])
            fit_rotation(frame, a, q_mul(foot_q, q_conj(q_from_matrix(worlds[a, :3, :3]))))
            corrected += 1
        _, after = skeleton.fk_sequence(local[first:last+1], root[first:last+1],
                                       heading[first:last+1], offsets[first:last+1])
        metrics.append({**window, "corrected_frames": corrected,
            "max_before_m": float(np.max(np.linalg.norm(original[first:last + 1, a] - goal, axis=1))),
            "max_after_m": float(np.max(np.linalg.norm(after[:, a] - goal, axis=1)))})
    return metrics
