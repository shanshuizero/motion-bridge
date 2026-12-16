"""Interpret source pose as joint triplets, with scale-free angular constraints."""
import numpy as np

from fbxpipe.alignment import CHAINS
from fbxpipe.solver import SLOTS, matrices, unit


def interpret(source, target, controls):
    raw = controls["fk_positions_m"]
    filtered = controls.get("clean_body_positions_m", raw).copy()
    for k, chain in enumerate(CHAINS.values()):
        filtered[:, [SLOTS.index(s) for s in chain]] = controls.get("clean_limb_points_m", controls["limb_points_m"])[:, k]
    valid = controls["valid"].astype(bool)
    count = len(raw)
    chest = next((s for s in ("Spine3", "Spine2", "Spine1") if s in source.ids), "Spine3")
    specs = [("head_neck_chest", ("Head", "Neck", "Spine3"), False, .12)]
    for side in "LR":
        arm, elbow, hand = CHAINS[f"arm_{side}"]
        thigh, knee, ankle = CHAINS[f"leg_{side}"]
        toe = f"Toe_{side}" if f"Toe_{side}" in target.ids else f"Ball_{side}"
        specs.extend([
            (f"wrist_upperarm_pelvis_{side}", (hand, arm, "Hips"), False, .22),
            (f"ankle_thigh_pelvis_xz_{side}", (ankle, thigh, "Hips"), True, .08),
            (f"ankle_thigh_chest_{side}", (ankle, thigh, "Spine3"), False, .24),
            (f"toe_ankle_knee_{side}", (toe, ankle, knee), False, .10),
            (f"head_pelvis_ankle_{side}", ("Head", "Hips", ankle), False, .21),
            (f"thigh_knee_ankle_{side}", (thigh, knee, ankle), False, .23),
            (f"upperarm_elbow_wrist_{side}", (arm, elbow, hand), False, .14),
        ])
    rows = []
    for label, slots, xz, weight in specs:
        if not all(s in target.ids for s in slots):
            continue
        ids = [target.ids[s] for s in slots]
        source_slots = [chest if s == "Spine3" else s for s in slots]
        ix = [SLOTS.index(s) for s in source_slots]
        current, measured = filtered[:, ix].copy(), raw[:, ix].copy()
        available = valid[:, ix].copy()
        evidence = "source_keypoints" if source_slots == list(slots) else f"source_chest_{chest}"
        if label.startswith("toe_") and slots[0] not in source.ids:
            j = "LR".index(label[-1])
            ankle = slots[1]
            if f"Ball_{label[-1]}" in source.ids:
                ball = SLOTS.index(f"Ball_{label[-1]}")
                current[:, 0] = measured[:, 0] = raw[:, ball]
                available[:, 0] = valid[:, ball]
                evidence = "source_ball"
            elif "foot_orientation_xyzw" in controls and controls["foot_orientation_method"][j] != "unavailable":
                node = target.ids[ankle]
                sole = target.bind[node, :3, :3] @ target.foot_frames[ankle]
                offset = unit((target.rest[ids[0]]-target.rest[node]) @ sole)
                forward = matrices(controls["foot_orientation_xyzw"][:, j]) @ offset
                length = np.linalg.norm(measured[:, 2]-measured[:, 1], axis=1)*.42
                current[:, 0] = current[:, 1]+forward*length[:, None]
                measured[:, 0] = current[:, 0]
                available[:, 0] = controls["foot_orientation_valid"][:, j]
                evidence = "inferred_sole"
                weight *= .45
        axis = np.array([1., 0. if xz else 1., 1.])
        cosine, _, edge_length = measure(current, axis)
        raw_cos, _, _ = measure(measured, axis)
        use = available.all(axis=1) & (edge_length.min(axis=1)>1e-8)
        if not use.any():
            continue
        confidence = np.ones(count)
        if xz:
            lengths = np.linalg.norm(current[:, (0,2)]-current[:, 1:2], axis=-1)
            confidence *= np.clip((edge_length/np.maximum(lengths, 1e-8)).min(axis=1)/.2, 0., 1.)
        if label == "head_neck_chest":
            # A short pivot can track changes but gives a rig-specific absolute angle.
            torso = raw[:, SLOTS.index("Neck")]-raw[:, SLOTS.index("Hips")]
            ratio = edge_length[:, 0]/np.maximum(np.linalg.norm(torso, axis=1), 1e-8)
            native = source.rest[[source.ids[s] for s in source_slots]] @ source.basis
            base, _, base_lengths = measure(native, axis)
            bind, _, _ = measure(target.rest[ids], axis)
            delta = np.clip(np.arccos(cosine)-np.arccos(base), -np.radians(16.), np.radians(16.))
            normalized = np.cos(np.clip(np.arccos(bind)+delta, 0., np.pi))
            trust = np.clip((ratio-.07)/.07, 0., 1.)
            cosine = trust*cosine+(1.-trust)*normalized
            confidence *= (.35+.65*trust)*valid[:, SLOTS.index("Hips")]*(base_lengths.min()>1e-8)
            if np.any(trust[use] < 1.):
                evidence = "source_keypoints_with_native_reference"
        rows.append((label, slots, ids, axis, cosine, raw_cos, use, weight*confidence*use, evidence))
    return rows


def measure(points, axis):
    """Return angle cosine and its gradients on the first and third markers."""
    u = (points[..., 0, :]-points[..., 1, :])*axis
    v = (points[..., 2, :]-points[..., 1, :])*axis
    lengths = np.stack((np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)),axis=-1)
    u, v = unit(u), unit(v)
    cosine = np.clip(np.sum(u*v, axis=-1), -1., 1.)
    grad_a = (v-cosine[..., None]*u)*axis/np.maximum(lengths[..., 0, None], 1e-8)
    grad_c = (u-cosine[..., None]*v)*axis/np.maximum(lengths[..., 1, None], 1e-8)
    return cosine, (grad_a, grad_c), lengths


def angle_report(rows, seed, readback):
    summary, fields = {}, {}
    for label, slots, ids, axis, goal, raw, use, weight, evidence in rows:
        before, _, _ = measure(seed[:, ids], axis)
        after, _, _ = measure(readback[:, ids], axis)
        src, dst0, dst1, expected = (np.degrees(np.arccos(a)) for a in (raw, before, after, goal))
        summary[label] = {"slots": slots, "pivot": slots[1], "space": "world_xz" if axis[1] == 0. else "3d",
                          "source_evidence": evidence, "source_frames": int(use.sum()),
                          "constrained_frames": int(np.count_nonzero(weight)),
                          "source_median_deg": float(np.median(src[use])),
                          "calibrated_goal_median_deg": float(np.median(expected[use])),
                          "output_median_deg": float(np.median(dst1[use])),
                          "goal_mean_absolute_error_deg": float(np.mean(np.abs(expected[use]-dst1[use]))),
                          "mean_absolute_error_deg": float(np.mean(np.abs(src[use]-dst1[use])))}
        fields.update({f"{label}_{key}": value for key,value in
                       (("valid",use), ("weight",weight), ("source_deg",src), ("goal_deg",expected),
                        ("seed_deg",dst0), ("target_deg",dst1))})
    return summary, fields
