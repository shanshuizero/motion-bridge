"""Anatomical observations, source replay and target IK/FK for the shared CST graph."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fbxpipe.alignment import CHAINS, body_basis, canonical_axes, limb_frames, strict_tpose, two_bone_ik
from fbxpipe.foot_orientation import FOOT_SLOTS, apply_orientation, calibrate_feet, infer_foot, observe_foot
from umf.core import IDENTITY_Q, load_cst_template, q_from_matrix, q_from_to, q_to_matrix
from umf.core import q_slerp


RECIPE = "cst-solver-v5"
RELATIVE_RECIPE = "bind-relative-body-v4"
MOTION_RECIPE = "observed-body-motion-v1"
OBSERVED_MODES = {"estimated_strict_from_posed_default", MOTION_RECIPE}
MODES = ("fk", "limb_ik", "full_body_ik")
SLOTS = tuple(load_cst_template("full").names)
TORSO = ("Hips", "Spine3", "Head")
BODY_SLOTS = ("motion_root", "Hips", "Spine1", "Spine2", "Spine3", "Neck", "Head",
              "Clavicle_L", "Clavicle_R", *(slot for chain in CHAINS.values() for slot in chain))
BODY_GUIDES = (*BODY_SLOTS, "HeadEnd", "Ball_L", "Ball_R", "Toe_L", "Toe_R", "Heel_L", "Heel_R")
CERVICAL_SLOTS = ("Neck", "Head")
CLAVICLE_SLOTS = ("Clavicle_L", "Clavicle_R")
PLANE_MIN = np.sin(np.deg2rad(5.0))
GRAPH = {"version": RECIPE, "slots": SLOTS, "chains": CHAINS, "modes": MODES,
         "torso": TORSO, "pole_space": "character_reference_world",
         "world": "RH_X-left_Y-up_Z-forward_m", "rotation": "xyzw",
         "arms": "two_segment_reference_relative_roll_with_observed_plane_transport_and_wrist_carry",
         "full_body": "simultaneous_limbs_and_torso_position_dls_root_locked"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


GRAPH_HASH = digest(GRAPH)


def matrices(quaternions):
    q = np.asarray(quaternions)
    return np.array([q_to_matrix(x) for x in q.reshape(-1, 4)]).reshape(*q.shape[:-1], 3, 3)


def quaternions(rotations):
    shape = rotations.shape[:-2]
    result = np.array([q_from_matrix(x) for x in rotations.reshape(-1, 3, 3)]).reshape(*shape, 4)
    if result.ndim > 1:
        flip = np.sum(result[1:] * result[:-1], axis=-1) < 0
        result[1:] *= np.cumprod(np.where(flip, -1, 1), axis=0)[..., None]
    return result


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def angle(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))


def perpendicular(vec, direction):
    return vec - np.sum(vec * direction, axis=-1, keepdims=True) * direction


def swing(a, b):
    return q_to_matrix(q_from_to(a, b))


def derivatives(points, clock):
    if len(clock) < 2:
        velocity = acceleration = jerk = np.zeros_like(points)
    else:
        velocity = np.gradient(points, clock, axis=0)
        acceleration = np.gradient(velocity, clock, axis=0)
        jerk = np.gradient(acceleration, clock, axis=0)
    return {"velocity_mps": velocity, "acceleration_mps2": acceleration, "jerk_mps3": jerk}


def despike_tracks(points, clock, valid, scale):
    """Remove isolated acceleration/jerk reversals with a bounded cubic estimate."""
    clean = points.copy()
    if len(clock) < 5:
        return clean
    dt = np.diff(clock)
    velocity = np.diff(points, axis=0) / dt[:, None, None]
    acceleration = np.diff(velocity, axis=0) / ((dt[1:]+dt[:-1])*.5)[:, None, None]
    jerk = np.diff(acceleration, axis=0) / dt[1:-1, None, None]
    neighbors = np.array([-2, -1, 1, 2])
    stencil = np.arange(2, len(clock)-2)[:, None] + neighbors
    t = clock[stencil]-clock[2:-2, None]
    weights = np.ones_like(t)
    for k in range(4):
        other = np.arange(4) != k
        weights[:, k] = np.prod(-t[:, other]/(t[:, k:k+1]-t[:, other]), axis=1)
    estimate = np.einsum("ft,ftkj->fkj", weights, points[stencil])
    error = points[2:-2]-estimate
    size = np.linalg.norm(error, axis=-1)
    # An impulse makes the two jerk samples oppose one another across its peak.
    entering = np.sum(jerk[:-1] * error, axis=-1)
    leaving = np.sum(jerk[1:] * error, axis=-1)
    magnitude = np.linalg.norm(acceleration, axis=-1)
    baseline = np.maximum(magnitude[:-2], magnitude[2:])
    usable = valid[stencil].all(axis=1) & valid[2:-2]
    spike = usable & (entering < 0.) & (leaving > 0.) & (magnitude[1:-1] > 1.55*baseline)
    spike &= size > .0015*scale
    amount = np.minimum(.009*scale, size*.8)
    clean[2:-2] -= (spike*amount)[..., None] * unit(error)
    return clean


def segment_frames(directions, poles, fallback):
    """Right-handed segment frames with a pole-anchored azimuth."""
    x = unit(directions)
    y = perpendicular(poles, x)
    unusable = np.linalg.norm(y, axis=-1) < 1e-8
    y[unusable] = perpendicular(fallback[unusable], x[unusable])
    still = np.linalg.norm(y, axis=-1) < 1e-8
    y[still] = perpendicular(np.eye(3)[np.argmin(np.abs(x[still]), axis=-1)], x[still])
    y = unit(y)
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def signed_angle(a, b, axis):
    return np.arctan2(np.sum(axis * np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))


def wrap(value):
    return np.arctan2(np.sin(value), np.cos(value))


def stabilize_arm(frames, raw_roll, observed, confidence, valid, times, reference):
    """Calibrate the roll zero and carry the observed plane across short straight-arm gaps."""
    if reference.get("biped_reference"):
        neutral, method = reference["roll_rad"], "biped_tpose_reference"
    elif reference["reliable"]:
        neutral, method = reference["roll_rad"], "native_reference_plane"
    elif reference.get("strict_standard"):
        neutral, method = 0., "strict_tpose_convention"
    else:
        circular = np.exp(1j * raw_roll[observed])
        mean = circular.mean() if circular.size else 0j
        if circular.size >= 5 and abs(mean) >= .85:
            center = np.angle(mean)
            neutral = float(wrap(center + np.median(wrap(raw_roll[observed] - center))))
            method = "observed_motion_plane"
        else:
            neutral, method = 0., "strict_tpose_convention"

    residual = wrap(raw_roll-neutral)
    if observed.any():
        # Interpolate continuous phase only for the geometrically unobservable frames.
        residual[~observed] = np.interp(times[~observed], times[observed], np.unwrap(residual[observed]))
    else:
        residual[:] = 0.
    intrinsic = frames @ roll_matrices(-neutral-residual)
    measured = frames @ roll_matrices(-raw_roll)
    axis, base = frames[:, :, 0], intrinsic[:, :, 1]
    offsets, weights = [], []
    for order in (range(len(times)), range(len(times)-1, -1, -1)):
        previous = None
        carried = np.zeros_like(base)
        weight = np.zeros(len(times))
        for i in order:
            if not valid[i]:
                previous = None
            elif observed[i]:
                last = times[i]
                carried[i] = measured[i, :, 1]
                previous = i
            elif previous is not None:
                carried[i] = swing(axis[previous], axis[i]) @ carried[previous]
                weight[i] = max(0., 1. - abs(times[i]-last)/.15)
                previous = i
        offsets.append(signed_angle(base, carried, axis))
        weights.append(weight)
    # Blend as angular offsets, keeping the joint axis fixed. Two anchors bridge brief gaps.
    total = weights[0] + weights[1]
    blend = np.divide(weights[1], total, out=np.zeros_like(total), where=total > 0)
    offset = wrap(offsets[0] + blend * wrap(offsets[1]-offsets[0]))
    offset *= np.minimum(total, 1.) * (1. - confidence)
    stable = intrinsic @ roll_matrices(offset)
    stable[observed] = measured[observed]
    return stable, residual, neutral, method


@dataclass
class Rig:
    skeleton: object
    mapping: dict
    tpose_guide: dict | None = None
    single_toe_heading: bool = False
    terminal_reference: dict | None = None

    def __post_init__(self):
        self.slots = {slot: name for name, slot in self.mapping.items() if name in self.skeleton.index and slot in SLOTS}
        self.ids = {slot: self.skeleton.index[name] for slot, name in self.slots.items()}
        self.anchor = self.ids.get("motion_root", self.ids.get("Hips"))
        if self.anchor is None:
            raise ValueError("Solver requires a pelvis or motion root")
        self.root = self.skeleton.index[self.skeleton.chain(self.skeleton.names[self.anchor])[0]]
        self.bind, self.rest = self.skeleton.fk()
        self.basis = body_basis(self.skeleton, self.slots, self.rest)
        anatomical = limb_frames(self.skeleton, self.slots, self.rest, self.basis)
        self.calibration = {slot: self.bind[i, :3, :3].T @ anatomical.get(slot, self.basis)
                            for slot, i in self.ids.items()}
        self.reference_planes = {}
        for label, chain in CHAINS.items():
            if not all(slot in anatomical for slot in chain):
                continue
            a, b, c = self.rest[[self.ids[slot] for slot in chain]] @ self.basis
            upper, lower = unit(b-a), unit(c-b)
            chord = unit(c-a)
            plane = unit(perpendicular(b-a, chord)) if np.linalg.norm(c-a) > 1e-8 else np.zeros(3)
            axes = self.basis.T @ anatomical[chain[0]]
            pole_y = unit(perpendicular(plane, upper))
            lower_axes = self.basis.T @ anatomical[chain[1]]
            lower_y = unit(perpendicular(plane, lower))
            reliable = bool(np.linalg.norm(np.cross(upper, lower)) >= PLANE_MIN and np.linalg.norm(pole_y) > .5)
            self.reference_planes[label] = {"points_m": np.array([a, b, c]), "pole": plane,
                "convention_pole": unit(perpendicular(axes[:, 1], chord)), "upper": upper,
                "flexion_deg": float(angle(upper, lower)), "reliable": reliable,
                "strict_standard": self.skeleton.template_id.startswith("MetaHuman-CST-"),
                "roll_rad": np.array([signed_angle(pole_y, axes[:, 1], upper),
                                      signed_angle(lower_y, lower_axes[:, 1], lower)])}
        self.guided_limbs = {}
        if self.tpose_guide is not None:
            for label, chain in CHAINS.items():
                guide = self.tpose_guide["limbs"][label]
                if label not in self.reference_planes or [self.slots[s] for s in chain] != guide["nodes"]:
                    continue
                calibration = {slot: np.asarray(guide["calibration"][slot]) for slot in chain}
                # The same Biped joint labels must also use the same local primary axes.
                for slot, child in zip(chain, chain[1:]):
                    i, j = self.ids[slot], self.ids[child]
                    actual = self.bind[i, :3, :3].T @ (self.rest[j] - self.rest[i])
                    if angle(actual, calibration[slot][:, 0]) > 1.:
                        break
                else:
                    self.calibration.update(calibration)
                    self.guided_limbs[label] = np.asarray(guide["neutral_roll_rad"])
        self.parents = [self.skeleton.index[j.parent] if j.parent is not None else -1 for j in self.skeleton.joints]
        self.foot_frames, self.foot_toes, self.foot_methods = calibrate_feet(self, single_toe_heading=self.single_toe_heading)
        for slot, evidence in (self.terminal_reference or {}).items():
            if slot in self.foot_frames:
                self.foot_frames[slot] = np.asarray(evidence["local_axes"])
                self.foot_methods[slot] = evidence["method"]
        self.rest_local = matrices(np.array([j.rest_q for j in self.skeleton.joints]))
        self.offsets = np.array([j.rest_t for j in self.skeleton.joints])
        self.spine = []
        hips = self.slots.get("Hips")
        tip = next((self.slots[s] for s in ("Neck", "Spine3", "Spine2", "Spine1", "Head") if s in self.slots), None)
        if hips and tip:
            path = self.skeleton.chain(tip)
            if hips in path[:-1]:
                self.spine = [self.skeleton.index[n] for n in path[path.index(hips):]]
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.rest[self.spine], axis=0), axis=-1))]
        self.spine_u = distance / distance[-1] if distance[-1] > 1e-8 and np.all(np.diff(distance) > 1e-8) else np.empty(0)
        self.rig_hash = digest({"skeleton": self.skeleton.to_dict(), "mapping": self.slots,
                                **({"single_toe_heading": True} if "single_toe_heading" in self.foot_methods.values() else {}),
                                **({"terminal_reference": self.terminal_reference} if self.terminal_reference else {}),
                                **({"guide": self.tpose_guide} if self.tpose_guide is not None else {})})

    def record(self):
        # UMF skeleton serialization rounds rest transforms to six decimals.
        # Near-straight IK replay needs the unrounded basis used for extraction.
        native = self.skeleton.to_dict()
        for entry, joint in zip(native["joints"], self.skeleton.joints):
            entry["rest"] = {"t": joint.rest_t.tolist(), "q": joint.rest_q.tolist()}
        chains = {}
        for key, slots in CHAINS.items():
            if not all(s in self.ids for s in slots):
                chains[key] = {"available": False}
                continue
            ids = [self.ids[s] for s in slots]
            frame = canonical_axes(key)
            chains[key] = {"available": True, "nodes": [self.slots[s] for s in slots],
                           "segment_lengths_m": np.linalg.norm(np.diff(self.rest[ids], axis=0), axis=1).tolist(),
                           "pole_proximal": [0., 1., 0.], "pole_tpose_world": frame[:, 1].tolist(),
                           "positive_flex_axis_proximal": [0., 0., -1.],
                           "positive_flex_axis_tpose_world": (-frame[:, 2]).tolist(),
                           "end_reference_axes": self.calibration[slots[-1]].tolist(),
                           "limits": {self.slots[s]: (getattr(self.skeleton.joints[self.ids[s]], "limits", None) or {})
                                      for s in slots}}
            if key in self.reference_planes:
                reference = self.reference_planes[key]
                chains[key]["native_plane"] = {"reliable": reference["reliable"],
                                              "flexion_deg": reference["flexion_deg"],
                                              "axial_neutral_deg": np.degrees(reference["roll_rad"]).tolist()}
            if key in self.guided_limbs:
                chains[key]["transfer_neutral"] = {"method": "biped_tpose_reference",
                                                   "roll_deg": np.degrees(self.guided_limbs[key]).tolist()}
        return {"graph": GRAPH, "graph_hash": GRAPH_HASH, "rig_hash": self.rig_hash, "chains": chains,
                **({"terminal_reference": self.terminal_reference} if self.terminal_reference else {}),
                **({"tpose_guide": self.tpose_guide} if self.tpose_guide is not None else {}),
                "native_skeleton": native, "native_rest_hash": digest(native), "native_joint_order": self.skeleton.names,
                "motion_anchor": self.skeleton.names[self.anchor], "native_root": self.skeleton.names[self.root],
                "body_basis": self.basis.tolist(),
                "foot_orientation": {s: {"method": self.foot_methods[s],
                    "ankle_local_axes": frame.tolist(),
                    "toe_roots": [self.skeleton.names[i] for i in self.foot_toes[s]]}
                    for s, frame in self.foot_frames.items()},
                "spine": {"nodes": [self.skeleton.names[i] for i in self.spine], "coordinates": self.spine_u.tolist()},
                "parent_relative_rest": {j.name: {"parent": j.parent, "offset_m": self.offsets[i].tolist(),
                    "length_m": float(np.linalg.norm(self.offsets[i])) if j.parent is not None else None,
                    "rotation_xyzw": j.rest_q.tolist()} for i, j in enumerate(self.skeleton.joints)},
                "joints": {s: {"node": self.slots[s], "path": self.skeleton.chain(self.slots[s]),
                               "bind_matrix": self.bind[i].tolist(), "anatomical_axes": self.calibration[s].tolist()}
                           for s, i in self.ids.items()}}

    def fk(self, local, offsets):
        count = len(local)
        world = np.broadcast_to(np.eye(4), (count, len(self.parents), 4, 4)).copy()
        world[:, :, :3, :3] = local
        world[:, :, :3, 3] = offsets
        for i in self.skeleton._order:
            p = self.parents[i]
            if p >= 0:
                world[:, i] = world[:, p] @ world[:, i]
        return world

    def localize(self, orientation, position):
        local = orientation.copy()
        offsets = position.copy()
        for i, parent in enumerate(self.parents):
            if parent >= 0:
                inv = orientation[:, parent].transpose(0, 2, 1)
                local[:, i] = inv @ orientation[:, i]
                offsets[:, i] = (inv @ (position[:, i] - position[:, parent])[..., None])[..., 0]
        return local, offsets


def extract(clip, rig, *, motion_direct=False):
    """Extract anatomical control observations and native FK channels for replay."""
    positions = np.asarray(clip.positions, dtype=float)
    orientation = matrices(clip.rotations)
    local, offsets = rig.localize(orientation, positions)
    count = len(positions)
    flags = np.zeros((count, len(SLOTS)), dtype=np.uint8)
    frames = np.broadcast_to(np.eye(3), (count, len(SLOTS), 3, 3)).copy()
    landmarks = np.zeros((count, len(SLOTS), 3))
    for slot, i in rig.ids.items():
        j = SLOTS.index(slot)
        flags[:, j] = 1 if clip.valid_mask is None else clip.valid_mask[:, i]
        frames[:, j] = rig.basis.T @ orientation[:, i] @ rig.calibration[slot]
        landmarks[:, j] = (positions[:, i] - rig.rest[rig.anchor]) @ rig.basis
    foot_frames = np.broadcast_to(np.eye(3), (count, len(FOOT_SLOTS), 3, 3)).copy()
    foot_reference = np.repeat(np.eye(3)[None], len(FOOT_SLOTS), axis=0)
    foot_confidence = np.zeros((count, len(FOOT_SLOTS)))
    for j, slot in enumerate(FOOT_SLOTS):
        if slot in rig.ids:
            foot_frames[:, j], foot_confidence[:, j] = observe_foot(rig, slot, positions, orientation, clip.valid_mask)
            foot_reference[j] = rig.basis.T @ rig.bind[rig.ids[slot], :3, :3] @ rig.foot_frames[slot]
    chain_points = np.zeros((count, len(CHAINS), 3, 3))
    pole = np.zeros((count, len(CHAINS), 3))
    valid = np.zeros((count, len(CHAINS)), dtype=np.uint8)
    pole_observed = valid.copy()
    flexion = np.zeros((count, len(CHAINS)))
    rolls = np.zeros((count, len(CHAINS), 2))
    plane_normal = np.zeros_like(pole)
    confidence = np.zeros_like(flexion)
    stable_arm = np.broadcast_to(np.eye(3), (count, len(CHAINS), 2, 3, 3)).copy()
    arm_delta = np.zeros_like(rolls)
    arm_neutral = np.zeros((len(CHAINS), 2))
    arm_method = np.full(arm_neutral.shape, "unavailable", dtype="U32")
    native_alignment = np.broadcast_to(np.eye(3), (count, len(CHAINS), 2, 3, 3)).copy()
    for k, (key, chain) in enumerate(CHAINS.items()):
        if not all(s in rig.ids for s in chain):
            continue
        ids = [SLOTS.index(s) for s in chain]
        points = landmarks[:, ids]
        chain_points[:, k] = points
        a, b, c = points.transpose(1, 0, 2)
        valid[:, k] = flags[:, ids].all(axis=1) & (np.linalg.norm(np.diff(points, axis=1), axis=-1) > 1e-8).all(axis=1)
        direction = unit(c - a)
        bend = perpendicular(b - a, direction)
        upper, lower = unit(b - a), unit(c - b)
        normal = np.cross(upper, lower)
        frame = frames[:, ids[0]]
        strength = np.linalg.norm(normal, axis=-1)
        plane_normal[:, k] = np.where(valid[:, k, None], unit(normal), 0.)
        confidence[:, k] = np.clip(strength / PLANE_MIN, 0., 1.) * valid[:, k]
        pole_observed[:, k] = (strength >= PLANE_MIN) & valid[:, k].astype(bool)
        fallback = frame[0, :, 1]
        for i in range(count):
            if valid[i, k] and np.linalg.norm(bend[i]) > 1e-7:
                fallback = unit(bend[i])
            else:
                carried = perpendicular(fallback, direction[i])
                if np.linalg.norm(carried) < 1e-7:
                    carried = perpendicular(frame[i, :, 1], direction[i])
                fallback = unit(carried)
            pole[i, k] = fallback
        flexion[:, k] = np.arctan2(-np.sum(normal * frame[:, :, 2], axis=-1), np.sum(upper * lower, axis=-1))
        # The two segment directions are positional observations, with axial roll from the measured frame.
        for j in range(2):
            segments = points[:, j + 1] - points[:, j]
            usable = valid[:, k].astype(bool)
            native = frames[:, ids[j]].copy()
            for i in np.flatnonzero(usable):
                prior = frames[i, ids[j]]
                frames[i, ids[j]] = swing(prior[:, 0], segments[i]) @ prior
            aimed = frames[:, ids[j]]
            native_alignment[usable, k, j] = aimed[usable].transpose(0, 2, 1) @ native[usable]
            geometric = segment_frames(segments[usable], pole[usable, k], aimed[usable, :, 1])
            relative = geometric.transpose(0, 2, 1) @ aimed[usable]
            rolls[usable, k, j] = np.arctan2(relative[:, 2, 1], relative[:, 1, 1])
            if key.startswith("arm") and key in rig.reference_planes:
                reference = rig.reference_planes[key]
                if key in rig.guided_limbs:
                    reference = {**reference, "roll_rad": rig.guided_limbs[key], "biped_reference": True}
                stable_arm[:, k, j], arm_delta[:, k, j], arm_neutral[k, j], arm_method[k, j] = stabilize_arm(
                    aimed, rolls[:, k, j], pole_observed[:, k].astype(bool), confidence[:, k], valid[:, k], clip.time,
                    {**reference, "roll_rad": float(reference["roll_rad"][j])})
    relative = relative_observations(clip, rig, positions, orientation, local, flags, motion_direct=motion_direct)
    rest_lengths = np.linalg.norm(np.diff(relative["relative_reference_limb_points_m"], axis=1), axis=-1).sum(axis=1)
    scale = np.repeat(rest_lengths, 2)
    valid_tracks = np.repeat(valid.astype(bool), 2, axis=1)
    def clean_limbs(points):
        proximal = points[:, :, :1]
        relative_points = (points[:, :, 1:]-proximal).reshape(count, -1, 3)
        cleaned = despike_tracks(relative_points, clip.time, valid_tracks, scale)
        return np.concatenate((proximal, proximal+cleaned.reshape(count, len(CHAINS), 2, 3)), axis=2)
    clean_world = clean_limbs(chain_points)
    root = relative["relative_root_displacement_m"]
    leg_length = [rest_lengths[k] for k,label in enumerate(CHAINS) if label.startswith("leg") and rest_lengths[k] > 0.]
    root_scale = np.mean(leg_length) if leg_length else max(np.ptp(rig.rest[:, 1]), 1e-8)
    hips = rig.ids.get("Hips", rig.anchor)
    root_valid = np.ones(count, bool) if clip.valid_mask is None else clip.valid_mask[:, hips].astype(bool)
    root_clean = despike_tracks(root[:, None], clip.time, root_valid[:, None], root_scale)[:, 0]
    hip_points = (positions[:, hips:hips+1]-rig.rest[rig.anchor]) @ rig.basis
    body_points = landmarks-hip_points
    filtered_body = despike_tracks(body_points, clip.time, flags.astype(bool) & root_valid[:, None], root_scale)
    filtered_body += hip_points
    raw_foot_frames = quaternions(foot_frames)
    methods = np.array([rig.foot_methods.get(s, "unavailable") for s in FOOT_SLOTS], dtype="U24")
    plants = np.zeros((count, len(FOOT_SLOTS)), dtype=np.uint8)
    foot_valid = flags[:, [SLOTS.index(s) for s in FOOT_SLOTS]].copy()
    heading = (rig.basis.T @ orientation[:, hips] @ rig.bind[hips, :3, :3].T @ rig.basis)[:, :, 2]
    if motion_direct and {"Thigh_L", "Thigh_R"} <= rig.ids.keys():
        li, ri = (SLOTS.index(s) for s in ("Thigh_L", "Thigh_R"))
        across = filtered_body[:, li]-filtered_body[:, ri]
        across[:, 1] = 0.
        use = flags[:, li].astype(bool) & flags[:, ri].astype(bool) & (np.linalg.norm(across, axis=1) > 1e-8)
        across = unit(across)
        heading[use] = np.cross(across[use], [0., 1., 0.])
        facing = np.stack((across[use], np.broadcast_to([0., 1., 0.], across[use].shape), heading[use]), axis=-1)
        root_rotation = matrices(relative["relative_root_delta_xyzw"])
        root_rotation[use] = facing
        relative["relative_root_delta_xyzw"] = quaternions(root_rotation)
    for j, slot in enumerate(FOOT_SLOTS):
        k = tuple(CHAINS).index("leg_"+slot[-1])
        toe = rig.ids.get("Toe_"+slot[-1])
        toe_ids = set(rig.foot_toes.get(slot, ())) | ({toe} if toe is not None else set())
        have_toes = bool(toe_ids) and (clip.valid_mask is None or clip.valid_mask[:, sorted(toe_ids)].any())
        if methods[j] == "rigid_ankle" and not have_toes and valid[:, k].any() and rest_lengths[k] > 1e-8:
            foot_frames[:, j], plants[:, j] = infer_foot(
                clean_world[:, k], heading, root_clean, clip.time, valid[:, k].astype(bool), rest_lengths[k])
            foot_valid[:, j] &= valid[:, k]
            methods[j] = "leg_plane"
        elif motion_direct and methods[j] == "heel_forefoot":
            heel = f"Heel_{slot[-1]}"
            tip = next(s for s in (f"Ball_{slot[-1]}", f"Toe_{slot[-1]}") if s in rig.ids)
            i, r = (SLOTS.index(s) for s in (tip, heel))
            direction = filtered_body[:, i]-filtered_body[:, r]
            use = foot_valid[:,j].astype(bool) & flags[:,i].astype(bool) & flags[:,r].astype(bool)
            use &= np.linalg.norm(direction,axis=1) > 1e-8
            use &= angle(foot_frames[:,j,:,2], direction) < 30.
            for f in np.flatnonzero(use):
                axes = foot_frames[f,j]
                foot_frames[f,j] = swing(axes[:,2], direction[f]) @ axes
    return {"graph_hash": np.array(GRAPH_HASH), "rig_hash": np.array(rig.rig_hash),
            "timestamps": np.asarray(clip.time, dtype=float), "slots": np.asarray(SLOTS),
            "valid": flags, "fk_anatomy_xyzw": quaternions(frames), "fk_positions_m": landmarks,
            "foot_orientation_xyzw": quaternions(foot_frames),
            "foot_raw_orientation_xyzw": raw_foot_frames,
            "foot_reference_xyzw": quaternions(foot_reference),
            "foot_toe_fit_confidence": foot_confidence,
            "foot_orientation_valid": foot_valid,
            "foot_orientation_method": methods, "foot_inferred_plant": plants,
            "foot_toe_root_count": np.array([len(rig.foot_toes.get(s, ())) for s in FOOT_SLOTS]),
            "fk_native_local_xyzw": quaternions(local), "fk_native_offsets_m": offsets,
            "root_displacement_m": (positions[:, rig.anchor] - rig.rest[rig.anchor]) @ rig.basis,
            "root_orientation_delta_xyzw": quaternions(
                rig.basis.T @ orientation[:, rig.anchor] @ rig.bind[rig.anchor, :3, :3].T @ rig.basis),
            "pelvis_local_shift_m": (np.einsum("fij,fj->fi", orientation[:, rig.parents[rig.ids["Hips"]]],
                 offsets[:, rig.ids["Hips"]] - rig.offsets[rig.ids["Hips"]]) @ rig.basis
                 if "Hips" in rig.ids and rig.ids["Hips"] != rig.anchor and rig.parents[rig.ids["Hips"]] >= 0
                 else np.zeros((count, 3))),
            "spine_u": rig.spine_u,
            "spine_positions_m": (positions[:, rig.spine] - rig.rest[rig.anchor]) @ rig.basis
                if rig.spine_u.size else np.empty((count, 0, 3)),
            "spine_valid": (np.ones((count, len(rig.spine)), dtype=np.uint8) if clip.valid_mask is None else
                clip.valid_mask[:, rig.spine].astype(np.uint8)) if rig.spine_u.size else np.empty((count, 0), dtype=np.uint8),
            "spine_delta_xyzw": quaternions(rig.basis.T @ orientation[:, rig.spine]
                @ rig.bind[rig.spine, :3, :3].transpose(0, 2, 1) @ rig.basis) if rig.spine_u.size else np.empty((count, 0, 4)),
            "limb_points_m": chain_points, "limb_pole": pole, "limb_pole_observed": pole_observed,
            "limb_valid": valid, "limb_signed_flexion_rad": flexion,
            "limb_plane_normal": plane_normal, "limb_plane_confidence": confidence,
            "arm_plane_xyzw": quaternions(stable_arm), "arm_roll_delta_xyzw": quaternions(roll_matrices(arm_delta)),
            "arm_neutral_roll_rad": arm_neutral, "arm_neutral_method": arm_method,
            "limb_roll_xyzw": quaternions(roll_matrices(rolls)),
            "limb_native_alignment_xyzw": quaternions(native_alignment),
            "limb_end_xyzw": quaternions(frames[:, [SLOTS.index(chain[-1]) for chain in CHAINS.values()]]),
            "full_body_goals_m": chain_points[:, :, -1].copy(),
            "full_body_enabled": valid.copy(),
            "full_body_torso_xyzw": quaternions(frames[:, [SLOTS.index(s) for s in TORSO]]),
            "full_body_torso_positions_m": landmarks[:, [SLOTS.index(s) for s in TORSO]],
            "clean_limb_points_m": clean_world,
            "clean_relative_limb_points_m": clean_limbs(relative["relative_limb_points_m"]),
            "clean_root_displacement_m": root_clean,
            "clean_body_positions_m": filtered_body,
            **relative}


def visibly_posed_rest(rig):
    """A take-derived pose must not zero the source's visible articulation."""
    for label, chain in CHAINS.items():
        if not all(slot in rig.ids for slot in chain):
            continue
        points = rig.rest[[rig.ids[slot] for slot in chain]] @ rig.basis
        if np.any(angle(np.diff(points, axis=0), canonical_axes(label)[:, 0]) > 30.):
            return True
    return False


def anatomical_local_motion(rig, local, flags, delta, mode, native_valid, slots):
    observed = flags[:, [SLOTS.index(s) for s in slots]].astype(bool).copy()
    vectors = np.zeros((*observed.shape, 3))
    for j, slot in enumerate(slots):
        if slot not in rig.ids:
            continue
        i = rig.ids[slot]
        parent = rig.parents[i]
        if native_valid is not None and parent >= 0:
            observed[:, j] &= native_valid[:, parent].astype(bool)
        rotation = delta[:, i]
        if mode == "estimated_strict_from_posed_default":
            # An inferred anatomical reference supplies geometry, but cannot attest these local zeroes.
            basis = rig.basis.T @ rig.bind[parent, :3, :3] if parent >= 0 else rig.basis.T
            rotation = basis @ (local[:, i] @ rig.rest_local[i].T) @ basis.T
        q = quaternions(rotation)
        xyz = q[:, :3] * np.where(q[:, 3:] < 0, -1., 1.)
        phase = 2*np.arctan2(np.linalg.norm(xyz, axis=-1), np.abs(q[:, 3]))
        if phase[observed[:, j]].max(initial=0.) < np.radians(.15):
            observed[:, j] = False
        vectors[:, j] = unit(xyz)*phase[:, None]
    return observed, vectors


def rotvec_quaternion(values):
    a = np.linalg.norm(values, axis=-1, keepdims=True)*.5
    return np.concatenate((unit(values)*np.sin(a), np.cos(a)), axis=-1)


def cervical_controls(rig, local, flags, delta, mode, native_valid):
    observed, vectors = anatomical_local_motion(rig, local, flags, delta, mode, native_valid, CERVICAL_SLOTS)
    measured = vectors.copy()
    caps = np.radians([[30.,36.,24.], [52.,80.,40.]])
    vectors = np.clip(vectors, -caps, caps) * observed[..., None]
    combined = matrices(rotvec_quaternion(vectors[:, 0])) @ matrices(rotvec_quaternion(vectors[:, 1]))
    phase = np.arccos(np.clip((np.trace(combined, axis1=-2, axis2=-1)-1.)*.5, -1., 1.))
    vectors *= np.minimum(1., np.radians(85.)/np.maximum(phase,1e-8))[:, None, None]
    return observed, measured, rotvec_quaternion(vectors)


def relative_observations(clip, rig, positions, orientation, local, flags, *, motion_direct=False):
    """Move native observations into their neutral parent frames before transfer."""
    reference = rig.bind.copy()
    reference[:, :3, :3] = rig.basis.T @ reference[:, :3, :3]
    reference[:, :3, 3] = reference[:, :3, 3] @ rig.basis
    authored = (rig.tpose_guide or {}).get("strict_native_rotations")
    mode = MOTION_RECIPE if motion_direct else "decoded_reference"
    if not motion_direct and (authored or (rig.skeleton.template_id == "FBX" and visibly_posed_rest(rig))):
        reference, _, _ = strict_tpose(rig.skeleton, rig.slots, guide=rig.tpose_guide)
        mode = "authored_guide" if authored else "estimated_strict_from_posed_default"
        for i, name in enumerate(rig.skeleton.names):
            if authored and name in authored:
                reference[i, :3, :3] = authored[name]
    rest_r, rest_p = reference[:, :3, :3], reference[:, :3, 3]
    reference_parent = np.array([rest_r[p] if p >= 0 else np.eye(3) for p in rig.parents])
    delta = reference_parent @ local @ rest_r.transpose(0, 2, 1)
    root = rig.root
    delta[:, root] = rig.basis.T @ local[:, root] @ rest_r[root].T
    count = len(positions)
    body = np.broadcast_to(np.eye(3), (count, len(SLOTS), 3, 3)).copy()
    body[:, [SLOTS.index(s) for s in rig.ids]] = delta[:, list(rig.ids.values())]
    cervical_valid, cervical_motion, cervical = cervical_controls(rig, local, flags, delta, mode, clip.valid_mask)
    body[:, [SLOTS.index(s) for s in CERVICAL_SLOTS]] = matrices(cervical)
    shoulder_valid, shoulder_motion = anatomical_local_motion(rig, local, flags, delta, mode, clip.valid_mask, CLAVICLE_SLOTS)
    size = np.minimum(np.linalg.norm(shoulder_motion,axis=-1,keepdims=True), np.radians(38.))
    shoulders = rotvec_quaternion(unit(shoulder_motion)*size*shoulder_valid[...,None])
    body[:, [SLOTS.index(s) for s in CLAVICLE_SLOTS]] = matrices(shoulders)
    parent_to_rest = {i: (rest_r[p] @ orientation[:, p].swapaxes(-1, -2) if p >= 0 else rig.basis.T)
                      for i, p in enumerate(rig.parents)}

    def link(a, b):
        before = rest_p[b]-rest_p[a]
        after = np.einsum("...ij,...j->...i", parent_to_rest[a], positions[:, b]-positions[:, a])
        return np.array([swing(before, value) for value in after])

    guide = np.broadcast_to(np.eye(3), body.shape).copy()
    guide_valid = np.zeros(flags.shape, dtype=np.uint8)
    spine_links = list(zip(rig.spine, rig.spine[1:])) if rig.spine_u.size else []
    spine_rotation = np.stack([link(a,b) for a,b in spine_links], axis=1) if spine_links else np.empty((count,0,3,3))
    spine_valid = np.ones((count, len(spine_links)), dtype=np.uint8)
    if clip.valid_mask is not None:
        for i, (a,b) in enumerate(spine_links):
            spine_valid[:, i] = clip.valid_mask[:, a] & clip.valid_mask[:, b]

    limb = np.zeros((count, len(CHAINS), 3, 3))
    rest_limb = np.zeros((len(CHAINS), 3, 3))
    for k, chain in enumerate(CHAINS.values()):
        if all(slot in rig.ids for slot in chain):
            a,b,c = (rig.ids[s] for s in chain)
            rest_limb[k] = rest_p[[a,b,c]] - rest_p[a]
            limb[:, k] = (parent_to_rest[a] @ (positions[:, [a,b,c]]-positions[:, a:a+1]).transpose(0,2,1)).transpose(0,2,1)
    pelvis = positions[:, rig.ids.get("Hips", rig.anchor)]
    reference_offset = np.array([rest_p[i]-rest_p[p] if p >= 0 else rest_p[i] for i, p in enumerate(rig.parents)])
    return {"relative_reference_mode": np.array(mode), "relative_reference_world_matrices": reference,
            "relative_reference_limb_points_m": rest_limb,
            "relative_reference_offsets_m": (reference_parent.transpose(0,2,1) @ reference_offset[..., None])[..., 0],
            "relative_reference_local_xyzw": quaternions(reference_parent.transpose(0,2,1) @ rest_r),
            "relative_limb_points_m": limb, "relative_body_delta_xyzw": quaternions(body),
            "cervical_observed": cervical_valid.astype(np.uint8), "cervical_source_rotvec_rad": cervical_motion,
            "clavicle_observed": shoulder_valid.astype(np.uint8), "clavicle_source_rotvec_rad": shoulder_motion,
            "relative_root_delta_xyzw": quaternions(delta[:, root]),
            "relative_root_displacement_m": (pelvis-pelvis[0]) @ rig.basis,
            "relative_guide_xyzw": quaternions(guide), "relative_guide_valid": guide_valid,
            "relative_spine_delta_xyzw": quaternions(delta[:, [a for a, _ in spine_links]]),
            "relative_spine_guide_xyzw": quaternions(spine_rotation), "relative_spine_guide_valid": spine_valid}


def roll_matrices(radians):
    r = np.broadcast_to(np.eye(3), (*radians.shape, 3, 3)).copy()
    r[..., 1, 1] = r[..., 2, 2] = np.cos(radians)
    r[..., 2, 1] = np.sin(radians)
    r[..., 1, 2] = -r[..., 2, 1]
    return r


def load_controls(folder, rig=None):
    with np.load(Path(folder) / "solver.npz", allow_pickle=False) as f:
        controls = {k: f[k] for k in f.files}
    if str(controls["graph_hash"]) != GRAPH_HASH or tuple(controls["slots"]) != SLOTS:
        raise ValueError("Incompatible solver graph")
    if rig and str(controls["rig_hash"]) != rig.rig_hash:
        raise ValueError("Solver data does not match the native rig")
    count = len(controls["timestamps"])
    if count == 0:
        raise ValueError("Empty solver clock")
    k, j = len(CHAINS), len(SLOTS)
    fixed = {"timestamps": (count,), "valid": (count, j), "fk_anatomy_xyzw": (count, j, 4),
             "fk_positions_m": (count, j, 3), "root_displacement_m": (count, 3),
             "root_orientation_delta_xyzw": (count, 4),
             "pelvis_local_shift_m": (count, 3),
             "limb_points_m": (count, k, 3, 3), "limb_pole": (count, k, 3), "limb_valid": (count, k),
             "limb_pole_observed": (count, k), "limb_signed_flexion_rad": (count, k),
             "limb_plane_normal": (count, k, 3), "limb_plane_confidence": (count, k),
             "arm_plane_xyzw": (count, k, 2, 4), "arm_roll_delta_xyzw": (count, k, 2, 4),
             "arm_neutral_roll_rad": (k, 2),
             "limb_end_xyzw": (count, k, 4), "full_body_goals_m": (count, k, 3),
             "limb_roll_xyzw": (count, k, 2, 4), "limb_native_alignment_xyzw": (count, k, 2, 4),
             "full_body_enabled": (count, k), "full_body_torso_xyzw": (count, len(TORSO), 4),
             "full_body_torso_positions_m": (count, len(TORSO), 3)}
    native = controls["fk_native_local_xyzw"]
    joints = len(rig.parents) if rig else native.shape[1]
    u = controls["spine_u"]
    if u.ndim != 1 or (u.size and (u[0] != 0 or u[-1] != 1 or not np.all(np.diff(u) > 0))):
        raise ValueError("Invalid spine coordinates")
    fixed.update(fk_native_local_xyzw=(count, joints, 4), fk_native_offsets_m=(count, joints, 3),
                 spine_delta_xyzw=(count, u.size, 4))
    if "spine_positions_m" in controls or "spine_valid" in controls:
        fixed.update(spine_positions_m=(count, u.size, 3), spine_valid=(count, u.size))
    if "relative_reference_world_matrices" in controls:
        links = max(u.size-1, 0)
        fixed.update(relative_reference_world_matrices=(joints, 4, 4), relative_reference_limb_points_m=(k, 3, 3),
                     relative_reference_offsets_m=(joints, 3), relative_reference_local_xyzw=(joints, 4),
                     relative_limb_points_m=(count, k, 3, 3), relative_body_delta_xyzw=(count, j, 4),
                     relative_root_delta_xyzw=(count, 4), relative_root_displacement_m=(count, 3),
                     relative_guide_xyzw=(count, j, 4), relative_guide_valid=(count, j),
                     relative_spine_delta_xyzw=(count, links, 4),
                     relative_spine_guide_xyzw=(count, links, 4), relative_spine_guide_valid=(count, links))
    if "cervical_observed" in controls:
        fixed.update(cervical_observed=(count, len(CERVICAL_SLOTS)), cervical_source_rotvec_rad=(count, len(CERVICAL_SLOTS), 3))
    if "clavicle_observed" in controls:
        fixed.update(clavicle_observed=(count,2), clavicle_source_rotvec_rad=(count,2,3))
    if "foot_orientation_xyzw" in controls:
        fixed.update(foot_orientation_xyzw=(count, 2, 4), foot_reference_xyzw=(2, 4), foot_orientation_valid=(count, 2),
                     foot_toe_root_count=(2,))
        if "foot_toe_fit_confidence" in controls:
            fixed.update(foot_toe_fit_confidence=(count, 2))
    if "foot_inferred_plant" in controls:
        fixed.update(foot_inferred_plant=(count, 2), clean_limb_points_m=(count, k, 3, 3),
                     clean_relative_limb_points_m=(count, k, 3, 3), clean_root_displacement_m=(count, 3))
    if "foot_raw_orientation_xyzw" in controls:
        fixed["foot_raw_orientation_xyzw"] = (count, 2, 4)
    if "clean_body_positions_m" in controls:
        fixed["clean_body_positions_m"] = (count, j, 3)
        if controls["foot_orientation_method"].shape != (2,):
            raise ValueError("Invalid foot orientation methods")
    for name, shape in fixed.items():
        a = controls[name]
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid solver array {name}")
        if name.endswith("xyzw") and np.max(np.abs(np.linalg.norm(a, axis=-1) - 1), initial=0) > 1e-3:
            raise ValueError(f"Non-unit solver quaternion in {name}")
    if count == 0 or np.any(np.diff(controls["timestamps"]) <= 0):
        raise ValueError("Invalid solver clock")
    if controls["arm_neutral_method"].shape != (k, 2) or np.any((controls["limb_plane_confidence"] < 0) |
                                                                 (controls["limb_plane_confidence"] > 1)):
        raise ValueError("Invalid arm calibration or plane confidence")
    return controls


def resample(controls, times, start, stop):
    clock = controls["timestamps"] - controls["timestamps"][0]
    pos = np.clip(times, clock[start], clock[stop-1])
    a = np.clip(np.searchsorted(clock, pos, side="right") - 1, start, stop-1)
    b = np.minimum(a+1, stop-1)
    interval = clock[b] - clock[a]
    weight = np.divide(pos-clock[a], interval, out=np.zeros_like(pos), where=interval>0)
    result = {k: controls[k] for k in ("graph_hash", "rig_hash", "slots", "spine_u", "arm_neutral_roll_rad",
                                      "arm_neutral_method")}
    for key in ("relative_reference_mode", "relative_reference_world_matrices", "relative_reference_limb_points_m", "relative_reference_offsets_m",
                "relative_reference_local_xyzw", "foot_orientation_method", "foot_reference_xyzw", "foot_toe_root_count"):
        if key in controls:
            result[key] = controls[key]
    for k, array in controls.items():
        if k in result or k == "timestamps":
            continue
        if k.endswith("xyzw"):
            shape = array.shape[1:]
            result[k] = np.array([[q_slerp(x, y, w) for x, y in zip(array[i].reshape(-1,4), array[j].reshape(-1,4))]
                                  for i,j,w in zip(a,b,weight)]).reshape(len(a), *shape)
        else:
            factor = weight.reshape(len(a), *([1]*(array.ndim-1)))
            if np.issubdtype(array.dtype, np.integer):
                result[k] = ((array[a].astype(bool) | (factor==1)) &
                             (array[b].astype(bool) | (factor==0))).astype(array.dtype)
            else:
                result[k] = array[a]*(1-factor) + array[b]*factor
    result["timestamps"] = np.asarray(times)
    points = result["limb_points_m"]
    vectors = unit(np.diff(points, axis=2))
    normals = np.cross(vectors[:, :, 0], vectors[:, :, 1])
    strength = np.linalg.norm(normals, axis=-1)
    valid = result["limb_valid"].astype(bool)
    result["limb_plane_normal"] = np.where(valid[..., None], unit(normals), 0.)
    result["limb_plane_confidence"] = np.clip(strength / PLANE_MIN, 0., 1.) * valid
    result["limb_pole_observed"] = ((strength >= PLANE_MIN) & valid).astype(np.uint8)
    proximal, middle, distal = points.transpose(2, 0, 1, 3)
    bend = perpendicular(middle-proximal, unit(distal-proximal))
    use = valid & (np.linalg.norm(bend, axis=-1) > 1e-7)
    result["limb_pole"][use] = unit(bend[use])
    return result


def target_arm(rig, controls, label, k):
    reference = rig.reference_planes.get(label)
    neutral = reference["roll_rad"] if reference and reference["reliable"] else 0.
    return (rig.basis @ matrices(controls["arm_plane_xyzw"][:, k])
            @ matrices(controls["arm_roll_delta_xyzw"][:, k]) @ roll_matrices(np.asarray(neutral)))


def body_directions(rig, controls):
    """Map neutral-relative link turns to actual target joints."""
    guides = {}
    u = controls["spine_u"]
    count = len(controls["timestamps"])
    if u.size > 1 and rig.spine_u.size > 1:
        turn = controls["relative_spine_guide_xyzw"]
        twist = controls["relative_spine_delta_xyzw"]
        available = controls["relative_spine_guide_valid"].astype(bool)
        for i, (parent, child) in enumerate(zip(rig.spine, rig.spine[1:])):
            overlap = (np.minimum(u[1:], rig.spine_u[i+1])-np.maximum(u[:-1], rig.spine_u[i])) / np.diff(u)
            use = overlap > 1e-9
            if parent == rig.root or not use.any():
                continue
            def compose(rotations):
                delta = np.repeat(np.eye(3)[None], count, axis=0)
                for j in np.flatnonzero(use):
                    delta = delta @ matrices([q_slerp(IDENTITY_Q, q, overlap[j]) for q in rotations[:, j]])
                return delta
            guides[parent] = child, compose(turn), available[:, use].all(axis=1), "spine_path", compose(twist)

    return guides


def relative_pelvis_displacement(rig, controls):
    """Restore pelvis travel measured in the source rig's own leg lengths."""
    source, target = [], []
    for k, (label, chain) in enumerate(CHAINS.items()):
        if not label.startswith("leg") or any(slot not in rig.ids for slot in chain):
            continue
        before = np.linalg.norm(np.diff(controls["relative_reference_limb_points_m"][k], axis=0), axis=-1).sum()
        after = np.linalg.norm(np.diff(rig.rest[[rig.ids[slot] for slot in chain]], axis=0), axis=-1).sum()
        if min(before, after) > 1e-7:
            source.append(before)
            target.append(after)
    scale = float(np.mean(target)/np.mean(source)) if source else 1.
    return controls.get("clean_root_displacement_m", controls["relative_root_displacement_m"]) @ rig.basis.T * scale, scale


def align_observed_torso(rig, controls, local, offsets):
    """Fit pelvis-to-neck and chest-to-neck directions in the target's fixed-length spine."""
    if (str(controls.get("relative_reference_mode")) not in OBSERVED_MODES
            or len(rig.spine) < 3 or "Hips" not in rig.ids or "Neck" not in rig.ids):
        return {}
    hips, neck = (rig.ids[s] for s in ("Hips", "Neck"))
    pivot = rig.spine[1]
    chest = rig.ids.get("Spine3")
    source = controls.get("clean_body_positions_m", controls["fk_positions_m"])
    valid = controls["valid"].astype(bool)
    upper = next((s for s in ("Spine3", "Spine2", "Spine1") if valid[:, SLOTS.index(s)].any()), "Spine3")
    h, n, s = [SLOTS.index(slot) for slot in ("Hips", "Neck", upper)]
    world = rig.fk(local, offsets)
    axis = unit(source[:, n]-source[:, h]) @ rig.basis.T
    mask = valid[:, h] & valid[:, n] & (np.linalg.norm(axis, axis=1) > .9)
    if not mask.any():
        return {}
    points = world[..., :3, 3]
    origin = points[:, hips]
    start = points[:, pivot]
    center = start-origin
    fit_chest = np.zeros(len(world), bool)
    pivot_goal = points[:, neck].copy()
    anchor = neck
    if chest in rig.spine[2:-1]:
        chest_axis = unit(source[:, n]-source[:, s]) @ rig.basis.T
        chest_offset = chest_axis*np.linalg.norm(points[:, neck]-points[:, chest], axis=-1, keepdims=True)
        base = center + chest_offset
        distance = np.linalg.norm(points[:, chest]-start, axis=1)
        fit_chest = mask & valid[:, s] & (np.linalg.norm(chest_axis, axis=1) > .9)
        fit_chest &= np.linalg.norm(perpendicular(base, axis), axis=1) < distance
        along = np.sum(axis*base, axis=1)
        ray = along + np.sqrt(np.maximum(distance**2-np.sum(perpendicular(base,axis)**2,axis=1), 0.))
        fit_chest &= ray > 0.
        pivot_goal[fit_chest] = (origin+axis*ray[:, None]-chest_offset)[fit_chest]
        anchor = chest
    fit_neck = mask & ~fit_chest
    span = np.linalg.norm(points[:, neck]-start, axis=1)
    ray = np.sum(axis*center, axis=1)+np.sqrt(np.maximum(span**2-np.sum(perpendicular(center,axis)**2,axis=1), 0.))
    pivot_goal[fit_neck] = (origin+axis*ray[:, None])[fit_neck]
    current = np.where(fit_chest[:, None], points[:, anchor], points[:, neck])

    def rotate(i, old, new, use, world):
        turn = np.array([swing(a,b) for a,b in zip(old[use],new[use])])
        parent = rig.parents[i]
        local[use, i] = world[use, parent, :3,:3].swapaxes(-1,-2) @ turn @ world[use, i, :3,:3]

    rotate(pivot, current-start, pivot_goal-start, mask, world)
    result = {pivot: mask}
    if fit_chest.any():
        world = rig.fk(local, offsets)
        rotate(chest, world[:, neck, :3,3]-world[:, chest, :3,3], chest_axis, fit_chest, world)
        result[chest] = fit_chest
    return result


def relative_fk(rig, controls, guides):
    count = len(controls["timestamps"])
    local = np.repeat(rig.rest_local[None], count, axis=0)
    offsets = np.repeat(rig.offsets[None], count, axis=0)
    deltas = matrices(controls["relative_body_delta_xyzw"])
    for slot, i in rig.ids.items():
        if i == rig.root or slot not in BODY_SLOTS:
            continue
        s = SLOTS.index(slot)
        use = controls["valid"][:, s].astype(bool)
        if slot in CERVICAL_SLOTS and "cervical_observed" in controls:
            use = controls["cervical_observed"][:, CERVICAL_SLOTS.index(slot)].astype(bool)
        if slot in CLAVICLE_SLOTS and "clavicle_observed" in controls:
            use = controls["clavicle_observed"][:, CLAVICLE_SLOTS.index(slot)].astype(bool)
        basis = rig.bind[rig.parents[i], :3, :3].T @ rig.basis
        local[use, i] = (basis @ deltas[use, s] @ basis.T) @ rig.rest_local[i]
    for i, (child, turn, use, _, delta) in guides.items():
        if not use.any():
            continue
        basis = rig.bind[rig.parents[i], :3, :3].T @ rig.basis
        prior = (basis @ delta[use] @ basis.T) @ rig.rest_local[i]
        edge = rig.offsets[child]
        expected = (basis @ turn[use] @ basis.T) @ (rig.rest_local[i] @ edge)
        local[use, i] = [swing(m @ edge, dest) @ m for m, dest in zip(prior, expected)]
    root = rig.root
    pelvis = rig.ids.get("Hips", root)
    local[:, root] = rig.basis @ matrices(controls["relative_root_delta_xyzw"]) @ rig.basis.T @ rig.rest_local[root]
    pelvis_world = rig.fk(local, offsets)[:, pelvis, :3, 3]
    travel, _ = relative_pelvis_displacement(rig, controls)
    offsets[:, root] += rig.rest[pelvis] + travel - pelvis_world
    return local, offsets


def body_support(rig, controls, guides):
    valid = np.zeros((len(controls["timestamps"]), len(rig.parents)), dtype=np.uint8)
    for slot, i in rig.ids.items():
        if slot in BODY_SLOTS:
            valid[:, i] = controls["valid"][:, SLOTS.index(slot)]
    for i, (_, _, mask, _, _) in guides.items():
        valid[mask, i] = 1
    if "cervical_observed" in controls:
        for j, slot in enumerate(CERVICAL_SLOTS):
            if slot in rig.ids:
                valid[:, rig.ids[slot]] = controls["cervical_observed"][:, j]
    if "clavicle_observed" in controls:
        for j, slot in enumerate(CLAVICLE_SLOTS):
            if slot in rig.ids:
                valid[:, rig.ids[slot]] = controls["clavicle_observed"][:, j]
    if "foot_orientation_valid" in controls:
        for j, slot in enumerate(FOOT_SLOTS):
            if slot in rig.ids:
                valid[:, rig.ids[slot]] = controls["foot_orientation_valid"][:, j]
    valid[:, rig.root] = 1
    return valid


def target_fk(rig, controls, mode):
    count = len(controls["timestamps"])
    frames = matrices(controls["fk_anatomy_xyzw"])
    for k, (label, chain) in enumerate(CHAINS.items()):
        if label.startswith("arm") and label in rig.reference_planes:
            valid = controls["limb_valid"][:, k].astype(bool)
            proximal, distal = [SLOTS.index(s) for s in chain[:2]]
            corrected = (rig.basis.T @ target_arm(rig, controls, label, k))[valid]
            change = corrected[:, 1] @ frames[valid, distal].transpose(0, 2, 1)
            wrist_node = rig.slots[chain[-1]]
            for s, node in rig.slots.items():
                if wrist_node in rig.skeleton.chain(node):
                    i = SLOTS.index(s)
                    frames[valid, i] = change @ frames[valid, i]
            frames[valid, proximal], frames[valid, distal] = corrected[:, 0], corrected[:, 1]
    if mode == "full_body_ik":
        frames[:, [SLOTS.index(s) for s in TORSO]] = matrices(controls["full_body_torso_xyzw"])
    local = np.repeat(rig.rest_local[None], count, axis=0)
    offsets = np.repeat(rig.offsets[None], count, axis=0)
    world_r = local.copy()
    inverse = {i: slot for slot, i in rig.ids.items()}
    redistributed = {}
    source_u = controls["spine_u"]
    if source_u.size and rig.spine_u.size and source_u.size != rig.spine_u.size:
        source = controls["spine_delta_xyzw"]
        for i, u in zip(rig.spine[1:-1], rig.spine_u[1:-1]):
            right = int(np.searchsorted(source_u, u, side="right"))
            left = right - 1
            weight = (u - source_u[left]) / (source_u[right] - source_u[left])
            delta = matrices([q_slerp(a, b, weight) for a, b in zip(source[:, left], source[:, right])])
            redistributed[i] = rig.basis @ delta @ rig.basis.T @ rig.bind[i, :3, :3]
    root = rig.basis @ matrices(controls["root_orientation_delta_xyzw"]) @ rig.basis.T @ rig.rest_local[rig.root]
    for i in rig.skeleton._order:
        parent = rig.parents[i]
        par = world_r[:, parent] if parent >= 0 else np.eye(3)
        slot = inverse.get(i)
        world_r[:, i] = par @ local[:, i]
        if i == rig.root:
            local[:, i] = root
            world_r[:, i] = root
        elif i in redistributed:
            world_r[:, i] = redistributed[i]
            local[:, i] = par.transpose(0, 2, 1) @ world_r[:, i]
        elif slot is not None:
            s = SLOTS.index(slot)
            valid = controls["valid"][:, s].astype(bool)
            desired = rig.basis @ frames[:, s] @ rig.calibration[slot].T
            world_r[valid, i] = desired[valid]
            local[:, i] = np.swapaxes(par, -1, -2) @ world_r[:, i]
    offsets[:, rig.root] += controls["root_displacement_m"] @ rig.basis.T
    hips = rig.ids.get("Hips")
    if hips is not None and hips != rig.root:
        shift = controls["pelvis_local_shift_m"] @ rig.basis.T
        offsets[:, hips] += (world_r[:, rig.parents[hips]].transpose(0, 2, 1) @ shift[..., None])[..., 0]
    return local, offsets, {rig.skeleton.names[i]: True for i in redistributed}


def limb_goals(rig, world, controls, k, chain):
    a,b,c = (rig.ids[s] for s in chain)
    if str(controls.get("relative_reference_mode", "")) in OBSERVED_MODES:
        # The observed pose supplies the bend direction even when the source axes lack an authored zero.
        lengths = np.linalg.norm(np.diff(rig.rest[[a,b,c]], axis=0), axis=-1)
        observed = controls.get("clean_limb_points_m", controls["limb_points_m"])
        segments = unit(np.diff(observed[:, k], axis=1)) @ rig.basis.T * lengths[:, None]
        middle = world[:, a, :3, 3] + segments[:, 0]
        return middle, middle + segments[:, 1]
    parent = rig.parents[a]
    mount = world[:, parent, :3, :3] @ rig.bind[parent, :3, :3].T @ rig.basis
    neutral = np.diff(rig.rest[[a,b,c]], axis=0) @ rig.basis
    before = np.diff(controls["relative_reference_limb_points_m"][k], axis=0)
    observed = controls.get("clean_relative_limb_points_m", controls["relative_limb_points_m"])
    after = np.diff(observed[:, k], axis=1)
    turned = np.array([[swing(ref, observed) @ target for ref, observed, target in zip(before, pair, neutral)]
                       for pair in after])
    posed = np.einsum("fij,fkj->fki", mount, turned)
    start = world[:, a, :3, 3]
    middle = start + posed[:, 0]
    return middle, middle + posed[:, 1]


def stabilize_relative_pole(controls, k, axis, bend, length, mount):
    """Use a nearby reliable pole only across nearly straight observations."""
    clock = controls["timestamps"]
    pole = unit(bend)
    observed = controls["limb_pole_observed"][:, k].astype(bool)
    unstable = ~observed & (np.linalg.norm(bend, axis=-1) < .01*length)
    reliable = np.flatnonzero(observed & (np.linalg.norm(bend, axis=-1) > 1e-7))
    if len(clock) < 2 or not unstable.any() or not reliable.size:
        return pole, 0
    dt = float(np.median(np.diff(clock)))
    points = controls.get("clean_relative_limb_points_m", controls["relative_limb_points_m"])[:, k, -1]
    motion = sum(np.linalg.norm(rate, axis=-1) * dt**order / divisor for order, (rate, divisor) in
                 enumerate(zip(derivatives(points, clock).values(), (1., 2., 6.)), 1))
    source_length = np.linalg.norm(np.diff(controls["relative_reference_limb_points_m"][k], axis=0), axis=-1).sum()
    changed = 0
    for i in np.flatnonzero(unstable):
        j = reliable[np.argmin(np.abs(clock[reliable]-clock[i]))]
        # Shorten the transport window when the relative endpoint is moving quickly.
        horizon = 2.5*dt / (1. + motion[i]/max(.01*source_length, 1e-6))
        if abs(clock[j]-clock[i]) <= horizon:
            carried = mount[i] @ mount[j].T @ pole[j]
            direction = perpendicular(carried, axis[i])
            if np.linalg.norm(direction) > 1e-7:
                pole[i] = unit(direction)
                changed += 1
    return pole, changed


def limb_ik(rig, local, offsets, controls, replay, body_only=False, expected=None, limb_goal_policy=None):
    world = rig.fk(local, offsets)
    goals = {}
    metrics = {}
    for k, (label, chain) in enumerate(CHAINS.items()):
        if not all(s in rig.ids for s in chain):
            continue
        a, b, c = (rig.ids[s] for s in chain)
        mask = controls["limb_valid"][:, k].astype(bool)
        if not mask.any():
            continue
        points = world[:, :, :3, 3][:, [a,b,c]]
        start = points[:, 0]
        observed = controls["limb_points_m"][:, k]
        lengths = np.linalg.norm(np.diff(points, axis=1), axis=-1)
        direct = unit(np.diff(observed, axis=1)) @ rig.basis.T
        guide = start + lengths[:, :1] * direct[:, 0]
        goal = guide + lengths[:, 1:] * direct[:, 1]
        if body_only:
            proposal = limb_goal_policy(rig, world, controls, k, chain) if limb_goal_policy else None
            guide, goal = proposal if proposal is not None else limb_goals(rig, world, controls, k, chain)
        elif replay:
            guide = observed[:, 1] @ rig.basis.T + rig.rest[rig.anchor]
            goal = observed[:, 2] @ rig.basis.T + rig.rest[rig.anchor]
        axis = unit(goal - start)
        pole_world = controls["limb_pole"][:, k] @ rig.basis.T
        bend_guide = perpendicular(guide-start, axis)
        pole = perpendicular(pole_world, axis)
        stable = np.linalg.norm(pole, axis=-1) > 1e-7
        pole = unit(np.where(stable[:, None], pole, bend_guide)) if replay else unit(bend_guide)
        raw_distance = np.linalg.norm(goal - start, axis=-1)
        l1, l2 = lengths.T
        adjusted_poles = 0
        if body_only:
            p = rig.parents[a]
            mount = world[:, p, :3, :3] @ rig.bind[p, :3, :3].T
            pole, adjusted_poles = stabilize_relative_pole(controls, k, axis, bend_guide, l1+l2, mount)
        # A folded chain with a zero chord keeps its measured proximal direction.
        mask &= (raw_distance > 1e-8) & (l1 > 1e-8) & (l2 > 1e-8)
        knee, endpoint = two_bone_ik(start, goal, lengths, pole,
                                    straight=np.linalg.norm(bend_guide, axis=-1) < 1e-8)
        corrected = not replay and not body_only and label.startswith("arm")
        end_orientation = (world[:, c, :3, :3].copy() if corrected else
                           rig.basis @ matrices(controls["limb_end_xyzw"][:, k]) @ rig.calibration[chain[-1]].T)
        rolls = matrices(controls["limb_roll_xyzw"][:, k])
        arm = target_arm(rig, controls, label, k)[mask] if corrected else None
        native_alignment = matrices(controls["limb_native_alignment_xyzw"][:, k]) if replay else None
        for j, (i, wanted) in enumerate(((a, knee), (b, endpoint))):
            parent = rig.parents[i]
            desired = wanted[mask] - world[mask, i, :3, 3]
            joint = world[mask, i, :3, :3]
            if body_only:
                edge = world[mask, (b,c)[j], :3, 3] - world[mask, i, :3, 3]
                rot = np.array([swing(before, after) @ m for before, after, m in zip(edge, desired, joint)])
            else:
                prior = joint @ rig.calibration[chain[j]]
                rot = segment_frames(desired, pole_world[mask], prior[:, :, 1]) @ rolls[mask, j]
                if replay:
                    rot = rot @ native_alignment[mask, j]
                elif corrected:
                    aimed = arm[:, j]
                    rot = np.array([swing(frame[:, 0], direction) @ frame for frame, direction in zip(aimed, desired)])
                rot = rot @ rig.calibration[chain[j]].T
            local[mask, i] = world[mask, parent, :3, :3].transpose(0, 2, 1) @ rot if parent >= 0 else rot
            world = rig.fk(local, offsets)
        if body_only:
            expected[label] = np.stack((start, knee, endpoint), axis=1), mask
            goals[b] = (knee, mask)
        else:
            parent = rig.parents[c]
            local[mask, c] = world[mask, parent, :3, :3].transpose(0, 2, 1) @ end_orientation[mask]
            world = rig.fk(local, offsets)
        goals[c] = (goal.copy(), mask)
        error = np.linalg.norm(world[:, c, :3, 3] - goal, axis=-1)
        metrics[label] = {"solved_frames": int(mask.sum()), "max_endpoint_error_m": float(error[mask].max(initial=0))}
        if body_only:
            metrics[label]["temporally_transported_poles"] = adjusted_poles
    return world, goals, metrics


def whole_body(rig, local, offsets, goals, *, overrides=None, movable=None, supported=None):
    """Joint DLS for simultaneous endpoint constraints with root and lengths fixed."""
    if overrides:
        for slot, position in overrides.items():
            if slot not in rig.ids or rig.ids[slot] not in goals:
                raise ValueError(f"Unavailable full-body endpoint {slot!r}")
            i = rig.ids[slot]
            value = np.broadcast_to(np.asarray(position, dtype=float), goals[i][0].shape)
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite goal for {slot!r}")
            goals[i] = value, goals[i][1]
    world = rig.fk(local, offsets)
    constraints = {i: set(rig.skeleton.index[n] for n in rig.skeleton.chain(rig.skeleton.names[i])[:-1])
                   - {rig.root} for i in goals}
    if movable is not None:
        constraints = {i: joints & movable for i, joints in constraints.items()}
    iterations = []
    max_error = 0.
    for frame in range(len(local)):
        active = {i: goal[frame] for i, (goal, valid) in goals.items() if valid[frame]}
        if not active:
            iterations.append(0)
            continue
        end = list(active)
        desired = np.array(list(active.values()))
        initial = world[frame:frame+1]
        ancestors = {i: constraints[i] for i in end}
        joints = sorted(set.union(*ancestors.values()))
        if supported is not None:
            joints = [j for j in joints if supported[frame, j]]
        adjusted = local[frame:frame+1]
        steps = 0
        for _ in range(24):
            err = desired - initial[0, end, :3, 3]
            if np.linalg.norm(err, axis=-1).max() <= 0.0005 or not joints:
                break
            jac = np.zeros((len(end) * 3, len(joints) * 3))
            for row, i in enumerate(end):
                for col, j in enumerate(joints):
                    if j in ancestors[i]:
                        displacement = initial[0, i, :3, 3] - initial[0, j, :3, 3]
                        jac[row*3:row*3+3, col*3:col*3+3] = np.cross(initial[0, j, :3, :3].T, displacement).T
            update = (jac.T @ np.linalg.solve(jac @ jac.T + 0.0025*np.eye(len(err)*3), err.ravel())).reshape(-1, 3)
            changed = adjusted.copy()
            for j, v in zip(joints, update):
                theta = np.linalg.norm(v)
                if theta > 1e-12:
                    q = np.r_[np.sin(min(theta, .2)/2)*v/theta, np.cos(min(theta, .2)/2)]
                    changed[0, j] = adjusted[0, j] @ q_to_matrix(q)
            candidate = rig.fk(changed, offsets[frame:frame+1])
            if np.linalg.norm(desired - candidate[0, end, :3, 3]) >= np.linalg.norm(err):
                break
            adjusted[:] = changed
            initial = candidate
            steps += 1
        world[frame] = initial[0]
        max_error = max(max_error, float(np.linalg.norm(desired - initial[0, end, :3, 3], axis=-1).max()))
        iterations.append(steps)
    return world, {"iterations": iterations, "max_endpoint_error_m": max_error, "converged": max_error <= .001}


def solve(rig, controls, mode="limb_ik", *, replay=False, goals=None, body_only=False, limb_goal_policy=None):
    if mode not in MODES or str(controls["graph_hash"]) != GRAPH_HASH:
        raise ValueError(f"Unsupported solver or graph: {mode!r}")
    spine = {}
    guides = {}
    expected = {}
    aligned_spine = {}
    relative = body_only and not replay
    if replay:
        if str(controls["rig_hash"]) != rig.rig_hash:
            raise ValueError("Source replay requires the observed rig instance")
        local = matrices(controls["fk_native_local_xyzw"])
        offsets = controls["fk_native_offsets_m"].copy()
    elif relative:
        guides = body_directions(rig, controls)
        local, offsets = relative_fk(rig, controls, guides)
        support = body_support(rig, controls, guides)
        spine = {rig.skeleton.names[i]: True for i, (_, _, use, _, _) in guides.items() if use.any()}
        aligned_spine = align_observed_torso(rig, controls, local, offsets)
        for i, observed in aligned_spine.items():
            support[observed, i] = 1
            spine[rig.skeleton.names[i]] = True
        torso = rig.fk(local, offsets)
    else:
        local, offsets, spine = target_fk(rig, controls, mode)
    quality = {}
    if mode == "fk":
        world = rig.fk(local, offsets)
    else:
        world, endpoints, quality = limb_ik(rig, local, offsets, controls, replay, relative, expected, limb_goal_policy)
        if mode == "full_body_ik" and relative:
            slots = (*TORSO, "Neck", "Clavicle_L", "Clavicle_R", "UpperArm_L", "UpperArm_R", "Thigh_L", "Thigh_R")
            for s in slots:
                if s in rig.ids:
                    i = rig.ids[s]
                    endpoints[i] = (torso[:, i, :3, 3], controls["valid"][:, SLOTS.index(s)].astype(bool))
            movable = ({i for s, i in rig.ids.items() if s in BODY_SLOTS} | set(guides)) - {
                rig.ids[s] for s in (*CERVICAL_SLOTS, *CLAVICLE_SLOTS, *FOOT_SLOTS) if s in rig.ids}
            world, quality["full_body"] = whole_body(rig, local, offsets, endpoints, overrides=goals, movable=movable,
                                                    supported=support)
            quality["full_body"]["constraints"] = [rig.skeleton.names[i] for i in endpoints]
        elif mode == "full_body_ik":
            for k, chain in enumerate(CHAINS.values()):
                i = rig.ids.get(chain[-1])
                if i in endpoints:
                    desired, enabled = endpoints[i]
                    correction = controls["full_body_goals_m"][:, k] - controls["limb_points_m"][:, k, -1]
                    endpoints[i] = (desired + correction @ rig.basis.T,
                                    enabled & controls["full_body_enabled"][:, k].astype(bool))
            for k, slot in enumerate(TORSO):
                if slot not in rig.ids:
                    continue
                i = rig.ids[slot]
                enabled = controls["valid"][:, SLOTS.index(slot)].astype(bool)
                if replay:
                    desired = controls["full_body_torso_positions_m"][:, k] @ rig.basis.T + rig.rest[rig.anchor]
                else:
                    shift = controls["full_body_torso_positions_m"][:, k] - controls["fk_positions_m"][:, SLOTS.index(slot)]
                    desired = world[:, i, :3, 3] + shift @ rig.basis.T
                endpoints[i] = (desired, enabled)
            world, quality["full_body"] = whole_body(rig, local, offsets, endpoints, overrides=goals)
    if relative:
        world = apply_orientation(rig, local, offsets, controls)
    roots = offsets[:, rig.root].copy()
    variation = rig.rest_local.transpose(0, 2, 1) @ local
    root_rotation = quaternions(local[:, rig.root] @ rig.rest_local[rig.root].T)
    variation[:, rig.root] = np.eye(3)
    if relative:
        valid = support
    else:
        valid = np.zeros(offsets.shape[:2], dtype=np.uint8)
        for s, i in rig.ids.items():
            valid[:, i] = controls["valid"][:, SLOTS.index(s)]
        valid[:, rig.root] = 1
    return {"local_rotation": quaternions(variation), "root_translation": roots, "root_rotation": root_rotation,
            "local_translation": offsets-rig.offsets, "valid_mask": valid,
            "timestamps": controls["timestamps"]-controls["timestamps"][0], "spine_distribution": spine,
            "solver": quality, "world": world, "relative_limb_targets": expected, "aligned_spine": aligned_spine}


def verify_replay(clip, rig, controls):
    """Compare each original-rig replay with independently decoded source samples."""
    original = matrices(clip.rotations)
    report, per_frame = {}, {}
    for mode in MODES:
        result = solve(rig, controls, mode, replay=True)
        position = np.linalg.norm(result["world"][:, :, :3, 3] - clip.positions, axis=-1)
        relative = np.swapaxes(original, -1, -2) @ result["world"][:, :, :3, :3]
        rotation = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1)-1)/2, -1, 1)))
        valid = np.ones(position.shape, dtype=bool) if clip.valid_mask is None else clip.valid_mask.astype(bool)
        p = np.where(valid, position, 0).max(axis=1)
        r = np.where(valid, rotation, 0).max(axis=1)
        converged = result["solver"].get("full_body", {}).get("converged", True)
        report[mode] = {"passed": bool(p.max() <= .001 and r.max() <= 1. and converged), "max_position_m": float(p.max()),
                        "max_rotation_deg": float(r.max()), "observed_joint_samples": int(valid.sum()),
                        "constraints": result["solver"]}
        per_frame[f"{mode}_position_m"], per_frame[f"{mode}_rotation_deg"] = p, r
    delta = np.swapaxes(original[:-1], -1, -2) @ original[1:]
    jumps = np.degrees(np.arccos(np.clip((np.trace(delta, axis1=-2, axis2=-1)-1)/2, -1, 1)))
    mask = jumps > 720*np.diff(clip.time)[:, None]
    report["source_jumps"] = [{"frame": int(f+1), "joint": rig.skeleton.names[j], "degrees": float(jumps[f,j])}
                              for f,j in np.argwhere(mask)]
    report["verified"] = all(report[m]["passed"] for m in MODES)
    return report, per_frame
