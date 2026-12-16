"""Transfer the pelvis/sternum/neck-root chords relative to each rig's neutral spine."""
import numpy as np

from fbxpipe.alignment import body_basis
from fbxpipe.solver import angle, matrices, quaternions, swing, unit
from fbxpipe.trajectory import rotation_error


ANCHORS = ("Hips", "Spine3", "Neck")
UP = np.array([0., 1., 0.])
COMPONENTS = ("lower_side", "lower_forward", "bend_side", "bend_forward")


def apply(rotation, vector):
    return (rotation @ vector[..., None])[..., 0]


def swings(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.stack([swing(x, y) for x, y in zip(a.reshape(-1, 3), b.reshape(-1, 3))]).reshape(*a.shape[:-1], 3, 3)


def rotation_fraction(a, b, weight):
    """Shortest-arc interpolation of batched rotations."""
    delta = quaternions(a.swapaxes(-1,-2) @ b)
    delta = np.where(delta[:,3:4]<0, -delta, delta)
    half = np.arctan2(np.linalg.norm(delta[:,:3],axis=1),delta[:,3]) * weight
    return a @ matrices(np.column_stack((unit(delta[:,:3])*np.sin(half[:,None]),np.cos(half))))


def direction_angles(direction):
    """Two signed components of the swing away from up, in radians."""
    flat = direction[..., [0, 2]]
    return unit(flat) * np.arctan2(np.linalg.norm(flat, axis=-1), direction[..., 1])[..., None]


def direction(angles):
    radians = np.linalg.norm(angles, axis=-1)
    flat = unit(angles) * np.sin(radians)[..., None]
    return np.stack((flat[..., 0], np.cos(radians), flat[..., 1]), axis=-1)


def chords(points, pelvis_axes):
    edges = np.diff(points, axis=-2) @ pelvis_axes
    lower, upper = unit(edges[..., 0, :]), unit(edges[..., 1, :])
    aligned_upper = apply(swings(lower, UP), upper)
    # An exactly reversed direction has no unique signed bend plane.
    valid = ((np.linalg.norm(edges, axis=-1) > 1e-7).all(axis=-1)
             & (lower[..., 1] > -.99999) & (aligned_upper[..., 1] > -.99999))
    return np.concatenate((direction_angles(lower), direction_angles(aligned_upper)), axis=-1), valid


def neutral_delta(delta):
    """A one-degree rest zone with a continuous transition to full motion at two degrees."""
    magnitude = np.degrees(np.linalg.norm(delta, axis=-1, keepdims=True))
    t = np.clip(magnitude - 1., 0., 1.)
    return delta * t*t*(3.-2.*t)


def standing_reference(rig, positions, basis):
    """Use a bilateral T/A arm span and a mostly upright trunk as evidence of an authored rest."""
    if not all(f"{part}_{side}" in rig.ids for part in ("UpperArm", "Hand") for side in "LR"):
        return False
    arms = np.array([positions[rig.ids[f"Hand_{s}"]]-positions[rig.ids[f"UpperArm_{s}"]] for s in "LR"])
    across = (unit(arms) @ basis)[:, 0] * np.array([1., -1.])
    trunk = positions[rig.ids["Neck"]]-positions[rig.ids["Hips"]]
    for side in "LR":
        keys = [k+"_"+side for k in ("Thigh", "Calf", "Foot")]
        if all(k in rig.ids for k in keys):
            upper, lower = np.diff(positions[[rig.ids[k] for k in keys]], axis=0)
            if angle(upper, lower) > 30.:
                return False
    return np.min(across) > .65 and angle(trunk, UP) < 25.


def source_neutral(source, target, clip, ids, target_points, manual):
    if manual:
        return source.rest[ids], source.bind[ids, :3, :3], source.basis, "profile_reference"
    native, positions = clip.skeleton.fk()
    basis = body_basis(clip.skeleton, source.slots, positions)
    # A rotated, translated or differently sized character can still have a neutral default.
    # Only fall back when the file default actually coincides with the action onset.
    height = np.linalg.norm(positions[ids[2]]-positions[ids[0]])
    same = np.allclose(clip.positions[0], positions, atol=max(1e-6, height*1e-6), rtol=0)
    if not same or standing_reference(source, positions, basis):
        return positions[ids], native[ids, :3, :3], basis, "source_file_reference"
    if clip.skeleton is not source.skeleton:
        return source.rest[ids], source.bind[ids, :3, :3], source.basis, "mapping_tpose_estimate"
    # The standalone SDK path may have no mapping T-pose (e.g. an unskinned
    # Biped export). Construct two neutral chords in the source body axes.
    edges = np.diff(positions[ids], axis=0)
    neutral = (unit(np.diff(target_points, axis=0)) @ target.basis) @ basis.T
    posed = np.vstack((positions[ids[0]], positions[ids[0]] + np.cumsum(neutral*np.linalg.norm(edges, axis=1)[:, None], axis=0)))
    rotations = native[ids, :3, :3].copy()
    corrections = swings(edges, neutral)
    rotations = corrections[[0, 1, 1]] @ rotations
    return posed, rotations, basis, "estimated_from_standard_chords"


def prepare(source, target, clip, common, *, manual_reference=False):
    count = len(clip.time)
    valid = np.zeros(count, bool)
    proxies={}
    if "Spine3" not in common and "Spine3" in target.ids:
        for slot in ("Spine2","Spine1"):
            if slot not in common:
                continue
            node=source.slots[slot]
            upper_branch=all(k in source.slots and source.skeleton.by_name[source.slots[k]].parent==node
                             for k in ("Neck","Clavicle_L","Clavicle_R"))
            if upper_branch or any(tag in node.lower() for tag in ("chest","thorax","sternum")):
                common={**common,"Spine3":(common[slot][0],target.ids["Spine3"])}
                proxies["single_chest"]=source.slots[slot]
                break
    missing = [s for s in ANCHORS if s not in common]
    meta = {"anchors": list(ANCHORS), "components": list(COMPONENTS), "neutral_zone_deg": 1.,
            "full_motion_deg": 2., "missing": missing}
    drives = {}
    samples = {"spine_valid": valid}
    if "Hips" in common:
        h, p = common["Hips"]
        hip_valid = np.ones(count, bool) if clip.valid_mask is None else clip.valid_mask[:, h].astype(bool)
        frame = target.basis @ source.basis.T
        delta = matrices(clip.rotations[:, h]) @ source.bind[h, :3, :3].T
        drives[p] = (frame @ delta @ frame.T @ target.bind[p, :3, :3], hip_valid)
    if missing:
        return drives, samples, meta
    ids, dst = (list(v) for v in zip(*(common[s] for s in ANCHORS)))
    if not manual_reference:
        # A co-located thorax/neck target supplies no second ray. Follow the
        # actual ancestor chain to the closest distinct vertebral pivot.
        hip,sternum,neck=ids
        def median_length(a,b):
            return np.median(np.linalg.norm(clip.positions[:,a]-clip.positions[:,b],axis=1))
        span=median_length(hip,neck)
        if span>1e-7 and median_length(sternum,neck)<.025*span:
            branch=source.skeleton.chain(source.skeleton.names[sternum])[:-1]
            for name in reversed(branch):
                j=source.skeleton.index[name]
                if j==hip:break
                if min(median_length(j,hip),median_length(j,neck))>.075*span:
                    proxies["coincident_chest_neck"]=[source.skeleton.names[sternum],name]
                    ids[1]=j
                    break
    if proxies:meta["observed_chord_proxies"]=proxies
    p, c, n = dst
    path = target.spine
    if any(j not in path for j in dst) or not (path.index(p) < path.index(c) < path.index(n)):
        meta["unavailable"] = "disconnected_target_spine"
        return drives, samples, meta
    rest = target.rest[dst]
    points, rotations, basis, origin = source_neutral(source, target, clip, ids, rest, manual_reference)
    meta.update(reference=origin, source_nodes=[source.skeleton.names[j] for j in ids],
                target_chain=[target.skeleton.names[j] for j in path])
    axes = matrices(clip.rotations[:, ids[0]]) @ rotations[0].T @ basis
    source_zero, src_ok = chords(points, basis)
    target_zero, dst_ok = chords(rest, target.basis)
    observed, sample_ok = chords(clip.positions[:, ids], axes)
    valid[:] = src_ok & dst_ok & sample_ok
    if clip.valid_mask is not None:
        contributors = [a for slot, (a, _) in common.items() if slot in (*ANCHORS, "Spine1", "Spine2")]
        valid &= clip.valid_mask[:, sorted(set(contributors+ids))].all(axis=1)
    meta.update(source_reference_deg=np.degrees(source_zero).tolist(), target_reference_deg=np.degrees(target_zero).tolist())
    delta = (observed-source_zero).reshape(count, 2, 2)
    change = neutral_delta(delta).reshape(count, 4)
    samples.update(spine_source_delta_deg=np.degrees(delta.reshape(count, 4)),
                   spine_requested_delta_deg=np.degrees(change),
                   spine_source_chord_bend_deg=np.degrees(np.linalg.norm(observed[:, 2:], axis=1)))
    # The source pelvis carries rigid lean, turn and roll exactly once.
    carrier = target.basis @ basis.T @ axes
    body_rotation = carrier @ target.basis.T
    drives[p] = (body_rotation @ target.bind[p, :3, :3], drives[p][1])
    goal = target_zero + change
    low = direction(goal[:, :2])
    high = apply(swings(UP, low), direction(goal[:, 2:]))
    low, high = low @ target.basis.T, high @ target.basis.T
    low_rest, high_rest = unit(np.diff(rest, axis=0))
    low_rot, high_rot = swings(low_rest, low), swings(high_rest, high)
    # Three points cannot observe roll. Use only the source chest's twist
    # relative to its pelvis and reference, independent of the measured swing.
    relative = axes.transpose(0, 2, 1) @ matrices(clip.rotations[:, ids[1]]) @ rotations[1].T @ basis
    q = quaternions(relative)
    axis = unit((points[2]-points[1]) @ basis)
    q = np.where(q[:, 3:] < 0., -q, q)
    axial = q[:, :3] @ axis
    observable = np.hypot(axial, q[:, 3]) > 1e-7
    twist_angle = np.where(observable, 2.*np.arctan2(axial, q[:, 3]), 0.)
    half = .5*neutral_delta(twist_angle[:, None])[:, 0]
    twist = matrices(np.column_stack((np.sin(half)[:, None]*high_rest, np.cos(half))))
    high_rot = high_rot @ twist
    drives[c] = (body_rotation @ high_rot @ target.bind[c, :3, :3], valid)
    # The neck inherits the solved chest. Preserve its own reference local
    # rotation unless a relative cervical movement is present.
    chest_to_neck = matrices(clip.rotations[:, ids[1]]).transpose(0, 2, 1) @ matrices(clip.rotations[:, ids[2]])
    neck_delta = chest_to_neck @ rotations[2].T @ rotations[1]
    chest_axes = target.bind[c, :3, :3].T @ target.basis @ basis.T @ rotations[1]
    neck_rest = target.bind[c, :3, :3].T @ target.bind[n, :3, :3]
    drives[n] = (drives[c][0] @ chest_axes @ neck_delta @ chest_axes.T @ neck_rest, valid)

    # The pelvis keeps its own attachment to the first mobile lumbar joint.
    # Distribute rotation along the authored arc, then fit the mobile span to
    # the requested lower ray with a single swing. This keeps every offset.
    chain = path[path.index(p):path.index(c)+1]
    chain_arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(target.rest[chain], axis=0), axis=1))]
    active = {j for j in chain[1:-1] if target.skeleton.names[j] not in target.mapping
              or target.mapping[target.skeleton.names[j]] in common}
    limited = np.zeros(count, bool)
    if active:
        start = next(k for k, j in enumerate(chain) if j in active)
        pivot = target.rest[chain[start]]-rest[0]
        span = np.zeros((count, 3))
        rotations_by_joint = {}
        for k in range(start, len(chain)-1):
            j, child = chain[k:k+2]
            if j in active:
                fraction = (chain_arc[k]-chain_arc[start])/max(chain_arc[-1]-chain_arc[start], 1e-9)
                current = rotation_fraction(low_rot, high_rot, fraction)
                rotations_by_joint[j] = current
            span += apply(current, target.rest[child]-target.rest[j])
        projection = low @ pivot
        discriminant = np.sum(span*span, axis=1) - (pivot@pivot - projection**2)
        reach = projection + np.sqrt(np.maximum(discriminant, 0.))
        limited = (discriminant < -1e-10) | (reach < 1e-7)
        correction = swings(span, np.maximum(reach, 0.)[:, None]*low-pivot)
        for j, current in rotations_by_joint.items():
            drives[j] = (body_rotation @ correction @ current @ target.bind[j, :3, :3], valid)
    else:
        limited = angle(low, low_rest) > .01
    samples["spine_lower_reach_limited"] = limited & valid
    return drives, samples, meta


def assess(target, world, samples, meta):
    valid = samples["spine_valid"].copy()
    if "spine_requested_delta_deg" in samples:
        ids = [target.ids[s] for s in ANCHORS]
        axes = world[:, ids[0], :3, :3] @ target.bind[ids[0], :3, :3].T @ target.basis
        measured, ok = chords(world[..., :3, 3][:, ids], axes)
        valid &= ok
        result = np.degrees(measured)-meta["target_reference_deg"]
        error = np.linalg.norm((result-samples["spine_requested_delta_deg"]).reshape(-1, 2, 2), axis=2)
        chain = target.spine
        positions = world[..., :3, 3][:, chain]
        lengths = np.linalg.norm(np.diff(positions, axis=1), axis=-1)
        reference_lengths = np.linalg.norm(np.diff(target.rest[chain], axis=0), axis=-1)
        parent = world[:, chain[:-1], :3, :3]
        local = parent.transpose(0, 1, 3, 2) @ world[:, chain[1:], :3, :3]
        samples.update(spine_target_delta_deg=result, spine_lower_bend_error_deg=error, spine_valid=valid,
                       spine_target_local_from_rest_deg=rotation_error(local, target.rest_local[chain[1:]]),
                       spine_target_length_error_m=lengths-reference_lengths,
                       spine_target_chord_bend_deg=np.degrees(np.linalg.norm(measured[:, 2:], axis=1)))
        meta["max_chain_length_error_m"] = float(np.max(np.abs(lengths-reference_lengths)))
        if valid.any():
            worst = np.flatnonzero(valid)[np.argmax(error[valid, 1])]
            raw_error = np.linalg.norm(result[:, 2:]-samples["spine_source_delta_deg"][:, 2:], axis=1)
            meta.update(lower_p95_deg=float(np.percentile(error[valid, 0], 95)),
                        bend_p95_deg=float(np.percentile(error[valid, 1], 95)),
                        raw_bend_p95_deg=float(np.percentile(raw_error[valid], 95)),
                        worst_bend_frame=int(worst), worst_bend_error_deg=float(error[worst, 1]),
                        reach_limited_frames=int(samples["spine_lower_reach_limited"].sum()))
    meta["valid_frames"] = int(valid.sum())
