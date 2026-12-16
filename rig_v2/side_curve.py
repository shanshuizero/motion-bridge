"""Sagittal line of action fitted at the target's own spine arc coordinates."""
import numpy as np

from fbxpipe.solver import matrices, quaternions, unit


def facing(points, left, right, fallback):
    across = points[:, left]-points[:, right]
    across[:, 1] = 0.
    return np.where((np.linalg.norm(across, axis=1) > 1e-6)[:, None], unit(across), fallback)


def pitch(edge, forward):
    return np.arctan2(np.sum(edge*forward, axis=-1), edge[..., 1])


def wrapped(radians):
    return np.arctan2(np.sin(radians), np.cos(radians))


def fit(source, target, clip, world, common, support, spine_samples, spine_report):
    """Fit normalized spine shape and both support-to-head lines. Keep the legs fixed."""
    required = ("Hips", "Spine3", "Neck", "Head", "Thigh_L", "Thigh_R", "Foot_L", "Foot_R")
    if not all(s in common for s in required) or not source.spine_u.size or not target.spine_u.size:
        return world, {"valid_frames": 0, "reason": "incomplete_side_chain"}, {}
    src, dst = source.ids, target.ids
    src_rest = (clip.skeleton.fk()[1] if spine_report.get("reference") == "source_file_reference" else source.rest)
    # Work in the character's instantaneous sagittal plane. Keep world up
    # so that whole-body tilt remains visible during turns.
    points = world[..., :3, 3]
    lateral = facing(points, dst["Thigh_L"], dst["Thigh_R"], target.basis[:, 0])
    forward = np.cross(lateral, [0., 1., 0.])
    src_forward = np.cross(facing(clip.positions, src["Thigh_L"], src["Thigh_R"], source.basis[:, 0]), [0., 1., 0.])
    rest_forward = np.cross(facing(src_rest[None], src["Thigh_L"], src["Thigh_R"], source.basis[:, 0])[0], [0., 1., 0.])
    good = spine_samples["spine_valid"].copy() & support[:, [dst[s] for s in required]].all(axis=1)
    if clip.valid_mask is not None:
        good &= clip.valid_mask[:, [*source.spine, *(src[s] for s in required)]].all(axis=1)
    if not good.any():
        return world, {"valid_frames": 0, "reason": "missing_side_observations"}, {}
    chain = target.spine
    mobile = [i for i in chain[1:] if support[:, i].any()]
    tips = [*mobile[1:], dst["Head"]]
    if not mobile or mobile[-1] != dst["Neck"]:
        return world, {"valid_frames": 0, "reason": "no_mobile_neck"}, {}
    # A chest label can be at 23% of one spine and 75% of another.
    # Sample the actual source polyline at the target rest arc fractions.
    coordinates = np.r_[0., np.cumsum(np.linalg.norm(np.diff(src_rest[source.spine], axis=0), axis=1))]
    if coordinates[-1] < 1e-8:
        return world, {"valid_frames": 0, "reason": "degenerate_source_spine"}, {}
    coordinates /= coordinates[-1]
    landmarks = {dst[s]: (clip.positions[:, src[s]], src_rest[src[s]]) for s in required}
    for j, u in zip(chain, target.spine_u):
        k = np.clip(np.searchsorted(coordinates, u, side="right")-1, 0, len(coordinates)-2)
        a, b = source.spine[k:k+2]
        w = (u-coordinates[k])/max(coordinates[k+1]-coordinates[k], 1e-12)
        landmarks[j] = ((1.-w)*clip.positions[:, a]+w*clip.positions[:, b], (1.-w)*src_rest[a]+w*src_rest[b])
    pairs = list(zip(mobile, tips))
    weights = [1.] * len(pairs)
    for side in "LR":
        for a, b, weight in (("Thigh_"+side, "Neck", 1.6), ("Foot_"+side, "Head", .85),
                             ("Foot_"+side, "Spine3", .45)):
            pairs.append((dst[a], dst[b]))
            weights.append(weight)
    ix, iy = [list(j) for j in zip(*pairs)]
    goals, trustworthy = [], []
    for a, b in pairs:
        x, x0 = landmarks[a]
        y, y0 = landmarks[b]
        v = y-x
        change = wrapped(pitch(v, src_forward)-pitch(y0-x0, rest_forward))
        goals.append(pitch(target.rest[b]-target.rest[a], target.basis[:, 2])+change)
        trustworthy.append(np.hypot(v[:, 1], (v*src_forward).sum(axis=1)) > .1*np.linalg.norm(v, axis=1)+1e-8)
    goals = np.stack(goals, axis=1)
    weights = np.array(weights)*np.stack(trustworthy, axis=1)
    ancestry = [set(target.skeleton.chain(n)[:-1]) for n in target.skeleton.names]
    below = np.array([[target.skeleton.names[i] in parents for i in mobile] for parents in ancestry])
    count = len(world)
    local, offsets = target.localize(world[..., :3, :3], points)
    # Re-enter SO(3) before composing several FK passes on long digit chains.
    local = matrices(quaternions(local))
    local[~support] = np.broadcast_to(target.rest_local, local.shape)[~support]
    original = world
    total = np.zeros((count, len(mobile)))
    # A neutral trunk follows the authored curve, even on a differently proportioned rig.
    activity = np.max(np.abs(spine_samples["spine_source_delta_deg"]), axis=1)
    gross = []
    for a, b in (("Hips", "Neck"), ("Foot_L","Head"), ("Foot_R","Head"), ("Neck","Head")):
        original_pitch = pitch(clip.positions[:, src[b]]-clip.positions[:, src[a]], src_forward)
        solved_pitch = pitch(points[:, dst[b]]-points[:, dst[a]], forward)
        gross.append(np.abs(np.degrees(wrapped(original_pitch-solved_pitch))))
    mismatch = np.max(gross, axis=0)
    use = good * np.clip((activity-1.)/2., 0., 1.) * np.clip((mismatch-2.)/5., 0., 1.)
    for _ in range(4):
        p = world[..., :3, 3]
        flat = np.stack((p[..., 1], (p*forward[:, None]).sum(axis=-1)), axis=-1)
        edge = flat[:, iy]-flat[:, ix]
        error = wrapped(goals-np.arctan2(edge[..., 1], edge[..., 0]))
        lever = ((flat[:, iy, None]-flat[:, None, mobile])*below[iy, :, None]
                 -(flat[:, ix, None]-flat[:, None, mobile])*below[ix, :, None])
        jac = np.sum(edge[:, :, None]*lever, axis=-1)/np.maximum(np.sum(edge**2, axis=-1, keepdims=True), 1e-8)
        weighted = jac*weights[..., None]
        normal = jac.transpose(0, 2, 1) @ weighted + .18*np.eye(len(mobile))
        rhs = (weighted.transpose(0, 2, 1) @ error[..., None])[..., 0]-.18*total
        step = np.linalg.solve(normal, rhs[..., None])[..., 0]*use[:, None]
        updated = np.clip(total+np.clip(step, -.24, .24), -.75, .75)
        step, total = updated-total, updated
        # Parallel world-space pitch axes commute, so each local increment
        # can be expressed in the parent space of the same starting pose.
        for k, joint in enumerate(mobile):
            parent = world[:, target.parents[joint], :3, :3]
            axis = (parent.transpose(0, 2, 1) @ lateral[..., None])[..., 0]
            half = .5*step[:, k]*support[:, joint]
            rot = matrices(np.column_stack((axis*np.sin(half[:, None]), np.cos(half))))
            local[:, joint] = rot @ local[:, joint]
        world = target.fk(local, offsets)
    # Keep measured arm directions while their shoulder mounts follow the trunk.
    for side in "LR":
        slot = "UpperArm_"+side
        if slot in common:
            j = dst[slot]
            keep = good & support[:, j]
            local[keep, j] = world[keep, target.parents[j], :3, :3].transpose(0, 2, 1) @ original[keep, j, :3, :3]
    result = target.fk(local, offsets)
    return result, {"valid_frames": int(good.sum()), "arc_joints": [target.skeleton.names[j] for j in mobile],
                    "terms": [[target.skeleton.names[i], target.skeleton.names[j]] for i, j in pairs]}, {
        "side_curve_goal_deg": np.degrees(goals), "side_curve_valid": good, "side_curve_weights": weights,
        "side_curve_local_pitch_change_deg": np.degrees(total)}
