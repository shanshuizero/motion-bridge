"""Rigid foot frames inferred from the available sole landmarks."""
import re

import numpy as np


FOOT_SLOTS = ("Foot_L", "Foot_R")


def sole_frame(lateral, forward):
    forward = forward / np.linalg.norm(forward)
    lateral = lateral - np.dot(lateral, forward) * forward
    lateral /= np.linalg.norm(lateral)
    return np.column_stack((lateral, np.cross(forward, lateral), forward))


def describe_foot(rig, slot, *, single_toe_heading=False):
    """Use the across-toe axis or the authored heel-to-forefoot centerline."""
    ankle = rig.ids[slot]
    side = slot[-1]
    toes = []
    for i in rig.skeleton._order:
        name = rig.skeleton.names[i]
        leaf = name.rsplit(":", 1)[-1].lower().replace("fbxasc032", " ")
        if not re.search(r"(?:^|[ _])(?:[a-z]+)?toe(?:[ _0-9]|$)", leaf):
            continue
        path = rig.skeleton.chain(name)[:-1]
        if rig.skeleton.names[ankle] in path and not any(rig.skeleton.names[j] in path for j in toes):
            toes.append(i)
    points = (rig.rest-rig.rest[ankle]) @ rig.basis
    forefoot = rig.ids.get(f"Ball_{side}", rig.ids.get(f"Toe_{side}"))
    heel = rig.ids.get(f"Heel_{side}")
    if heel is not None and forefoot is not None:
        forward = points[forefoot]-points[heel]
        lateral = np.cross([0., 1., 0.], forward)
        if np.linalg.norm(lateral) > 1e-6:
            return sole_frame(lateral, forward), toes, "heel_forefoot"
    if len(toes) >= 2:
        tips = points[toes]
        horizontal = tips[:, [0, 2]]
        _, width, vt = np.linalg.svd(horizontal-horizontal.mean(axis=0), full_matrices=False)
        if width[0] > 1e-4 and width[1] < .8*width[0]:
            lateral = np.array([vt[0, 0], 0., vt[0, 1]])
            forward = np.cross(lateral, [0., 1., 0.])
            center = np.mean(tips, axis=0)
            advance = float(forward @ center)
            if abs(advance) > .005:
                if advance < 0.:
                    lateral, forward = -lateral, -forward
                # The first toe joints sample the forefoot across its width. Their
                # transverse slope gives sole roll without tracking toe flexion.
                span = tips @ lateral
                y = tips[:, 1]-tips[:, 1].mean()
                lateral[1] = np.dot(span-span.mean(), y)/np.sum((span-span.mean())**2)
                return sole_frame(lateral, forward), toes, "multi_toe_forefoot"
    if forefoot is not None:
        centered = f"Ball_{side}" in rig.ids
        # An isolated toe may calibrate target heading if it is the sole front marker.
        if centered or (single_toe_heading and len(toes) <= 1):
            forward = points[forefoot].copy()
            forward[1] = 0.
            if np.linalg.norm(forward) > 1e-6:
                axes = sole_frame(np.cross([0., 1., 0.], forward), forward)
                return axes, toes, "centered_ball" if centered else "single_toe_heading"
    return np.eye(3), toes, "rigid_ankle"


def calibrate_feet(rig, *, single_toe_heading=False):
    frames, toes, methods = {}, {}, {}
    for slot in FOOT_SLOTS:
        if slot in rig.ids:
            frame, toes[slot], methods[slot] = describe_foot(rig, slot, single_toe_heading=single_toe_heading)
            frames[slot] = rig.bind[rig.ids[slot], :3, :3].T @ rig.basis @ frame
    return frames, toes, methods


def observe_foot(rig, slot, positions, rotations, native_valid):
    """Fuse the ankle with a rigid fit of toe-root trajectories when observable."""
    from fbxpipe.solver import matrices, quaternions
    from umf.core import q_slerp

    ankle = rig.ids[slot]
    local_frame = rig.foot_frames[slot]
    result = rotations[:, ankle] @ local_frame
    confidence = np.zeros(len(positions))
    roots = rig.foot_toes[slot]
    if len(roots) < 3:
        return rig.basis.T @ result, confidence
    rest = (rig.rest[roots]-rig.rest[ankle]) @ rig.bind[ankle, :3, :3]
    world = positions[:, roots]-positions[:, ankle:ankle+1]
    use = np.ones(world.shape[:2], dtype=bool) if native_valid is None else (
        native_valid[:, roots].astype(bool) & native_valid[:, ankle:ankle+1].astype(bool))
    cross = np.einsum("fki,kj,fk->fij", world, rest, use)
    left, spectrum, right = np.linalg.svd(cross)
    left[:, :, -1] *= np.sign(np.linalg.det(left @ right))[:, None]
    fit = left @ right
    residual = world-rest @ fit.swapaxes(-1, -2)
    rms = np.sqrt(np.sum(np.sum(residual**2, axis=-1)*use, axis=-1)/np.maximum(use.sum(axis=-1), 1))
    delta = rotations[:, ankle].swapaxes(-1,-2) @ fit
    turn = np.degrees(np.arccos(np.clip((np.trace(delta, axis1=-2, axis2=-1)-1.)*.5, -1.,1.)))
    scale = max(float(np.linalg.norm(rest,axis=-1).mean()), 1e-8)
    confidence = (np.clip((.05*scale-rms)/(.04*scale), 0., 1.) * np.clip((30.-turn)/15., 0., 1.) *
                  (use.sum(axis=1) >= 3) * (spectrum[:, 1] > 1e-6))
    changing = (confidence > 0.) & (turn > 1e-5)
    if changing.any():
        prior = quaternions(result[changing])
        observed = quaternions(fit[changing] @ local_frame)
        result[changing] = matrices([q_slerp(a, b, k) for a,b,k in zip(prior, observed, confidence[changing])])
    return rig.basis.T @ result, confidence


def plant_windows(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(boundaries[::2], boundaries[1::2]))


def plant_envelope(clock, first, stop):
    """Hold each observed support sample and ease into it on its original clock."""
    duration = max(.192, 3.*np.median(np.diff(clock)))
    distance = np.maximum(clock[first]-clock, clock-clock[stop-1])
    x = np.clip(1.-distance/duration, 0., 1.)
    return x**3*(10.+x*(-15.+6.*x))


def infer_foot(leg, heading, root, clock, valid, length):
    """Infer a sole frame from the signed knee plane, gait and floor normal."""
    from fbxpipe.solver import perpendicular, unit

    def horizontal(track, fallback):
        track = track.copy()
        track[:, 1] = 0.
        return np.where((np.linalg.norm(track, axis=1) > 1e-8)[:, None], unit(track), fallback)

    def temporal(track, radius):
        # Symmetric in real time and renormalized at clip edges and missing observations.
        output = track.copy()
        for i,t in enumerate(clock):
            start, stop = np.searchsorted(clock, (t-radius,t+radius))
            weight = np.maximum(1.-np.abs(clock[start:stop]-t)/radius, 0.) * valid[start:stop]
            if weight.any():
                output[i] = weight @ track[start:stop] / weight.sum()
        return output

    hip, knee, ankle = leg.transpose(1, 0, 2)
    heading = horizontal(temporal(heading, .19), [0., 0., 1.])
    if len(clock) > 1:
        travel = np.gradient(root, clock, axis=0)
        travel[:, 1] = 0.
        travel = temporal(travel, .20)
        assistance = (np.linalg.norm(travel, axis=1) > .3*length) & ((unit(travel)*heading).sum(axis=1) > .45)
        heading = unit(heading+.35*assistance[:, None]*unit(travel))
    calf = unit(ankle-knee)
    normal = np.cross(unit(knee-hip), calf)
    across = np.cross(normal, [0., 1., 0.])
    pole = perpendicular(knee-hip, unit(ankle-hip))
    across *= np.where(np.sum(across*pole, axis=1) < 0, -1., 1.)[:, None]
    across = horizontal(across, heading)
    agree = np.sum(across*heading, axis=1)
    trust = (np.clip(np.linalg.norm(normal, axis=1)/.35, 0., 1.) *
             np.clip((agree-.15)/.65, 0., 1.))
    forward = horizontal(temporal(heading+.52*trust[:, None]*across, .15), heading)
    pitch = temporal(np.clip(np.sum(forward*calf, axis=1)*.42, -.38, .38)[:, None], .13)[:, 0]
    planted = np.zeros(len(clock), bool)
    if len(clock) >= 3:
        ground = np.percentile(ankle[valid, 1], 2)
        height = (ankle[:, 1]-ground)/length
        speed = np.linalg.norm(np.gradient(ankle[:, [0,2]], clock, axis=0), axis=1)/length
        low = valid & (height < .05)
        planted = low & (speed < .55)
        planted[1:-1] |= planted[:-2] & planted[2:] & low[1:-1]
        for first, stop in plant_windows(planted):
            if stop-first < 2 or clock[stop-1]-clock[first] < .025:
                planted[first:stop] = False
        # Keep a single heading and level sole during each support window.
        blend = np.zeros(len(clock))
        locked = np.zeros_like(forward)
        for first, stop in plant_windows(planted):
            weight = plant_envelope(clock, first, stop)
            use = weight > blend
            locked[use] = unit(forward[first:stop].mean(axis=0))
            blend[use] = weight[use]
        forward = unit((1.-blend[:, None])*forward + blend[:, None]*locked)
        pitch *= 1.-blend
    lateral = np.cross([0., 1., 0.], forward)
    forward = np.cos(pitch)[:, None]*forward
    forward[:, 1] = np.sin(pitch)
    return np.stack((lateral, np.cross(forward, lateral), forward), axis=-1), planted.astype(np.uint8)


def apply_orientation(rig, local, offsets, controls, *, expected=None):
    """Hold the solved rigid foot in character space while lower legs move."""
    world = rig.fk(local, offsets)
    if expected is None:
        expected = expected_feet(rig, controls)
    for i, (desired, use) in expected.items():
        parent = rig.parents[i]
        local[use, i] = world[use, parent, :3, :3].swapaxes(-1, -2) @ desired[use] if parent >= 0 else desired[use]
        local[~use, i] = rig.rest_local[i]
    return rig.fk(local, offsets) if expected else world


def expected_feet(rig, controls):
    from fbxpipe.solver import matrices

    if "foot_orientation_xyzw" not in controls:
        return {}
    frames = rig.basis @ matrices(controls["foot_orientation_xyzw"])
    result = {}
    decoded = str(controls.get("relative_reference_mode")) == "decoded_reference"
    source_rest = matrices(controls["foot_reference_xyzw"])
    for j, slot in enumerate(FOOT_SLOTS):
        if slot not in rig.ids:
            continue
        i = rig.ids[slot]
        desired = frames[:, j] @ rig.foot_frames[slot].T
        method = controls["foot_orientation_method"][j]
        if method == "rigid_ankle" or (decoded and method != "leg_plane"):
            desired = frames[:, j] @ source_rest[j].T @ rig.basis.T @ rig.bind[i, :3, :3]
        result[i] = desired, controls["foot_orientation_valid"][:, j].astype(bool)
    return result
