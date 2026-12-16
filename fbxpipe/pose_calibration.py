"""Source landmark targets, constrained pose fitting and contact validation."""
import numpy as np

from fbxpipe.alignment import two_bone_ik
from fbxpipe.foot_orientation import FOOT_SLOTS, apply_orientation, expected_feet, plant_envelope, plant_windows
from fbxpipe.posture import angle_report, interpret, measure
from fbxpipe.solver import (CERVICAL_SLOTS, CHAINS, CLAVICLE_SLOTS, MOTION_RECIPE, OBSERVED_MODES, SLOTS, angle, body_directions, body_support,
                            derivatives, limb_goals, matrices, perpendicular, swing, unit)
from umf.contacts import detect
from umf.core import Joint, Skeleton


RECIPE = "whole-body-relative-attachments-contact-v5"
FLEXION_LIMITS = {"arm": 158., "leg": 165.}


def landmarks(source, target, clip, controls, seed):
    """Build goals directly from decoded source points in the source pelvis frame."""
    rest = controls["relative_reference_world_matrices"]
    hips, pelvis = source.ids["Hips"], target.ids["Hips"]
    source_rotation = matrices(clip.rotations[:, hips])
    motion = rest[hips, :3, :3] @ source_rotation.swapaxes(-1, -2)
    local = np.einsum("fij,fkj->fki", motion, clip.positions - clip.positions[:, hips:hips+1])
    neutral = rest[:, :3, 3]-rest[hips, :3, 3]
    target_rest = (target.rest-target.rest[pelvis]) @ target.basis
    live = target.basis @ source.basis.T @ source_rotation @ rest[hips, :3, :3].T
    origin = seed[:, pelvis, :3, 3]
    valid = np.ones(local.shape[:2], bool) if clip.valid_mask is None else clip.valid_mask.astype(bool)
    markers = {}
    weights = {}
    posed_default = str(controls.get("relative_reference_mode", "")) in OBSERVED_MODES

    def put(label, dst, obs, ref, mask, weight, base=None, src_base=None, ref_base=None):
        base_p, base_i = (np.zeros((len(local), 3)), pelvis) if base is None else (markers[base][1], markers[base][0])
        source_edge = ref if ref_base is None else ref-ref_base
        target_edge = target_rest[dst]-target_rest[base_i]
        observed_edge = obs if src_base is None else obs-src_base
        # Project directions onto a reachable target-length edge. Compound torso chords can contract.
        if posed_default and base is not None:
            # A measured articulated segment gives its direction without relying on a guessed rest axis.
            edge = unit(observed_edge) * np.linalg.norm(target_edge)
        else:
            edge = np.array([swing(source_edge, value) @ target_edge for value in observed_edge])
        length = np.linalg.norm(source_edge)
        if base is None and length > 1e-8:
            edge *= np.clip(np.linalg.norm(observed_edge, axis=1)/length, .85, 1.1)[:, None]
        delta = base_p + edge
        markers[label] = dst, delta, mask
        weights[label] = weight

    def named(label, slot, weight, base=None, parent=None):
        if slot not in source.ids or slot not in target.ids or (base is not None and base not in markers):
            return
        s, t = source.ids[slot], target.ids[slot]
        parent_id = source.ids[parent] if parent else None
        mask = valid[:, s] & valid[:, hips]
        if parent_id is not None:
            mask &= valid[:, parent_id]
        put(label, t, local[:, s], neutral[s], mask, weight, base,
            local[:, parent_id] if parent else None, neutral[parent_id] if parent else None)

    named("pelvis", "Hips", 3.)
    head_weight = 1.2
    if {"Neck", "Head"} <= source.ids.keys():
        neck = np.linalg.norm(source.rest[source.ids["Head"]]-source.rest[source.ids["Neck"]])
        height = np.linalg.norm(source.rest[source.ids["Head"]]-source.rest[hips])
        if neck < .12*height:
            head_weight = .35
    for label, slot, weight in (("neck_base", "Neck", 1.4), ("head", "Head", head_weight), ("head_tip", "HeadEnd", .5)):
        named(label, slot, weight)
    # Sample the actual source spine curve at the corresponding target arc coordinates.
    if source.spine_u.size > 1 and target.spine_u.size > 1:
        abdomen = target.skeleton.index.get("spine_02", target.spine[len(target.spine)//2])
        chest = target.ids.get("Spine3", target.spine[-2])
        for label, ti, weight in (("abdomen", abdomen, 1.0), ("sternum", chest, 1.6)):
            if ti not in target.spine:
                continue
            u = target.spine_u[target.spine.index(ti)]
            hi = np.clip(np.searchsorted(source.spine_u, u, side="right"), 1, len(source.spine_u)-1)
            a, b = source.spine[hi-1:hi+1]
            w = (u-source.spine_u[hi-1])/(source.spine_u[hi]-source.spine_u[hi-1])
            put(label, ti, (1-w)*local[:, a]+w*local[:, b], (1-w)*neutral[a]+w*neutral[b],
                valid[:, a] & valid[:, b] & valid[:, hips], weight)
    for name, chain in CHAINS.items():
        kind, side = name.split("_")
        parts = ("upperarm_root", "elbow", "wrist") if kind == "arm" else ("thigh_root", "knee", "ankle")
        if kind == "arm":
            named(f"clavicle_{side}", f"Clavicle_{side}", .9)
        for j, (part, slot) in enumerate(zip(parts, chain)):
            clavicle = f"clavicle_{side}"
            use_clavicle = posed_default and j == 0 and kind == "arm" and clavicle in markers
            named(f"{part}_{side}", slot, (1.4, 1.5, 2.2)[j],
                  f"{parts[j-1]}_{side}" if j else clavicle if use_clavicle else None,
                  chain[j-1] if j else f"Clavicle_{side}" if use_clavicle else None)
        if kind == "leg":
            toe = next((f"{part}_{side}" for part in ("Toe", "Ball")
                        if f"{part}_{side}" in source.ids and f"{part}_{side}" in target.ids), None)
            if toe:
                named(f"toe_{side}", toe, 1.3, f"ankle_{side}", chain[-1])
    names = list(markers)
    ids = [markers[name][0] for name in names]
    goals = origin[:, None] + np.einsum("fij,fkj->fki", live, np.stack([markers[name][1] for name in names], axis=1))
    return names, ids, goals, np.stack([markers[name][2] for name in names], axis=1), np.array(list(weights.values()))


def inherited_contact_tasks(target, clip, seed, events):
    """Keep the observed support clock, and choose anchors in the target's own rest space."""
    applied, rejected, nodes = [], [], []
    for event in events:
        side, first, stop = event["foot"], event["start"], event["stop"]
        if side not in ("L", "R") or not 0 <= first < stop <= len(seed):
            raise ValueError("接触事件超出源动作时钟")
        part = event["slot"].split("_")[0]
        candidates = [part, "Foot"] if part == "Heel" else [part, "Ball", "Toe", "Foot"]
        slot = next((p+"_"+side for p in candidates if p+"_"+side in target.ids), None)
        if event.get("disabled") or slot is None or not all(s in target.ids for s in CHAINS["leg_"+side]):
            rejected.append({**event, "status":"edited_out" if event.get("disabled") else "missing_leg"})
            continue
        node = target.ids[slot]
        if node not in nodes:
            nodes.append(node)
        applied.append({**event, "source_slot":event["slot"], "slot":slot, "joint":target.skeleton.names[node],
                        "end":stop-1, "status":"accepted" if slot==event["slot"] else "substituted"})
    anchors = seed[...,:3,3][:,nodes].copy()
    weights = np.zeros(anchors.shape[:2])
    for event in applied:
        a,b = event["start"],event["stop"]
        node = target.ids[event["slot"]]
        i = nodes.index(node)
        center = np.median(seed[a:b,node,:3,3],axis=0)
        center[1] = target.rest[node,1]
        anchors[a:b,i] = center
        weights[a:b,i] = 5. * np.minimum(1.,np.minimum(np.arange(1,b-a+1),np.arange(b-a,0,-1))/2.)
    return nodes, anchors, weights, applied, rejected


def contact_tasks(source, target, clip, seed, *, motion_direct=False):
    markers = {s: s for s in (f"{part}_{side}" for side in "LR" for part in ("Toe", "Ball"))
               if s in source.ids and s in target.ids}
    if motion_direct:
        for side in "LR":
            front = [f"{part}_{side}" for part in ("Ball", "Toe")]
            if not any(s in markers for s in front):
                target_front = next((s for s in front if s in target.ids), None)
                source_front = next((s for s in front if s in source.ids), None)
                if target_front and source_front:
                    markers[source_front] = target_front
    slots = list(markers)
    count = len(clip.time)
    if not slots or count < 3:
        return [], np.zeros((count, 0, 3)), np.zeros((count, 0)), []
    indices = [source.ids[s] for s in slots]
    positions = clip.positions[:, indices]
    ids = [target.ids[markers[s]] for s in slots]
    span = np.ptp(source.rest[:, 1])
    proxy = Skeleton([Joint(s, None) for s in slots])
    data = detect(proxy, positions, float(clip.fps), height=max(float(span), .2), timestamps=clip.time,
                  valid_mask=clip.valid_mask[:, indices] if clip.valid_mask is not None else None)
    ground = min(target.rest[i, 1] for s,i in target.ids.items() if s.startswith(("Toe_", "Heel_", "Ball_")))
    feet = seed[:, :, :3, 3][:, ids].copy()
    anchors = feet.copy()
    weight = np.zeros(feet.shape[:2])
    windows = []
    for side in "LR":
        candidates = [i for i,s in enumerate(slots) if s.endswith(side) and s in data["probability"]]
        for window in (w for w in data["windows"] if w["joint"].endswith(side)):
            first, last = window["start"], window["end"]
            if last-first < 2 or not candidates:
                continue
            ix = np.arange(first, last+1)
            i = max(candidates, key=lambda k: float(data["probability"][slots[k]][ix].mean()))
            p = data["probability"][slots[i]][ix]
            if p.mean() < .52:
                continue
            ramp = np.minimum(1., np.minimum(ix-first+1, last-ix+1)/2.)
            goal = np.median(feet[ix, i], axis=0)
            goal[1] = ground + max(0., target.rest[ids[i], 1]-ground)
            anchors[ix, i] = goal
            weight[ix, i] = 5.0*ramp*p
            windows.append({"foot": side, "slot": slots[i], "joint": target.skeleton.names[ids[i]],
                            "start": first, "end": last, "mean_source_confidence": float(p.mean())})
    return ids, anchors, weight, windows


def inferred_support(rig, controls, seed, leg_policy=None):
    """Build stationary targets for the lowest target sole marker in each source plant."""
    clock = controls["timestamps"]
    plants = controls.get("foot_inferred_plant", np.zeros((len(clock), 2), dtype=bool))
    positions = seed[..., :3, 3]
    soles = [[rig.ids[f"{s}_{side}"] for s in ("Heel", "Ball", "Toe") if f"{s}_{side}" in rig.ids]
             for side in "LR"]
    floor = min((rig.rest[i, 1] for group in soles for i in group), default=0.)
    tasks = []
    for j, side in enumerate("LR"):
        chain = CHAINS[f"leg_{side}"]
        if not soles[j] or not all(s in rig.ids for s in chain) or not plants[:, j].any():
            continue
        for first, stop in plant_windows(plants[:, j].astype(bool)):
            i = soles[j][int(np.argmin(np.median(positions[first:stop, soles[j], 1], axis=0)))]
            center = np.median(positions[first:stop, i], axis=0)
            if leg_policy is not None:
                center = leg_policy.anchor(j,slice(first,stop),i,seed,center)
            center[1] = floor
            tasks.append((j, first, stop, i, center))
    return soles, floor, tasks


def smooth_correction(values):
    """Apply a symmetric local cubic filter without shifting sample times."""
    padded = np.pad(values, ((3, 3), *((0, 0),)*(values.ndim-1)), mode="edge")
    kernel = (-2., 3., 6., 7., 6., 3., -2.)
    result = sum(v*padded[i:i+len(values)] for i,v in enumerate(kernel))/21.
    result[[0,-1]] = values[[0,-1]]
    return result


def lock_inferred_support(rig, controls, world, feet, soles, floor, tasks, leg_policy=None):
    """Resolve sole anchors with two-bone IK, using only the root lift needed for reach."""
    local, offsets = rig.localize(world[..., :3, :3], world[..., :3, 3])
    points = world[..., :3, 3]
    clock = controls["timestamps"]
    contact_ids = sorted({node for _, _, _, node, _ in tasks})
    anchors = points[:, contact_ids].copy()
    contact_weight = np.zeros(anchors.shape[:2])
    windows = []
    goals = {}
    for j, side in enumerate("LR"):
        chain = CHAINS[f"leg_{side}"]
        if not soles[j] or not all(s in rig.ids for s in chain) or controls["foot_orientation_method"][j] != "leg_plane":
            continue
        h, k, a = (rig.ids[s] for s in chain)
        available = controls["foot_orientation_valid"][:, j].astype(bool)
        goal = points[:, a].copy()
        blend = np.zeros(len(world))
        low = points[:, soles[j], 1].min(axis=1)
        for foot, first, stop, node, target in tasks:
            if foot != j:
                continue
            weight = plant_envelope(clock, first, stop)*available
            use = weight > blend
            correction = target-points[:, node]
            if leg_policy is None:
                correction[:, 1] = floor-low
            goal[use] = points[use, a]+weight[use, None]*correction[use]
            blend[use] = weight[use]
            index = contact_ids.index(node)
            anchors[first:stop, index] = target
            contact_weight[first:stop, index] = 1.
            windows.append({"foot": side, "slot": chain[-1], "joint": rig.skeleton.names[node],
                            "start": int(first), "end": int(stop-1), "source": "inferred_ankle_support"})
        # Soft onset outside support pairs exact floor contact with a C1 landing envelope.
        clearance = low+(goal[:, 1]-points[:, a, 1])-floor
        near = .006
        lift = np.where(clearance < -near, -clearance, np.maximum(near-clearance, 0.)**2/(4.*near))
        goal[:, 1] += lift*(1.-blend)*available
        lengths = np.linalg.norm(np.diff(rig.rest[[h,k,a]], axis=0), axis=-1)
        body_relative = goal-points[:, h]
        shift = smooth_correction(body_relative)-body_relative
        limit = .027*lengths.sum()
        shift = unit(shift)*np.minimum(np.linalg.norm(shift, axis=1, keepdims=True), limit)
        smoothing = (1.-.5*blend)*available*(blend < 1.)
        goal += shift*smoothing[:, None]
        floor_ankle_y = points[:,a,1] + floor-low
        if leg_policy is None:
            goal[:,1] = np.where(available,np.maximum(goal[:,1],floor_ankle_y),goal[:,1])
            goals[h,k,a] = goal, lengths, blend, available
        else:
            goals[h,k,a] = goal, lengths, blend, available, floor_ankle_y
    if leg_policy is not None:
        # Keep the same bend plane used at initialization when contact moves the ankle.
        local, offsets = leg_policy.project(world, goals)
        return apply_orientation(rig, local, offsets, controls, expected=feet), contact_ids, anchors, contact_weight, windows
    # A vertical offset is shared by both feet and used only when a plant would overextend a leg.
    lower = np.zeros(len(world))
    for (h,k,a), (goal, lengths, blend, _) in goals.items():
        edge = points[:, h]-goal
        reach = np.sqrt(np.maximum((lengths.sum()-.0001)**2-np.sum(edge[:, [0,2]]**2, axis=-1), 0.))
        lower = np.maximum(lower, np.minimum(.06, np.maximum(edge[:, 1]-reach, 0.))*blend)
    offsets[:, rig.root, 1] -= lower
    world = rig.fk(local, offsets)
    for (h,k,a), (goal, lengths, _, available) in goals.items():
        use = available & (np.linalg.norm(goal-world[:, a, :3, 3], axis=1) > 1e-7)
        if not use.any():
            continue
        start, middle, ankle = (world[use, i, :3, 3] for i in (h,k,a))
        direction = unit(goal[use]-start)
        pole = perpendicular(middle-start, direction)
        fallback = perpendicular(world[use, a, :3, :3] @ rig.foot_frames[
            next(slot for slot in FOOT_SLOTS if rig.ids.get(slot) == a)][:,2], direction)
        pole = unit(np.where((np.linalg.norm(pole, axis=1)>1e-7)[:, None], pole, fallback))
        mid, end = two_bone_ik(start, goal[use], lengths, pole)
        for joint, child, target in ((h,k,mid), (k,a,end)):
            from_joint = world[use, joint, :3, 3]
            turn = np.array([swing(x, y) for x,y in zip(world[use, child, :3, 3]-from_joint, target-from_joint)])
            desired = turn @ world[use, joint, :3, :3]
            local[use, joint] = world[use, rig.parents[joint], :3, :3].swapaxes(-1,-2) @ desired
            world = rig.fk(local, offsets)
    return apply_orientation(rig, local, offsets, controls, expected=feet), contact_ids, anchors, contact_weight, windows


def flexion(world, rig):
    bounds = [(label, [rig.ids[s] for s in chain]) for label, chain in CHAINS.items() if all(s in rig.ids for s in chain)]
    values = np.stack([angle(*np.moveaxis(np.diff(world[:, ids], axis=1), 1, 0)) for _, ids in bounds], axis=1)
    limit = np.array([FLEXION_LIMITS[name.split("_")[0]] for name, _ in bounds])
    return [name for name, _ in bounds], values, np.maximum(values-limit, 0.)


def raw_pose_links(source, target, clip):
    """Observe raw directions without using any generated T-pose or projected IK goals."""
    names, target_pairs, source_vectors, valid = [], [], [], []
    pairs = [("Hips", "Neck"), ("Hips", "Head"), ("Neck", "Head")]
    for chain in CHAINS.values():
        pairs.extend(zip(chain, chain[1:]))
    for side in "LR":
        pairs.append((f"Clavicle_{side}", f"UpperArm_{side}"))
    for a,b in pairs:
        if not all(slot in rig.ids for rig in (source, target) for slot in (a,b)):
            continue
        i,j = (source.ids[s] for s in (a,b))
        edge = (clip.positions[:, j]-clip.positions[:, i]) @ source.basis
        mask = np.linalg.norm(edge, axis=-1) > 1e-8
        if clip.valid_mask is not None:
            mask &= clip.valid_mask[:, i].astype(bool) & clip.valid_mask[:, j].astype(bool)
        names.append(f"{a}->{b}")
        target_pairs.append((target.ids[a],target.ids[b]))
        source_vectors.append(unit(edge))
        valid.append(mask)
    if not names:
        return [], np.empty((0,2), dtype=int), np.empty((len(clip.time),0,3)), np.empty((len(clip.time),0), dtype=bool)
    return names, np.asarray(target_pairs), np.stack(source_vectors, axis=1), np.stack(valid, axis=1)


def torso_overlap(points, names, radius):
    """Approximate wrist/torso clearance with a torso capsule."""
    base = points[:, names.index("pelvis")]
    edge = points[:, names.index("neck_base")]-base
    hands = points[:, [names.index("wrist_L"), names.index("wrist_R")]]-base[:, None]
    fraction = (hands*edge[:, None]).sum(axis=-1)/np.maximum(np.sum(edge**2,axis=-1,keepdims=True),1e-8)
    distance = np.linalg.norm(hands - np.clip(fraction, 0., 1.)[..., None]*edge[:, None],axis=-1)
    return np.maximum(radius-distance, 0.)


def relative_tasks(rig, controls, seed, names, ids, valid):
    """Build limb goals in their owning attachment frames and preserve torso FK."""
    mount = [rig.parents[i] if rig.parents[i] >= 0 else i for i in ids]
    anchor = list(mount)
    points = seed[..., :3, 3]
    desired = points[:, ids].copy()
    observed_limbs = controls["limb_valid"].astype(bool)
    for k, (label, chain) in enumerate(CHAINS.items()):
        if not all(s in rig.ids for s in chain) or not observed_limbs[:, k].any():
            continue
        a, b, c = (rig.ids[s] for s in chain)
        mid, end = limb_goals(rig, seed, controls, k, chain)
        for i, point in ((b, mid), (c, end)):
            if i in ids:
                row = ids.index(i)
                anchor[row], mount[row], desired[:, row] = a, rig.parents[a], point
                valid[:, row] &= observed_limbs[:, k]
    for j, name in enumerate(names):
        if name == "pelvis" or name.startswith("toe_"):
            # Root and sole contact have separate world-space tasks.
            valid[:, j] = False
    target = (seed[:, mount, :3, :3].swapaxes(-1,-2) @
              (desired-points[:, anchor])[..., None])[..., 0]
    return anchor, mount, target


def small_rotvec(rotation):
    """Log map inside the optimizer's trust region, far from the π singularity."""
    phase = np.arccos(np.clip((np.trace(rotation, axis1=-2, axis2=-1)-1.)*.5, -1., 1.))
    axial = np.stack((rotation[...,2,1]-rotation[...,1,2], rotation[...,0,2]-rotation[...,2,0],
                      rotation[...,1,0]-rotation[...,0,1]),axis=-1)*.5
    return axial / np.sinc(phase[..., None]/np.pi)


def small_rotation(vector):
    """Batched Rodrigues formula for bounded IK steps."""
    x,y,z = np.moveaxis(vector, -1, 0)
    zero = np.zeros_like(x)
    skew = np.stack((zero,-z,y,z,zero,-x,-y,x,zero),axis=-1).reshape(*vector.shape[:-1],3,3)
    phase = np.linalg.norm(vector,axis=-1)[...,None,None]
    return np.eye(3) + np.sinc(phase/np.pi)*skew + .5*np.sinc(phase/(2*np.pi))**2*(skew@skew)


def align_cervical_angle(rig, controls, support, seed, interpreted):
    """Refine neck flexion when the source provides both a usable neck edge and motion."""
    row = next((item for item in interpreted if item[0] == "head_neck_chest"), None)
    if row is None:
        return seed
    _, _, (head, neck, chest), _, desired, _, valid, _, _ = row
    raw = controls["fk_positions_m"]
    h, n, p = (SLOTS.index(s) for s in ("Head", "Neck", "Hips"))
    ratio = np.linalg.norm(raw[:, h]-raw[:, n], axis=1)/np.maximum(
        np.linalg.norm(raw[:, n]-raw[:, p], axis=1), 1e-8)
    use = valid & support[:, neck].astype(bool) & (ratio > .10)
    if not use.any():
        return seed
    points = seed[..., :3, 3]
    a, b = points[:, head]-points[:, neck], points[:, chest]-points[:, neck]
    axis = np.cross(a,b)
    amount = np.clip(np.radians(angle(a,b))-np.arccos(desired), -np.radians(16.), np.radians(16.))
    correction = unit(axis)*amount[:, None]*use[:, None]
    if use.all():
        correction = smooth_correction(correction)
    local, offsets = rig.localize(seed[..., :3,:3], points)
    change = small_rotation(correction[use]) @ seed[use, neck, :3,:3]
    update = seed[use, rig.parents[neck], :3,:3].swapaxes(-1,-2) @ change
    delta = small_rotvec(rig.rest_local[neck].T @ update)
    magnitude = np.minimum(np.linalg.norm(delta,axis=1), np.radians(50.))
    local[use, neck] = rig.rest_local[neck] @ small_rotation(unit(delta)*magnitude[:, None])
    return rig.fk(local, offsets)


def polish(source, rig, clip, controls, seed, *, support=None, leg_policy=None):
    """Weighted whole-body DLS with fixed offsets, anatomical guards and source contact tasks."""
    points = seed[..., :3, 3].copy()
    seed_rotations = seed[..., :3, :3]
    if support is None:
        support = body_support(rig, controls, body_directions(rig, controls))
    interpreted = interpret(source, rig, controls)
    seed = align_cervical_angle(rig, controls, support, seed, interpreted)
    mode = str(controls.get("relative_reference_mode", "legacy"))
    links = raw_pose_links(source, rig, clip)
    names, ids, desired, valid, weights = landmarks(source, rig, clip, controls, seed)
    rejected = []
    if "inherited_contacts" in controls:
        contacts, anchors, confidence, windows, rejected = inherited_contact_tasks(
            rig, clip, seed, controls["inherited_contacts"])
        inferred_tasks = []
    else:
        contacts, anchors, confidence, windows = contact_tasks(source, rig, clip, seed, motion_direct=mode == MOTION_RECIPE)
        inferred_soles, inferred_floor, inferred_tasks = inferred_support(rig, controls, seed,leg_policy=leg_policy)
    floor_bias = 0.
    trusted = confidence >= 2.
    if np.count_nonzero(trusted.any(axis=1)) >= 8:
        # Align the reference floor once, retaining the clip's relative vertical trajectory.
        gaps = anchors[..., 1] - points[:, contacts, 1]
        floor_bias = float(np.clip(np.median(gaps[trusted]), -.20, .20))
    elif inferred_tasks:
        gaps = np.concatenate([inferred_floor-points[first:stop, node, 1] for _,first,stop,node,_ in inferred_tasks])
        floor_bias = float(np.median(gaps))
    seed = seed.copy()
    seed[:, :, 1, 3] += floor_bias
    desired[..., 1] += floor_bias
    base_local, offsets = rig.localize(seed[:, :, :3, :3], seed[:, :, :3, 3])
    local = base_local.copy()
    root_offset = offsets[:, rig.root].copy()
    feet = expected_feet(rig, controls)
    constrained = valid.copy()
    attachment, mount, relative = relative_tasks(rig, controls, seed, names, ids, constrained)
    target_ids = ids + contacts
    target = np.concatenate((desired, anchors), axis=1)
    limb_row = [name.startswith(("elbow_", "wrist_", "knee_", "ankle_")) for name in names]
    weight = np.sqrt(np.concatenate((constrained*(weights + 8.*np.asarray(limb_row)), confidence), axis=1))[..., None]
    physics_ids = [i for s,i in rig.ids.items() if s.startswith(("Toe_", "Ball_", "Heel_"))]
    floor_ids = physics_ids if contacts else []
    if floor_ids:
        floor = float(rig.rest[floor_ids, 1].min())
        target_ids += floor_ids
        floor_task = np.zeros((len(points), len(floor_ids), 3))
        floor_task[..., 1] = floor
        target = np.concatenate((target, floor_task), axis=1)
        weight = np.concatenate((np.broadcast_to(weight, (*weight.shape[:2],3)),
                                 np.broadcast_to([0., 1.8, 0.], floor_task.shape)),axis=1)
    held = {rig.root, *(rig.ids[s] for s in (*CERVICAL_SLOTS, *CLAVICLE_SLOTS, *FOOT_SLOTS) if s in rig.ids)}
    active = sorted(set(np.flatnonzero(support.any(axis=0))) - held)
    available = support[:, active].astype(bool)
    def ancestry(indices, include_self=False):
        trees = [rig.skeleton.chain(rig.skeleton.names[i]) for i in indices]
        return np.array([[rig.skeleton.names[j] in (tree if include_self else tree[:-1]) for j in active]
                         for tree in trees], dtype=float)
    influence = ancestry(target_ids)
    attachment_influence = ancestry(attachment)
    mount_influence = ancestry(mount, include_self=True)
    foot_pivots = [(row, i, mask) for row, joint in enumerate(target_ids)
                   for i, (_, mask) in feet.items() if i != joint and
                   rig.skeleton.names[i] in rig.skeleton.chain(rig.skeleton.names[joint])[:-1]]
    angular = [row for row in interpreted if row[7].any()]
    angular_nodes = sorted({i for row in angular for i in row[2]})
    angular_ids = np.array([[angular_nodes.index(i) for i in row[2]] for row in angular], dtype=int)
    angular_axis = np.asarray([row[3] for row in angular])
    angular_goal = np.stack([row[4] for row in angular], axis=1) if angular else None
    angular_weight = np.stack([row[7] for row in angular], axis=1) if angular else None
    angular_influence = ancestry(angular_nodes)
    angular_feet = [(row, i, mask) for row, joint in enumerate(angular_nodes)
                    for i, (_, mask) in feet.items() if i != joint and
                    rig.skeleton.names[i] in rig.skeleton.chain(rig.skeleton.names[joint])[:-1]]

    def angular_residual(points):
        sampled = points[:, angular_nodes][:, angular_ids]
        cosine, gradient, _ = measure(sampled, angular_axis)
        return (angular_goal-cosine)*angular_weight, gradient
    _, _, base_excess = flexion(points, rig)
    def bend(world):
        normals = []
        for chain in CHAINS.values():
            if not all(s in rig.ids for s in chain):
                continue
            ii = [rig.ids[s] for s in chain]
            segments = unit(np.diff(world[:, :, :3, 3][:, ii], axis=1))
            normal = np.cross(segments[:,0],segments[:,1])
            normals.append(np.einsum("fji,fj->fi", world[:, ii[0], :3, :3], normal))
        return np.stack(normals, axis=1)
    base_bend = bend(seed)
    observed_bend = np.linalg.norm(base_bend, axis=-1) >= .12
    def transported(world):
        return (world[:, mount, :3, :3] @ relative[..., None])[..., 0]

    def pose_error(world):
        positions = world[..., :3, 3]
        error = positions[:, ids]-positions[:, attachment]-transported(world)
        return np.sqrt(np.sum(np.sum(error**2, axis=-1)*constrained,axis=1)/np.maximum(1,constrained.sum(axis=1)))
    pose_limit = pose_error(seed) + .01
    use_torso = {"pelvis", "neck_base", "wrist_L", "wrist_R"} <= set(names)
    radius = .27*np.linalg.norm(rig.rest[rig.ids["UpperArm_L"]]-rig.rest[rig.ids["UpperArm_R"]]) if use_torso else 0.
    if use_torso:
        overlap_limit = np.maximum(torso_overlap(points[:, ids], names, radius), torso_overlap(desired, names, radius))+.01
    def residual(world):
        points = world[..., :3, 3]
        positions = points[:, target_ids]
        trial = target-positions
        trial[:, :len(ids)] = points[:, attachment] + transported(world) - positions[:, :len(ids)]
        if floor_ids:
            trial[:, -len(floor_ids):, 1] = np.maximum(trial[:, -len(floor_ids):, 1], 0.)
        return trial*weight
    max_update = np.radians(18.)
    world = seed.copy()
    can_shift_root = (confidence > 0).any(axis=1)
    iterations = np.zeros(len(points), dtype=np.int16)
    joint_penalty = .13
    for _ in range(8):
        positions = world[..., :3, 3]
        current = positions[:, target_ids].copy()
        error = residual(world)
        pivot = world[:, :, :3, 3][:, active]
        basis = world[:, active, :3, :3].swapaxes(-1, -2)
        # A rigidly oriented sole marker translates with the ankle. Its spin
        # from calf/hip rotations is canceled by the foot orientation constraint.
        for row, i, mask in foot_pivots:
            current[mask, row] = world[mask, i, :3, 3]
        displacement = current[:, :, None, :] - pivot[:, None, :, :]
        axes = basis[:, None]
        rotation_jac = np.cross(axes, displacement[..., None, :]) * influence[None, :, :, None, None]
        attached = positions[:, attachment, None, :] - pivot[:, None]
        rotation_jac[:, :len(ids)] -= np.cross(axes, attached[..., None, :]) * attachment_influence[None, :, :, None, None]
        rotation_jac[:, :len(ids)] -= np.cross(axes, transported(world)[:, :, None, None, :]) * mount_influence[None, :, :, None, None]
        rotation_jac *= available[:, None, :, None, None]
        jac = rotation_jac.transpose(0,1,4,2,3).reshape(len(world), len(target_ids), 3, -1)
        root_jac = np.broadcast_to(np.eye(3), (*jac.shape[:2], 3, 3))
        jac = np.concatenate((root_jac, jac), axis=-1)
        jac[:, :len(ids), :, :3] = 0.
        jac *= weight[..., None]
        jac[~can_shift_root, :, :, :3] = 0.
        if floor_ids:
            jac[:, -len(floor_ids):, 1] *= (error[:, -len(floor_ids):, 1] > 0)[..., None]
        jac = jac.reshape(len(world), -1, jac.shape[-1])
        data = error.reshape(len(world), -1)
        if angular:
            angular_value, (grad_a, grad_c) = angular_residual(positions)
            pivots = positions[:, angular_nodes].copy()
            for row, i, mask in angular_feet:
                pivots[mask, row] = positions[mask, i]
            jac_points = np.cross(axes, (pivots[:, :, None]-pivot[:, None])[..., None, :])
            jac_points *= angular_influence[None, :, :, None, None]*available[:, None, :, None, None]
            angle_jac = np.zeros((len(world), len(angular), jac.shape[-1]))
            for row, (a,b,c) in enumerate(angular_ids):
                gradient = (np.einsum("fp,fjkp->fjk", grad_a[:, row], jac_points[:, a]-jac_points[:, b]) +
                            np.einsum("fp,fjkp->fjk", grad_c[:, row], jac_points[:, c]-jac_points[:, b]))
                angle_jac[:, row, 3:] = gradient.reshape(len(world), -1)*angular_weight[:, row, None]
            jac = np.concatenate((jac, angle_jac), axis=1)
            data = np.concatenate((data, angular_value), axis=1)
        transpose = jac.swapaxes(-1, -2)
        diag = np.r_[np.full(3, 2.), np.full(3*len(active), joint_penalty)]
        old_rotation = small_rotvec(base_local[:, active].swapaxes(-1, -2) @ local[:, active])
        rhs = (transpose @ data[..., None])[..., 0]
        rhs[:, :3] -= 2. * (offsets[:, rig.root]-root_offset)
        rhs[:, 3:] -= joint_penalty*old_rotation.reshape(len(world), -1)
        update = np.linalg.solve(transpose @ jac + np.diag(diag), rhs[..., None])[..., 0]
        old_cost = np.sum(data**2, axis=1) + 2*np.sum((offsets[:, rig.root]-root_offset)**2, axis=1)
        old_cost += joint_penalty*np.sum(old_rotation**2,axis=(1,2))
        accepted = np.zeros(len(world), dtype=bool)
        for step in (1., .5, .25):
            changed = local.copy()
            before = base_local[:, active]
            v = update[:, 3:].reshape(len(world), len(active), 3)*step
            magnitude = np.minimum(np.linalg.norm(v, axis=-1,keepdims=True), np.radians(7.))
            move = before.swapaxes(-1, -2) @ (local[:, active] @ small_rotation(unit(v)*magnitude))
            vector = small_rotvec(move)
            phase = np.minimum(np.linalg.norm(vector,axis=-1), max_update)
            changed[:, active] = before @ small_rotation(unit(vector)*phase[...,None])
            changed[:, active] = np.where(available[..., None, None], changed[:, active], before)
            carrier = offsets.copy()
            shift = offsets[:, rig.root]-root_offset + step*update[:, :3]
            carrier[:, rig.root] = root_offset + np.clip(shift, [-.055,-.12,-.055], [.055,.12,.055])
            proposed = apply_orientation(rig, changed, carrier, controls, expected=feet)
            _, _, excess = flexion(proposed[:, :, :3, 3], rig)
            cost = np.sum(residual(proposed)**2, axis=(1,2))
            if angular:
                cost += np.sum(angular_residual(proposed[..., :3,3])[0]**2, axis=1)
            cost += 2*np.sum((carrier[:, rig.root]-root_offset)**2, axis=1) + joint_penalty*np.sum(phase**2,axis=1)
            no_flip = (~observed_bend | ((bend(proposed)*base_bend).sum(axis=-1) >= 0.)).all(axis=1)
            use = (~accepted & (cost < old_cost-1e-10) & (excess <= base_excess + .25).all(axis=1)
                   & no_flip & (pose_error(proposed) <= pose_limit))
            if use_torso:
                overlap = torso_overlap(proposed[:, :, :3, 3][:, ids], names, radius)
                use &= (overlap <= overlap_limit).all(axis=1)
            world[use], local[use], offsets[use] = proposed[use], changed[use], carrier[use]
            accepted |= use
            if accepted.all():
                break
        iterations += accepted
        if not accepted.any():
            break
    if inferred_tasks and available.all() and iterations.any():
        # Temporal regularization applies to optimizer corrections, preserving the source-shaped seed.
        delta = small_rotvec(base_local[:, active].swapaxes(-1,-2) @ local[:, active])
        local[:, active] = base_local[:, active] @ small_rotation(smooth_correction(delta))
        world = apply_orientation(rig, local, offsets, controls, expected=feet)
    if windows:
        # A shared horizontal correction can reduce stance drift without changing the body pose.
        sample = world[:, :, :3, 3][:, contacts]
        delta = (anchors[..., [0,2]]-sample[..., [0,2]])*confidence[..., None]
        influence = confidence.sum(axis=1,keepdims=True)
        movement = delta.sum(axis=1)/np.maximum(influence,3.)
        previous = offsets[:, rig.root][:, [0,2]]-root_offset[:, [0,2]]
        stable = (confidence[1:] > 0) & (confidence[:-1] > 0)
        if stable.any():
            dt = np.diff(clip.time)[:,None,None]
            def slip(points):
                return np.sum((np.diff(points, axis=0)/dt)[stable]**2)
            foot = sample[..., [0,2]]
            best, correction = slip(foot), np.zeros_like(movement)
            for gain in (.35, .7, 1.):
                trial = np.clip(previous + gain*movement, -.055, .055) - previous
                cost = slip(foot+trial[:, None])
                if cost < best:
                    best, correction = cost, trial
            world[:, :, 0, 3] += correction[:, 0:1]
            world[:, :, 2, 3] += correction[:, 1:2]
    floor_projection = np.zeros(len(world))
    if floor_ids:
        # A bounded unilateral projection removes residual penetration after the soft solve.
        low = world[:, :, 1, 3][:, floor_ids].min(axis=1)
        floor_projection = np.maximum(floor-low-.004, 0.)
        if len(world) > 1:
            adjacent = np.pad(floor_projection, 1)
            floor_projection = np.maximum(floor_projection, .55*np.maximum(adjacent[:-2], adjacent[2:]))
        available = .12-(offsets[:, rig.root, 1]-root_offset[:, 1])
        floor_projection = np.minimum(floor_projection, np.minimum(.08, np.maximum(available, 0.)))
        world[:, :, 1, 3] += floor_projection[:, None]
    if inferred_tasks:
        world, locked_ids, locked_goals, locked_mask, locked_windows = lock_inferred_support(
            rig, controls, world, feet, inferred_soles, inferred_floor, inferred_tasks, leg_policy=leg_policy)
        contacts += locked_ids
        anchors = np.concatenate((anchors, locked_goals), axis=1)
        confidence = np.concatenate((confidence, locked_mask), axis=1)
        windows += locked_windows
    elif leg_policy is not None:
        local, offsets = leg_policy.project(world)
        world = apply_orientation(rig, local, offsets, controls, expected=feet)
    if leg_policy is not None and inferred_tasks:
        # A global lift is allowed only outside contact, where it cannot move a
        # locked sole. The planted phase already solved height from the anchors.
        low = world[:, :, 1, 3][:, physics_ids].min(axis=1)
        extra = np.maximum(inferred_floor-low-.004,0.)
        extra = np.minimum(np.maximum(extra,smooth_correction(extra)),.065)
        extra *= ~(confidence>0.).any(axis=1)
        world[:, :, 1, 3] += extra[:,None]
        floor_projection += extra
    return world, {"names": names, "ids": ids, "goals": desired, "valid": valid, "seed": points,
                   "attachment_tasks": (attachment, mount, relative, constrained, seed_rotations),
                   "posture_triplets": interpreted,
                   "contacts": contacts, "contact_goals": anchors, "contact_weights": confidence,
                   "windows": windows, "rejected_contacts": rejected, "physics_ids": physics_ids, "iterations": iterations,
                   "torso_capsule_radius_m": radius if use_torso else None,
                   "floor_alignment_m": floor_bias,
                   "floor_projection_m": floor_projection,
                   "source_reference_mode": mode, "raw_pose_links": links,
                   "animated_nodes": [rig.skeleton.names[i] for i in active]}


def report(rig, plan, actual, clock, rotations=None):
    """Measure SDK-read pose, attachment objectives and contacts."""
    ids, goals, mask = plan["ids"], plan["goals"], plan["valid"]
    seed = plan["seed"]
    def relative_error(position):
        pelvis = position[:, rig.ids["Hips"]:rig.ids["Hips"]+1]
        goal_pelvis = goals[:, :1]
        return np.linalg.norm((position[:, ids]-pelvis)-(goals-goal_pelvis), axis=-1)
    before, after = relative_error(seed), relative_error(actual)
    keys, raw_flex, raw_excess = flexion(seed, rig)
    _, end_flex, end_excess = flexion(actual, rig)
    ground_ids = plan["physics_ids"]
    ground = float(rig.rest[ground_ids, 1].min()) if ground_ids else 0.
    dest = plan["contacts"]
    mask_contact = plan["contact_weights"] > 0
    contact_goal = plan["contact_goals"]
    def physics(positions):
        points = positions[:, dest]
        penetration = np.maximum(ground-positions[:, ground_ids, 1], 0.).max(axis=1, initial=0.)
        gaps = np.abs(points[..., 1]-contact_goal[..., 1])
        slip = np.linalg.norm(np.diff(points[..., [0,2]], axis=0), axis=-1) / np.diff(clock)[:, None]
        stable = mask_contact[1:] & mask_contact[:-1]
        return {"max_ground_penetration_m": float(penetration.max()),
                "plant_height_error_rms_m": float(np.sqrt(np.mean(gaps[mask_contact]**2))) if mask_contact.any() else None,
                "plant_sliding_rms_mps": float(np.sqrt(np.mean(slip[stable]**2))) if stable.any() else None}, penetration
    prior_physics, prior_penetration = physics(seed)
    final_physics, final_penetration = physics(actual)
    rms = lambda x: float(np.sqrt(np.mean(np.square(x)))) if x.size else None
    per_landmark = {label: {"target": rig.skeleton.names[i], "observations": int(use.sum()),
                           "before_rms_m": rms(before[use,j]), "after_rms_m": rms(after[use,j]),
                           "max_after_m": float(after[use,j].max(initial=0.))}
                    for j,(label, i, use) in enumerate(zip(plan["names"], ids, mask.T))}
    summary = {"recipe": RECIPE, "position_space": "target_pelvis_relative_diagnostic_m", "landmarks": per_landmark,
               "before_rms_m": rms(before[mask]), "after_rms_m": rms(after[mask]),
               "calibrated_frames": int(np.count_nonzero(plan["iterations"])), "contact_windows": plan["windows"],
               "rejected_contacts":plan.get("rejected_contacts", []),
               "floor_alignment_m": plan["floor_alignment_m"],
               "max_floor_projection_m": float(plan["floor_projection_m"].max()),
               "source_reference_mode": plan["source_reference_mode"],
               "kinematics": {key: {"review_threshold_deg": FLEXION_LIMITS[key.split("_")[0]],
                   "p95_flexion_deg": float(np.percentile(end_flex[:, i],95)),
                   "excess_before_frames": int((raw_excess[:, i] > .25).sum()),
                   "excess_after_frames": int((end_excess[:, i] > .25).sum())} for i,key in enumerate(keys)},
               "contact_before": prior_physics, "contact_after": final_physics}
    fields = {"landmarks": np.asarray(plan["names"]), "timestamps_s": clock, "valid": mask,
              "goals_m": goals, "before_m": seed[:, ids], "after_m": actual[:, ids],
              "error_before_m": before, "error_after_m": after,
              "flexion_before_deg": raw_flex, "flexion_after_deg": end_flex,
              "ground_penetration_before_m": prior_penetration, "ground_penetration_after_m": final_penetration,
              "contact_target_m": contact_goal, "contact_valid": mask_contact, "iterations": plan["iterations"],
              "floor_projection_m": plan["floor_projection_m"],
              **{f"before_{key}": value for key,value in derivatives(seed[:, ids], clock).items()},
              **{f"goal_{key}": value for key,value in derivatives(goals, clock).items()},
              **{f"after_{key}": value for key,value in derivatives(actual[:, ids], clock).items()}}
    if rotations is not None:
        anchor, mount, target, use, seed_rotation = plan["attachment_tasks"]
        def attachment_error(points, orientation):
            offset = (orientation[:, mount].swapaxes(-1, -2) @ (points[:, ids]-points[:, anchor])[..., None])[..., 0]
            return np.linalg.norm(offset-target, axis=-1)
        before_local, after_local = attachment_error(seed, seed_rotation), attachment_error(actual, rotations)
        summary["attachment_relative_fit"] = {"before_rms_m": rms(before_local[use]),
                                              "after_rms_m": rms(after_local[use])}
        fields.update(attachment_valid=use, attachment_goal_m=target,
                      attachment_error_before_m=before_local, attachment_error_after_m=after_local)
    summary["posture_angles"], angles = angle_report(plan["posture_triplets"], seed, actual)
    fields.update(angles)
    radius = plan["torso_capsule_radius_m"]
    if radius is not None:
        raw = torso_overlap(seed[:, ids], plan["names"], radius)
        end = torso_overlap(actual[:, ids], plan["names"], radius)
        summary["wrist_torso_capsule"] = {"radius_m": float(radius), "before_peak_overlap_m": float(raw.max()),
                                          "after_peak_overlap_m": float(end.max())}
        fields.update(torso_capsule_before_m=raw, torso_capsule_after_m=end)
    shift = actual[:,rig.ids["Hips"]] - seed[:,rig.ids["Hips"]]
    summary["max_pelvis_correction_m"] = float(np.linalg.norm(shift, axis=-1).max())
    fields["pelvis_correction_m"] = shift
    link_names, mapped, source_directions, observed = plan["raw_pose_links"]
    def direction_errors(points):
        direction = (points[:, mapped[:, 1]]-points[:, mapped[:, 0]]) @ rig.basis
        return angle(source_directions, direction)
    start_angles, end_angles = direction_errors(seed), direction_errors(actual)
    summary["raw_link_directions_deg"] = {
        name: {"first_frame": float(end_angles[0, j]) if mask[0] else None,
               "before_mean": float(start_angles[mask, j].mean()) if mask.any() else None,
               "after_mean": float(end_angles[mask, j].mean()) if mask.any() else None,
               "after_p95": float(np.percentile(end_angles[mask, j], 95)) if mask.any() else None}
        for j,(name,mask) in enumerate(zip(link_names, observed.T))}
    fields.update(raw_direction_links=np.asarray(link_names), raw_direction_valid=observed,
                  raw_direction_before_deg=start_angles, raw_direction_after_deg=end_angles)
    return summary, fields
