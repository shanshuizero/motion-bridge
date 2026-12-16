"""FK retarget with matched joint paths, source-timed IK and planted soles."""
from dataclasses import replace
import numpy as np

from fbxpipe.alignment import two_bone_ik
from fbxpipe.foot_orientation import FOOT_SLOTS, plant_envelope, plant_windows
from fbxpipe.pose_calibration import landmarks, raw_pose_links
from fbxpipe.posture import interpret
from fbxpipe.solver import (BODY_SLOTS, CHAINS, angle, derivatives,
                            matrices, perpendicular, quaternions, swing, unit)
from rig_v2.cli import ellipsoid_points
from rig_v2 import cervical, contact_fit, kneeling, side_curve, spine_intent
from rig_v2.spine_intent import rotation_fraction
from rig_v2.leg_intent import FLEX_MIN, distance_for_flex, pelvis_axes, transported
from rig_v2.orientation import (DEFAULT_POLICY, anatomical_palm, anatomical_terminal, check_heel_to_toe, continuous_poles, foot_front_evidence, independent_rotation, limb_plane_rest,
                                plane_observations, remove_isolated_turns)
from umf.contacts import detect
from umf.core import Joint, Skeleton, q_slerp

RECIPE = "v2-matched-fk-contact-rhythm@13"


def match_joints(source, target):
    slots = set(BODY_SLOTS) | {"Ball_L", "Ball_R"}
    common = {s: (source.ids[s], t) for s,t in target.ids.items() if s in slots and s in source.ids}
    # A driver is admitted only when its nearest matched ancestry is consistent.
    # Max Biped mounts the legs under the first spine node, within the pelvis branch.
    names = {s: source.slots[s] for s in common}
    for slot, (_, t) in list(common.items()):
        if slot == "motion_root":
            continue
        for p in reversed(target.skeleton.chain(target.skeleton.names[t])[:-1]):
            parent = next((s for s in common if target.slots[s] == p), None)
            if parent is not None:
                ancestry = source.skeleton.chain(names[slot])[:-1]
                if names[parent] not in ancestry:
                    # Some authored hips and leg chains attach to a common pelvis carrier.
                    carrier = source.skeleton.by_name[names[parent]].parent
                    siblings = parent=="Hips" and slot.startswith("Thigh_") and carrier in ancestry
                    if not siblings:
                        del common[slot]
                break
    return common


def track_scale(source, target, common):
    lengths = []
    for key, chain in CHAINS.items():
        if all(s in common for s in chain):
            a,b = zip(*(common[s] for s in chain))
            x,y = [np.linalg.norm(np.diff(r.rest[list(ids)],axis=0),axis=1).sum()
                   for r,ids in ((source,a),(target,b))]
            if x > 1e-8:
                lengths.append((key.startswith("leg"),y/x))
    return float(np.mean([v for leg,v in lengths if leg] or [v for _,v in lengths] or [1.]))


def aim(current, desired, rotations):
    return np.array([swing(a,b) @ r for a,b,r in zip(current,desired,rotations)])


def gaussian(values, clock, valid, events, cuts, *, cap_m=.012, sigma_s=.047, protect_peaks=True):
    """Damp high-order residuals on the sample clock, between protected beats."""
    if len(clock) < 5:
        return values.copy()
    rates = derivatives(values,clock)
    velocity = rates["velocity_mps"]
    speed = np.linalg.norm(velocity,axis=2)
    accel = np.linalg.norm(rates["acceleration_mps2"],axis=2)
    jerk = np.linalg.norm(rates["jerk_mps3"],axis=2)
    radius = max(1,int(np.ceil(3.*sigma_s/np.median(np.diff(clock)))))
    frames = np.arange(len(clock))
    peak = speed > np.maximum(np.quantile(speed,.75,axis=0),.12)
    peak &= (speed >= np.roll(speed,1,axis=0)) & (speed > np.roll(speed,-1,axis=0))
    peak &= (np.roll(velocity,1,axis=0)*np.roll(velocity,-1,axis=0)).sum(axis=-1) > .20*speed**2
    protected = (peak if protect_peaks else False) | events[:,None]
    protected[[0,-1]] = True
    span = np.searchsorted(cuts,frames,side="right")
    idx = np.clip(frames[:,None]+np.arange(-radius,radius+1),0,len(clock)-1)
    delta = clock[idx]-clock[:,None]
    weight = np.exp(-.5*(delta/sigma_s)**2)[...,None]
    weight = weight*(span[idx]==span[:,None])[...,None] * valid[idx]
    weight /= np.maximum(weight.sum(axis=1,keepdims=True),1e-10)
    filtered = (weight[...,None]*values[idx]).sum(axis=1)
    correction = filtered-values
    roughness = sigma_s*jerk/(.65+accel)
    amount = np.clip((roughness-.30)/1.45,.16,.94)
    amount = (weight*amount[idx]).sum(axis=1)
    distance = np.min(np.where(protected[idx],abs(delta)[...,None],np.inf),axis=1)
    ease = 1.-np.exp(-(distance/(1.20*np.median(np.diff(clock))))**2)
    amount *= valid*ease
    bounded = unit(correction)*np.minimum(np.linalg.norm(correction,axis=2,keepdims=True),cap_m)
    return values+bounded*amount[...,None]


def kneeling_phase(source, clip, cuts):
    """Sustained bilateral folded legs with low knees and nearly level shins."""
    weight = np.zeros(len(clip.time))
    legs = [CHAINS["leg_"+s] for s in "LR"]
    if not all(slot in source.ids for chain in legs for slot in chain):
        return weight
    for part in np.split(np.arange(len(weight)),cuts):
        both = np.ones(len(part),bool)
        for chain in legs:
            ids = [source.ids[s] for s in chain]
            p = clip.positions[part][:,ids]
            upper, lower = np.moveaxis(np.diff(p,axis=1),1,0)
            shin = np.linalg.norm(lower,axis=1)
            valid = np.ones(len(part),bool) if clip.valid_mask is None else clip.valid_mask[part][:,ids].all(axis=1)
            if not valid.any():
                both[:] = False
                break
            low = np.percentile(np.minimum(p[valid,1,1],p[valid,2,1]), 5)
            both &= valid & (angle(upper,lower)>65.) & (np.abs(lower[:,1])<.5*shin) & (p[:,1,1]<low+.50*shin)
        for a,b in plant_windows(both):
            t=clip.time[part[a:b]]
            if t[-1]-t[0] >= .24:
                fade=np.minimum((t-t[0])/.12, (t[-1]-t)/.12)
                weight[part[a:b]]=np.clip(fade,0.,1.)
    return weight


def phase_filter(values, clock, phase, cap):
    """Symmetric quadratic fit preserves quadratic arcs at their turning points."""
    out = values.copy()
    for a,b in plant_windows(phase>0.):
        for i in range(a,b):
            left,right = np.searchsorted(clock,[clock[i]-.20,clock[i]+.20])
            idx = np.arange(max(a,left),min(b,right))
            if len(idx)<5:
                continue
            dt=(clock[idx]-clock[i])/.075
            design=np.column_stack((np.ones(len(dt)),dt,dt**2))
            weighted=design.T*np.exp(-.5*dt**2)
            kernel=np.linalg.solve(weighted@design,[1.,0.,0.])@weighted
            shift=np.tensordot(kernel,values[idx],axes=(0,0))-values[i]
            out[i]+=phase[i]*unit(shift)*np.minimum(np.linalg.norm(shift,axis=-1,keepdims=True),cap)
    return out


def filter_take(source, clip, common, scale, beats, cuts, phase):
    """Filter articulated tracks on each continuous valid interval, in target meters."""
    selected = sorted(set(source.spine) | {a for a, _ in common.values()} |
                      {i for group in source.foot_toes.values() for i in group} |
                      {i for slot, i in source.ids.items() if slot.startswith(("Ball_", "Toe_", "Heel_"))})
    h = source.ids["Hips"]
    raw = (clip.positions[:, selected]-clip.positions[:, h:h+1])*scale
    valid = (np.ones(raw.shape[:2], bool) if clip.valid_mask is None else
             clip.valid_mask[:, selected].astype(bool) & clip.valid_mask[:, h:h+1].astype(bool))
    cleaned = raw.copy()
    arrays = {"body_track_names": np.array([source.skeleton.names[i] for i in selected]), "body_track_valid": valid}
    for part in np.split(np.arange(len(raw)), cuts):
        masks, groups = np.unique(valid[part].T, axis=0, return_inverse=True)
        for k, mask in enumerate(masks):
            joints = np.flatnonzero(groups == k)
            for a,b in plant_windows(mask):
                idx = part[a:b]
                ix = np.ix_(idx, joints)
                clean = gaussian(raw[ix], clip.time[idx], valid[ix], beats[idx], [],
                                 cap_m=.024, sigma_s=.070)
                source_rates = derivatives(raw[ix],clip.time[idx])
                jerk = np.linalg.norm(source_rates["jerk_mps3"],axis=-1)
                # Leave smooth holds and slow arcs alone. Scale is target meters.
                level = np.percentile(jerk,95,axis=0)
                gain = np.clip((level-3.)/24.,0.,1.)
                clean = raw[ix]+(clean-raw[ix])*gain[None,:,None]
                clean = phase_filter(clean,clip.time[idx],phase[idx],.025)
                cleaned[ix] = clean
                for kind, rates in (("raw",source_rates), ("filtered",derivatives(clean,clip.time[idx]))):
                    for rate, data in rates.items():
                        key = "body_track_"+kind+"_"+rate
                        if key not in arrays:
                            arrays[key] = np.zeros(raw.shape, dtype=np.float32)
                        arrays[key][ix] = data
    quiet=False
    if valid.any():
        roughness = [np.percentile(np.linalg.norm(arrays["body_track_"+kind+"_jerk_mps3"][valid],axis=-1),95)
                     for kind in ("raw","filtered")]
        quiet = roughness[0]<5. and roughness[1]>roughness[0]+.1 and not phase.any()
        if quiet:
            cleaned=raw.copy()
            for rate in ("velocity_mps","acceleration_mps2","jerk_mps3"):
                arrays["body_track_filtered_"+rate]=arrays["body_track_raw_"+rate]
    arrays.update(body_track_quiet_hold=quiet,body_track_raw_m=raw.astype(np.float32), body_track_filtered_m=cleaned.astype(np.float32),
                  bilateral_kneeling_weight=phase)
    positions = clip.positions.copy()
    positions[:, selected] += (cleaned-raw)/scale
    return replace(clip, positions=positions), arrays


def distribute_axial(source, target, clip, common, local, support, absolute):
    anchors = [s for s in ("Neck","Head") if s in common]
    frame = target.basis @ source.basis.T
    for start,end in zip(anchors,anchors[1:]):
        a,b = common[start]
        c,d = common[end]
        def path(rig, first, last):
            route = [rig.skeleton.index[n] for n in rig.skeleton.chain(rig.skeleton.names[last])]
            return route[route.index(first):] if first in route else []
        dst,src = path(target,b,d),path(source,a,c)
        if len(dst)<3 or len(src)<2:
            continue
        dst_arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(target.rest[dst],axis=0),axis=1))]
        src_arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(source.rest[src],axis=0),axis=1))]
        if min(dst_arc[-1],src_arc[-1])<1e-8:
            continue
        src_arc /= src_arc[-1]
        use = support[:,b] & support[:,d]
        if clip.valid_mask is not None:
            use &= clip.valid_mask[:,src].all(axis=1)
        delta = frame @ matrices(clip.rotations[:,src]) @ source.bind[src,:3,:3].transpose(0,2,1) @ frame.T
        left = absolute[:,b] @ target.bind[b,:3,:3].T @ delta[:,0].swapaxes(-1,-2)
        right = absolute[:,d] @ target.bind[d,:3,:3].T @ delta[:,-1].swapaxes(-1,-2)
        parent_rot = absolute[:,b]
        for k,j in enumerate(dst[1:-1],1):
            if target.skeleton.names[j] in target.mapping:
                # An independently mapped, missing slot owns its reference local pose.
                parent_rot = parent_rot @ local[:,j]
                continue
            t = dst_arc[k]/dst_arc[-1]
            i = min(len(src)-2,max(0,np.searchsorted(src_arc,t,side="right")-1))
            u = (t-src_arc[i])/max(1e-12,src_arc[i+1]-src_arc[i])
            desired = rotation_fraction(left,right,t) @ rotation_fraction(delta[:,i],delta[:,i+1],u) @ target.bind[j,:3,:3]
            local[use,j] = (parent_rot.swapaxes(-1,-2) @ desired)[use]
            support[:,j] |= use
            parent_rot = desired
        local[use,d] = (parent_rot.swapaxes(-1,-2) @ absolute[:,d])[use]


def fk_baseline(source, target, clip, controls, common, scale, *, events=None, cuts=(), terminals=None, spine=None):
    source_world = matrices(clip.rotations)
    frame = target.basis @ source.basis.T
    source_pos = clip.positions @ frame.T * scale
    source_rest = source.rest @ frame.T
    count = len(clip.time)
    local = np.repeat(target.rest_local[None],count,axis=0)
    offsets = np.repeat(target.offsets[None],count,axis=0)
    support = np.zeros(local.shape[:2],bool)
    guide = {a:b for chain in CHAINS.values() for a,b in zip(chain,chain[1:])}
    if spine is None:
        spine, _, _ = spine_intent.prepare(source,target,clip,common)
    guide.update({f"Clavicle_{s}":f"UpperArm_{s}" for s in "LR"})
    by_target = {t:s for s,(_,t) in common.items()}
    abs_rotation = local.copy()
    for t in target.skeleton._order:
        parent = target.parents[t]
        parent_rotation = abs_rotation[:,parent] if parent >= 0 else np.broadcast_to(np.eye(3),(count,3,3))
        abs_rotation[:,t] = parent_rotation @ local[:,t]
        if t in spine and t != target.root:
            desired, valid = spine[t]
            local[valid,t] = parent_rotation[valid].transpose(0,2,1) @ desired[valid]
            abs_rotation[valid,t] = desired[valid]
            support[:,t] = valid
            continue
        slot = by_target.get(t)
        if slot is None or t == target.root or slot in ("Spine1","Spine2","Spine3"):
            continue
        s,_ = common[slot]
        native = source_world[:,s]
        bind = source.bind[s,:3,:3]
        target_bind = target.bind[t,:3,:3]
        child = guide.get(slot)
        valid = np.ones(count,bool) if clip.valid_mask is None else clip.valid_mask[:,s].astype(bool)
        if child in common:
            a,b = common[child]
            rest_edge = source_rest[a]-source_rest[s]
            target_edge = target.rest[b]-target.rest[t]
            neutral = swing(target_edge,rest_edge) @ target_bind
            prior = (frame @ native @ bind.T @ frame.T) @ neutral
            observed = source_pos[:,a]-source_pos[:,s]
            if events is not None:
                observed = gaussian(observed[:,None],clip.time,valid[:,None],events,cuts,cap_m=.006)[:,0]
            desired = aim((prior @ (target_bind.T @ target_edge)),observed,prior)
        elif terminals is not None and slot in terminals:
            desired = terminals[slot]
        elif slot in FOOT_SLOTS:
            j = FOOT_SLOTS.index(slot)
            desired = target.basis @ matrices(controls["foot_raw_orientation_xyzw"][:,j]) @ target.foot_frames[slot].T
        else:
            # A terminal keeps its native parent-relative angular delta. For a
            # missing intermediary, the gap adds no extra rotation channels.
            sp = source.parents[s]
            relative = source_world[:,sp].transpose(0,2,1) @ native if sp >= 0 else native
            sb = source.bind[sp,:3,:3] if sp >= 0 else np.eye(3)
            basis = target.bind[parent,:3,:3].T @ frame @ sb if parent >= 0 else frame @ sb
            delta = relative @ source.rest_local[s].T
            desired = parent_rotation @ basis @ delta @ basis.T @ target.rest_local[t]
        local[valid,t] = parent_rotation[valid].transpose(0,2,1) @ desired[valid]
        abs_rotation[valid,t] = desired[valid]
        support[:,t] = valid
    support[:,target.root] = True  # locomotion track, even when the source pelvis is its root
    distribute_axial(source,target,clip,common,local,support,abs_rotation)
    world = target.fk(local,offsets)
    return world, source_pos, support


def ankle_evidence(source, clip, source_pos, cuts):
    """Find stable support from source ankle and forefoot tracks."""
    tracks = {}
    clock = clip.time
    events = np.zeros(len(clock),bool)
    events[cuts] = events[cuts-1] = True
    for side in "LR":
        slot = f"Foot_{side}"
        if slot not in source.ids:
            continue
        ankle = source.ids[slot]
        marker = source.ids.get(f"Ball_{side}",source.ids.get(f"Toe_{side}"))
        front = source.foot_toes.get(slot,[]) or ([] if marker is None else [marker])
        if not front:
            continue
        valid = np.ones(len(clock),bool) if clip.valid_mask is None else clip.valid_mask[:,[ankle,*front]].all(axis=1)
        if not valid.any():
            continue
        raw = np.stack((source_pos[:,ankle],source_pos[:,front].mean(axis=1)),axis=1)
        clean = gaussian(raw,clock,np.broadcast_to(valid[:,None],raw.shape[:2]),events,cuts,cap_m=.012,sigma_s=.065)
        speed = np.linalg.norm(derivatives(clean,clock)["velocity_mps"],axis=-1)
        low = np.percentile(clean[valid,1,1],5)
        stable = valid & (clean[:,1,1] < low+.034) & (speed[:,0]<.18) & (speed[:,1]<.14)
        for first,stop in plant_windows(~stable):
            # Bridge brief sampling noise between two stable observations.
            if first and stop<len(clock) and clock[stop]-clock[first-1] <= .105 and valid[first:stop].all():
                if np.linalg.norm(np.ptp(clean[first-1:stop+1],axis=0),axis=-1).max() < .018:
                    stable[first:stop] = True
        windows = []
        for first,stop in plant_windows(stable):
            split = [first,*cuts[(cuts>first)&(cuts<stop)],stop]
            for a,b in zip(split,split[1:]):
                area = np.ptp(clean[a:b,0][:,[0,2]],axis=0)
                if clock[b-1]-clock[a] >= .10 and np.linalg.norm(area)<.065:
                    windows.append((int(a),int(b)))
        tracks[side] = {"raw":raw,"clean":clean,"valid":valid,"windows":windows}
    return tracks


def support_goals(source, target, clip, controls, common, source_pos, world, cuts, ankles):
    """Measure the ground and identify contact from observed source timing."""
    soles = {}
    proxies = {}
    for side in "LR":
        foot = f"Foot_{side}"
        if foot not in common or not all(s in common for s in CHAINS[f"leg_{side}"]):
            continue
        s,t = common[foot]
        nodes = [target.ids[f"{part}_{side}"] for part in ("Heel","Ball","Toe")]
        soles[side] = (t,nodes)
        marker = next((f"{part}_{side}" for part in ("Toe","Ball") if f"{part}_{side}" in source.ids),None)
        if side in ankles:
            proxy = ankles[side]["clean"][:,1]
        elif marker:
            proxy = source_pos[:,source.ids[marker]].copy()
        else:
            points = world[..., :3,3][:,nodes]
            low = points[np.arange(len(world)),points[...,1].argmin(axis=1)]
            proxy = source_pos[:,s]+low-world[:,t,:3,3]
        proxies[side] = proxy, marker or "ankle_sole_proxy"
    h,p = common["Hips"]
    pelvis = source_pos[:,h].copy()
    pelvis[:,[0,2]] += target.rest[p,[0,2]]-pelvis[0,[0,2]]
    floor_nodes = [i for s,i in target.ids.items() if s.startswith(("Heel_","Ball_","Toe_"))]
    floor = float(target.rest[floor_nodes,1].min())
    ground = min((float(np.percentile(v[:,1],2)) for v,_ in proxies.values()), default=None)
    pelvis[:,1] += floor-ground if ground is not None else target.rest[p,1]-pelvis[0,1]
    world[..., :3,3] += (pelvis-world[:,p,:3,3])[:,None,:]
    windows = []
    for side,(proxy,evidence) in proxies.items():
        name = f"Foot_{side}"
        shell = Skeleton([Joint(name,None)])
        data = detect(shell,proxy[:,None,:],float(clip.fps),height=1.25,
                      timestamps=clip.time,ground_y=ground)
        contacts = data["windows"]
        if side in ankles:
            contacts = [{"start":a,"end":b-1} for a,b in ankles[side]["windows"]]
            evidence = "ankle_forefoot"
        elif evidence == "ankle_sole_proxy":
            inferred = controls["foot_inferred_plant"][:,"LR".index(side)].astype(bool)
            speed = np.linalg.norm(derivatives(proxy,clip.time)["velocity_mps"][:,[0,2]],axis=1)
            inferred &= (speed < .15) & (proxy[:,1] < ground+.065)
            linked = data["foot_binary"][name].astype(bool) | inferred
            contacts = [{"start":a,"end":b-1} for a,b in plant_windows(linked)]
        for event in contacts:
            a,b = event["start"],event["end"]+1
            splits = [a,*cuts[(cuts>a)&(cuts<b)],b]
            for first,stop in zip(splits,splits[1:]):
                if stop-first < 3 or clip.time[stop-1]-clip.time[first] < .055:
                    continue
                _, nodes = soles[side]
                sole = world[..., :3,3][first:stop,nodes]
                index = np.median(sole[...,1],axis=0).argmin()
                node = nodes[index]
                center = np.median(sole[:,index],axis=0)
                center[1] = floor
                if evidence == "ankle_sole_proxy" and np.max(np.linalg.norm(sole[:,index]-center,axis=1)) > .14:
                    continue
                windows.append((side,int(first),int(stop),node,center,evidence))
    heights = {side: proxy[:,1] for side,(proxy,_) in proxies.items()}
    return soles, floor, floor_nodes, windows, ground, heights


def floor_support(heights, windows, ground, clock, cuts):
    """Complete short near-floor transfers between observed stance windows."""
    stance = np.zeros((len(clock),2),bool)
    for side,first,stop,*_ in windows:
        stance[first:stop,"LR".index(side)] = True
    bridge = np.zeros_like(stance)
    if ground is None:
        return stance,bridge
    sole = np.stack([heights.get(side,np.full(len(clock),np.inf)) for side in "LR"],axis=1)
    for first,stop in plant_windows(~stance.any(axis=1)):
        if (first == 0 or stop == len(clock) or clock[stop]-clock[first-1] > .14
                or np.any((cuts>=first)&(cuts<=stop))):
            continue
        frames = np.arange(first,stop)
        side = sole[frames].argmin(axis=1)
        # A small contact detector gap during a transfer still has a low foot.
        # Elevated feet and longer airborne spans cannot seed this constraint.
        near = sole[frames,side] <= ground+.02
        bridge[frames[near],side[near]] = True
    return stance|bridge,bridge


def sole_height(spec, rig, world, side, ankle, nodes, orientation=None):
    """Measure the lowest sole point at the current or a proposed ankle rotation."""
    proxies = spec.get("proxy_meshes",{})
    center = world[:,ankle,:3,3]
    up = np.broadcast_to([0.,1.,0.],center.shape) if orientation is None else np.einsum(
        "fi,fji->fj",orientation[:,1,:],world[:,ankle,:3,:3])
    surfaces = []
    for part in ("hindfoot","forefoot"):
        shape = proxies.get(f"{part}_{side.lower()}")
        if shape is None:
            continue
        vertices = ellipsoid_points(shape["radii_m"]) @ np.asarray(shape["local_axes"]).T
        vertices += np.asarray(shape["local_center_m"])
        transform = world[:,rig.skeleton.index[shape["parent"]]]
        direction = np.einsum("fi,fij->fj",up,transform[:,:3,:3])
        height = np.sum(up*(transform[:,:3,3]-center),axis=1)+center[:,1]
        surfaces.append((direction @ vertices.T + height[:,None]).min(axis=1))
    if surfaces:
        return np.minimum.reduce(surfaces)
    return np.einsum("fi,fni->fn",up,world[...,:3,3][:,nodes]-center[:,None]).min(axis=1)+center[:,1]


def project_ground_height(spec, rig, world, soles, floor_support_lr, leg_valid_lr):
    """Plant supported soles, preserving knee flexion and foot orientation."""
    ground = float(spec["reference"]["ground_y_m"])
    heights = np.full((len(world),2),np.inf)
    for side,(ankle,nodes) in soles.items():
        heights[:,"LR".index(side)] = sole_height(spec,rig,world,side,ankle,nodes)
    before = heights-ground
    lowest_support = np.where(floor_support_lr,before,np.inf).min(axis=1)
    active = np.isfinite(lowest_support)
    # An unobserved leg cannot be adjusted to clear the floor. Include its
    # sole in the common height in that case to avoid forcing it underground.
    fixed = np.where(~leg_valid_lr,before,np.inf).min(axis=1)
    delta = np.where(active,-np.minimum(lowest_support,fixed),0.)
    chords = {}
    for side in soles:
        col = "LR".index(side)
        hip,knee,ankle = (rig.ids[name] for name in CHAINS[f"leg_{side}"])
        edge = world[:,ankle,:3,3]-world[:,hip,:3,3]
        radius = np.linalg.norm(edge,axis=1)
        chords[col] = hip,knee,ankle,edge,radius
        # If the spherical ankle path cannot reach the floor, lower the
        # pelvis just enough for the shorter vertical reach.
        reach_delta = radius+edge[:,1]-before[:,col]
        delta = np.where(floor_support_lr[:,col],np.minimum(delta,reach_delta),delta)
    world[...,1,3] += delta[:,None]
    after = before+delta[:,None]
    if not active.any():
        return before,after,delta

    local,offsets = rig.localize(world[...,:3,:3],world[...,:3,3])
    adjusted = np.zeros(len(world),bool)
    for col,(hip,knee,ankle,edge,radius) in chords.items():
        # A planted foot follows the floor. A swing foot only gets corrected
        # when it would penetrate, and airborne frames keep their solved pose.
        correction = np.where(floor_support_lr[:,col],-after[:,col],np.maximum(-after[:,col],0.))
        use = active & leg_valid_lr[:,col] & (np.abs(correction)>1.e-8)
        if not use.any():
            continue
        v = edge[use]
        r = radius[use]
        y = np.clip(v[:,1]+correction[use],-r,r)
        bearing = v[:,[0,2]]
        horizontal = np.linalg.norm(bearing,axis=1)
        forward = pelvis_axes(rig,world[use,rig.ids["Hips"],:3,:3])[:,[0,2],2]
        bearing = unit(np.where((horizontal>1.e-8)[:,None],bearing,forward))
        desired = v.copy()
        desired[:,[0,2]] = bearing*np.sqrt(np.maximum((r-y)*(r+y),0.))[:,None]
        desired[:,1] = y
        turn = np.stack([swing(a,b) for a,b in zip(v,desired)])
        parent = world[use,rig.parents[hip],:3,:3]
        local[use,hip] = parent.transpose(0,2,1) @ turn @ world[use,hip,:3,:3]
        # The knee local rotation is unchanged. Counter-rotate the ankle so
        # the entire sole translates while retaining pitch, yaw and roll.
        shin = turn @ world[use,knee,:3,:3]
        local[use,ankle] = shin.transpose(0,2,1) @ world[use,ankle,:3,:3]
        after[use,col] += y-v[:,1]
        adjusted |= use
    world[adjusted] = rig.fk(local[adjusted],offsets[adjusted])
    return before,after,delta


def stance_envelope(clock, first, stop, cuts):
    boundaries = np.searchsorted(cuts,np.arange(len(clock)),side="right")
    return plant_envelope(clock,first,stop)*(boundaries == boundaries[first])


def extension_limit(rig, label, lengths):
    """Keep the authored elbow or knee bend even at maximum reach."""
    reference = rig.reference_planes[label]
    return distance_for_flex(lengths, max(np.radians(reference["flexion_deg"]),FLEX_MIN))


def hinge_goal(start, goal, lengths, label, fallback):
    edge = goal-start
    span = np.linalg.norm(edge, axis=1)
    minimum = distance_for_flex(lengths, np.radians(168. if label.startswith("leg") else 160.))
    forward = np.where((span>1e-8)[:,None], unit(edge), unit(fallback))
    return start+forward*np.maximum(span, minimum)[:,None]


def settle_supported_body(rig, world, phase, clock, chains, leg_valid, source_pos, common):
    """Filter the kneeling pelvis with each solved ankle track fixed at its own sample."""
    if not phase.any():
        return world, np.zeros((len(world),3))
    local, offsets = rig.localize(world[..., :3,:3], world[..., :3,3])
    pelvis = world[:,rig.ids["Hips"],:3,3]
    shift = phase_filter(pelvis, clock, phase, .032)-pelvis
    # With both shins down the ankles are the support base. Fit the pelvis
    # fore/aft over that base without asking the neck to absorb leg proportions.
    if all(s in common for s in ("Head","Neck","Thigh_L","Thigh_R","Foot_L","Foot_R")):
        side_axis = side_curve.facing(source_pos,common["Thigh_L"][0],common["Thigh_R"][0],rig.basis[:,0])
        forward = np.cross(side_axis,[0.,1.,0.])
        drive = np.zeros(len(world))
        stiffness = np.ones(len(world))*.40
        for side in "LR":
            s,t = common["Foot_"+side]
            for tip,weight in (("Head",2.),("Neck",1.),("Thigh_"+side,.40)):
                a,b = common[tip]
                edge = world[:,b,:3,3]+shift-world[:,t,:3,3]
                depth = np.sum(edge*forward,axis=1)
                jac = edge[:,1]/np.maximum(edge[:,1]**2+depth**2,.03)
                err = side_curve.wrapped(side_curve.pitch(source_pos[:,a]-source_pos[:,s],forward)
                                         -side_curve.pitch(edge,forward))
                drive += jac*np.clip(err,-.35,.35)*weight
                stiffness += jac**2*weight
        leg = np.mean([v[2].sum() for k,v in chains.items() if k.startswith("leg")])
        distance = np.clip(drive/stiffness,-.13*leg,.13*leg)*phase*leg_valid.all(axis=1)
        shift += phase_filter(distance[:,None],clock,phase,.015)*forward
    # Keep every stance target inside its reachable annulus.
    for side,(ids,_,lengths) in ((k[-1],v) for k,v in chains.items() if k.startswith("leg_")):
        active = leg_valid[:,"LR".index(side)] & (phase>0.)
        origin = world[:,ids[0],:3,3]
        goal = world[:,ids[2],:3,3]
        for _ in range(12):
            distance = np.linalg.norm(goal-origin-shift,axis=1)
            clash = active & ((distance>extension_limit(rig,"leg_"+side,lengths)+1e-9) |
                              (distance<distance_for_flex(lengths,np.radians(168.))-1e-9))
            if not clash.any():
                break
            shift[clash] *= .5
    offsets[:,rig.root]+=shift
    for label,(ids,_,lengths) in chains.items():
        if not label.startswith("leg"):
            continue
        col="LR".index(label[-1])
        keep = leg_valid[:,col] & (np.linalg.norm(shift,axis=1)>1e-10)
        if keep.any():
            hip,ankle=world[keep,ids[0],:3,3],world[keep,ids[2],:3,3]
            refit_leg(rig,world,local,label,ids,lengths,keep,hip+shift[keep],ankle,world[keep,ids[2],:3,:3])
    return rig.fk(matrices(quaternions(local)), offsets), shift


def knee_reference_pole(rig, label, pelvis_rotation, chord):
    reference = rig.reference_planes[label]
    points = reference["points_m"]
    plane = reference["pole"] if reference["reliable"] else reference["convention_pole"]
    pelvis = pelvis_axes(rig,pelvis_rotation)
    return transported(chord,pelvis@unit(points[2]-points[0]),pelvis@plane)


def refit_leg(rig, world, local, label, ids, lengths, use, start, goal, terminal):
    a,b,c = ids
    hip,knee,ankle = (world[use,i,:3,3] for i in ids)
    goal = hinge_goal(start,goal,lengths,label,ankle-hip)
    old = unit(ankle-hip)
    chord = unit(goal-start)
    bend = perpendicular(knee-hip,old)
    pole = transported(chord,old,unit(bend))
    fallback = knee_reference_pole(rig,label,world[use,rig.ids["Hips"],:3,:3],chord)
    valid_pole = (np.linalg.norm(bend,axis=1)>1.e-6) & (np.linalg.norm(pole,axis=1)>.5)
    pole = np.where(valid_pole[:,None],pole,fallback)
    middle,end = two_bone_ik(start,goal,lengths,pole)
    thigh = aim(knee-hip,middle-start,world[use,a,:3,:3])
    shin = aim(ankle-knee,end-middle,world[use,b,:3,:3])
    local[use,a] = world[use,rig.parents[a],:3,:3].transpose(0,2,1) @ thigh
    local[use,b] = thigh.transpose(0,2,1) @ shin
    local[use,c] = shin.transpose(0,2,1) @ terminal


def solve_ik(target, seed, chain_curves, support, clock, soles, floor, windows, cuts, *, beats=None, policy=None, prefiltered=False):
    """Project both stance goals through the same hip translation, then solve the limbs."""
    local, offsets = target.localize(seed[...,:3,:3],seed[...,:3,3])
    others = [i for i in range(len(target.parents)) if i != target.root]
    offsets[:,others] = target.offsets[others]
    # Keep the measured foot rotation when the planted point remains lowest.
    # For a conflicting toe/heel clearance, rotate only toward a feasible
    # observed frame inside that same stance.
    pre = seed[..., :3,3]
    compatible_support = policy is not None and policy.get("compatible_support",False)
    for side,(ankle,nodes) in soles.items():
        selected = np.zeros(len(pre))
        original = seed[:,ankle,:3,:3]
        pose = quaternions(original)
        chosen = pose.copy()
        for foot,first,stop,node,_,_ in windows:
            if foot != side:
                continue
            gap = pre[:,nodes,1].min(axis=1)-pre[:,node,1]
            mid = first+np.argmax(gap[first:stop])
            if gap[mid] < -.002:
                continue
            w = stance_envelope(clock,first,stop,cuts)
            use = (w > selected) & (gap < -.002)
            selected[use] = w[use]
            for i in np.flatnonzero(use):
                fraction = float(w[i])*min(1.,(-gap[i]-.002)/.010)
                if compatible_support:
                    # Keep the measured sole within an 18 degree clearance budget.
                    turn = np.degrees(2.*np.arccos(np.clip(abs(pose[i] @ pose[mid]),0.,1.)))
                    fraction = min(fraction,18./max(turn,1.e-8))
                trial = q_slerp(pose[i],pose[mid],fraction)
                chosen[i] = trial
        valid = selected > 0.
        corrected = matrices(chosen[valid])
        local[valid,ankle] = seed[valid,target.parents[ankle],:3,:3].transpose(0,2,1) @ corrected
    seed = target.fk(local,offsets)
    pos = seed[..., :3,3]
    requests = {}
    max_reach = {label:extension_limit(target,label,lengths)
                 for label,(_,_,lengths) in chain_curves.items()}
    for label,(ids,edges,lengths) in chain_curves.items():
        a,b,c = ids
        good = support[:, ids].all(axis=1)
        clocked = edges
        if beats is not None and not prefiltered:
            curve = np.cumsum(edges,axis=1)
            clocked = np.diff(np.concatenate((np.zeros_like(curve[:,:1]),
                              gaussian(curve,clock,np.repeat(good[:,None],2,axis=1),beats,cuts,
                                       cap_m=.025*lengths.sum())),axis=1),axis=1)
        shape = unit(clocked)*lengths[None,:,None]
        goal = pos[:,a]+shape.sum(axis=1)
        weight = np.zeros(len(pos))
        if label.startswith("leg") and label[-1] in soles:
            side = label[-1]
            _, nodes = soles[side]
            for foot,first,stop,node,anchor,_ in windows:
                if foot != side:
                    continue
                w = stance_envelope(clock,first,stop,cuts)*good
                request = anchor-(pos[:,node]-pos[:,c])
                intent = pos[:,a]+shape.sum(axis=1)
                distance = np.linalg.norm(request-intent,axis=1)
                w *= np.where(w>=1.-1e-10,1.,np.minimum(1.,.085/np.maximum(distance,1e-9)))
                if compatible_support:
                    bearing = (unit(request-pos[:,a])*unit(shape.sum(axis=1))).sum(axis=1)
                    clearance = pos[:,node,1]-pos[:,nodes,1].min(axis=1)
                    w *= np.clip((bearing-.30)/.50,0.,1.)*np.clip((.055-clearance)/.043,0.,1.)
                use = w > weight
                goal[use] = intent[use]+w[use,None]*(request-intent)[use]
                weight[use] = w[use]
        requests[label] = (ids, lengths, goal, shape, weight, good)

    root = np.zeros((len(pos),3))
    preference = np.zeros(len(pos))
    confidence = np.full(len(pos),.45)
    for label,(ids,lengths,goal,shape,weight,good) in requests.items():
        if not label.startswith("leg"):
            continue
        hip = pos[:,ids[0]]
        edge = goal-hip
        reach = np.minimum(np.linalg.norm(shape.sum(axis=1),axis=1),max_reach[label])
        dy = np.sqrt(np.maximum(reach**2-np.sum(edge[:,[0,2]]**2,axis=1),0.))
        valid = good & (edge[:,1] < -.08) & (dy>0.)
        w = weight**2*valid
        preference += w*np.clip(goal[:,1]+dy-hip[:,1],-.11,.11)
        confidence += w
    root[:,1] = preference/confidence
    if beats is not None:
        root = gaussian(root[:,None],clock,np.ones((len(root),1),bool),beats,cuts,cap_m=.022)[:,0]
    for _ in range(12):
        for label,(ids,lengths,goal,_,weight,good) in requests.items():
            if not label.startswith("leg"):
                continue
            hip = pos[:,ids[0]]+root
            edge = goal-hip
            radius = max_reach[label]
            # Translate vertically when the reach sphere permits it. Pull
            # horizontally only when the plant cannot otherwise be reached.
            dy = np.sqrt(np.maximum(radius**2-np.sum(edge[:,[0,2]]**2,axis=1),0.))
            vertical = edge[:,1]-np.clip(edge[:,1],-dy,dy)
            delta = unit(edge)*np.maximum(np.linalg.norm(edge,axis=1)-radius,0.)[:,None]
            delta[:,1] = np.where(dy>0.,vertical,delta[:,1])
            delta[dy>0.,0] = delta[dy>0.,2] = 0.
            root += (weight*good)[:,None]*delta

    in_contact = np.maximum.reduce([w for _,_,_,_,w,_ in requests.values()]) if requests else np.zeros(len(pos))
    lift = np.zeros(len(pos))
    for label,(ids,_,goal,_,_,good) in requests.items():
        if label.startswith("leg") and label[-1] in soles:
            _, nodes = soles[label[-1]]
            low = (pos[:,nodes,1]-pos[:,ids[2]:ids[2]+1,1]).min(axis=1)
            lift = np.maximum(lift,np.maximum(floor-goal[:,1]-root[:,1]-low,0.)*good)
    root[:,1] += lift*(1.-in_contact)
    offsets[:,target.root] += root
    world = target.fk(local,offsets)
    sole_rotations = {}
    for label,(ids,lengths,goal,shape,weight,good) in requests.items():
        a,b,c = ids
        start = world[:,a,:3,3]
        goal = goal+root*(1.-weight[:,None])
        if label.startswith("leg") and label[-1] in soles:
            _, nodes = soles[label[-1]]
            low = (pos[:,nodes,1]-pos[:,c:c+1,1]).min(axis=1)
            goal[:,1] += np.maximum(floor-goal[:,1]-low,0.)*(1.-weight**4)
        knee = label.startswith("leg")
        edge = goal-start
        span = np.linalg.norm(edge,axis=1)
        goal = start+edge*np.minimum(1.,max_reach[label]/np.maximum(span,1.e-12))[:,None]
        goal = hinge_goal(start,goal,lengths,label,world[:,c,:3,3]-start)
        chord = unit(goal-start)
        if knee:
            fallback = knee_reference_pole(target,label,seed[:,target.ids["Hips"],:3,:3],chord)
            # Carry the source plane to the constrained chord for both IK
            # passes. Weak observations fall back to the authored knee plane.
            pole = continuous_poles(shape,chord,fallback,clock,good,cuts,knee=True,policy=policy or DEFAULT_POLICY)
        else:
            reference = target.reference_planes[label]
            mount = target.parents[a]
            body = seed[:,mount,:3,:3] @ target.bind[mount,:3,:3].T @ target.basis
            points = reference["points_m"]
            # A measured authored 4.2-degree elbow is intentional even though
            # it falls below the confidence threshold for animated planes.
            plane = reference["pole"] if np.linalg.norm(reference["pole"])>.5 else reference["convention_pole"]
            fallback = transported(chord,body@unit(points[2]-points[0]),body@plane)
            pole = continuous_poles(shape,chord,fallback,clock,good,cuts,knee=False,policy=policy or DEFAULT_POLICY)
        pole = unit(np.where(np.linalg.norm(pole,axis=1,keepdims=True)>1e-8,pole,fallback))
        middle,end = two_bone_ik(start,goal,lengths,pole)
        for node,child,point in ((a,b,middle),(b,c,end)):
            center = world[:,node,:3,3]
            desired = aim(world[:,child,:3,3]-center,point-center,world[:,node,:3,:3])
            local[good,node] = world[good,target.parents[node],:3,:3].transpose(0,2,1) @ desired[good]
            world = target.fk(local,offsets)
        sole_rotations[c] = good
    for c,good in sole_rotations.items():
        # Recover the original FK wrist/foot rotation after position IK.
        local[good,c] = world[good,target.parents[c],:3,:3].transpose(0,2,1) @ seed[good,c,:3,:3]
    return target.fk(local,offsets)


def settle_knees(rig, world, chains, clock, cuts, grounded, valid, sole_gap):
    """Smooth solver-added flexion while holding the solved stance feet."""
    count = len(clock)
    height = np.zeros(count)
    stance_count = np.zeros(count)
    ceiling = np.full(count,np.inf)
    split = np.zeros(count,bool)
    split[cuts] = split[cuts-1] = True
    on_ground = grounded.any(axis=1) & ~(~valid & np.isfinite(sole_gap)).any(axis=1)
    if not on_ground.any() or count < 5:
        return world,height
    plans = []
    for col,side in enumerate("LR"):
        label = f"leg_{side}"
        if label not in chains:
            continue
        (a,b,c),edges,lengths = chains[label]
        positions = world[...,:3,3][:,[a,b,c]]
        hip,knee,ankle = np.moveaxis(positions,1,0)
        chord = ankle-hip
        xz2 = np.sum(chord[:,[0,2]]**2,axis=1)
        maximum = extension_limit(rig,label,lengths)
        minimum_flex = max(rig.reference_planes[label]["flexion_deg"],np.degrees(FLEX_MIN))
        source = np.maximum(angle(edges[:,0],edges[:,1]),minimum_flex)
        solved = angle(knee-hip,ankle-knee)
        # Filter the excess bend on the real clock. Inverting flexion to a
        # distance is better conditioned than smoothing a nearly straight chord.
        scale = lengths.sum()
        residual = np.radians(solved-source)*scale
        cleaned = gaussian(residual[:,None,None],clock,valid[:,col:col+1],split,cuts,
                           sigma_s=.077,cap_m=.22,protect_peaks=False)[:,0,0]
        desired = np.maximum(solved+np.clip(np.degrees((cleaned-residual)/scale),-12.,12.),minimum_flex)
        span = distance_for_flex(lengths,np.radians(desired))
        at_stance = on_ground & grounded[:,col] & (chord[:,1]<-.10)
        reachable = np.sqrt(np.maximum(maximum*maximum-xz2,0.))
        target_drop = np.sqrt(np.maximum(span**2-xz2,0.))
        height += np.where(at_stance,np.clip(target_drop+chord[:,1],-.022,.022),0.)
        stance_count += at_stance
        ceiling = np.minimum(ceiling,np.where(at_stance,reachable+chord[:,1],np.inf))
        plans.append((col,label,(a,b,c),lengths,hip,ankle,chord,reachable,target_drop))
    delta = height/np.maximum(stance_count,1.)
    delta = gaussian(delta[:,None,None],clock,on_ground[:,None],split,cuts,
                     sigma_s=.054,cap_m=.012,protect_peaks=False)[:,0,0]
    delta = np.where(on_ground,np.minimum(delta,np.maximum(ceiling,-1.e-8)),0.)
    local,offsets = rig.localize(world[...,:3,:3],world[...,:3,3])
    offsets[:,rig.root,1] += delta
    affected = np.abs(delta)>1.e-9
    for col,label,(a,b,c),lengths,hip,ankle,chord,reachable,target_drop in plans:
        start = hip.copy()
        start[:,1] += delta
        goal = ankle.copy()
        swing = on_ground & ~grounded[:,col] & valid[:,col] & (chord[:,1]<-.10)
        # Ease the swing correction at takeoff and touchdown. Stance is a
        # hard target, and elevated swings retain non-negative sole clearance.
        nearest = np.full(count,np.inf)
        for first,stop in plant_windows(grounded[:,col]):
            np.minimum(nearest,np.maximum(clock[first]-clock,clock-clock[stop-1]),out=nearest)
        ease = np.clip(nearest/.12,0.,1.)
        ease = ease*ease*(3.-2.*ease)
        vertical = np.clip(start[:,1]-target_drop-ankle[:,1],-.022,.022)*ease
        vertical = np.maximum(vertical,np.maximum(-sole_gap[:,col],start[:,1]-reachable-ankle[:,1]))
        vertical = np.where(swing,vertical,0.)
        goal[:,1] += vertical
        sole_gap[:,col] += vertical
        changed = valid[:,col] & ((np.abs(delta)>1.e-9) | (np.abs(vertical)>1.e-9))
        affected |= changed
        if not changed.any():
            continue
        refit_leg(rig,world,local,label,(a,b,c),lengths,changed,start[changed],goal[changed],world[changed,c,:3,:3])
    world[affected] = rig.fk(local[affected],offsets[affected])
    return world,delta


def stabilize_ankles(spec, rig, world, chains, soles, ankle_tracks, clock, cuts, beats, leg_valid, origin, terminals):
    """Fit filtered ankle motion and hold both the position and orientation of a planted sole."""
    count = len(clock)
    lock = np.zeros((count,2),bool)
    floor = float(spec["reference"]["ground_y_m"])
    max_drop = np.full(count,np.inf)
    min_drop = np.full(count,-np.inf)
    plans = []
    audit = {"ankle_lock_requested_lr":lock}
    for col,side in enumerate("LR"):
        label = f"leg_{side}"
        if side not in soles or label not in chains:
            continue
        (a,b,c),_,lengths = chains[label]
        _,nodes = soles[side]
        current = world[:,c,:3,3]
        goal = current.copy()
        rotations = world[:,c,:3,:3].copy()
        weight = np.zeros(count)
        track = ankle_tracks.get(side)
        if track:
            valid = leg_valid[:,col] & track["valid"]
            raw,clean = track["raw"][:,0],track["clean"][:,0]
            residual = current-raw
            goal += clean-raw + gaussian(residual[:,None],clock,valid[:,None],beats,cuts,
                                        sigma_s=.065,cap_m=.018)[:,0]-residual
            observed = quaternions(terminals.get(f"Foot_{side}",rotations))
            output_q = quaternions(rotations)
            for i,(first,stop) in enumerate(track["windows"]):
                if not valid[first:stop].all():
                    continue
                samples = observed[first:stop]
                mean = unit(np.median(samples,axis=0))
                # A true pivot can happen even when the toes are low.
                spread = np.degrees(2.*np.arccos(np.clip(abs(samples @ mean),0.,1.)))
                if np.linalg.norm(mean)<.5 or np.max(spread)>15.:
                    continue
                goal_xz = np.median(clean[first:stop],axis=0) + origin
                left_gap = clock[first]-clock[track["windows"][i-1][1]-1] if i else np.inf
                right_gap = clock[track["windows"][i+1][0]]-clock[stop-1] if i+1<len(track["windows"]) else np.inf
                left = (clock[first]-clock)/min(.125,left_gap*.5)
                right = (clock-clock[stop-1])/min(.125,right_gap*.5)
                x = np.clip(1.-np.maximum(left,right),0.,1.)
                w = x*x*(3.-2.*x)*valid
                same_shot = np.searchsorted(cuts,np.arange(count),side="right") == np.searchsorted(cuts,first,side="right")
                w *= same_shot
                weight = np.maximum(weight,w)
                goal[:,[0,2]] += w[:,None]*(goal_xz[[0,2]]-goal[:,[0,2]])
                use = np.flatnonzero(w>0)
                rotations[use] = matrices([q_slerp(output_q[k],mean,w[k]) for k in use])
                lock[first:stop,col] = True
            audit[f"ankle_{side}_source_m"] = raw+origin
            audit[f"ankle_{side}_source_filtered_m"] = clean+origin
            audit.update({f"ankle_{side}_source_{k}":v for k,v in derivatives(raw,clock).items()})
            audit.update({f"ankle_{side}_filtered_{k}":v for k,v in derivatives(clean,clock).items()})
            audit[f"ankle_{side}_target_before_m"] = current.copy()
        surface = sole_height(spec,rig,world,side,c,nodes,rotations)
        elevation = goal[:,1]-current[:,1]+surface
        goal[:,1] += weight*(floor-elevation)
        # Use the shared vertical reach interval while keeping the pelvis XZ track.
        radius = extension_limit(rig,label,lengths)
        edge = goal-world[:,a,:3,3]
        square = radius**2-np.sum(edge[:,[0,2]]**2,axis=1)
        height = np.sqrt(np.maximum(square,0.))
        hard = (weight>0.) & (square>=0.)
        max_drop = np.minimum(max_drop,np.where(hard,edge[:,1]+height,np.inf))
        min_drop = np.maximum(min_drop,np.where(hard,edge[:,1]-height,-np.inf))
        plans.append((col,side,(a,b,c),lengths,radius,nodes,goal,rotations,surface,weight>0.))
    delta = np.where(min_drop<=max_drop,np.clip(0.,min_drop,max_drop),0.)
    audit["ankle_lock_pelvis_y_m"] = delta
    if not ankle_tracks:
        return audit
    local,offsets = rig.localize(world[...,:3,:3],world[...,:3,3])
    offsets[:,rig.root,1] += delta
    any_plant = lock.any(axis=1)
    affected = abs(delta)>1.e-9
    achieved = np.zeros_like(lock)
    gaps = np.full((count,2),np.inf)
    for col,side,(a,b,c),lengths,limit,_,goal,rotations,surface,transition in plans:
        start,ankle = (world[:,i,:3,3] for i in (a,c))
        hip = start + delta[:,None]*[0.,1.,0.]
        clearance = surface+goal[:,1]-ankle[:,1]
        goal[:,1] += np.where(any_plant & ~lock[:,col],np.maximum(floor-clearance,0.),0.)
        edge = goal-hip
        span = np.linalg.norm(edge,axis=1)
        goal = hip+edge*np.minimum(1.,limit/np.maximum(span,1.e-12))[:,None]
        use = leg_valid[:,col] & ((np.linalg.norm(goal-ankle,axis=1)>1.e-9) | (abs(delta)>1.e-9) | transition)
        affected |= use
        achieved[:,col] = lock[:,col] & (span<=limit+1.e-8)
        if not use.any():
            continue
        refit_leg(rig,world,local,f"leg_{side}",(a,b,c),lengths,use,hip[use],goal[use],rotations[use])
    world[affected] = rig.fk(local[affected],offsets[affected])
    for col,side,(_,_,c),_,_,nodes,*_ in plans:
        gaps[:,col] = sole_height(spec,rig,world,side,c,nodes)-floor
        if side in ankle_tracks:
            after = world[:,c,:3,3].copy()
            audit[f"ankle_{side}_target_after_m"] = after
            audit.update({f"ankle_{side}_target_{k}":v for k,v in derivatives(after,clock).items()})
    audit["ankle_lock_achieved_lr"] = achieved
    audit["ankle_lock_sole_gap_lr_m"] = gaps
    return audit


def apply_plane_terminals(source,target,clip,controls,world,chains,support,terminals,palms,cuts,policy,beats):
    local,offsets=target.localize(world[...,:3,:3],world[...,:3,3])
    observations,stats,defaults={},{},{}
    source_rotations=matrices(clip.rotations)
    audit={}
    for label,(ids,_,_) in chains.items():
        slots=CHAINS[label]
        end=slots[-1]
        s=[source.ids[k] for k in slots]
        a,b,c=ids
        mount=target.parents[a]
        carrier=world[:,mount,:3,:3]@target.bind[mount,:3,:3].T
        delta=limb_plane_rest(target.rest[list(ids)],world[...,:3,3][:,list(ids)],carrier,cuts,clock=clip.time)
        default=delta@target.bind[c,:3,:3]
        chain_valid=support[:,list(ids)].all(axis=1)
        valid=chain_valid.copy()
        if end.startswith("Hand"):
            witnesses=[source.skeleton.index[n] for n in palms[end][-1]] if end in palms else []
            valid &= end in palms
        else:
            j=FOOT_SLOTS.index(end)
            witnesses=list(source.foot_toes[end])
            witnesses.extend(source.ids[k] for k in ("Toe_"+end[-1],"Ball_"+end[-1],"Heel_"+end[-1]) if k in source.ids)
            method=str(controls["foot_orientation_method"][j])
            valid &= controls["foot_orientation_valid"][:,j].astype(bool) & (method not in ("rigid_ankle","leg_plane","unavailable"))
        if clip.valid_mask is not None:
            valid &= clip.valid_mask[:,s].astype(bool).all(axis=1)
            if witnesses:
                valid &= clip.valid_mask[:,witnesses].astype(bool).all(axis=1)
        drivers=[s[-1]] if end.startswith("Hand") else [s[-1],*witnesses]
        has_input=independent_rotation(clip,drivers,source_rotations)
        valid &= (end in terminals and has_input)
        result,corrected=plane_observations(default,terminals.get(end),valid,clip.positions[:,s],clip.time,
                                            cuts,policy["jump_deg"],policy["max_glitch_seconds"])
        foot = end.startswith("Foot")
        axes = target.foot_frames[end] if foot else target.palm_frames[end]
        ray, rest_ray = None, None
        ray_valid = np.zeros(len(world), bool)
        complete = np.full(len(world), not foot, bool)
        calibrated = valid.copy()
        if foot:
            side = end[-1]
            tips = source.foot_toes[end]
            complete[:] = len(tips) >= 2 and np.linalg.matrix_rank(
                source.rest[tips]-source.rest[s[-1]], tol=1e-5) >= 2
            tip = next((q for q in ("Ball_"+side, "Toe_"+side) if q in source.ids and q in target.ids), None)
            if tip or tips:
                witnesses = [source.ids[tip]] if tip else tips
                vec = clip.positions[:, witnesses].mean(axis=1)-clip.positions[:, s[-1]]
                ray = unit(vec) @ (target.basis @ source.basis.T).T
                j = target.ids[tip or "Ball_"+side]
                rest_ray = unit(target.rest[j]-target.rest[c]) @ (target.bind[c,:3,:3] @ axes)
                ray_valid = chain_valid & (np.linalg.norm(vec,axis=1)>1e-7)
                if clip.valid_mask is not None:
                    ray_valid &= clip.valid_mask[:,witnesses].all(axis=1)
            conflict = angle((default@axes)[:,:,1], (result@axes)[:,:,1])
            plausible_stance = method == "motion_stance" and valid.any() and np.percentile(conflict[valid],90)<45.
            calibrated = complete | plausible_stance
            observed,usable,evidence = foot_front_evidence(source,target,clip,side)
            heel,toe = (target.ids[k+"_"+side] for k in ("Heel","Toe"))
            edge = unit(world[:,toe,:3,3]-world[:,heel,:3,3])
            in_ankle = (world[:,c,:3,:3].transpose(0,2,1)@edge[...,None])[...,0]
            proposed = (result@in_ankle[...,None])[...,0]
            suspect = usable & chain_valid & (np.sum(proposed*observed,axis=1)<.15)
            signed = usable & chain_valid & (suspect | (evidence=="heel_to_forefoot"))
            if signed.any():
                ray = np.where(signed[:,None],observed,ray if ray is not None else 0.)
                rest_ray = np.where(signed[:,None],in_ankle@axes,rest_ray if rest_ray is not None else [0.,0.,1.])
                ray_valid |= signed
                calibrated &= ~suspect
                complete &= ~suspect
            audit["terminal_"+end+"_heel_toe_conflict"]=suspect
        points = clip.positions[:,s] @ (target.basis @ source.basis.T).T
        result,bounds=anatomical_terminal(end,default,result,axes,valid,chain_valid,ray,ray_valid,rest_ray,
                                           complete,calibrated,points,clip.time,cuts,beats,gaussian)
        local[chain_valid,c]=world[chain_valid,b,:3,:3].transpose(0,2,1)@result[chain_valid]
        observations[end]=result
        defaults[end]=bounds["trend_used"]
        raw=terminals.get(end,default)
        relative_angle=np.degrees(np.arccos(np.clip((np.trace(default.transpose(0,2,1)@raw,axis1=1,axis2=2)-1)*.5,-1.,1.)))
        solved_offset=angle((result@axes)[:,:,1],(default@axes)[:,:,1])
        large=valid&~corrected&(solved_offset>policy["jump_deg"])
        ranges=[]
        for start,stop in plant_windows(large):
            boundaries=[int(start),*[int(i) for i in cuts if start<i<stop],int(stop)]
            ranges.extend([[a,b] for a,b in zip(boundaries,boundaries[1:])])
        key="terminal_"+end+"_"
        limits = bounds.pop("limits_deg")
        audit.update({key+k:v for k,v in bounds.items()})
        audit.update({key+"reference_xyzw":quaternions(default),key+"input_valid":valid,
                      key+"source_target_xyzw":quaternions(raw),key+"corrected":corrected,
                      key+"plane_offset_deg":np.where(valid,relative_angle,np.nan)})
        stats[end]={"independent_rotation":has_input,"measured_frames":int(valid.sum()),"plane_default_frames":int((chain_valid&~valid).sum()),
                    "corrected_frames":np.flatnonzero(corrected).tolist(),"retained_large_offset_ranges":ranges,
                    "pitch_yaw_roll_limits_deg":limits.tolist(),"toe_ray_frames":int(bounds["toe_ray_used"].sum()),
                    "roll_observed_frames":int(bounds["roll_observed"].sum())}
    return target.fk(local,offsets),observations,stats,defaults,audit


def finish_swing_feet(spec,rig,world,soles,defaults,contact,clock,cuts,terminal_arrays,terminals):
    """Update the neutral ankle after pelvis/leg refits, preserving the planted sole."""
    local,offsets=rig.localize(world[...,:3,:3],world[...,:3,3])
    weights={}
    for side,(ankle,nodes) in soles.items():
        slot="Foot_"+side
        if slot not in defaults or not defaults[slot].any():
            continue
        ids=[rig.ids[s] for s in CHAINS["leg_"+side]]
        mount=rig.parents[ids[0]]
        carrier=world[:,mount,:3,:3]@rig.bind[mount,:3,:3].T
        desired=limb_plane_rest(rig.rest[ids],world[...,:3,3][:,ids],carrier,cuts,clock=clock)@rig.bind[ankle,:3,:3]
        prior = matrices(terminal_arrays["terminal_"+slot+"_reference_xyzw"])
        desired = desired @ prior.transpose(0,2,1) @ terminals[slot]
        sole_locked=contact[:,"LR".index(side)]
        weight=defaults[slot].astype(float)
        for start,stop in plant_windows(sole_locked):
            weight=np.minimum(weight,1.-stance_envelope(clock,start,stop,cuts))
        current=world[:,ankle,:3,:3]
        base,goal=quaternions(current),quaternions(desired)
        floor=np.minimum(sole_height(spec,rig,world,side,ankle,nodes),spec["reference"]["ground_y_m"])
        for _ in range(9):
            rotations=matrices([q_slerp(a,b,t) for a,b,t in zip(base,goal,weight)])
            low=sole_height(spec,rig,world,side,ankle,nodes,rotations)<floor-1.e-6
            if not low.any():
                break
            weight[low]*=.5
        rotations[low]=current[low]
        weight[low]=0.
        local[:,ankle]=world[:,ids[1],:3,:3].transpose(0,2,1)@rotations
        weights["swing_plane_weight_"+slot]=weight
    return rig.fk(local,offsets),weights


def solve_v2(source, target, clip, controls, *, orientation_policy=DEFAULT_POLICY, spec=None, manual_spine_reference=False):
    common = match_joints(source,target)
    scale = track_scale(source,target,common)
    frame = target.basis @ source.basis.T
    source_hips = clip.positions[:,common["Hips"][0]] @ frame.T * scale
    step = np.linalg.norm(np.diff(source_hips,axis=0),axis=1)
    neighbor = np.maximum(np.r_[0.,step[:-1]],np.r_[step[1:],0.])
    cuts = np.flatnonzero((step>.22)&(step>3.*neighbor))+1
    terminals, palms = {}, {}
    plane_policy=(spec or {}).get("terminal_plane_policy")
    if orientation_policy is not None:
        for j,slot in enumerate(FOOT_SLOTS):
            if slot in common:
                terminals[slot] = target.basis @ matrices(controls["foot_orientation_xyzw"][:,j]) @ target.foot_frames[slot].T
        palm_evidence = getattr(source,"palm_evidence",None)
        for slot,axes in getattr(target,"palm_frames",{}).items():
            if slot not in common:
                continue
            evidence = anatomical_palm(source,slot) if palm_evidence is None else palm_evidence.get(slot)
            if evidence is not None:
                calibration, knuckles = evidence
                s,t = common[slot]
                measured = matrices(clip.rotations[:,s]) @ calibration
                palms[slot] = (t,axes,source.basis.T @ measured,knuckles)
                terminals[slot] = frame @ measured @ axes.T
        if not plane_policy:
            for slot,rotations in terminals.items():
                terminals[slot] = remove_isolated_turns(rotations,clip.time,cuts,orientation_policy["terminal_jump_deg"])
    spine, spine_samples, spine_report = spine_intent.prepare(source,target,clip,common,manual_reference=manual_spine_reference)
    fk, source_pos, support = fk_baseline(source,target,clip,controls,common,scale,terminals=terminals,spine=spine)
    ankles = ankle_evidence(source,clip,source_pos,cuts) if spec is not None else {}
    soles,floor,floor_nodes,windows,ground,source_heights = support_goals(source,target,clip,controls,common,source_pos,fk,cuts,ankles)
    beats = np.zeros(len(fk),bool)
    beats[cuts] = beats[cuts-1] = True
    for _,first,stop,_,_,_ in windows:
        beats[[first,stop-1]] = True
    pelvis = target.ids["Hips"]
    height = fk[:,pelvis,1,3]
    beat = 3
    for i in range(beat,len(fk)-beat):
        section = height[i-beat:i+beat+1]
        if np.ptp(section)>.009 and (height[i] == section.min() or height[i] == section.max()):
            beats[i] = True
    phase = kneeling_phase(source,clip,cuts)
    clean_clip, body_tracks = filter_take(source,clip,common,scale,beats,cuts,phase)
    clean_spine, _, _ = spine_intent.prepare(source,target,clean_clip,common,manual_reference=manual_spine_reference)
    quiet = body_tracks["body_track_quiet_hold"]
    clean_fk,clean_pos,_ = fk_baseline(source,target,clean_clip,controls,common,scale,terminals=terminals,spine=clean_spine,
                                       events=beats if quiet else None,cuts=cuts)
    pelvis_track = gaussian(fk[:,pelvis:pelvis+1,:3,3],clip.time,np.ones((len(fk),1),bool),beats,cuts,cap_m=.012)
    pelvis_track = phase_filter(pelvis_track,clip.time,phase,.035)
    clean_fk[..., :3,3] += pelvis_track-clean_fk[:,pelvis:pelvis+1,:3,3]
    chains = {}
    for label,chain in CHAINS.items():
        if all(s in common for s in chain):
            a,b = zip(*(common[s] for s in chain))
            if target.parents[b[1]] == b[0] and target.parents[b[2]] == b[1]:
                chains[label] = b,np.diff(source_pos[:,a],axis=1),np.linalg.norm(np.diff(target.rest[list(b)],axis=0),axis=1)
    ik = solve_ik(target,fk,chains,support,clip.time,soles,floor,windows,cuts)
    clean_chains = {key:(ids,np.diff(clean_pos[:,[common[s][0] for s in CHAINS[key]]],axis=1),lengths)
                    for key,(ids,_,lengths) in chains.items()}
    final = solve_ik(target,clean_fk,clean_chains,support,clip.time,soles,floor,windows,cuts,beats=beats,policy=orientation_policy,
                     prefiltered=not quiet)
    final, side_report, side_samples = side_curve.fit(source,target,clean_clip,final,common,support,spine_samples,spine_report)
    if phase.any():
        local, offsets = target.localize(final[..., :3,:3], final[..., :3,3])
        q = quaternions(local)
        # Filter only continuous supported channels in the target's local space.
        for mask in np.unique(support.T,axis=0):
            idx = np.flatnonzero((support.T==mask).all(axis=1))
            q[:,idx] = unit(phase_filter(q[:,idx],clip.time,phase*mask,.065))
        final = target.fk(matrices(q),offsets)
    terminal_stats = {}
    defaults = {}
    terminal_arrays = {}
    if plane_policy:
        final,terminals,terminal_stats,defaults,terminal_arrays=apply_plane_terminals(source,target,clean_clip,controls,final,chains,support,
                                                            terminals,palms,cuts,plane_policy,beats)
    final,neck_report,neck_samples=cervical.fit(source,target,clip,final,common,support,beats,cuts,gaussian,manual_spine_reference,spec)
    contact_geometry = {}
    contact_arrays = {}
    if spec is not None and soles:
        grounded,bridge = floor_support(source_heights,windows,ground,clip.time,cuts)
        leg_valid = np.zeros_like(grounded)
        for side in soles:
            indices = [target.ids[name] for name in CHAINS[f"leg_{side}"]]
            leg_valid[:,"LR".index(side)] = support[:,indices].all(axis=1)
        grounded &= leg_valid
        before,after,vertical = project_ground_height(spec,target,final,soles,grounded,leg_valid)
        settled = np.zeros(len(final))
        # Re-evaluate residuals once on the constrained result. This spreads
        # the support handoff across existing samples without moving planted feet.
        for _ in range(2):
            final,adjustment = settle_knees(target,final,clean_chains,clip.time,cuts,grounded,leg_valid,after)
            settled += adjustment
        ankle_fit = {}
        if ankles:
            origin = target.rest[pelvis]-source_pos[0,common["Hips"][0]]
            origin[1] = floor-ground
            ankle_fit = stabilize_ankles(spec,target,final,chains,soles,ankles,clip.time,cuts,beats,leg_valid,origin,terminals)
            after = ankle_fit["ankle_lock_sole_gap_lr_m"]
        if phase.any():
            final,shift = settle_supported_body(target,final,phase,clip.time,chains,leg_valid,clean_pos,common)
            ankle_fit["kneeling_root_filter_m"]=shift
            for side,(ankle,ids) in soles.items():
                after[:,"LR".index(side)]=sole_height(spec,target,final,side,ankle,ids)-spec["reference"]["ground_y_m"]
        if any(end.startswith("Foot") and missing.any() for end,missing in defaults.items()):
            final,weights=finish_swing_feet(spec,target,final,soles,defaults,
                grounded|ankle_fit.get("ankle_lock_requested_lr",False),clip.time,cuts,terminal_arrays,terminals)
            for side,(ankle,ids) in soles.items():
                after[:,"LR".index(side)]=sole_height(spec,target,final,side,ankle,ids)-spec["reference"]["ground_y_m"]
            ankle_fit.update(weights)
        for side in soles:
            ray,observed,_ = foot_front_evidence(source,target,clip,side)
            final = contact_fit.guard_foot_heading(target,final,side,ray,observed,leg_valid[:,"LR".index(side)])
        if phase.any() and all("leg_"+side in chains for side in "LR"):
            points = kneeling.observations(source,source_pos)
            fronts = [source_pos[:,toe]-source_pos[:,source.ids[slot]]
                      for slot in FOOT_SLOTS for toe in source.foot_toes.get(slot,[])[:1]]
            islands = kneeling.stationary_islands(points,clip.time,leg_valid,cuts,ground,fronts)
            final,kneel_fit = kneeling.reconstruct(target,final,points,clip.time,islands,
                                                   spec["reference"]["ground_y_m"],spec,support,cuts)
            ankle_fit.update(kneel_fit)
            influence = kneel_fit["kneeling_contact_weight"]
            if influence.any():
                # Standing sole events and kneeling surface events have different anchors.
                split_windows = []
                for side,first,stop,node,anchor,evidence in windows:
                    for a,b in kneeling.runs(influence[first:stop]==0.):
                        split_windows.append((side,first+a,first+b,node,anchor,evidence))
                windows = split_windows
                grounded[influence>0.] = False
                for first,stop in kneeling.runs(influence>=1.-1e-8):
                    for side in "LR":
                        for slot in ("Calf_","Foot_"):
                            node = target.ids[slot+side]
                            anchor = np.median(final[first:stop,node,:3,3],axis=0)
                            windows.append((side,first,stop,node,anchor,"stationary_bilateral_kneel"))
                for side,(ankle,ids) in soles.items():
                    after[:,"LR".index(side)] = sole_height(spec,target,final,side,ankle,ids)-spec["reference"]["ground_y_m"]
                    key = f"ankle_{side}_target_after_m"
                    if key in ankle_fit:
                        ankle_fit[f"ankle_{side}_before_kneeling_m"] = ankle_fit[key]
                        ankle_fit[key] = final[:,ankle,:3,3].copy()
                        ankle_fit.update({f"ankle_{side}_target_{k}":v for k,v in
                                          derivatives(ankle_fit[key],clip.time).items()})
                if "ankle_lock_requested_lr" in ankle_fit:
                    requested = ankle_fit["ankle_lock_requested_lr"] & (influence[:,None]==0.)
                    ankle_fit["ankle_lock_requested_lr"] = requested
                    ankle_fit["ankle_lock_achieved_lr"] &= requested
                    ankle_fit["ankle_lock_sole_gap_lr_m"] = after.copy()
        influence = ankle_fit.get("kneeling_contact_weight",np.zeros(len(final)))
        source_ankles = {s:source_pos[:,source.ids["Foot_"+s]] for s in soles}
        source_landmarks={}
        for s in soles:
            slot=next((p+"_"+s for p in ("Toe","Ball") if p+"_"+s in source.ids),"Foot_"+s)
            joint=source.ids[slot]
            observed=np.ones(len(clip.time),bool) if clip.valid_mask is None else clip.valid_mask[:,joint]
            source_landmarks[s]=(source_pos[:,joint],slot=="Foot_"+s,observed)
        windows = contact_fit.support_windows(final,target,soles,windows,source_heights,ground,source_ankles,
                                              clip.time,cuts,leg_valid,influence,source_landmarks)
        final,windows,stride=contact_fit.treadmill_support(final,source,source_pos,soles,windows,clip.time,cuts,leg_valid)
        ankle_fit.update(stride)
        observed={s:foot_front_evidence(source,target,clip,s)[1] for s in "LR"}
        final=contact_fit.planted_orientation(target,final,windows,clip.time,cuts,observed,leg_valid,influence)
        final,windows,correction = contact_fit.fit_floor(target,spec,final,chains,soles,windows,clip.time,cuts,
                                                         leg_valid,influence,refit_leg,extension_limit,support)
        ankle_fit.update(correction)
        for side,first,stop,_,_,method in windows:
            if method!="stationary_bilateral_kneel":
                grounded[first:stop,"LR".index(side)] = True
        for side,(ankle,ids) in soles.items():
            after[:,"LR".index(side)] = sole_height(spec,target,final,side,ankle,ids)-spec["reference"]["ground_y_m"]
            key=f"ankle_{side}_target_after_m"
            if key in ankle_fit:
                ankle_fit[key]=final[:,ankle,:3,3].copy()
                ankle_fit.update({f"ankle_{side}_target_{k}":v for k,v in derivatives(ankle_fit[key],clip.time).items()})
        if "ankle_lock_sole_gap_lr_m" in ankle_fit:
            ankle_fit["ankle_lock_sole_gap_lr_m"]=after.copy()
        active = grounded.any(axis=1)
        contact_geometry = {"evidence_frames":int(active.sum()),"bridge_frames":int((bridge&grounded).any(axis=1).sum()),
                            "double_support_frames":int(grounded.all(axis=1).sum()),
                            "max_abs_gap_before_m":float(np.max(np.abs(before.min(axis=1)[active]),initial=0.)),
                            "max_abs_gap_after_m":float(np.max(np.abs(after.min(axis=1)[active]),initial=0.)),
                            "max_supported_sole_gap_m":float(np.max(np.abs(after[grounded]),initial=0.)),
                            "max_penetration_m":float(np.max(-after.min(axis=1)[active],initial=0.)),
                            "max_abs_vertical_correction_m":float(np.max(np.abs(vertical),initial=0.))}
        contact_arrays = {"ground_contact_evidence_lr":grounded,"ground_contact_bridge_lr":bridge&grounded,
                          "sole_ground_gap_before_m":before.min(axis=1),"sole_ground_gap_after_m":after.min(axis=1),
                          "sole_ground_gap_before_lr_m":before,"sole_ground_gap_after_lr_m":after,
                          "ground_height_delta_m":vertical,"knee_settle_pelvis_y_m":settled,**ankle_fit}
        if "kneeling_surface_gap_after_lr_m" in ankle_fit:
            contact_geometry["stationary_kneel_frames"] = int((influence>=1.-1e-8).sum())
            contact_geometry["leg_and_foot_penetration_all_frames_m"] = float(np.maximum(
                -ankle_fit["kneeling_surface_gap_after_lr_m"].min(),0.))
        if "ankle_lock_requested_lr" in ankle_fit:
            contact_geometry["ankle_lock_requested_frames_lr"] = ankle_fit["ankle_lock_requested_lr"].sum(axis=0).tolist()
            contact_geometry["ankle_lock_achieved_frames_lr"] = ankle_fit["ankle_lock_achieved_lr"].sum(axis=0).tolist()
    contacts = sorted({n for _,_,_,n,_,_ in windows})
    goals = final[..., :3,3][:,contacts].copy()
    weights = np.zeros(goals.shape[:2])
    plants = np.zeros((len(final),2),bool)
    events = []
    for side,first,stop,node,anchor,evidence in windows:
        col = contacts.index(node)
        goals[first:stop,col] = anchor
        weights[first:stop,col] = 1.
        plants[first:stop,"LR".index(side)] = True
        events.append({"foot":side,"start":first,"end":stop-1,"joint":target.skeleton.names[node],"source":evidence})
    names, ids, points, valid, _ = landmarks(source,target,clip,controls,fk)
    mount = [max(target.parents[i],0) for i in ids]
    local_ref = (fk[:,mount,:3,:3].transpose(0,1,3,2) @
                 (points-fk[..., :3,3][:,mount])[...,None])[...,0]
    root_shift = final[:,target.root,:3,3]-fk[:,target.root,:3,3]
    curves = {"time_s":clip.time,"refined_inferred_stance":plants,"root_correction_m":root_shift,**contact_arrays}
    qa = {}
    foot_directions = {}
    for side in "LR":
        slot = "Foot_"+side
        if slot in common and all(k+"_"+side in target.ids for k in ("Heel","Toe")):
            record, arrays = check_heel_to_toe(target,final,side,foot_front_evidence(source,target,clip,side),
                                               support[:,target.ids[slot]])
            foot_directions[slot] = record
            terminal_arrays.update({"heel_to_toe_"+side+"_"+k:v for k,v in arrays.items()})
    spine_intent.assess(target,final,spine_samples,spine_report)
    samples = {"time_s":clip.time,"names":np.asarray(target.skeleton.names),"fk_world_m":fk,"ik_world_m":ik,**terminal_arrays,**spine_samples,
               **body_tracks,**side_samples,**neck_samples,"protected_beats":beats,"source_discontinuity_frames":cuts,"pelvis_filtered_m":pelvis_track[:,0]}
    for label,(indices,edges,_) in chains.items():
        final_points = final[..., :3,3][:,indices]
        flex = [angle(*np.moveaxis(e,1,0)) for e in
                (edges,*(np.diff(w[..., :3,3][:,indices],axis=1) for w in (fk,ik,final)))]
        for stage, curve in zip(("source","fk","ik","final"),flex):
            samples[f"{label}_{stage}_flexion_deg"] = curve
        samples.update({f"{label}_{k}":v for k,v in derivatives(final_points,clip.time).items()})
        qa[label] = {"ik_flexion_p95_error_deg":float(np.percentile(abs(flex[2]-flex[0]),95)),
                     "final_flexion_p95_error_deg":float(np.percentile(abs(flex[3]-flex[0]),95))}
        supported = support[:,list(indices)].all(axis=1)
        floor_deg = max(target.reference_planes[label]["flexion_deg"],float(np.degrees(FLEX_MIN)))
        qa[label].update(reference_flexion_floor_deg=floor_deg,
                         final_min_flexion_deg=float(flex[3][supported].min()) if supported.any() else None)
    plan = {"names":names,"ids":ids,"goals":points,"valid":valid,"seed":fk[...,:3,3],
            "attachment_tasks":(mount,mount,local_ref,valid,fk[...,:3,:3]),
            "posture_triplets":interpret(source,target,controls),"contacts":contacts,"contact_goals":goals,
            "contact_weights":weights,"windows":events,"physics_ids":floor_nodes,"iterations":np.ones(len(final),int),
            "torso_capsule_radius_m":None,"floor_alignment_m":0.,"floor_projection_m":root_shift[:,1],
            "source_reference_mode":RECIPE,"raw_pose_links":raw_pose_links(source,target,clip),
            "leg_curves":curves,"leg_intent":{"recipe":RECIPE,"legs":{k:v for k,v in qa.items() if k.startswith("leg")},
                                             "ground_contact":contact_geometry,
                                             "contact_frames_lr":plants.sum(axis=0).tolist()},
            "stages":samples,"palms":palms,"fk_intent":{"matched":{s:source.slots[s] for s in common},
                "orientation_policy":orientation_policy, "terminal_plane_evidence":terminal_stats, "spine_chain":spine_report,
                "side_curve":side_report, "cervical_pose":neck_report,
                "heel_to_toe":foot_directions,
                "palm_evidence":{s:list(value[-1]) for s,value in palms.items()},
                "held": [n for i,n in enumerate(target.skeleton.names) if not support[:,i].any()],
                "source_excluded_slots": sorted(source.ids.keys()-common.keys()),
                "source_proxy_floor_target_units_m":ground,"source_discontinuity_frames":cuts.tolist(),
                "protected_frames":int(beats.sum()),"limb_flexion":qa,"length_scale":scale}}
    return (final,plan), {"valid_mask":support}
