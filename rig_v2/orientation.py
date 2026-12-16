"""Anatomical end-effector frames and continuous IK planes for the V2 solver."""
import re

import numpy as np

from fbxpipe.foot_orientation import plant_windows
from fbxpipe.solver import angle, matrices, perpendicular, quaternions, unit
from rig_v2.leg_intent import transported
from umf.core import q_slerp


def anatomical_palm(rig, slot):
    """Map the wrist to a frame with +X toward the fingers and +Y palm-down."""
    evidence = (rig.terminal_reference or {}).get(slot)
    if evidence:
        return np.asarray(evidence["local_axes"]),tuple(evidence["nodes"])
    hand = rig.ids.get(slot)
    if hand is None:
        return None
    root = rig.skeleton.names[hand]
    roots = {}
    for digit,semantic in (("index","Index1"),("middle","Middle1"),("ring","Ring1"),("little","Pinky1")):
        j = rig.ids.get(semantic+"_"+slot[-1])
        if j is not None and root in rig.skeleton.chain(rig.skeleton.names[j])[:-1]:
            roots[digit] = j
    for i in rig.skeleton._order:
        name = rig.skeleton.names[i]
        if root not in rig.skeleton.chain(name)[:-1]:
            continue
        leaf = name.rsplit(":", 1)[-1].lower().replace("fbxasc032", " ")
        match = re.search(r"(index|middle|ring|pinky|pinkie|little|finger[1-4])(?![a-z])", leaf)
        if not match or re.search(r"(twist|end|tip|nub|helper)(?:[^a-z]|$)", leaf):
            continue
        symbol = match.group()
        digit = {"finger1":"index","finger2":"middle","finger3":"ring","finger4":"little",
                 "pinky":"little","pinkie":"little"}.get(symbol,symbol)
        roots.setdefault(digit,i)
    if not {"index","little"} <= roots.keys():
        return None
    knuckles = rig.rest[list(roots.values())]-rig.rest[hand]
    forward = unit(knuckles.mean(axis=0))
    across = perpendicular(rig.rest[roots["index"]]-rig.rest[roots["little"]],forward)
    width = np.linalg.norm(across)
    length = np.linalg.norm(knuckles.mean(axis=0))
    if length<1e-6 or not .13*length < width < 1.8*length:
        return None
    normal = unit(np.cross(forward,across))*(1. if slot.endswith("_L") else -1.)
    frame = np.stack((forward,normal,np.cross(forward,normal)),axis=-1)
    return rig.bind[hand,:3,:3].T @ frame,tuple(rig.skeleton.names[i] for i in roots.values())


def continuous_poles(shape, chord, fallback, clock, use, cuts, *, knee, policy):
    """Transport the observed plane before projecting a changed endpoint."""
    source_chord = unit(shape.sum(axis=1))
    observed = perpendicular(shape[:,0],source_chord)
    strength = np.linalg.norm(observed,axis=-1)/np.maximum(np.linalg.norm(shape[:,0],axis=-1),1e-8)
    sign = np.linalg.norm(source_chord,axis=-1) > .5
    stable = transported(chord,source_chord,unit(observed))
    usable = sign & (np.linalg.norm(stable,axis=-1)>.5) & use
    low,high,limit = policy["leg" if knee else "arm"]
    confidence = np.where(usable,np.clip((strength-low)/(high-low),0.,1.),0.)
    # An unobservable bend must not seed the transported plane. Equivalent
    # FBX and float32 GLB samples can have opposite sub-millimeter bend signs.
    stable = np.where((confidence>0.)[:,None],stable,unit(fallback))
    discontinuous = np.zeros(len(clock),bool)
    discontinuous[cuts] = True
    for i in range(1,len(stable)):
        if confidence[i]>=1. or not use[i] or not use[i-1] or discontinuous[i] or np.dot(chord[i],chord[i-1])<-.8:
            continue
        carried = transported(chord[i],chord[i-1],stable[i-1])
        if np.linalg.norm(carried)<.5:
            continue
        tangent = np.cross(chord[i],carried)
        delta = np.arctan2(tangent @ stable[i],carried @ stable[i])
        bound = np.radians(limit*(clock[i]-clock[i-1]))
        drift = confidence[i]*np.clip(delta,-bound,bound)
        stable[i] = np.cos(drift)*carried+np.sin(drift)*tangent
    return stable


def remove_isolated_turns(rotations, clock, cuts, limit):
    """Correct a one-frame orientation reversal between two agreeing samples."""
    if len(clock)<3:
        return rotations
    q = quaternions(rotations)
    axes = rotations.transpose(0,2,1)
    turn = lambda a,b: np.degrees(np.arccos(np.clip((np.trace(axes[a]@rotations[b],axis1=-2,axis2=-1)-1.)/2.,-1.,1.)))
    spacing = np.diff(clock)
    move = turn(slice(None,-1),slice(1,None))
    agree = turn(slice(None,-2),slice(2,None))
    bad = (move[:-1]>limit)&(move[1:]>limit)&(agree<.42*np.minimum(move[:-1],move[1:]))
    regular = np.maximum(spacing[:-1],spacing[1:]) <= 1.5*np.minimum(spacing[:-1],spacing[1:])
    segments = np.searchsorted(cuts,np.arange(len(clock)),side="right")
    use = bad & regular & (segments[:-2]==segments[2:])
    for i in np.flatnonzero(use)+1:
        q[i] = q_slerp(q[i-1],q[i+1],spacing[i-1]/(spacing[i-1]+spacing[i]))
    return matrices(q) if use.any() else rotations


DEFAULT_POLICY = {"arm":(.018,.080,540.),"leg":(.022,.100,400.),"terminal_jump_deg":64.,"compatible_support":True}


def load_policy(path):
    """Load a fitted policy from a local numeric NPZ archive."""
    with np.load(path,allow_pickle=False) as data:
        pose = {k:tuple(float(v) for v in data[k]) for k in ("arm","leg")}
        pose["terminal_jump_deg"] = float(data["terminal_jump_deg"])
    for key in ("arm","leg"):
        low,high,rate = pose[key]
        if not (0. <= low < high < 1. and 0. < rate <= 1440.):
            raise ValueError(f"Invalid {key} pole continuity range: {path}")
    if not 0. < pose["terminal_jump_deg"] < 180.:
        raise ValueError(f"Invalid terminal jump threshold: {path}")
    return pose


def limb_plane_rest(rest, posed, proximal_rotation, cuts, *, clock=None):
    """Carry the authored wrist/ankle orientation in the solved bend plane."""
    def segments(points):
        return unit(points[...,1,:]-points[...,0,:]),unit(points[...,2,:]-points[...,1,:])
    r0,x0=segments(rest)
    n0=unit(np.cross(r0,x0))
    if np.linalg.norm(n0)<.5:
        raise ValueError("The standard requires a reference bend or explicit plane")
    a,x=segments(posed)
    normal=np.cross(a,x)
    bend=np.linalg.norm(normal,axis=1)
    reset=set(cuts)|{0}
    for i in range(len(x)):
        reference=proximal_rotation[i]
        prior=(transported(x[i],reference@x0,reference@n0) if i in reset else
               transported(x[i],x[i-1],normal[i-1]))
        base=unit(perpendicular(prior,x[i]))
        if np.linalg.norm(base)<.5:
            base=transported(x[i],reference@x0,reference@n0)
        measured=unit(normal[i])
        if measured@base<0:
            measured=-measured
        w=np.clip((bend[i]-.015)/.045,0,1)
        candidate=unit((1-w)*base+w*measured)
        if clock is not None and i not in reset:
            # Limit spin about the distal axis only. Its measured bend and
            # direction can still turn rapidly during an accent.
            tangent=np.cross(x[i],base)
            turn=np.arctan2(candidate@tangent,candidate@base)
            bound=np.radians(420.)*(clock[i]-clock[i-1])
            turn=np.clip(turn,-bound,bound)
            candidate=np.cos(turn)*base+np.sin(turn)*tangent
        normal[i]=candidate
    ref=np.stack((x0,n0,np.cross(x0,n0)),axis=-1)
    live=np.stack((x,normal,np.cross(x,normal)),axis=-1)
    return live@ref.T


def plane_observations(default, measured, valid, points, clock, cuts, jump_deg, horizon):
    """Repair short unsupported out-and-back excursions in the moving plane's coordinates."""
    out=default.copy()
    corrected=np.zeros(len(clock),bool)
    if measured is None or not valid.any():
        return out,corrected
    relative=quaternions(default.transpose(0,2,1)@measured)
    def gap(a,b):
        return np.degrees(2*np.arccos(np.clip(np.abs(np.sum(a*b,axis=-1)),0,1)))
    turn=gap(relative[1:],relative[:-1])
    # The source end's arc relative to its proximal joint supports genuine fast accents.
    arc=points[:,2]-points[:,0]
    reach=np.maximum(np.linalg.norm(np.diff(points,axis=1),axis=2).sum(axis=1),1e-8)
    arc_speed=np.linalg.norm(np.diff(arc,axis=0),axis=1)/(reach[1:]*np.diff(clock))
    context=np.minimum(35.,np.degrees(np.arctan(arc_speed*.06)))
    segment=np.searchsorted(cuts,np.arange(len(clock)),side="right")
    for i in np.flatnonzero(turn>jump_deg+context)+1:
        if corrected[i-1] or not (valid[i-1] and valid[i]) or segment[i-1]!=segment[i]:
            continue
        for j in range(i+1,len(clock)):
            if clock[j]-clock[i]>horizon or segment[j]!=segment[i] or not valid[j]:
                break
            if turn[j-1]<jump_deg or gap(relative[i-1],relative[j])>min(25.,turn[i-1]*.35):
                continue
            for k in range(i,j):
                relative[k]=q_slerp(relative[i-1],relative[j],(clock[k]-clock[i-1])/(clock[j]-clock[i-1]))
            corrected[i:j]=True
            break
    out[valid]=default[valid]@matrices(relative[valid])
    return out,corrected


def independent_rotation(clip, indices, rotations):
    """Static child markers alone do not establish separately posed wrist/ankle motion."""
    for i in indices:
        joint=clip.skeleton.joints[i]
        if joint.parent is None:
            continue
        p=clip.skeleton.index[joint.parent]
        valid=np.ones(len(clip.time),bool) if clip.valid_mask is None else (
            clip.valid_mask[:,i].astype(bool)&clip.valid_mask[:,p].astype(bool))
        local=rotations[valid,p].transpose(0,2,1)@rotations[valid,i]
        rest=matrices(np.asarray(joint.rest_q)[None])[0]
        cosine=(np.trace(local@rest.T,axis1=1,axis2=2)-1)*.5
        if np.count_nonzero(cosine<np.cos(np.deg2rad(.5)))>=min(2,len(clip.time)):
            return True
    return False


def foot_front_evidence(source, target, clip, side):
    """Directed heel to forefoot; an ankle to toe ray gives a partial observation."""
    count = len(clip.time)
    foot = source.ids.get("Foot_"+side)
    if foot is None:
        return np.zeros((count,3)), np.zeros(count,bool), "unobserved"
    name = source.skeleton.names[foot]
    fore = next((source.ids[s+"_"+side] for s in ("Toe","Ball") if s+"_"+side in source.ids),None)
    tips = [fore] if fore is not None else list(source.foot_toes.get("Foot_"+side,[]))
    tips = [j for j in tips if name in source.skeleton.chain(source.skeleton.names[j])[:-1]]
    if not tips:
        return np.zeros((count,3)), np.zeros(count,bool), "unobserved"
    heel = source.ids.get("Heel_"+side)
    explicit = heel is not None and name in source.skeleton.chain(source.skeleton.names[heel])[:-1]
    start = heel if explicit else foot
    edge = clip.positions[:,tips].mean(axis=1)-clip.positions[:,start]
    valid = np.linalg.norm(edge,axis=1)>1e-7
    if clip.valid_mask is not None:
        valid &= clip.valid_mask[:,[start,*tips]].all(axis=1)
    return unit(edge) @ (source.basis @ target.basis.T), valid, "heel_to_forefoot" if explicit else "ankle_to_forefoot"


def check_heel_to_toe(target, world, side, evidence, chain_valid):
    i,j,k = [target.ids[s+"_"+side] for s in ("Heel","Toe","Foot")]
    direction, valid, method = evidence
    axis = world[:,j,:3,3]-world[:,i,:3,3]
    rest = unit(target.rest[j]-target.rest[i])
    own = world[:,k,:3,:3] @ (target.bind[k,:3,:3].T @ rest)
    valid = valid & chain_valid
    measured = np.sum(unit(axis)*direction,axis=1)
    intrinsic = np.sum(unit(axis)*own,axis=1)
    bad = (chain_valid & ((np.linalg.norm(axis,axis=1)<1e-7) | (intrinsic<=0.))) | (valid & (measured<=0.))
    if bad.any():
        sample=int(np.flatnonzero(bad)[0])
        raise ValueError(f"Foot_{side}: heel-to-toe direction is reversed or indeterminate at sample {sample} ({method})")
    return ({"evidence":method,"observed_frames":int(valid.sum()),"reversed_frames":int(bad.sum()),
             "min_observed_dot":float(measured[valid].min()) if valid.any() else None},
            {"source_valid":valid,"observed_dot":measured,"ankle_frame_dot":intrinsic,
             "world_heel_to_toe_m":axis})


def anatomical_terminal(end, default, measured, axes, valid, chain_valid, ray, ray_valid, rest_ray,
                        full_frame, calibrated_heading, points, clock, cuts, beats, smooth):
    """Resolve direction, then observable roll, inside the moving distal limb plane."""
    foot = end.startswith("Foot")
    # Unified anatomical columns are transverse, normal, forward.
    axes = axes if foot else np.stack((-axes[:, 2], axes[:, 1], axes[:, 0]), axis=1)
    base = default @ axes
    measured = measured @ axes
    inv = base.transpose(0, 2, 1)
    relative = inv @ measured
    fwd = relative[:, :, 2]
    elev = lambda v: np.arctan2(v[..., 1], v[..., 2])
    lateral = lambda v: np.arcsin(np.clip(v[..., 0], -1., 1.))
    angles = np.column_stack((elev(fwd), lateral(fwd), np.zeros(len(clock))))
    # A single toe gives a ray, not the sole normal. Preserve a geometrically
    # credible stance pitch; recover conflicting and uncalibrated single rays in the IK plane.
    use_ray = ray_valid & ~(valid & calibrated_heading)
    if ray is not None:
        local_ray = (inv @ ray[..., None])[..., 0]
        observed_pitch = elev(local_ray)-elev(rest_ray)
        observed_yaw = lateral(local_ray)-lateral(rest_ray)
        angles[use_ray, :2] = np.column_stack((observed_pitch, observed_yaw))[use_ray]
    else:
        use_ray = np.zeros(len(clock), bool)
    inferred = ~(valid | use_ray)
    # Small anticipatory flexion from the distal trajectory; stationary
    # hands/feet retain the authored orientation in their current IK plane.
    tangent = np.zeros((len(clock), 3))
    segments = np.split(np.arange(len(clock)), cuts)
    for segment in segments:
        for first, stop in plant_windows(chain_valid[segment]):
            idx = segment[first:stop]
            if len(idx) > 1:
                tangent[idx] = np.gradient(points[idx, 2]-points[idx, 0], clock[idx], axis=0)
    length = np.linalg.norm(np.diff(points, axis=1), axis=2).sum(axis=1)
    distal = unit(points[:, 2]-points[:, 1])
    trend = np.sum(np.cross(distal, tangent)*base[:, :, 0], axis=1)/np.maximum(length, 1e-8)
    angles[inferred, 0] = np.clip(-.04*trend[inferred], -.14, .14)
    angles[inferred, 1] = 0.
    right = unit(perpendicular(np.broadcast_to([1., 0., 0.], fwd.shape), fwd))
    up = unit(np.cross(fwd, right))
    roll = np.arctan2(np.sum(relative[:, :, 0]*up, axis=1), np.sum(relative[:, :, 0]*right, axis=1))
    roll_valid = valid & full_frame & (np.linalg.norm(right, axis=1) > .5)
    angles[:, 2] = np.where(roll_valid, roll, 0.)
    # Relaxed animation envelopes in the limb frame, including forearm roll
    # for palms. Positive pitch raises the toe. Units are degrees here.
    limits = np.array([[-88., 45.], [-38., 38.], [-43., 43.]] if foot else
                      [[-88., 90.], [-48., 48.], [-105., 105.]])
    bounds = np.radians(limits)
    angles = np.arctan2(np.sin(angles), np.cos(angles))
    original = angles.copy()
    for segment in segments:
        for first, stop in plant_windows(chain_valid[segment]):
            idx = segment[first:stop]
            v = np.unwrap(angles[idx], axis=0)
            # An unresolved half-turn in roll cannot identify a twist sign.
            # Recover the calibrated neutral instead of alternating between the limits.
            if not foot:
                confidence = np.clip((180.-np.abs(np.degrees(angles[idx, 2])))/35., 0., 1.)
                v[:, 2] *= confidence
            v = np.clip(v, bounds[:, 0], bounds[:, 1])
            v = smooth(v[:, None], clock[idx], np.ones((len(idx), 1), bool), beats[idx], [],
                       cap_m=.18, sigma_s=.060, protect_peaks=False)[:, 0]
            for k in range(1, len(idx)):
                limit = np.radians(540.)*(clock[idx[k]]-clock[idx[k-1]])
                v[k] = v[k-1]+np.clip(v[k]-v[k-1], -limit, limit)
            angles[idx] = v
    pitch, yaw, twist = angles.T
    forward = np.column_stack((np.sin(yaw), np.sin(pitch)*np.cos(yaw), np.cos(pitch)*np.cos(yaw)))
    right = unit(perpendicular(np.broadcast_to([1., 0., 0.], forward.shape), forward))
    normal = np.cross(forward, right)
    right = right*np.cos(twist[:, None])+normal*np.sin(twist[:, None])
    result = base @ np.stack((right, np.cross(forward, right), forward), axis=-1) @ axes.T
    return result, {"anatomical_input_deg": np.degrees(original), "anatomical_solved_deg": np.degrees(angles),
                    "toe_ray_used": use_ray, "roll_observed": roll_valid, "trend_used": inferred & chain_valid,
                    "limits_deg": limits}
