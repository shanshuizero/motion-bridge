"""Stationary bilateral kneeling contacts on the source sample clock."""
import numpy as np

from fbxpipe.solver import angle, derivatives, matrices, quaternions, swing, unit
from rig_v2.cli import ellipsoid_points
from umf.core import q_slerp


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2].tolist(), edges[1::2].tolist())


def observations(rig, positions):
    return np.stack([positions[:, [rig.ids[name+"_"+side] for name in ("Thigh","Calf","Foot")]]
                     for side in "LR"], axis=1)


def stationary_islands(points, clock, valid, cuts, floor, fronts=()):
    """Reject travelling knees, airborne folds and deliberate foot pivots."""
    islands = []
    for part in np.split(np.arange(len(clock)), cuts):
        if len(part)<5:
            continue
        p = points[part]
        femur, shin = p[:,:,1]-p[:,:,0], p[:,:,2]-p[:,:,1]
        length = np.linalg.norm(shin,axis=-1)
        eligible = valid[part].all(axis=1) & ((angle(femur,shin)>67.) &
            (abs(shin[...,1])<.46*length) & (p[:,:,1,1]<floor+.48*length) &
            (p[:,:,2,1]<floor+.43*length) & (length>1e-6)).all(axis=1)
        base = p[:,:,1:,:][:,:,:,[0,2]]
        for a,b in runs(eligible):
            t = clock[part[a:b]]
            # Compare robust positions on either side of each sample. A moving
            # gait can have very low instantaneous speed at a turning point.
            stable = np.ones(len(t),bool)
            foot_print = base[a:b]
            for i,sec in enumerate(t):
                left,mid,right = np.searchsorted(t,[sec-.22,sec,sec+.22])
                before = np.median(foot_print[left:i+1],axis=0)
                after = np.median(foot_print[mid:max(right,i+1)],axis=0)
                stable[i] = np.all(np.linalg.norm(after-before,axis=-1)<.24*length[a+i,:,None])
            # A short speed spike inside a compact footprint is noise evidence.
            # Bridge it only within an uninterrupted valid, low, folded pose.
            for lo,hi in runs(~stable):
                if 0<lo and hi<len(t) and t[hi]-t[lo]<=.10:
                    stable[lo:hi] = True
            for lo,hi in runs(stable):
                ids = part[a+lo:a+hi]
                if clock[ids[-1]]-clock[ids[0]] < .38:
                    continue
                footprint = base[a+lo:a+hi]
                span = np.linalg.norm(footprint-np.median(footprint,axis=0),axis=-1)
                if np.any(np.quantile(span,.95,axis=0)>.26*np.median(length[a+lo:a+hi],axis=0)[:,None]):
                    continue
                if any(np.percentile(angle(v[ids],np.median(v[ids],axis=0)),90)>25. for v in fronts):
                    continue
                weight = np.ones(len(ids))
                if lo+a>0:
                    weight = np.minimum(weight,(clock[ids]-clock[ids[0]])/.18)
                if a+hi<len(part):
                    weight = np.minimum(weight,(clock[ids[-1]]-clock[ids])/.18)
                weight = np.clip(weight,0.,1.)
                islands.append((ids,weight*weight*(3.-2.*weight)))
    return islands


def smooth_thigh_directions(p, clock):
    """Zero-phase Gaussian local quadratic fit with acceleration/jerk gating."""
    raw = p[:,:,0]-p[:,:,1]
    rates = derivatives(raw,clock)
    jerk = np.linalg.norm(rates["jerk_mps3"],axis=-1)
    acc = np.linalg.norm(rates["acceleration_mps2"],axis=-1)
    size = np.median(np.linalg.norm(raw,axis=-1),axis=0)
    result = raw.copy()
    for i,t in enumerate(clock):
        lo,hi = np.searchsorted(clock,[t-.22,t+.22])
        if hi-lo<4:
            continue
        dt = (clock[lo:hi]-t)/.085
        basis = np.stack([np.ones_like(dt),dt,dt**2],axis=1)
        weight = np.exp(-.5*dt**2)
        fit = np.linalg.lstsq(basis*weight[:,None], raw[lo:hi].reshape(hi-lo,-1)*weight[:,None],rcond=None)[0][0]
        gain = np.clip(.085*jerk[i]/(size+acc[i]+1e-10),.85,1.)
        result[i] += gain[:,None]*(fit.reshape(2,3)-raw[i])
    return unit(result)


def hinge_frame(thigh, shin):
    axis = unit(thigh)
    normal = unit(np.cross(axis,shin))
    return np.stack((axis,np.cross(normal,axis),normal),axis=-1)


def proxy_points(shape):
    if "local_points_m" in shape:
        return np.asarray(shape["local_points_m"],dtype=float)
    return ellipsoid_points(shape["radii_m"])@np.asarray(shape["local_axes"]).T+shape["local_center_m"]

def surfaces(spec, rig, side):
    out = {}
    for part in ("thigh_surface","shin_surface","hindfoot","forefoot"):
        shape = spec.get("proxy_meshes",{}).get(part+"_"+side.lower())
        if shape:
            points = proxy_points(shape)
            out[rig.skeleton.index[shape["parent"]]] = points
    for slot in ("Calf","Foot","Ball","Heel","Toe"):
        j = rig.ids.get(slot+"_"+side)
        if j is not None:
            out[j] = np.vstack((out.get(j,np.empty((0,3))),np.zeros(3)))
    for j in rig.foot_toes.get("Foot_"+side,[]):
        if j not in out:
            out[j] = np.zeros((1,3))
    return out


def minimum_height(world, geometry):
    return np.minimum.reduce([(world[:,j,1,:3]@v.T+world[:,j,1,3:4]).min(axis=1) for j,v in geometry.items()])


def reconstruct(rig, world, source_points, clock, islands, ground, spec, supported, cuts=()):
    """Reconstruct a closed hip/knee linkage over rigid shin and foot anchors."""
    count = len(clock)
    weights = np.zeros(count)
    if not islands:
        return world, {"kneeling_contact_weight":weights}
    position = world[...,:3,3]
    rotation = world[...,:3,:3]
    local, offsets = rig.localize(rotation,position)
    legs = [[rig.ids[k+"_"+side] for k in ("Thigh","Calf","Foot")] for side in "LR"]
    # A Max Biped may mount both thighs on the first spine joint. Rotating
    # the semantic pelvis while restoring that spine leaves the hips behind.
    mounts = [rig.skeleton.chain(rig.skeleton.names[hip])[:-1] for hip,_,_ in legs]
    shared = [a for a,b in zip(*mounts) if a==b]
    if not shared:
        return world, {"kneeling_contact_weight":weights}
    carrier = rig.skeleton.index[shared[-1]]
    hip_branches = {rig.skeleton.index[n] for path in mounts for n in path[len(shared):]}
    geometry = [surfaces(spec,rig,side) for side in "LR"]
    for ids,weight in islands:
        if not np.any(weight>0):
            continue
        # The anchor sample represents the median sole orientation on this island.
        anchor_scores = np.zeros(len(ids))
        for hip,knee,ankle in legs:
            axes = rotation[ids,ankle]
            anchor_scores += np.linalg.norm(axes-np.median(axes,axis=0),axis=(1,2))
        anchor = ids[np.argmin(anchor_scores)]
        directions = smooth_thigh_directions(source_points[ids],clock[ids])
        knees, thigh_lengths, shin_rotations = [],[],[]
        for col,(hip,knee,ankle) in enumerate(legs):
            shin = position[anchor,ankle]-position[anchor,knee]
            forward = np.median(source_points[ids,col,2]-source_points[ids,col,1],axis=0)
            forward[1] = 0.
            forward = unit(forward)
            if np.linalg.norm(forward)<.5:
                break
            sole = {j:v for j,v in geometry[col].items() if j not in (hip,knee)}
            sole_depth = minimum_height(world[anchor:anchor+1],sole)[0]-position[anchor,ankle,1]
            lower,upper = -.46,.46
            for _ in range(20):
                slope = .5*(lower+upper)
                direction = np.sqrt(1.-slope**2)*forward
                direction[1] = slope
                twist = swing(shin,direction)@rotation[anchor,knee]
                shin_depth = (geometry[col][knee]@twist[1]).min()
                if slope*np.linalg.norm(shin)+sole_depth>shin_depth:
                    upper = slope
                else:
                    lower = slope
            target_knee = np.median(position[ids,knee],axis=0)
            target_knee[1] = ground-min(shin_depth,slope*np.linalg.norm(shin)+sole_depth)
            knees.append(target_knee)
            shin_rotations.append(twist)
            thigh_lengths.append(np.linalg.norm(position[ids,hip]-position[ids,knee],axis=1))
        if len(knees)!=2:
            continue
        # Starting at the source thigh directions, project the two femurs and
        # the target's rigid hip width. Both knees stay on their own anchors.
        knees = np.array(knees)
        lengths = np.stack(thigh_lengths,axis=1)
        hips = knees+directions*lengths[...,None]
        h0,h1 = legs[0][0],legs[1][0]
        old_axis = position[ids,h1]-position[ids,h0]
        width = np.linalg.norm(old_axis,axis=-1)
        for _ in range(45):
            axis = hips[:,1]-hips[:,0]
            delta = .5*(axis-unit(axis)*width[:,None])
            hips[:,0] += delta
            hips[:,1] -= delta
            hips = knees+unit(hips-knees)*lengths[...,None]
            if np.max(abs(np.linalg.norm(hips[:,1]-hips[:,0],axis=-1)-width))<1e-8:
                break
        if np.max(abs(np.linalg.norm(hips[:,1]-hips[:,0],axis=-1)-width)/np.maximum(width,1e-9))>.002:
            continue
        legal = True
        for col,(_,knee,ankle) in enumerate(legs):
            axis = rotation[anchor,knee].T@(position[anchor,ankle]-position[anchor,knee])
            flex = angle(knees[col]-hips[:,col],shin_rotations[col]@axis)
            ref = getattr(rig,"reference_planes",{}).get("leg_"+"LR"[col],{})
            legal &= bool(np.all((flex>=ref.get("flexion_deg",0.)) & (flex<=168.)))
        if not legal:
            continue
        turns = np.array([swing(a,b) for a,b in zip(old_axis,hips[:,1]-hips[:,0])])
        center = position[ids,carrier]
        new_center = hips.mean(axis=1)-(turns@((position[ids,h0]+position[ids,h1])*.5-center)[...,None])[...,0]
        desired = {carrier:turns@rotation[ids,carrier]}
        for col,(hip,knee,ankle) in enumerate(legs):
            # During sustained support, reconstruct thigh twist from the whole
            # hinge plane. Frame-by-frame source roll contains capture noise.
            old_shin = position[anchor,ankle]-position[anchor,knee]
            fixed_shin = shin_rotations[col]@rotation[anchor,knee].T@old_shin
            reference = hinge_frame(position[anchor,knee]-position[anchor,hip],old_shin)
            plane = hinge_frame(knees[col]-hips[:,col],fixed_shin)
            desired[hip] = plane@reference.T@rotation[anchor,hip]
            degenerate=(np.linalg.det(plane)<.99)|(np.linalg.det(reference)<.99)
            if degenerate.any():
                neutral=position[anchor,knee]-position[anchor,hip]
                desired[hip][degenerate]=np.stack([swing(neutral,d)@rotation[anchor,hip]
                                                   for d in (knees[col]-hips[:,col])[degenerate]])
            desired[knee] = np.broadcast_to(shin_rotations[col],(len(ids),3,3))
            desired[ankle] = np.broadcast_to(rotation[anchor,ankle],(len(ids),3,3))
            ball = rig.ids.get("Ball_"+"LR"[col])
            if ball is not None and supported[ids,ball].all() and rig.parents[ball]==ankle:
                desired[ball] = np.broadcast_to(rotation[anchor,ball],(len(ids),3,3))
        current = {}
        for j in rig.skeleton._order:
            parent = rig.parents[j]
            if j in desired:
                qa,qb = quaternions(rotation[ids,j]),quaternions(desired[j])
                current[j] = matrices([q_slerp(a,b,t) for a,b,t in zip(qa,qb,weight)])
            elif parent==carrier and j not in hip_branches and supported[ids,j].all():
                current[j] = rotation[ids,j]
            else:
                current[j] = current[parent]@local[ids,j] if parent>=0 else local[ids,j]
                continue
            local[ids,j] = current[parent].transpose(0,2,1)@current[j] if parent>=0 else current[j]
        offsets[ids,rig.root] += (new_center-center)*weight[:,None]
        weights[ids] = weight
    if not weights.any():
        return world, {"kneeling_contact_weight":weights}
    result = rig.fk(local,offsets)
    before = np.stack([minimum_height(world,g)-ground for g in geometry],axis=1)
    gaps = np.stack([minimum_height(result,g)-ground for g in geometry],axis=1)
    # Unilateral collision also covers landing/release. Never pull airborne limbs down.
    lift = np.zeros(count)
    continuous = np.zeros(max(0,count-1),bool)
    valid = supported[:,np.asarray(legs).ravel()].all(axis=1)
    for part in np.split(np.arange(count),cuts):
        for first,stop in runs(valid[part]):
            frames = part[first:stop]
            if weights[frames].any():
                lift[frames] = np.maximum(-gaps[frames].min(axis=1),0.)
                continuous[frames[:-1]] = True
    # FK has curved paths between baked samples. Clear landing arcs at
    # quarter frames without lifting an established support anchor.
    free = weights < 1.-1e-8
    pairs = np.flatnonzero(continuous & (free[:-1] | free[1:]))
    extra = np.zeros(count)
    if len(pairs):
        q = quaternions(local)
        for t in (.25,.5,.75):
            sample = rig.fk(matrices(unit(q[pairs]*(1.-t)+q[pairs+1]*t)),
                            offsets[pairs]*(1.-t)+offsets[pairs+1]*t)
            low = np.minimum.reduce([minimum_height(sample,g) for g in geometry])
            low += (1.-t)*lift[pairs]+t*lift[pairs+1]-ground
            movable = (1.-t)*free[pairs]+t*free[pairs+1]
            margin = np.where(low < -1e-8, (.00008-low)/movable, 0.)
            np.maximum.at(extra,pairs,margin*free[pairs])
            np.maximum.at(extra,pairs+1,margin*free[pairs+1])
        lift += extra
    result[...,1,3] += lift[:,None]
    return result, {"kneeling_contact_weight":weights, "kneeling_surface_gap_before_lr_m":before,
                    "kneeling_surface_gap_after_lr_m":gaps+lift[:,None], "kneeling_collision_lift_m":lift,
                    "kneeling_between_sample_lift_m":extra}
