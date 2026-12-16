"""Retarget lower-body intent in the pelvis frame, with a target knee hinge."""
from __future__ import annotations

import numpy as np

from fbxpipe.alignment import CHAINS, two_bone_ik
from fbxpipe.foot_orientation import plant_windows
from fbxpipe.solver import angle, matrices, perpendicular, relative_pelvis_displacement, swing, unit


RECIPE = "v2-ground-anchored-leg-intent-v2"
POLE_YAW = np.radians(35.)
POLE_RATE = np.radians(235.)
FLEX_MIN, FLEX_MAX = np.radians([3., 150.])
CHORD_SWING = np.radians(90.)
CONTACT_DIRECTION = np.radians(10.)
STANCE_SPEED_BODY_LENGTHS_PER_S = .16
MAX_ROOT_PLANAR_CORRECTION_M = .18
DOWN = np.array([0., -1., 0.])
FORWARD = np.array([0., 0., 1.])


def transported(chord, reference, pole):
    """Transport a reference pole with the shortest rotation to the current chord."""
    dot = np.sum(chord * reference, axis=-1)
    shift = (np.sum(chord * pole, axis=-1) / np.maximum(1. + dot, 1e-7))[..., None]
    out = pole - shift * (reference + chord)
    return unit(np.where((dot > -.999999)[..., None], out, perpendicular(pole, chord)))


def cone(direction, reference, limit):
    tangent = perpendicular(direction, reference)
    dot = np.sum(direction * reference, axis=-1)
    clamped = np.cos(limit)*reference + np.sin(limit)*unit(tangent)
    clamped = np.where((np.linalg.norm(tangent, axis=-1) > 1e-8)[..., None], clamped, reference)
    return np.where((dot >= np.cos(limit))[..., None], direction, clamped)


def smooth(values):
    """Zero-phase local smoothing of a correction signal."""
    padded = np.pad(values, (2, 2), mode="edge")
    return sum(w*padded[k:k+len(values)] for k,w in enumerate((.0625,.25,.375,.25,.0625)))


def limit_rate(values, clock, rate):
    forward, backward = values.copy(), values.copy()
    for i, dt in enumerate(np.diff(clock), 1):
        delta = rate*dt
        forward[i] = np.clip(forward[i],forward[i-1]-delta,forward[i-1]+delta)
    for i in range(len(values)-2,-1,-1):
        delta = rate*(clock[i+1]-clock[i])
        backward[i] = np.clip(backward[i],backward[i+1]-delta,backward[i+1]+delta)
    return (forward+backward)*.5


def distance_for_flex(lengths, radians):
    a,b = lengths
    return np.sqrt(np.maximum(a*a+b*b+2.*a*b*np.cos(radians),0))


def pelvis_axes(rig, world_axes):
    hips = rig.ids["Hips"]
    return world_axes @ rig.bind[hips,:3,:3].T @ rig.basis


def bend_measure(points, frame, reference, ref_pole):
    local = (points-points[:,:1]) @ frame
    ab, bc = local[:,1], local[:,2]-local[:,1]
    chord = unit(local[:,2])
    chord = np.where((np.linalg.norm(chord,axis=1)>.5)[:,None],chord,reference)
    pole = unit(perpendicular(ab,chord))
    forward = transported(chord,reference,ref_pole)
    tangent = np.cross(chord,forward)
    yaw = np.arctan2(np.sum(tangent*pole,axis=-1),np.sum(forward*pole,axis=-1))
    flex = np.radians(angle(ab,bc))
    return chord, pole, yaw, flex


def segment_basis(direction, plane_normal):
    x = unit(direction)
    z = unit(perpendicular(plane_normal,x))
    return np.stack((x,np.cross(z,x),z),axis=-1)


class LegIntent:
    """Reuse one bounded bend signal across initialization, stance and final FK."""
    def __init__(self, source, target, clip, controls):
        self.rig, self.clock, self.legs = target, clip.time, {}
        self.request_error = {}
        self.root_correction = np.zeros((len(clip.time),3))
        self.plants = controls["foot_inferred_plant"].astype(bool).copy()
        self.raw_plant_samples = self.plants.sum(axis=0).tolist()
        axes = pelvis_axes(source, matrices(clip.rotations[:,source.ids["Hips"]]))
        observed = controls.get("clean_limb_points_m",controls["limb_points_m"])
        measured = observed @ source.basis.T
        _, self.root_scale = relative_pelvis_displacement(target,controls)
        source_origin = (clip.positions[0,source.ids["Hips"]]-source.rest[source.anchor]) @ source.basis
        target_origin = target.rest[target.ids["Hips"]]
        for k,(label,chain) in enumerate(CHAINS.items()):
            if not label.startswith("leg") or not all(s in source.ids and s in target.ids for s in chain):
                continue
            ids = tuple(target.ids[s] for s in chain)
            use = controls["limb_valid"][:,k].astype(bool)
            if not use.any():
                continue
            rest = target.rest[list(ids)]
            neutral = unit(rest[2]-rest[0])
            reference = neutral @ target.basis
            ref_pole = unit(perpendicular(FORWARD,reference))
            if np.linalg.norm(ref_pole)<.5:
                ref_pole = unit(perpendicular([1.,0.,0.],reference))
            ref_normal = target.basis @ np.cross(reference,ref_pole)
            edge = np.diff(rest,axis=0)
            c0 = controls["relative_reference_limb_points_m"][k]
            source_lengths = np.linalg.norm(np.diff(c0,axis=0),axis=1)
            source_length = float(source_lengths.sum())
            lengths = np.linalg.norm(edge,axis=1)
            if min(source_lengths.min(),lengths.min()) <= 1e-8:
                continue
            side = "LR".index(label[-1])
            if self.plants[:,side].any() and len(self.clock)>2 and source_length>1e-8:
                track = measured[:,k,2][:,[0,2]]
                speed = np.linalg.norm(np.gradient(track,self.clock,axis=0),axis=1)/source_length
                stable = self.plants[:,side] & (smooth(speed) <= STANCE_SPEED_BODY_LENGTHS_PER_S)
                for first, stop in plant_windows(stable):
                    if stop-first<3 or self.clock[stop-1]-self.clock[first]<.055:
                        stable[first:stop] = False
                self.plants[:,side] = stable
            source_ref = unit(c0[-1]-c0[0])
            # A posed or degenerate source rest cannot define an upright neutral.
            source_ref = source_ref if source_ref @ DOWN > .6 else DOWN
            source_pole = unit(perpendicular(FORWARD,source_ref))
            source_chord, _, raw_yaw, raw_flex = bend_measure(measured[:,k],axes,source_ref,source_pole)
            reliability = np.clip((raw_flex-np.radians(5.))/np.radians(14.),0.,1.)*use
            trusted = (reliability>.65)&(np.abs(raw_yaw)<np.radians(75.))
            bias = float(np.median(raw_yaw[trusted])) if trusted.any() else 0.
            centered = (raw_yaw-bias+np.pi)%(2*np.pi)-np.pi
            yaw = limit_rate(smooth(np.clip(centered,-POLE_YAW,POLE_YAW)*reliability),self.clock,POLE_RATE)
            source_rest_flex = np.radians(angle(c0[1]-c0[0],c0[2]-c0[1]))
            source_straight = np.clip(source_rest_flex,np.radians(1.),np.radians(12.))
            target_straight = np.clip(np.radians(angle(*edge)),FLEX_MIN,np.radians(12.))
            shortfall = (distance_for_flex(source_lengths,source_straight)
                         - distance_for_flex(source_lengths,raw_flex))/source_length
            reach = distance_for_flex(lengths,target_straight)-shortfall*lengths.sum()
            reach = np.clip(reach,distance_for_flex(lengths,FLEX_MAX),distance_for_flex(lengths,FLEX_MIN))
            flex = np.arccos(np.clip((reach**2-np.sum(lengths**2))/(2.*np.prod(lengths)),-1.,1.))
            direction = cone(source_chord @ swing(source_ref,reference).T,reference,CHORD_SWING)
            src_rest_offset = (source.rest[source.ids[chain[-1]]]-source.rest[source.ids["Hips"]]) @ source.basis
            tgt_rest_offset = (rest[2]-target_origin) @ target.basis
            mount_offset = tgt_rest_offset-src_rest_offset*self.root_scale
            mount_offset[1] = 0.
            ankle_path = target_origin + (observed[:,k,2]-source_origin)*self.root_scale @ target.basis.T
            self.legs[k] = {"label":label,"ids":ids,"use":use,"yaw":yaw,"flex":flex,"direction":direction,
                            "source_flex":raw_flex,"source_yaw":raw_yaw,"source_reliability":reliability,
                            "source_yaw_bias":bias,"reference":reference,"ref_pole":ref_pole,
                            "lengths":lengths,"ankle_path":ankle_path,"mount_offset":mount_offset,
                            "source_default_lengths":source_lengths,"source_straight":source_straight,
                            "target_straight":target_straight,
                            "axis_offsets":[segment_basis(e,ref_normal).T @ target.bind[i,:3,:3]
                                            for e,i in zip(edge,ids)]}

    def anchor(self, side, window, node, seed, center):
        """Build a stationary sole point from scaled source travel and target rest offsets."""
        leg = next((v for v in self.legs.values() if v["label"][-1]=="LR"[side]),None)
        if leg is None:
            return center
        _,_,ankle = leg["ids"]
        world = seed[window]
        axes = pelvis_axes(self.rig,world[:,self.rig.ids["Hips"],:3,:3])
        mount_offset = (axes @ leg["mount_offset"][...,None])[...,0]
        sole_offset = world[:,node,:3,3]-world[:,ankle,:3,3]
        estimated = leg["ankle_path"][window] + mount_offset + sole_offset
        center[[0,2]] = np.median(estimated[:,[0,2]],axis=0)
        return center

    def points(self, leg, start, frame, direction, dist):
        base = transported(direction,leg["reference"],leg["ref_pole"])
        yaw = leg["yaw"][:,None]
        local_pole = np.cos(yaw)*base + np.sin(yaw)*np.cross(direction,base)
        chord, pole = (
            (frame @ direction[...,None])[...,0], (frame @ local_pole[...,None])[...,0])
        knee, foot = two_bone_ik(start,start+chord*dist[:,None],leg["lengths"],pole)
        return knee,foot,np.cross(chord,pole)

    def goals(self, rig, world, controls, k, chain):
        if k not in self.legs:
            return None
        leg = self.legs[k]
        frame = pelvis_axes(rig,world[:,rig.ids["Hips"],:3,:3])
        knee, foot, _ = self.points(leg,world[:,leg["ids"][0],:3,3],frame,leg["direction"],
                                    distance_for_flex(leg["lengths"],leg["flex"]))
        return knee, foot

    def project(self, world, contacts=None):
        """Fit stance first, solving one root height shared by both fixed-length legs."""
        rig = self.rig
        location = world[..., :3,3]
        local, offsets = rig.localize(world[..., :3,:3],location)
        frame = pelvis_axes(rig,world[:,rig.ids["Hips"],:3,:3])
        requests = {}
        for key,leg in self.legs.items():
            _,_,a = leg["ids"]
            if contacts and leg["ids"] in contacts:
                goal, _, blend, available, floor_y = contacts[leg["ids"]]
                blend = blend*available
            else:
                goal = location[:,a]
                blend = np.zeros(len(world))
                floor_y = np.full(len(world), -np.inf)
            hard = (blend>=1.-1e-8) & leg["use"]
            band = np.radians(2.5+6.*blend)
            low = distance_for_flex(leg["lengths"],np.minimum(leg["flex"]+band,FLEX_MAX))
            high = distance_for_flex(leg["lengths"],np.maximum(leg["flex"]-band,FLEX_MIN))
            requests[key] = goal.copy(), blend, hard, floor_y, low, high
        self.root_correction = self.contact_root(location,requests)
        offsets[:,rig.root] += self.root_correction
        for key,leg in self.legs.items():
            h,k,a = leg["ids"]
            use = leg["use"]
            start = location[:,h] + self.root_correction
            requested, blend, hard, floor_y, low, high = requests[key]
            requested += (1.-blend[:,None])*self.root_correction
            requested[:,1] = np.where(hard,requested[:,1],np.maximum(requested[:,1],floor_y))
            vec = ((requested-start)[:,None,:] @ frame)[:,0,:]
            dist = np.linalg.norm(vec,axis=1)
            direction = np.where((dist>1e-8)[:,None],unit(vec),leg["direction"])
            near_intent = cone(direction,leg["direction"],CONTACT_DIRECTION)
            tend = np.where(hard[:,None],direction,unit(near_intent*(1.-blend[:,None])+direction*blend[:,None]))
            direction = cone(tend,leg["reference"],CHORD_SWING)
            low = (1.-blend)*low + blend*distance_for_flex(leg["lengths"],FLEX_MAX)
            high = (1.-blend)*high + blend*distance_for_flex(leg["lengths"],FLEX_MIN)
            reach = np.clip(dist,low,high)
            world_chord = (frame @ direction[...,None])[...,0]*reach[:,None]
            floor_delta = floor_y-start[:,1]
            lift = ~hard & (world_chord[:,1]<floor_delta) & (floor_delta<=high)
            if lift.any():
                # Steer only the swinging leg above the sole floor. A post-FK
                # root lift would move the opposite planted foot.
                vertical = floor_delta[lift]
                extent = np.sqrt(np.maximum(reach[lift]**2-vertical**2,0.))
                world_chord[lift,1] = vertical
                planar = unit(world_chord[lift][:,[0,2]]) * extent[:,None]
                world_chord[np.ix_(lift,[0,2])] = planar
                candidate = (world_chord[lift,None,:] @ frame[lift])[:,0,:]
                direction[lift] = cone(unit(candidate),leg["reference"],CHORD_SWING)
                reach[lift] = np.clip(np.linalg.norm(candidate,axis=1),low[lift],high[lift])
            knee, foot, normal = self.points(leg,start,frame,direction,reach)
            upper = segment_basis(knee-start,normal) @ leg["axis_offsets"][0]
            lower = segment_basis(foot-knee,normal) @ leg["axis_offsets"][1]
            local[use,h] = world[use,rig.parents[h],:3,:3].swapaxes(-1,-2) @ upper[use]
            local[use,k] = upper[use].swapaxes(-1,-2) @ lower[use]
            self.request_error[leg["label"]] = np.linalg.norm(requested-foot,axis=1)
        return local,offsets

    def contact_root(self, location, requests):
        correction = np.zeros((len(location),3))
        edges = {key:location[:,leg["ids"][0]]-requests[key][0] for key,leg in self.legs.items()}
        # Only use horizontal movement when a stance would otherwise require an
        # almost horizontal leg. The ankle anchor and the authored limb stay fixed.
        for _ in range(4):
            for key,leg in self.legs.items():
                edge = edges[key][:,[0,2]] + correction[:,[0,2]]
                limit = .92*distance_for_flex(leg["lengths"],FLEX_MIN)
                excess = np.maximum(np.linalg.norm(edge,axis=1)-limit,0.)
                correction[:,[0,2]] -= (requests[key][1]*excess)[:,None]*unit(edge)
        for axis in (0,2):
            correction[:,axis] = smooth(correction[:,axis])
        amplitude = np.linalg.norm(correction,axis=1)
        correction *= np.minimum(1.,MAX_ROOT_PLANAR_CORRECTION_M/np.maximum(amplitude,1e-9))[:,None]
        preferred, weight = np.zeros(len(location)), np.zeros(len(location))
        lower, upper = np.full(len(location),-np.inf), np.full(len(location),np.inf)
        for key,leg in self.legs.items():
            _,blend,hard,_,_,_ = requests[key]
            edge = edges[key]+correction
            planar_squared = np.sum(edge[:,[0,2]]**2,axis=1)
            def height(dist):
                return np.sqrt(np.maximum(dist**2-planar_squared,0.))-edge[:,1]
            w = blend**2*leg["use"]
            preferred += w*height(distance_for_flex(leg["lengths"],leg["flex"]))
            weight += w
            lower = np.maximum(lower,np.where(hard,height(distance_for_flex(leg["lengths"],FLEX_MAX)),-np.inf))
            upper = np.minimum(upper,np.where(hard,height(distance_for_flex(leg["lengths"],FLEX_MIN)),np.inf))
        shared = smooth(preferred/(weight+.17))
        # If the two bounds conflict, use the extension-safe height and report
        # the residual on the incompatible foot rather than stretching either leg.
        correction[:,1] = np.clip(shared,np.minimum(lower,upper),upper)
        return correction

    def quality(self, world):
        rig = self.rig
        frame = pelvis_axes(rig,world[:,rig.ids["Hips"],:3,:3])
        report, arrays = {}, {"time_s":self.clock,"refined_inferred_stance":self.plants,
                              "root_correction_m":self.root_correction}
        for leg in self.legs.values():
            label, use = leg["label"], leg["use"]
            points = world[..., :3,3][:,leg["ids"]]
            chord,pole,yaw,flex = bend_measure(points,frame,leg["reference"],leg["ref_pole"])
            flex_deg, yaw_deg = np.degrees(flex), np.degrees(yaw)
            yaw_rate = np.abs(np.diff(yaw_deg))/np.diff(self.clock)
            jump = angle(pole[1:],pole[:-1])
            pairs = use[:-1]&use[1:]
            observed = use & (flex_deg >= 7.)
            bent_pairs = observed[:-1]&observed[1:]
            source_flex = np.degrees(leg["source_flex"])
            delta = np.abs(flex_deg-source_flex)
            chord_swing = angle(chord,leg["reference"])
            residual = self.request_error[label]
            report[label] = {"pole_yaw_abs_max_deg":float(np.max(np.abs(yaw_deg[use]))),
                             "pole_yaw_rate_max_deg_s":float(np.max(yaw_rate[pairs],initial=0.)),
                             "pole_measured_bent_adjacent_jump_deg":float(np.max(jump[bent_pairs],initial=0.)),
                             "pole_jump_gt_30_deg_count":int(np.sum(bent_pairs&(jump>30.))),
                             "knee_rear_frames":int(np.sum(observed&(np.abs(yaw_deg)>90.))),
                             "knee_flexion_min_max_deg":[float(flex_deg[use].min()),float(flex_deg[use].max())],
                             "knee_flexion_mae_deg":float(np.mean(delta[use])),
                             "knee_flexion_p95_error_deg":float(np.percentile(delta[use],95)),
                             "max_hip_to_ankle_swing_deg":float(chord_swing[use].max()),
                             "source_pole_yaw_center_deg":float(np.degrees(leg["source_yaw_bias"])),
                             "source_default_segments_m":leg["source_default_lengths"].tolist(),
                             "target_default_segments_m":leg["lengths"].tolist(),
                             "source_near_extension_deg":float(np.degrees(leg["source_straight"])),
                             "target_near_extension_deg":float(np.degrees(leg["target_straight"])),
                             "ankle_request_p95_residual_m":float(np.percentile(residual[use],95)),
                             "ankle_request_max_residual_m":float(residual[use].max())}
            if (np.abs(yaw_deg[use]).max() > np.degrees(POLE_YAW)+.001 or flex[use].min() < FLEX_MIN-1e-5
                    or flex[use].max() > FLEX_MAX+1e-5 or chord_swing[use].max() > np.degrees(CHORD_SWING)+.001):
                raise RuntimeError(f"Final leg pose left the configured envelope: {label}")
            arrays.update({f"{label}_{key}":v for key,v in {
                "valid":use,"source_flexion_deg":source_flex,"target_flexion_deg":flex_deg,
                "source_pole_yaw_deg":np.degrees(leg["source_yaw"]),"target_pole_yaw_deg":yaw_deg,
                "source_pole_reliability":leg["source_reliability"],"target_pole_pelvis":pole,
                "target_chord_pelvis":chord,"ankle_request_error_m":residual}.items()})
        return {"recipe":RECIPE,"inferred_stance":{"samples_before":self.raw_plant_samples,
                 "samples_after":self.plants.sum(axis=0).tolist(),
                 "max_ankle_speed_leg_lengths_s":STANCE_SPEED_BODY_LENGTHS_PER_S},
                 "limits":{"pole_yaw_deg":float(np.degrees(POLE_YAW)),
                 "pole_yaw_rate_deg_s":float(np.degrees(POLE_RATE)),
                 "knee_flexion_deg":np.degrees([FLEX_MIN,FLEX_MAX]).tolist(),
                 "hip_to_ankle_swing_deg":float(np.degrees(CHORD_SWING)),
                 "contact_adjustment_deg":float(np.degrees(CONTACT_DIRECTION)),
                 "max_root_planar_correction_m":MAX_ROOT_PLANAR_CORRECTION_M},
                 "root_height_delta_range_m":[float(self.root_correction[:,1].min()),
                                              float(self.root_correction[:,1].max())],
                 "source_root_to_target_leg_scale":self.root_scale,"legs":report},arrays
