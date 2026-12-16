"""Motion descriptors in world, moving body, limb and floor frames."""
import numpy as np

from fbxpipe.foot_orientation import plant_windows
from fbxpipe.solver import BODY_GUIDES, CHAINS, angle, perpendicular, quaternions, signed_angle, unit


RECIPE = "motion-descriptors-v1"


def describe(points, valid, clock, sole, sole_valid, length, *, rotations=None, plants=None):
    """Build comparable source/output features and their validity from semantic tracks."""
    arrays = {"timestamps_s": clock, "body_slots": np.asarray(BODY_GUIDES), "world_m": points,
              "world_valid": valid, "normalization_leg_length_m": np.asarray(length)}
    features = {}
    n = len(clock)
    up = np.broadcast_to([0., 1., 0.], (n, 3))
    front = np.broadcast_to([0., 0., 1.], (n, 3))
    hips = BODY_GUIDES.index("Hips")
    chest_labels = [BODY_GUIDES.index(s) for s in ("Spine3", "Spine2", "Spine1")]
    chest = next((i for i in chest_labels if valid[:, i].any()), chest_labels[0])
    neck, head = (BODY_GUIDES.index(s) for s in ("Neck", "Head"))

    def frame(left, right, low, high):
        li, ri = (BODY_GUIDES.index(s) for s in (left, right))
        x, y = points[:, li]-points[:, ri], points[:, high]-points[:, low]
        ready = valid[:, [li,ri,low,high]].all(axis=1)
        z = np.cross(unit(x), unit(y))
        ready &= (np.linalg.norm(z, axis=-1) > .05) & (np.linalg.norm(x, axis=-1) > 1e-8)
        x, z = unit(x), unit(z)
        return np.stack((x, np.cross(z,x), z), axis=-1), ready

    pelvis, pelvis_valid = frame("Thigh_L", "Thigh_R", hips, chest)
    thorax, thorax_valid = frame("UpperArm_L", "UpperArm_R", chest, neck)
    arrays.update(pelvis_local_m=np.einsum("fji,fkj->fki", pelvis, points-points[:, hips:hips+1]),
                  chest_local_m=np.einsum("fji,fkj->fki", thorax, points-points[:, chest:chest+1]),
                  pelvis_frame_valid=pelvis_valid, chest_frame_valid=thorax_valid)
    arrays["pelvis_local_leg_lengths"] = arrays["pelvis_local_m"]/max(length, 1e-8)
    arrays["sole_frame_xyzw"] = quaternions(np.where(sole_valid[..., None,None], sole, np.eye(3)))
    arrays["sole_frame_valid"] = sole_valid
    arrays["pelvis_frame_xyzw"] = quaternions(np.where(pelvis_valid[:, None,None], pelvis, np.eye(3)))
    arrays["chest_frame_xyzw"] = quaternions(np.where(thorax_valid[:, None,None], thorax, np.eye(3)))
    if rotations is not None:
        arrays["world_joint_xyzw"] = quaternions(rotations)
    if plants is not None:
        arrays["support"] = plants

    def rates(key, values, mask):
        # Expand the mask for each derivative so estimates never straddle missing observations.
        step = values
        keep = mask.copy() if len(clock) > 1 else np.zeros_like(mask)
        for label in ("velocity", "acceleration", "jerk"):
            step = np.gradient(step, clock, axis=0) if len(clock) > 1 else np.zeros_like(step)
            keep = keep & np.r_[keep[:1], keep[:-1]] & np.r_[keep[1:], keep[-1:]]
            coverage = keep[(...,)+(None,)*(step.ndim-keep.ndim)]
            arrays[f"{key}_{label}"] = np.where(coverage, step, np.nan)

    for key, mask in (("world_m", valid), ("pelvis_local_m", valid & pelvis_valid[:, None]),
                      ("chest_local_m", valid & thorax_valid[:, None])):
        arrays[key+"_valid"] = mask
        rates(key, arrays[key], mask)

    def signal(key, values, mask, *, circular=False, units="deg"):
        span = values.copy()
        if circular:
            for start, end in plant_windows(mask):
                span[start:end] = np.degrees(np.unwrap(np.radians(values[start:end])))
        arrays[key] = np.where(mask, values, np.nan)
        arrays[key+"_valid"] = mask
        rates(key, span, mask)
        x = span[mask]
        features[key] = {"unit": units, "circular": circular, "valid_frames": int(mask.sum()),
                         "range_p05_p95": float(np.ptp(np.percentile(x,[5,95]))) if x.size else None,
                         "median": float(np.median(x)) if x.size else None}
        for rate in ("velocity", "acceleration", "jerk"):
            y = arrays[f"{key}_{rate}"]
            y = y[np.isfinite(y)]
            features[key][rate+"_rms"] = float(np.sqrt(np.mean(y*y))) if y.size else None

    def heading(key, a, b, mask):
        u, v = perpendicular(a, up), perpendicular(b, up)
        good = mask & (np.linalg.norm(u, axis=1) > 1e-6) & (np.linalg.norm(v, axis=1) > 1e-6)
        signal(key,np.degrees(signed_angle(unit(u),unit(v),up)),good,circular=True)

    groups = {}

    def joint_group(key, slots, *, anchor=0, upper=False):
        """Measure a chain together and keep partial observations addressable."""
        ids = [BODY_GUIDES.index(s) for s in slots]
        p, available = points[:, ids], valid[:, ids]
        origin, shape = p[:, anchor:anchor+1], available & available[:, anchor:anchor+1]
        complete = available.all(axis=1)
        local = p-origin
        rotation, seen = (thorax,thorax_valid) if upper else (pelvis,pelvis_valid)
        moving = np.einsum("fji,fkj->fki",rotation,local)
        rel_valid = shape & seen[:, None]
        segment = np.diff(p,axis=1)
        lengths = np.linalg.norm(segment,axis=-1)
        connected = available[:, :-1] & available[:, 1:] & (lengths > 1e-8)
        base = "group_"+key
        arrays.update({base+"_slots":np.asarray(slots), base+"_joint_valid":available,
                       base+"_complete":complete, base+"_anchor_relative_m":np.where(shape[...,None],local,np.nan),
                       base+"_body_relative_m":np.where(rel_valid[...,None],moving,np.nan),
                       base+"_segment_m":np.where(connected[...,None],segment,np.nan),
                       base+"_segment_valid":connected})
        rates(base+"_anchor_relative_m", local, shape)
        rates(base+"_body_relative_m", moving, rel_valid)
        span = np.linalg.norm(p[:, -1]-p[:, 0],axis=-1)
        path = lengths.sum(axis=1)
        signal(base+"_extension_ratio",span/np.maximum(path,1e-8),complete&(path>1e-8),units="ratio")
        signal(base+"_end_to_end_leg_lengths",span/max(length,1e-8),available[:,0]&available[:,-1],
               units="leg_length")
        for i in range(1,len(slots)-1):
            signal(base+f"_bend_{i:02d}",angle(segment[:,i-1],segment[:,i]),
                   connected[:,i-1]&connected[:,i])
        gaps = np.linalg.norm(np.diff(local,axis=0),axis=-1)
        pairs = shape[:-1]&shape[1:]
        groups[key] = {"slots": slots,"anchor":slots[anchor],
                       "moving_frame":"chest" if upper else "pelvis",
                       "bend_pivots":list(slots[1:-1]),
                       "complete_frames":int(complete.sum()),"any_observed_frames":int(available.any(axis=1).sum()),
                       "joint_observed_frames":available.sum(axis=0).tolist(),
                       "anchor_relative_path_length_m":np.where(pairs,gaps,0.).sum(axis=0).tolist()}

    chest_slot = BODY_GUIDES[chest]
    joint_group("torso_neck_head", ("Hips", chest_slot, "Neck", "Head"))
    joint_group("chest_neck_head", (chest_slot, "Neck", "Head"), upper=True)
    for side in "LR":
        arm = CHAINS[f"arm_{side}"]
        thigh, knee, ankle = CHAINS[f"leg_{side}"]
        ball, toe, heel = (f"{name}_{side}" for name in ("Ball","Toe","Heel"))
        joint_group(f"arm_{side}", arm, upper=True)
        joint_group(f"thigh_knee_ankle_{side}", (thigh,knee,ankle))
        joint_group(f"leg_foot_{side}", (thigh,knee,ankle,ball,toe))
        joint_group(f"knee_ankle_toe_{side}", (knee,ankle,toe), anchor=1)
        joint_group(f"heel_ankle_toe_{side}", (heel,ankle,toe), anchor=1)
        joint_group(f"head_pelvis_ankle_{side}", ("Head","Hips",ankle), anchor=1)
    features["groups"] = groups

    pelvis_forward, chest_forward = pelvis[..., 2], thorax[..., 2]
    heading("pelvis_heading", front, pelvis_forward, pelvis_valid)
    heading("chest_twist_relative_pelvis", pelvis_forward, chest_forward, pelvis_valid & thorax_valid)
    for key, a, b in (("torso_lean", hips, neck), ("neck_chord_lean", chest, neck), ("head_chord_lean", neck, head)):
        edge = points[:,b]-points[:,a]
        signal(key, angle(edge,up),valid[:, a]&valid[:, b]&(np.linalg.norm(edge,axis=1)>1e-8))
    head_end = BODY_GUIDES.index("HeadEnd")
    direction = points[:,head_end]-points[:,head]
    signal("head_to_end_lean", angle(direction,up),
           valid[:,head]&valid[:,head_end]&(np.linalg.norm(direction,axis=1)>1e-8))
    for key, a, b in (("wrist_span", "Hand_L", "Hand_R"), ("ankle_span", "Foot_L", "Foot_R"),
                      ("shoulder_span", "UpperArm_L", "UpperArm_R")):
        i, j = (BODY_GUIDES.index(s) for s in (a,b))
        signal(key, np.linalg.norm(points[:,i]-points[:,j],axis=1)/max(length, 1e-8),
               valid[:,i]&valid[:,j],units="leg_length")
    travel = points[:,hips]-points[:1,hips]
    signal("pelvis_travel_xz",np.linalg.norm(perpendicular(travel,up),axis=1)/max(length,1e-8),
           valid[:,hips]&valid[0,hips],units="leg_length")
    for side in "LR":
        leg_normal = None
        for kind in ("arm", "leg"):
            chain = CHAINS[f"{kind}_{side}"]
            i, j, k = (BODY_GUIDES.index(s) for s in chain)
            a,b,c = (points[:, m] for m in (i,j,k))
            upper, lower = unit(b-a), unit(c-b)
            normal = np.cross(upper,lower)
            chord = unit(c-a)
            pole = perpendicular(b-a,chord)
            use = valid[:, [i,j,k]].all(axis=1)
            use &= (np.linalg.norm(b-a,axis=1)>1e-8)&(np.linalg.norm(c-b,axis=1)>1e-8)
            reliability = np.linalg.norm(normal,axis=1)
            plane_valid = use & (reliability >= np.sin(np.radians(5)))
            prefix = f"{kind}_{side}"
            arrays[prefix+"_plane_normal"] = np.where(plane_valid[:,None],unit(normal),np.nan)
            arrays[prefix+"_pole"] = np.where(plane_valid[:,None],unit(pole),np.nan)
            arrays[prefix+"_plane_valid"] = plane_valid
            arrays[prefix+"_segment_direction"] = np.stack((upper,lower),axis=1)
            signal(prefix+"_flexion", angle(upper,lower),use)
            reference = perpendicular(pelvis_forward,chord)
            azimuth_valid = plane_valid & pelvis_valid & (np.linalg.norm(reference,axis=1)>.05)
            signal(prefix+"_pole_about_chord",
                   np.degrees(signed_angle(unit(reference),unit(pole),chord)), azimuth_valid, circular=True)
            if kind == "leg":
                leg_normal = unit(normal)
                leg_valid = plane_valid
                ankle, knee = c,b
        toe, heel = (BODY_GUIDES.index(f"{s}_{side}") for s in ("Toe","Heel"))
        f = "LR".index(side)
        foot_forward = sole[:, f, :, 2]
        foot_up = sole[:, f, :, 1]
        foot_use = sole_valid[:, f]
        heading(f"foot_{side}_world_yaw", front, foot_forward, foot_use)
        heading(f"foot_{side}_pelvis_relative_yaw", pelvis_forward, foot_forward, foot_use & pelvis_valid)
        signal(f"foot_{side}_ground_pitch", np.degrees(np.arctan2(foot_forward[:,1],
               np.linalg.norm(perpendicular(foot_forward,up),axis=1))), foot_use)
        projected_up = perpendicular(up, foot_forward)
        signal(f"foot_{side}_roll",np.degrees(signed_angle(unit(projected_up),foot_up,foot_forward)),
               foot_use & (np.linalg.norm(projected_up,axis=1)>.05),circular=True)
        tip, rear = points[:,toe]-ankle, points[:,heel]-ankle
        full_foot = valid[:,toe] & valid[:,heel] & valid[:, BODY_GUIDES.index("Foot_"+side)]
        full_foot &= (np.linalg.norm(tip,axis=1)>1e-8)&(np.linalg.norm(rear,axis=1)>1e-8)
        signal(f"foot_{side}_toe_ankle_heel",angle(tip,rear),full_foot)
        signal(f"foot_{side}_heel_height_over_toe", points[:,heel,1]-points[:,toe,1],full_foot,units="m")
        observed_tip = valid[:,toe] & (np.linalg.norm(tip,axis=1)>1e-8)
        arrays[f"foot_{side}_toe_direction_measured"] = observed_tip
        direction = np.where(observed_tip[:,None],unit(tip),foot_forward)
        floor_axis = unit(np.cross(leg_normal,up))
        floor_axis *= np.where(np.sum(floor_axis*foot_forward,axis=1)<0,-1.,1.)[:,None]
        normal = unit(np.cross(floor_axis,up))
        leg_calf = perpendicular(knee-ankle,leg_normal)
        axis_valid = leg_valid & (np.linalg.norm(floor_axis,axis=1)>.05)
        for label, plane_direction, available in (("toe", direction, observed_tip|foot_use),
                                                    ("sole", foot_forward, foot_use)):
            leg_tip = perpendicular(plane_direction,leg_normal)
            leg_use = axis_valid & available & (np.linalg.norm(leg_tip,axis=1)>.05)
            pitch = "leg_plane_pitch" if label == "toe" else "sole_leg_plane_pitch"
            signal(f"foot_{side}_{pitch}",
                   np.degrees(signed_angle(floor_axis,unit(leg_tip),normal)),leg_use,circular=True)
            signal(f"foot_{side}_{label}_ankle_knee_leg_plane",
                   np.degrees(signed_angle(unit(leg_calf),unit(leg_tip),normal)),leg_use,circular=True)
            heading(f"foot_{side}_{label}_ankle_knee_ground",knee-ankle,plane_direction,
                    available & valid[:, BODY_GUIDES.index("Calf_"+side)])
        heading(f"foot_{side}_toe_ground_heading",front,direction,observed_tip|foot_use)
        if plants is not None:
            events = plant_windows(plants[:,f].astype(bool))
            touchdowns = np.array([start for start,_ in events], dtype=int)
            phase = np.full(n, np.nan)
            for a,b in zip(touchdowns,touchdowns[1:]):
                phase[a:b] = (clock[a:b]-clock[a])/(clock[b]-clock[a])
            arrays[f"foot_{side}_cycle_phase"] = phase
            arrays[f"foot_{side}_touchdown_frames"] = touchdowns
            intervals = np.diff(clock[touchdowns])
            features[f"foot_{side}_support"] = {"window_count": len(events),
                "same_side_cycle_median_s": float(np.median(intervals)) if len(intervals) else None}
    return features, arrays


def compare(source, target, source_arrays, target_arrays):
    summary = {}
    for label, row in source.items():
        entry = {"source": row, "output": target[label]}
        if label in source_arrays:
            mask = source_arrays[label+"_valid"] & target_arrays[label+"_valid"]
            if label.startswith("foot_") and label.split("_",2)[2] in {
                    "leg_plane_pitch", "toe_ankle_knee_leg_plane", "toe_ankle_knee_ground", "toe_ground_heading"}:
                measured = label[:6]+"_toe_direction_measured"
                mask &= source_arrays[measured] & target_arrays[measured]
            difference = source_arrays[label][mask]-target_arrays[label][mask]
            if row["circular"]:
                difference = (difference+180.) % 360.-180.
            entry.update(paired_frames=int(mask.sum()),
                         mae=float(np.mean(np.abs(difference))) if difference.size else None)
            if difference.size:
                bias = np.median(difference)
                if row["circular"]:
                    phase = np.radians(difference)
                    bias = np.degrees(np.arctan2(np.sin(phase).mean(),np.cos(phase).mean()))
                offset = difference-bias
                if row["circular"]:
                    offset = (offset+180.) % 360.-180.
                entry["mean_abs_error_after_constant_offset"] = float(np.mean(np.abs(offset)))
        summary[label] = entry
    return summary
