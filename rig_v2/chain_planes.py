"""Measure anatomically labelled moving planes and compare source and V2 curves."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fbxpipe.solver import angle, derivatives, perpendicular, unit
from .angle_audit import yaw
from .cli import write_json
from .spec import definition, hash_definition

UP = np.array([0., 1., 0.])
FLEX_MIN_DEG = 7.


def rules(spec):
    """A plane's first two points define its X axis. The third selects its normal."""
    planes = {
        "pelvis_coronal": {"points":["thigh_r","thigh_l","pelvis"],"kind":"ground_heading","origin":"pelvis"},
        "pelvis_sagittal": {"parent":"pelvis_coronal","kind":"sagittal"},
        "pelvis_transverse": {"parent":"pelvis_coronal","kind":"transverse"},
        "trunk_coronal": {"points":["thigh_r","thigh_l","chest"],"kind":"lateral_up","origin":"pelvis"},
        "trunk_sagittal": {"parent":"trunk_coronal","kind":"sagittal"},
        "chest_coronal": {"points":["upper_arm_r","upper_arm_l","neck_base"],"kind":"lateral_up","origin":"chest"},
        "chest_sagittal": {"parent":"chest_coronal","kind":"sagittal"},
        "neck_sagittal": {"points":["upper_arm_r","upper_arm_l","head"],"kind":"sagittal_from_lateral","origin":"neck_base"},
        "support_sagittal": {"points":["ankle_r","ankle_l","pelvis"],"kind":"sagittal_from_lateral","origin":"ankle_midpoint"},
        "face": {"points":["eye_r","eye_l","nose_tip"],"kind":"triangle","origin":"head"},
    }
    angles = {}
    for chain in (
        ("pelvis","lumbar_lower","lumbar_upper","thorax_lower","chest","neck_base","neck_upper","head","head_top"),
        ("pelvis","chest","neck_base","head"),
    ):
        for a,b,c in zip(chain,chain[1:],chain[2:]):
            angles[f"{a}__{b}__{c}"] = [a,b,c]
    for side in "lr":
        def names(*items):
            return [f"{n}_{side}" for n in items]
        for slug,points,kind,origin in (
            ("elbow",names("upper_arm","wrist","forearm"),"hinge",None),
            ("shoulder_girdle",["chest",*names("upper_arm","clavicle")],"triangle",None),
            ("wrist",names("forearm","palm_frame","wrist"),"triangle",None),
            ("palm",names("wrist","palm_index","palm_pinky"),"triangle",None),
            ("knee",names("thigh","ankle","shin"),"hinge",None),
            ("ankle_forefoot",names("shin","ball","ankle"),"triangle",None),
            ("ankle_toe",names("shin","toe_tip","ankle"),"triangle",None),
            ("heel_ankle_toe",names("heel","toe_tip","ankle"),"triangle",None),
            ("forefoot",names("ankle","toe_tip","ball"),"triangle",None),
            ("sole",names("heel","ball_medial","ball_lateral"),"sole",None),
        ):
            record = {"points":points,"kind":kind,**({"origin":origin} if origin else {})}
            if kind == "hinge":
                record["authored_pole"] = spec["controls"][f"{slug}_pole_{side}"]["reference_direction_world"]
                record["authored_driver"] = points[0]
            planes[f"{slug}_{side}"] = record
        for chain in (
            names("clavicle","upper_arm","forearm","wrist","palm_frame"),
            names("thigh","shin","ankle","ball","toe_tip"),
            names("heel","ankle","toe_tip"),names("shin","ankle","toe_tip"),
            [*names("wrist","upper_arm"),"pelvis"], [*names("ankle","thigh"),"chest"],
            ["head","pelvis",*names("ankle")],
        ):
            for a,b,c in zip(chain,chain[1:],chain[2:]):
                angles[f"{a}__{b}__{c}"] = [a,b,c]
        for digit in ("thumb","index","middle","ring","pinky"):
            chain = names(f"{digit}_1", f"{digit}_2", f"{digit}_3", f"{digit}_tip")
            planes[f"{digit}_bend_{side}"] = {
                "points":[chain[0],chain[-1],chain[1]],"kind":"triangle",
                "authored_fallback_joint":chain[0]}
            for a,b,c in zip(chain,chain[1:],chain[2:]):
                angles[f"{a}__{b}__{c}"] = [a,b,c]
    return planes, angles


def frame(primary, secondary):
    x = unit(primary)
    normal = np.cross(x,unit(secondary))
    z = unit(normal)
    y = np.cross(z,x)
    return np.stack((x,y,z),axis=-1),np.linalg.norm(normal,axis=-1)


def plane_frames(defs, pos, observed, orient=None, rest_axes=None):
    result = {}
    for name,record in defs.items():
        kind = record["kind"]
        if "parent" in record:
            origin,basis,valid,state = result[record["parent"]]
            cols = [2,1,0] if kind=="sagittal" else [0,2,1]
            axes = basis[:,:,cols].copy()
            axes[:,:,2] *= -1.
            result[name] = origin,axes,valid,state
            continue
        n0,n1,n2 = record["points"]
        p0,p1,p2 = (pos[n] for n in (n0,n1,n2))
        origin_id = record.get("origin",n0)
        origin = pos[origin_id]
        ready = observed[n0]&observed[n1]&observed[n2]&observed[origin_id]
        if kind=="sole":
            # Forward axis uses the center of the forefoot. Use +Y for the
            # normal with the same semantic polarity on both feet.
            primary = .5*(p1+p2)-p0
            secondary = (p2-p1) if name.endswith("_l") else (p1-p2)
        elif kind in ("lateral_up","sagittal_from_lateral","ground_heading"):
            primary = p1-p0
            secondary = p2-origin
            if kind == "ground_heading":
                primary = perpendicular(primary,UP)
                secondary = np.broadcast_to(UP,primary.shape)
        else:
            primary,secondary = p1-p0,p2-p0
        axes,quality = frame(primary,secondary)
        valid = ready & (np.linalg.norm(primary,axis=-1)>1e-5) & (np.linalg.norm(secondary,axis=-1)>1e-5)
        valid &= quality>.035
        if kind=="hinge":
            flex = angle(p2-p0,p1-p2)
            valid &= (flex>=FLEX_MIN_DEG)&(flex<=180.-FLEX_MIN_DEG)
        if kind=="sagittal_from_lateral":
            axes = axes[:,:,[2,1,0]]
            axes[:,:,2] *= -1.
        if name=="palm_r":
            axes[:,:,1:] *= -1.
        state = valid.astype(np.uint8)
        fallback = record.get("authored_fallback_joint")
        if orient is not None and fallback:
            use = ready&~valid
            fallback_axes, confidence = frame(primary, np.cross(orient[fallback][:,:,2],primary))
            use &= confidence>.035
            axes[use],state[use] = fallback_axes[use],2
        if orient is not None and "authored_pole" in record:
            driver = record["authored_driver"]
            pole = orient[driver] @ (rest_axes[driver].T @ record["authored_pole"])
            fallback_axes, confidence = frame(primary,pole)
            use = ready&~valid&(np.linalg.norm(primary,axis=1)>1e-5)&(confidence>.035)
            axes[use],state[use] = fallback_axes[use],2
        result[name] = np.where((state>0)[:,None],origin,np.nan),np.where(
            (state>0)[:,None,None],axes,np.nan),valid,state
    return result


def signed_angle(a,b,normal):
    pa,pb = perpendicular(a,normal),perpendicular(b,normal)
    valid = np.minimum(np.linalg.norm(pa,axis=1),np.linalg.norm(pb,axis=1))>1e-5
    value = np.degrees(np.arctan2(np.sum(np.cross(pa,pb)*normal,axis=1),np.sum(pa*pb,axis=1)))
    return np.where(valid,value,np.nan)


def pole_step(basis,valid):
    # Transport the old bend direction under the smallest chord rotation.
    a,b = basis[:-1,:,0],basis[1:,:,0]
    pole = basis[:-1,:,1]
    cross = np.cross(a,b)
    dot = np.sum(a*b,axis=1)
    first = np.cross(cross,pole)
    transported = pole+first+np.cross(cross,first)/np.maximum(1.+dot[:,None],1e-8)
    delta = signed_angle(transported,basis[1:,:,1],b)
    return np.r_[np.nan,np.where(valid[:-1]&valid[1:]&(dot>-.999),delta,np.nan)]


def define_measurements(angles, points, seen, planes):
    measured = {}
    for slug,(a,b,c) in angles.items():
        ab,bc = points[b]-points[a],points[c]-points[b]
        use = seen[a]&seen[b]&seen[c]&(np.minimum(np.linalg.norm(ab,axis=1),np.linalg.norm(bc,axis=1))>1e-5)
        measured[slug+"_flex_deg"] = np.where(use,angle(ab,bc),np.nan)
    for side in "lr":
        for joint in ("elbow","knee"):
            _,hinge,valid,_ = planes[f"{joint}_{side}"]
            measured[f"{joint}_pole_step_{side}_deg"] = pole_step(hinge,valid)
        _,basis,knee_valid,_ = planes[f"knee_{side}"]
        p = basis[:,:,1]
        normal = basis[:,:,2]
        forward = points[f"toe_tip_{side}"]-points[f"heel_{side}"]
        knee_heading = unit(np.cross(normal,UP))
        dot = np.sum(knee_heading*p,axis=1)
        knee_heading *= np.where(dot<0.,-1.,1.)[:,None]
        measured_foot = seen[f"toe_tip_{side}"]&seen[f"heel_{side}"]&(np.linalg.norm(forward,axis=1)>1e-5)
        available = knee_valid&measured_foot&(np.abs(dot)>.1)
        available &= np.linalg.norm(perpendicular(unit(forward),UP),axis=1)>.12
        measured[f"toe_vs_knee_ground_{side}_deg"] = np.where(available,yaw(knee_heading,forward),np.nan)
        measured[f"knee_ground_heading_{side}_deg"] = np.where(
            knee_valid&(np.abs(dot)>.1),yaw(np.broadcast_to([0.,0.,1.],forward.shape),knee_heading),np.nan)
        plane_angle = np.degrees(np.arcsin(np.clip(np.sum(unit(forward)*normal,axis=1),-1.,1.)))
        measured[f"toe_vs_knee_out_of_plane_{side}_deg"] = np.where(knee_valid&measured_foot,plane_angle,np.nan)
        shin = points[f"ankle_{side}"]-points[f"shin_{side}"]
        toe_ray = points[f"toe_tip_{side}"]-points[f"ankle_{side}"]
        forefoot_ray = points[f"ball_{side}"]-points[f"ankle_{side}"]
        # Use one polarity on both sides: ground heading toward up is positive pitch.
        polarity = np.sum(normal*np.cross(knee_heading,UP),axis=1)
        pitch_normal = normal*np.where(polarity<0.,-1.,1.)[:,None]
        measured[f"foot_pitch_in_knee_plane_{side}_deg"] = np.where(
            knee_valid&measured_foot&(np.abs(dot)>.1),signed_angle(knee_heading,forward,pitch_normal),np.nan)
        measured[f"knee_ankle_toe_in_knee_plane_{side}_deg"] = np.where(
            knee_valid&seen[f"toe_tip_{side}"]&(np.abs(dot)>.1),signed_angle(shin,toe_ray,pitch_normal),np.nan)
        measured[f"knee_ankle_forefoot_in_knee_plane_{side}_deg"] = np.where(
            knee_valid&seen[f"ball_{side}"]&(np.abs(dot)>.1),signed_angle(shin,forefoot_ray,pitch_normal),np.nan)
        measured[f"ankle_forefoot_ground_yaw_{side}_deg"] = np.where(
            seen[f"ankle_{side}"]&seen[f"ball_{side}"]&(np.linalg.norm(perpendicular(forefoot_ray,UP),axis=1)>1e-4),
            yaw(np.broadcast_to([0.,0.,1.],forefoot_ray.shape),forefoot_ray),np.nan)
        measured[f"foot_ground_yaw_{side}_deg"] = np.where(
            measured_foot&(np.linalg.norm(perpendicular(unit(forward),UP),axis=1)>.12),
            yaw(np.broadcast_to([0.,0.,1.],forward.shape),forward),np.nan)
        ax = np.array([1.,0.,1.])
        h,k,a = (
            points["pelvis"],points["thigh_"+side],points["ankle_"+side])
        of,ot = (a-k)*ax,(h-k)*ax
        valid = seen["pelvis"]&seen[f"thigh_{side}"]&seen[f"ankle_{side}"]
        valid &= np.minimum(np.linalg.norm(of,axis=1),np.linalg.norm(ot,axis=1))>1e-5
        measured[f"ankle_hip_pelvis_XZ_{side}_deg"] = np.where(valid,angle(of,ot),np.nan)
    hips,shoulders = (points[a+"_l"]-points[a+"_r"] for a in ("thigh","upper_arm"))
    use = seen["thigh_l"]&seen["thigh_r"]&seen["upper_arm_l"]&seen["upper_arm_r"]
    measured["shoulder_vs_hip_yaw_deg"] = np.where(use,yaw(hips,shoulders),np.nan)
    spine = points["head"]-points["pelvis"]
    use = seen["head"]&seen["pelvis"]
    measured["body_line_coronal_deg"] = np.where(use,np.degrees(np.arctan2(spine[:,0],spine[:,1])),np.nan)
    measured["body_line_sagittal_deg"] = np.where(use,np.degrees(np.arctan2(spine[:,2],spine[:,1])),np.nan)
    for name,a,b,c,reference in (
        ("trunk_neck_sagittal","pelvis","chest","neck_base","trunk_sagittal"),
        ("chest_neck_head_sagittal","chest","neck_base","head","chest_sagittal"),
    ):
        _,basis,valid,_ = planes[reference]
        use = seen[a]&seen[b]&seen[c]&valid
        measured[f"{name}_deg"] = np.where(use,signed_angle(points[b]-points[a],points[c]-points[b],
                                                           basis[:,:,2]),np.nan)
    return measured


def source_slots():
    slots = {"motion_root":"motion_root","pelvis":"Hips","head":"Head","head_top":"HeadEnd","neck_base":"Neck",
             "lumbar_lower":"Spine1","lumbar_upper":"Spine2","jaw":"Jaw"}
    for side in "lr":
        slots.update({f"{point}_{side}":f"{slot}_{side.upper()}" for point,slot in (
            ("clavicle","Clavicle"),("upper_arm","UpperArm"),("forearm","LowerArm"),("wrist","Hand"),
            ("thigh","Thigh"),("shin","Calf"),("ankle","Foot"),("ball","Ball"),("toe_tip","ToeTip"),
            ("heel","Heel"),("eye","Eye"))})
        for digit in ("thumb","index","middle","ring","pinky"):
            for i in range(1,4):
                slots[f"{digit}_{i}_{side}"] = f"{digit.title()}{i}_{side.upper()}"
    return slots


def curve_match(a,b,ar,br,clock,first):
    valid = np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)
    result = {"paired_samples":int(valid.sum())}
    if len(a)<2 or not valid.all():
        return result
    steps = [np.linalg.norm(np.diff(p,axis=0),axis=1) for p in (a,b)]
    lengths = [float(s.sum()) for s in steps]
    progress = [np.r_[0.,np.cumsum(s)]/length for s,length in zip(steps,lengths)] if min(lengths)>.01 else None
    delta = (b-b[:1])-(a-a[:1])
    result.update(relative_path_length_m=lengths,
                  end_delta_source_m=(a[-1]-a[0]).tolist(),end_delta_v2_m=(b[-1]-b[0]).tolist(),
                  relative_displacement_mae_m=float(np.linalg.norm(delta,axis=1).mean()),
                  spacing_progress_mae=float(np.abs(progress[0]-progress[1]).mean()) if progress else None)
    for key in ar:
        good = np.isfinite(ar[key]).all(axis=1)&np.isfinite(br[key]).all(axis=1)
        result[key+"_vector_mae"] = float(np.linalg.norm(br[key][good]-ar[key][good],axis=1).mean()) if good.any() else None
    speed = [np.linalg.norm(r["velocity_mps"],axis=1) for r in (ar,br)]
    if progress and all(np.isfinite(s).any() for s in speed):
        peaks = [int(np.nanargmax(s)) for s in speed]
        if all(0 < p < len(a)-1 for p in peaks):
            result.update(speed_peak_frame_0=[first+p for p in peaks],
                          speed_peak_mps=[float(s[p]) for s,p in zip(speed,peaks)],
                          speed_peak_delta_s=float(clock[peaks[1]]-clock[peaks[0]]))
    return result


def angular_rates(values,clock):
    valid = np.isfinite(values)
    boundaries = np.flatnonzero(np.diff(np.r_[False,valid,False]))
    rates = np.full((len(clock),3),np.nan)
    for first,last in zip(boundaries[::2],boundaries[1::2]):
        if last-first>=3:
            t = slice(first,last)
            unwrapped = np.degrees(np.unwrap(np.radians(values[t])))
            for i,data in enumerate(derivatives(unwrapped,clock[t]).values()):
                margin = i+1
                if last-first>2*margin:
                    rates[first+margin:last-margin,i] = data[margin:-margin]
    return rates


def audit(case, out, start, end, take_index=0):
    spec = definition()
    ids = list(spec["joints"])+list(spec["markers"])
    plane_defs, angle_defs = rules(spec)
    folder = case/f"{take_index:03d}.umf"
    manifest = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    rig_hash = hash_definition(spec)
    if manifest["v2_rig_hash"]!=rig_hash:
        raise ValueError("The archived pose belongs to a different V2 rig definition")
    quality = json.loads((folder/"quality.json").read_text(encoding="utf8"))
    scale = quality["root_scale_by_leg"]
    with np.load(folder/"native.npz",allow_pickle=False) as a:
        clock = a["time"]
        src_names = a["names"].tolist()
        source_p = a["positions_m"]
    with np.load(folder/"v2.npz",allow_pickle=False) as a:
        dst_names = a["names"].tolist()
        world = a["world_m"]
        if not np.array_equal(clock,a["time"]) or not np.isfinite(clock).all() or np.any(np.diff(clock)<=0):
            raise ValueError("Expected strictly increasing, identical source and V2 sample clocks")
    if not 0<=start<=end<len(clock):
        raise ValueError("Invalid inclusive analysis window")
    contact_path, contact_clock, contact_key = "leg-intent.npz","time_s","refined_inferred_stance"
    if not (folder/contact_path).is_file():
        contact_path, contact_clock, contact_key = "motion.npz","source_timestamps_s","source_support"
    with np.load(folder/contact_path,allow_pickle=False) as a:
        if not np.array_equal(clock,a[contact_clock]):
            raise ValueError("Contact clock differs from pose clock")
        plant = a[contact_key].astype(bool)
    rig = json.loads((case/"source-rig.json").read_text(encoding="utf8"))
    joints = rig["joints"]
    src_basis = np.asarray(rig["body_basis"])
    slots = source_slots()
    # A short source spine can offer only one chest observation; do not reuse
    # that point as a lumbar pivot in the same curve.
    chest = next((s for s in ("Spine3","Spine2","Spine1") if s in joints),None)
    slots = {n:s for n,s in slots.items() if s!=chest}
    slots["chest"] = chest
    for side in "lr":
        if slots[f"ball_{side}"] not in joints:
            slots[f"ball_{side}"] = f"Toe_{side.upper()}"
    source_map = {n:joints[s]["node"] for n,s in slots.items() if s in joints}
    target_axes = {n:world[:,i,:3,:3] for i,n in enumerate(dst_names)}
    v2 = {n:world[:,i,:3,3] for i,n in enumerate(dst_names)}
    for n,d in spec["markers"].items():
        parent = d["parent"]
        v2[n] = v2[parent]+target_axes[parent]@d["local_position_m"]
    missing = np.full((len(clock),3),np.nan)
    src = {n:(source_p[:,src_names.index(source_map[n])]@src_basis)*scale
           if n in source_map else missing for n in ids}
    rest_axes = {n:np.asarray(d["reference_axes"]) for n,d in spec["joints"].items()}
    source_rest = {n:(np.asarray(joints[slots[n]]["bind_matrix"])[None,:3,3]@src_basis)*scale
                   if n in source_map else missing[:1] for n in ids}
    v2_rest = {n:np.asarray(d["reference_position_m"])[None,:] for n,d in spec["joints"].items()}
    for n,d in spec["markers"].items():
        parent = d["parent"]
        v2_rest[n] = v2_rest[parent]+rest_axes[parent]@d["local_position_m"]
    arrays = {"time_s":clock,"point_ids":np.asarray(ids),"plane_ids":np.asarray(list(plane_defs)),
              "contact_candidate_lr":plant,"frame_index_0":np.arange(len(clock))}
    focus = slice(start,end+1)
    observations, curves, references, report, path_data = {}, {}, {}, {}, {}
    upper = ("clavicle","upper_arm","forearm","wrist","palm","thumb","index","middle","ring","pinky")
    path_frames = {n:"chest_coronal" if n.startswith(upper) else "pelvis_coronal" for n in ids}
    for kind,points,orient,rest in (("source",src,None,source_rest),("v2",v2,target_axes,v2_rest)):
        points["ankle_midpoint"] = .5*(points["ankle_l"]+points["ankle_r"])
        rest["ankle_midpoint"] = .5*(rest["ankle_l"]+rest["ankle_r"])
        rest_seen = {n:np.isfinite(p).all(axis=1) for n,p in rest.items()}
        rest_poses = plane_frames(plane_defs,rest,rest_seen,
                                  {n:a[None] for n,a in rest_axes.items()} if orient is not None else None,
                                  rest_axes)
        references[kind] = define_measurements(angle_defs,rest,rest_seen,rest_poses)
        arrays[f"{kind}_reference_points_m"] = np.stack([rest[n][0] for n in ids])
        arrays[f"{kind}_reference_plane_origin_m"] = np.stack([p[0][0] for p in rest_poses.values()])
        arrays[f"{kind}_reference_plane_axes_xyz"] = np.stack([p[1][0] for p in rest_poses.values()])
        arrays[f"{kind}_reference_plane_state"] = np.array([p[3][0] for p in rest_poses.values()])
        observed = {n:np.isfinite(points[n]).all(axis=1) for n in ids}
        observed["ankle_midpoint"] = observed["ankle_l"]&observed["ankle_r"]
        poses = plane_frames(plane_defs,points,observed,orient=orient,rest_axes=rest_axes)
        angles = define_measurements(angle_defs,points,observed,poses)
        observations[kind] = poses
        curves[kind] = angles
        paths = []
        for n,reference in path_frames.items():
            origin,basis,valid,_ = poses[reference]
            p = np.einsum("fi,fij->fj",points[n]-origin,basis)
            paths.append(np.where((valid&observed[n])[:,None],p,np.nan))
        paths = np.stack(paths,axis=1)
        rates = derivatives(paths,clock)
        velocity, acceleration = rates["velocity_mps"], rates["acceleration_mps2"]
        speed = np.linalg.norm(velocity,axis=-1)
        curvature = np.divide(np.linalg.norm(np.cross(velocity,acceleration),axis=-1),speed**3,
                              out=np.full_like(speed,np.nan),where=speed>.01)
        step = np.linalg.norm(np.diff(paths,axis=0),axis=-1)
        arrays[f"{kind}_relative_points_m"] = paths.astype("f4")
        arrays[f"{kind}_relative_spacing_m"] = np.vstack((np.full(len(ids),np.nan),step)).astype("f4")
        arrays[f"{kind}_relative_curvature_inv_m"] = curvature.astype("f4")
        for name,data in rates.items():
            arrays[f"{kind}_relative_{name}"] = data.astype("f4")
        path_data[kind] = paths[focus],{key:value[focus] for key,value in rates.items()}
        arrays[f"{kind}_points_m"] = np.stack([points[n] for n in ids],axis=1).astype("f4")
        arrays[f"{kind}_point_observed"] = np.stack([observed[n] for n in ids],axis=1)
        for f,j in (("origin_m",0),("axes_xyz",1),("valid_geometry",2),("state",3)):
            arrays[f"{kind}_plane_{f}"] = np.stack([row[j] for row in poses.values()],axis=1)
        for n,value in angles.items():
            arrays[f"{kind}_{n}"] = value
        rate_names = [n for n in angles if "_pole_step_" not in n]
        arrays[f"{kind}_angle_rates"] = np.stack([angular_rates(angles[n],clock) for n in rate_names],axis=1).astype("f4")
    arrays["angle_rate_ids"] = np.asarray(rate_names)
    angle_rows = {"frame_0":np.arange(start,end+1),"time_s":clock[focus],
                  "inferred_contact_l":plant[focus,0],"inferred_contact_r":plant[focus,1]}
    for n,left in curves["source"].items():
        u,v = left[focus],curves["v2"][n][focus]
        use = np.isfinite(u)&np.isfinite(v)
        delta = (v-u+180.)%360.-180.
        refs = [float(references[k][n][0]) for k in ("source","v2")]
        change = ((delta[use]-delta[use][0]+180.)%360.-180.) if use.any() else np.empty(0)
        ref_change = (delta[use]-(refs[1]-refs[0])+180.)%360.-180. if all(np.isfinite(refs)) else np.empty(0)
        report[n] = {"source_samples":int(np.isfinite(u).sum()),"v2_samples":int(np.isfinite(v).sum()),
                     "paired_samples":int(use.sum()),"paired_mae_deg":float(np.abs(delta[use]).mean()) if use.any() else None,
                     "first_paired_sample_delta_mae_deg":float(np.abs(change).mean()) if change.size else None,
                     "reference_deg":[r if np.isfinite(r) else None for r in refs],
                     "reference_delta_mae_deg":float(np.abs(ref_change).mean()) if ref_change.size else None,
                     "v2_abs_max_deg":float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else None,
                     "v2_abs_peak_frame_0":start+int(np.nanargmax(np.abs(v))) if np.isfinite(v).any() else None}
        angle_rows[f"source_{n}"] = u
        angle_rows[f"v2_{n}"] = v
    (a,ar),(b,br) = path_data["source"],path_data["v2"]
    path_rows = {n:curve_match(a[:,i],b[:,i],{k:d[:,i] for k,d in ar.items()},{k:d[:,i] for k,d in br.items()},
                               clock[focus],start) for i,n in enumerate(ids)}
    for side in "lr":
        for chain in ("arm","leg"):
            names = spec["chains"][f"{chain}_basic_{side}"]["points"]
            end_point = names[-1]
            i = ids.index(end_point)
            spans = [float(np.linalg.norm(np.diff(np.stack([p[n][0] for n in names]),axis=0),axis=1).sum())
                     for p in (source_rest,v2_rest)]
            if min(spans)>1e-5 and path_rows[end_point]["paired_samples"]==len(a):
                u,v = a[:,i]/spans[0],b[:,i]/spans[1]
                path_rows[end_point]["relative_displacement_mae_chain_lengths"] = float(
                    np.linalg.norm((v-v[:1])-(u-u[:1]),axis=1).mean())
    for n in ("pelvis","chest","head","forearm_l","wrist_l","forearm_r","wrist_r","shin_l","ankle_l","shin_r","ankle_r"):
        i = ids.index(n)
        for kind,(_,rates) in path_data.items():
            angle_rows[f"{kind}_{n}_relative_speed_mps"] = np.linalg.norm(rates["velocity_mps"][:,i],axis=1)
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"chain-plane-registry.json",
               {"schema":"motion-bridge.chain-planes@2","source_to_v2_scale":scale,
                "v2_rig_hash":rig_hash,"source_sha256":manifest["source_sha256"],
                "point_ids":ids,"source_node_for_v2_point":source_map,"planes":plane_defs,
                "point_evidence":{"source":"mapped FBX bone points","v2_joints":"solved or held FK",
                                  "source_cst_role":{n:slots[n] for n in source_map},
                                  "v2_markers":{n:d["parent"] for n,d in spec["markers"].items()}},
                "references":{"source":"native bind, not a T-pose conversion","v2":"authored neutral"},
                "contact_candidate_source":f"{contact_path}:{contact_key}",
                "relative_path_frame":path_frames,
                "angle_rate_columns":["deg/s","deg/s^2","deg/s^3"],
                "angles_serial_flexion_points":angle_defs,"angle_extras":{
                    "pole_step":"signed pole change after transporting the previous chord, both geometric samples required",
                    "knee_ground_heading":"ground intersection of the knee plane, signed by the bend direction",
                    "toe_vs_knee":"knee plane ground heading and signed out-of-plane angle, toe points required",
                    "foot_pitch_in_knee_plane":"heel-to-toe axis projected in knee plane, positive toward up",
                    "knee_ankle_toe_in_knee_plane":"shin to ankle-to-toe projected in knee plane, same polarity",
                    "foot_ground_yaw":"world forward to projected heel-to-toe axis, Y-up",
                    "ankle_forefoot":"ankle-to-ball or toe-root proxy, never heel-to-toe evidence",
                    "body_line":"head minus pelvis projected to frontal/sagittal planes",
                    "ankle_hip_pelvis_XZ":"ankle–hip–pelvis projection with hip as pivot"},
                "plane_state":{"0":"unsupported_or_degenerate","1":"geometric","2":"V2_authored_axes_fallback"},
                "plane_axes_format":"columns [primary, secondary, normal]","authored_chains":spec["chains"]})
    write_json(out/"angle-match.json",
               {"source_fbx":str((case/"source.fbx").resolve()),"v2_fbx":str((case/"v2.fbx").resolve()),
                "take":quality["take"],"focus_inclusive_0_based":[start,end],"frames_full":len(clock),"point_count":len(ids),
                "contact_candidate_frames_lr":plant[focus].sum(axis=0).tolist(),
                "plane_count":len(plane_defs),"angle_series_count":len(curves["v2"]),
                "focus_times_s":[float(clock[start]),float(clock[end])],
                "planes":{k:{n:{"geometry":int(a[2][focus].sum()),"authored_fallback":int((a[3][focus]==2).sum())}
                             for n,a in rows.items()} for k,rows in observations.items()},
                "angle_metrics":report,"curve_matches":path_rows})
    np.savez_compressed(out/"chain-planes.npz",**arrays)
    with (out/f"angles-{start}-{end}.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(angle_rows)
        writer.writerows(zip(*angle_rows.values()))
    return len(plane_defs),len(curves["v2"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",type=Path)
    parser.add_argument("destination",type=Path,help="Output folder, or the prior report in the legacy three-path form")
    parser.add_argument("legacy_output",type=Path,nargs="?",help="Output folder in the legacy three-path form")
    parser.add_argument("--take-index",type=int,default=0)
    parser.add_argument("--first",type=int,default=790)
    parser.add_argument("--last",type=int,default=850)
    args = parser.parse_args()
    print(audit(args.case,args.legacy_output or args.destination,args.first,args.last,args.take_index))


if __name__ == "__main__":
    main()
