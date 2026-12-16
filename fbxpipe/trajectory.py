"""Compare reference planes and independently fit SDK limb tracks to source motion."""
import numpy as np

from fbxpipe.alignment import CHAINS, is_authored_male170, strict_pose_report, strict_tpose
from fbxpipe.core import q_from_fbx_matrix, t_from_fbx_matrix, time_from_ticks
from fbxpipe.foot_orientation import FOOT_SLOTS, expected_feet
from fbxpipe.solver import (BODY_GUIDES, PLANE_MIN, SLOTS, angle, body_directions, matrices, perpendicular,
                           derivatives, relative_pelvis_displacement, signed_angle, swing, target_arm, unit)


def rotation_error(a, b):
    relative = a.swapaxes(-1, -2) @ b
    cosine = (np.trace(relative, axis1=-2, axis2=-1) - 1.) / 2.
    return np.degrees(np.arccos(np.clip(cosine, -1., 1.)))


def heading_error(a, b):
    """Signed +Z heading error; heading is undefined for a vertical sole axis."""
    a, b = a[..., [0, 2], 2], b[..., [0, 2], 2]
    signed = np.arctan2(a[..., 1]*b[..., 0]-a[..., 0]*b[..., 1], np.sum(a*b, axis=-1))
    return np.where(np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1) > 1e-6, np.degrees(signed), np.nan)


def foot_readback(controls, rig, rotations):
    summary, arrays = {}, {}
    expected = expected_feet(rig, controls)
    for j, slot in enumerate(FOOT_SLOTS):
        i = rig.ids.get(slot)
        if i not in expected:
            continue
        desired, use = expected[i]
        axes = rig.foot_frames[slot]
        wanted = rig.basis.T @ desired @ axes
        measured = rig.basis.T @ rotations(i) @ axes
        angle_error = rotation_error(wanted, measured)
        yaw = heading_error(wanted, measured)
        headings = np.abs(yaw[use & np.isfinite(yaw)])
        confidence = controls.get("foot_toe_fit_confidence", np.zeros((len(use), 2)))[:, j]
        summary[slot] = {"observed_frames": int(use.sum()), "target": rig.slots[slot],
                         "source_method": str(controls["foot_orientation_method"][j]),
                         "source_toe_roots": int(controls["foot_toe_root_count"][j]),
                         "toe_rigid_fit_frames": int(np.count_nonzero(use & (confidence >= .5))),
                         "target_method": rig.foot_methods[slot],
                         "max_orientation_error_deg": float(angle_error[use].max()) if use.any() else None,
                         "max_heading_error_deg": float(headings.max()) if headings.size else None}
        arrays.update({f"{slot}_orientation_valid": use, f"{slot}_orientation_error_deg": angle_error,
                       f"{slot}_heading_error_deg": yaw, f"{slot}_expected_sole_axes": wanted,
                       f"{slot}_readback_sole_axes": measured})
    return summary, arrays


def tpose_comparison(source, target, guide=None):
    src_world, src_anatomical, src_evidence = strict_tpose(source.skeleton, source.slots, guide=guide)
    authored = is_authored_male170(target.skeleton.names)
    if authored:
        dst_world, dst_anatomical = target.bind, target.bind.copy()
        for slot,i in target.ids.items():
            dst_anatomical[i,:3,:3] = target.bind[i,:3,:3] @ target.calibration[slot]
        target_quality = {"reference_pose_mode": "authored_fbx_rest", "checked_joints": len(target.skeleton.names)}
    else:
        dst_world, dst_anatomical, dst_evidence = strict_tpose(target.skeleton, target.slots)
        target_quality = strict_pose_report(dst_anatomical, target.slots, target.skeleton.names, dst_evidence)
    result = {}
    for label, chain in CHAINS.items():
        if label not in source.reference_planes or label not in target.reference_planes:
            result[label] = {"available": False}
            continue
        a, b = source.reference_planes[label], target.reference_planes[label]
        si, ti = ([rig.ids[s] for s in chain] for rig in (source, target))
        sp, tp = src_world[si, :3, 3], dst_world[ti, :3, 3]
        a_strict = src_anatomical[si[0], :3, :3]
        b_strict = dst_anatomical[ti[0], :3, :3]

        def reference(entry):
            return {"flexion_deg": entry["flexion_deg"], "plane_reliable": entry["reliable"],
                    "measured_pole": entry["pole"].tolist() if entry["reliable"] else None,
                    "convention_pole_in_native_pose": entry["convention_pole"].tolist(),
                    "measured_pole_vs_convention_deg": float(angle(entry["pole"], entry["convention_pole"]))
                    if entry["reliable"] else None,
                    "axial_neutral_deg": np.degrees(entry["roll_rad"]).tolist() if entry["reliable"] else None}

        source_chord = unit(a["points_m"][2] - a["points_m"][0])
        target_chord = unit(b["points_m"][2] - b["points_m"][0])
        cross_rig = (float(angle(swing(source_chord, target_chord) @ a["pole"], b["pole"]))
                     if a["reliable"] and b["reliable"] else None)
        result[label] = {"available": True, "source_nodes": [source.slots[s] for s in chain],
                         "target_nodes": [target.slots[s] for s in chain],
                         "source_native": reference(a), "target_native": reference(b),
                         "native_pole_difference_after_chord_alignment_deg": cross_rig,
                         "strict": {"source_measured_pole": None, "target_measured_pole": None,
                                    "source_convention_pole": a_strict[:, 1].tolist(),
                                    "target_convention_pole": b_strict[:, 1].tolist(),
                                    "convention_pole_difference_deg": float(angle(a_strict[:, 1], b_strict[:, 1])),
                                    "segment_direction_difference_deg": angle(np.diff(sp, axis=0), np.diff(tp, axis=0)).tolist(),
                                    "source_proximal_relative_points_m": (sp-sp[0]).tolist(),
                                    "target_proximal_relative_points_m": (tp-tp[0]).tolist(),
                                    "source_segment_lengths_m": np.linalg.norm(np.diff(sp, axis=0), axis=-1).tolist(),
                                    "target_segment_lengths_m": np.linalg.norm(np.diff(tp, axis=0), axis=-1).tolist(),
                                    "native_joint_axes_difference_deg": rotation_error(src_world[si, :3, :3],
                                                                                         dst_world[ti, :3, :3]).tolist()}}
        if label in source.guided_limbs:
            result[label]["source_transfer_neutral"] = {"method": "biped_tpose_reference",
                "axial_neutral_deg": np.degrees(source.guided_limbs[label]).tolist()}
    return {"space": "character_reference_m", "source_rig_hash": source.rig_hash,
            "target_rig_hash": target.rig_hash, "chains": result,
            **({"tpose_guide": guide} if guide is not None else {}),
            "source_strict_quality": strict_pose_report(src_anatomical, source.slots, source.skeleton.names, src_evidence),
            "target_strict_quality": target_quality}


def raw_roll(quaternion):
    return 2 * np.arctan2(quaternion[..., 0], quaternion[..., 3])


def source_trajectory(controls):
    clock = controls["timestamps"]
    points = controls["limb_points_m"]
    relative = points - points[:, :, :1]
    relative_derivatives = derivatives(relative, clock)
    speed = np.linalg.norm(relative_derivatives["velocity_mps"], axis=-1)
    indexes = [SLOTS.index(slot) for slot in BODY_GUIDES]
    body = controls["fk_positions_m"][:, indexes]
    body_valid = controls["valid"][:, indexes].astype(bool)
    body_derivatives = derivatives(body, clock)
    arrays = {"timestamps": clock, "chains": np.asarray(tuple(CHAINS)), "source_points_m": points,
              "source_proximal_relative_m": relative, "source_relative_speed_mps": speed,
              "body_slots": np.asarray(BODY_GUIDES), "source_body_points_m": body, "source_body_valid": body_valid,
              **{f"source_{key}": value for key, value in derivatives(points, clock).items()},
              **{f"source_relative_{key}": value for key, value in relative_derivatives.items()},
              **{f"source_body_{key}": value for key, value in body_derivatives.items()},
              "source_base_displacement_m": controls["root_displacement_m"],
              "limb_pole": controls["limb_pole"], "limb_plane_normal": controls["limb_plane_normal"],
              "limb_valid": controls["limb_valid"], "limb_pole_observed": controls["limb_pole_observed"],
              "limb_plane_confidence": controls["limb_plane_confidence"],
              "stable_arm_plane_y": matrices(controls["arm_plane_xyzw"])[..., :, 1],
              "source_roll_deg": np.degrees(np.unwrap(raw_roll(controls["limb_roll_xyzw"]), axis=0)),
              "source_roll_delta_deg": np.degrees(np.unwrap(raw_roll(controls["arm_roll_delta_xyzw"]), axis=0))}
    report = {}
    for k, label in enumerate(CHAINS):
        valid = controls["limb_valid"][:, k].astype(bool)
        seen = controls["limb_pole_observed"][:, k].astype(bool)
        travel = np.diff(relative[:, k], axis=0)
        pair = valid[:-1] & valid[1:]
        pole_pair = seen[:-1] & seen[1:]
        pole_step = angle(arrays["limb_plane_normal"][:-1, k], arrays["limb_plane_normal"][1:, k])
        report[label] = {"valid_frames": int(valid.sum()), "observed_plane_frames": int(seen.sum()),
                         "relative_path_length_m": np.linalg.norm(travel[pair], axis=-1).sum(axis=0).tolist(),
                         "max_relative_speed_mps": speed[valid, k].max(axis=0, initial=0).tolist(),
                         "max_observed_plane_step_deg": float(pole_step[pole_pair].max(initial=0)),
                         "source_arm_neutral_roll_deg": np.degrees(controls["arm_neutral_roll_rad"][k]).tolist(),
                         "source_arm_neutral_method": controls["arm_neutral_method"][k].tolist()}
    if "spine_positions_m" in controls:
        spine = controls["spine_positions_m"]
        arrays.update(source_spine_u=controls["spine_u"], source_spine_points_m=spine, source_spine_valid=controls["spine_valid"],
                      **{f"source_spine_{key}": value for key, value in derivatives(spine, clock).items()})
    if "relative_limb_points_m" in controls:
        points = controls["relative_limb_points_m"]
        arrays.update(source_parent_relative_limb_m=points,
                      source_parent_relative_limb_rest_m=controls["relative_reference_limb_points_m"],
                      **{f"source_parent_relative_limb_{key}": value for key, value in derivatives(points, clock).items()})
    body_report = {slot: {"valid_frames": int(mask.sum()),
                          **{f"max_{key}": float(np.linalg.norm(values[mask, i], axis=-1).max(initial=0.))
                             for key, values in body_derivatives.items()}}
                   for i, (slot, mask) in enumerate(zip(BODY_GUIDES, body_valid.T)) if mask.any()}
    return {"frames": len(clock), "space": "character_reference_m", "chains": report, "body_points": body_report}, arrays


def fit_trajectory(controls, rig, targets, segment_frames, relative_targets=None):
    """Fit target-shaped curves to measured source directions, independently of solved transforms."""
    report, arrays = source_trajectory(controls)
    clock = controls["timestamps"]
    for k, (label, chain) in enumerate(CHAINS.items()):
        if label not in targets or not controls["limb_valid"][:, k].any():
            continue
        src = arrays["source_proximal_relative_m"][:, k]
        valid = controls["limb_valid"][:, k].astype(bool)
        target = targets[label] @ rig.basis
        relative = target - target[:, :1]
        lengths = np.linalg.norm(np.diff(rig.rest[[rig.ids[s] for s in chain]], axis=0), axis=-1)
        if relative_targets is not None and label in relative_targets:
            projected, solved = relative_targets[label]
            expected = (projected - projected[:, :1]) @ rig.basis
            valid &= solved
        else:
            expected = np.concatenate((np.zeros_like(src[:, :1]),
                                       np.cumsum(unit(np.diff(src, axis=1)) * lengths[:, None], axis=1)), axis=1)
        if not valid.any():
            continue
        error = np.linalg.norm(relative-expected, axis=-1)
        curve_derivatives = derivatives(relative, clock)
        expected_derivatives = derivatives(expected, clock)
        s, t = unit(np.diff(expected, axis=1)), unit(np.diff(relative, axis=1))
        tn = np.cross(t[:, 0], t[:, 1])
        sn = np.cross(s[:, 0], s[:, 1]) if relative_targets is not None else controls["limb_plane_normal"][:, k]
        seen = (np.linalg.norm(sn, axis=-1) >= PLANE_MIN if relative_targets is not None else
                controls["limb_pole_observed"][:, k].astype(bool)) & valid
        represented = np.linalg.norm(tn, axis=-1) >= PLANE_MIN/2
        compare = seen & represented
        plane_error = angle(sn, tn)
        rms = np.sqrt(np.mean(error[valid]**2, axis=0))
        peak = error[valid].max(axis=0)
        stats = report["chains"][label]
        stats.update(point_rms_m=rms.tolist(), point_max_m=peak.tolist(),
                     **{key.replace("_", "_rms_", 1):
                        np.sqrt(np.mean(np.sum((values-expected_derivatives[key])[valid]**2, axis=-1), axis=0)).tolist()
                        for key, values in curve_derivatives.items()},
                     target_segment_lengths_m=lengths.tolist(),
                     max_segment_direction_deg=float(angle(s, t)[valid].max(initial=0)),
                     missing_planes=int((seen & ~represented).sum()),
                     inverted_planes=int((compare & (plane_error > 90)).sum()),
                     max_plane_error_deg=float(plane_error[compare].max(initial=0)))
        stats["fit_passed"] = bool(peak.max() <= .001 and stats["max_segment_direction_deg"] <= .1
                                   and not stats["missing_planes"] and not stats["inverted_planes"]
                                   and stats["max_plane_error_deg"] <= 1.)
        arrays.update({f"{label}_target_points_m": target, f"{label}_target_relative_m": relative,
                       f"{label}_expected_relative_m": expected, f"{label}_position_residual_m": error,
                       **{f"{label}_target_{key}": values for key, values in curve_derivatives.items()},
                       **{f"{label}_expected_{key}": values for key, values in expected_derivatives.items()},
                       f"{label}_plane_error_deg": np.where(compare, plane_error, np.nan)})
        if label.startswith("arm") and relative_targets is None:
            calibration = np.array([rig.calibration[s] for s in chain])
            calibrated = rig.basis.T @ segment_frames[label] @ calibration
            arm = calibrated[:, :2]
            raw_plane_y = unit(perpendicular(controls["limb_pole"][:, k, None], t))
            roll = signed_angle(raw_plane_y, arm[..., :, 1], t)
            wanted = rig.basis.T @ target_arm(rig, controls, label, k)
            deviation = rotation_error(wanted, arm)
            source = matrices(controls["fk_anatomy_xyzw"][:, [SLOTS.index(s) for s in chain[1:]]])
            source_wrist = source[:, 0].transpose(0, 2, 1) @ source[:, 1]
            target_wrist = calibrated[:, 1].transpose(0, 2, 1) @ calibrated[:, 2]
            wrist_error = rotation_error(source_wrist, target_wrist)
            reference = rig.reference_planes[label]
            target_neutral = reference["roll_rad"] if reference["reliable"] else np.zeros(2)
            stats.update(target_arm_neutral_roll_deg=np.degrees(target_neutral).tolist(),
                         applied_neutral_change_deg=np.degrees(signed_angle_delta(target_neutral, controls["arm_neutral_roll_rad"][k])).tolist(),
                         max_arm_anatomical_fit_deg=deviation[valid].max(axis=0).tolist(),
                         max_forearm_relative_wrist_error_deg=float(wrist_error[valid].max()))
            arrays[f"{label}_target_roll_deg"] = np.where(seen[:, None], np.degrees(roll), np.nan)
            arrays[f"{label}_arm_anatomical_residual_deg"] = deviation
            arrays[f"{label}_forearm_relative_wrist_error_deg"] = wrist_error
    return report, arrays


def signed_angle_delta(target, source):
    return (target-source+np.pi) % (2*np.pi) - np.pi


def readback_fit(file, take, ticks, controls, rig, selected=CHAINS, *, body_only=False, relative_targets=None,
                 aligned_spine=None):
    file.set_stack(file.take(take))
    times = list(map(time_from_ticks, ticks))
    axes = file.axis_to_canonical()
    points, frames = {}, {}
    for label, chain in CHAINS.items():
        if label not in rig.reference_planes or label not in selected:
            continue
        nodes = [file.bone_by_name[rig.slots[slot]].node for slot in chain]
        points[label] = np.array([[t_from_fbx_matrix(node.EvaluateGlobalTransform(time)) for node in nodes]
                                  for time in times]) @ axes.T * file.meters_per_unit
        if label.startswith("arm"):
            orientations = [[q_from_fbx_matrix(node.EvaluateGlobalTransform(time)) for node in nodes] for time in times]
            frames[label] = axes @ matrices(orientations) @ axes.T
    report, arrays = fit_trajectory(controls, rig, points, frames, relative_targets)
    if body_only:
        slots = [slot for slot in BODY_GUIDES if slot in rig.ids]
        ids = {rig.ids[slot] for slot in slots}
        guides = body_directions(rig, controls)
        ids.update(guides)
        ids.update(child for child, _, _, _, _ in guides.values())
        clock = controls["timestamps"]
        samples = {}
        for i in sorted(ids):
            node = file.bone_by_name[rig.skeleton.names[i]].node
            samples[i] = np.array([t_from_fbx_matrix(node.EvaluateGlobalTransform(t)) for t in times]) @ axes.T * file.meters_per_unit
        body = np.stack([samples[rig.ids[slot]] for slot in slots], axis=1)
        arrays.update(target_body_slots=np.asarray(slots), target_body_points_m=body,
                      **{f"target_body_{key}": value for key, value in derivatives(body, clock).items()})
        direction_report = {}
        parent_rotation = {}
        def sampled_rotation(i):
            if i not in parent_rotation:
                node = file.bone_by_name[rig.skeleton.names[i]].node
                parent_rotation[i] = axes @ matrices([q_from_fbx_matrix(node.EvaluateGlobalTransform(t))
                                                       for t in times]) @ axes.T
            return parent_rotation[i]
        for i, (child, turn, valid, source, _) in guides.items():
            if aligned_spine and i in aligned_spine:
                valid = valid & ~aligned_spine[i]
            if not valid.any():
                continue
            name = rig.skeleton.names[i]
            parent = rig.parents[i]
            basis = sampled_rotation(parent) @ rig.bind[parent, :3, :3].T @ rig.basis
            edge = (rig.rest[child] - rig.rest[i]) @ rig.basis
            desired = (basis @ turn) @ edge
            observed = samples[child] - samples[i]
            errors = derivatives(observed-desired, clock)
            direction_report[name] = {"child": rig.skeleton.names[child], "source_guide": source,
                                      "valid_frames": int(valid.sum()),
                                      "max_direction_deg": float(angle(observed[valid], desired[valid]).max(initial=0.)),
                                      **{f"rms_{key}": float(np.sqrt(np.mean(np.sum(value[valid]**2, axis=-1))))
                                         for key, value in errors.items()}}
            arrays[f"body_edge_{name}_target_m"] = observed
            arrays[f"body_edge_{name}_expected_m"] = desired
        report["body_direction_fit"] = direction_report
        report["body_direction_fit_passed"] = all(
            row["max_direction_deg"] <= .1 for row in direction_report.values())
        report["foot_orientation"], foot_arrays = foot_readback(controls, rig, sampled_rotation)
        if "foot_inferred_plant" in controls:
            arrays["source_inferred_plant"] = controls["foot_inferred_plant"]
        if "clean_limb_points_m" in controls:
            before = controls["limb_points_m"]-controls["limb_points_m"][:, :, :1]
            after = controls["clean_limb_points_m"]-controls["clean_limb_points_m"][:, :, :1]
            report["source_derivative_cleanup"] = {}
            for key, label, raw, clean in (("limb", "chain_relative", before, after),
                                           ("pelvis", "root_travel", controls["relative_root_displacement_m"],
                                            controls["clean_root_displacement_m"])):
                changed = np.any(np.abs(clean-raw) > 1e-9, axis=tuple(range(1, raw.ndim)))
                summary = {"space": label, "changed_frames": int(changed.sum()),
                           "max_correction_m": float(np.linalg.norm(clean-raw, axis=-1).max())}
                for stage, values in (("before", raw), ("after", clean)):
                    for quantity, rates in derivatives(values, clock).items():
                        arrays[f"source_{key}_{stage}_{quantity}"] = rates
                        if quantity != "velocity_mps":
                            summary[f"{stage}_rms_{quantity}"] = float(np.sqrt(np.mean(rates**2)))
                report["source_derivative_cleanup"][key] = summary
        arrays.update(foot_arrays)
        report["foot_orientation_fit_passed"] = all(
            row["max_orientation_error_deg"] is None or row["max_orientation_error_deg"] <= 1.
            for row in report["foot_orientation"].values())
        slots_ = ("UpperArm_L", "UpperArm_R", "Spine3")
        if all(slot in rig.ids for slot in slots_):
            left, right, chest = (rig.ids[slot] for slot in slots_)
            chest_lateral = rig.bind[chest, :3, :3].T @ rig.basis[:, 0]
            axis = sampled_rotation(chest) @ chest_lateral
            width = np.einsum("fi,fi->f", samples[left]-samples[right], axis)
            report["shoulder_attachment_width_m"] = {"bind": float((rig.rest[left]-rig.rest[right]) @ rig.basis[:, 0]),
                                                     "min": float(width.min()), "median": float(np.median(width)),
                                                     "max": float(width.max())}
            arrays["chest_local_shoulder_width_m"] = width
        report["fit_reference"] = "source_motion_in_target_rest_and_parent_frames"
        pelvis = rig.ids.get("Hips", rig.root)
        delta = samples[pelvis] - samples[pelvis][0]
        expected, scale = relative_pelvis_displacement(rig, controls)
        report["pelvis_relative_curve_max_error_m"] = float(np.linalg.norm(delta-expected, axis=-1).max())
        report["pelvis_travel_scale_from_leg_lengths"] = scale
        arrays.update(target_pelvis_displacement_m=delta, expected_pelvis_displacement_m=expected)
    return report, arrays
