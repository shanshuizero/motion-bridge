"""Apply a versioned UMF edit to a fresh take in an existing FBX scene."""
import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fbxpipe.alignment import CHAINS, is_authored_male170
from fbxpipe.solver import RECIPE, Rig, extract, resample, solve, verify_replay
from fbxpipe.core import (FbxFile, fbx_matrix_np,
                          last_sample_index, q_from_fbx_matrix, ticks_per_second, time_from_ticks)
from fbxpipe.library import archive_native, archive_solver, fingerprint, style_report, verify_solver_archive, write_json
from fbxpipe.pipeline import _read_modules, cst_slot_nodes
from fbxpipe.readers import SourceClip, read_fbx
from fbxpipe.trajectory import readback_fit
from fbxpipe.writer_full import create_take, export_scene, write_curves, write_pose_tracks
from umf.core import q_axis_angle, q_conj, q_from_matrix, q_from_to, q_mul, q_slerp, q_to_matrix
from umf.contacts import lock_foot_contacts
from umf.io import UMFDocument, build_umf
from umf.profile import CharacterProfile
from umf.semantic import resolve


ARMS = {side: {f"{part}_{side}" for part in ("Clavicle", "UpperArm", "LowerArm", "Hand")}
        for side in "LR"}


def _mask(mask, skeleton):
    arms = ARMS["L"] | ARMS["R"]
    masks = {"all": set(skeleton.names), "left_arm": ARMS["L"], "right_arm": ARMS["R"],
             "upper_body": arms | {"Spine1", "Spine2", "Spine3", "Neck", "Head"},
             "lower_body": {f"{part}_{side}" for side in "LR" for part in ("Thigh", "Calf", "Foot", "Ball", "Toe", "Heel")}}
    if isinstance(mask, str):
        if mask not in masks:
            raise ValueError(f"Unknown mask {mask!r}")
        return masks[mask]
    if isinstance(mask, list) and mask and all(n in skeleton.index for n in mask):
        return set(mask)
    raise ValueError("Mask must be a preset or a nonempty list of CST slots")


def _range(value, size):
    value = [0, size] if value is None else value
    if (not isinstance(value, (list, tuple)) or len(value) != 2 or
            any(type(n) is not int for n in value) or not 0 <= value[0] < value[1] <= size):
        raise ValueError(f"Invalid half-open range {value!r} for {size} frames")
    return value


def _time_end(times, end, fps):
    return float(times[end]) if end < len(times) else float(times[-1] + 1 / fps)


def _sample_clip(clip, time, start, end):
    available = clip.time[start:end]
    where = np.clip(time, available[0], available[-1])
    left = np.searchsorted(available, where, side="right") - 1
    right = np.minimum(left + 1, len(available) - 1)
    span = available[right] - available[left]
    weight = np.divide(where - available[left], span, out=np.zeros_like(where), where=span > 0)
    p, q = clip.positions[start:end], clip.rotations[start:end]
    positions = p[left] * (1 - weight[:, None, None]) + p[right] * weight[:, None, None]
    rotations = np.array([[q_slerp(qa, qb, float(w)) for qa, qb in zip(q[i], q[j])]
                         for i, j, w in zip(left, right, weight)])
    valid = None
    if clip.valid_mask is not None:
        segment = clip.valid_mask[start:end].astype(bool)
        valid = (segment[left] | (weight[:, None] == 1)) & (segment[right] | (weight[:, None] == 0))
    return SourceClip(clip.name, clip.skeleton, time, positions, rotations, clip.fps, valid_mask=valid)


def _style(doc, slots, config, first, end):
    skeleton = doc.skeleton()
    lr = doc.local_rotation.copy()
    strength = float(config.get("strength", 1.0))
    arm = float(config.get("arm_swing_scale", 1.0))
    degrees = float(config.get("lean_degrees", 0.0))
    if not np.isfinite([strength, arm, degrees]).all() or not 0 <= strength <= 1 or arm <= 0:
        raise ValueError("Invalid style strength, arm scale or lean angle")
    rt = doc.root_translation[first:end]
    rr = doc.root_rotation[first:end]
    shifts = doc.local_translation[first:end] if doc.local_translation is not None else None
    worlds, pos = skeleton.fk_sequence(lr[first:end], rt, rr, shifts)

    def rotate(node, corrections):
        i = skeleton.index[node]
        joint = skeleton.joints[i]
        parent = skeleton.index[joint.parent]
        for frame, q in enumerate(corrections):
            base = q_from_matrix(worlds[frame, parent, :3, :3])
            actual = q_from_matrix(worlds[frame, i, :3, :3])
            lr[first + frame, i] = q_mul(q_conj(joint.rest_q), q_mul(q_conj(base), q_mul(q, actual)))

    if strength and degrees and "Spine1" in slots:
        lean = q_axis_angle("X", np.radians(degrees * strength))
        rotate("Spine1", [q_mul(q_mul(q, lean), q_conj(q)) for q in rr])
        worlds, pos = skeleton.fk_sequence(lr[first:end], rt, rr, shifts)
    if strength and arm != 1.0:
        rest_worlds, _ = skeleton.fk()
        chest = skeleton.index["Spine3"]
        forward = (worlds[:, chest, :3, :3] @ rest_worlds[chest, :3, :3].T)[:, :, 2]
        for side in "LR":
            node, hand = f"UpperArm_{side}", f"Hand_{side}"
            if node not in slots:
                continue
            swing = pos[:, skeleton.index[hand]] - pos[:, skeleton.index[node]]
            z = np.sum(swing * forward, axis=1)
            desired = swing + forward * ((z - np.mean(z)) * (arm - 1.0) * strength)[:, None]
            rotate(node, [q_from_to(a, b) for a, b in zip(swing, desired)])
    return lr


def _segment_style(doc, first, end, *, rotations=None, roots=None):
    part = slice(first, end)
    report = style_report(replace(doc,
        local_rotation=(doc.local_rotation if rotations is None else rotations)[part],
        root_translation=(doc.root_translation if roots is None else roots)[part], root_rotation=doc.root_rotation[part],
        local_translation=None if doc.local_translation is None else doc.local_translation[part],
        valid_mask=None if doc.valid_mask is None else doc.valid_mask[part]))
    return report["metrics"]


def _target_mapping(skeleton, profile_path, modules=None):
    if profile_path:
        profile = CharacterProfile.load(profile_path)
        if profile.fingerprint != fingerprint(skeleton):
            raise ValueError("Target Profile does not match the target FBX")
        overrides = profile.mapping
    elif is_authored_male170(skeleton.names) or {"root", "pelvis", "spine_05", "FACIAL_C_FacialRoot"} <= set(skeleton.names):
        overrides = {n: s for s, n in cst_slot_nodes(skeleton.names, modules or _read_modules()).items() if n in skeleton.index}
        overrides["root"] = "motion_root"
    else:
        overrides = None
    mapping, report = resolve(skeleton, overrides=overrides)
    if report["missing_required"] or report["hierarchy_conflicts"]:
        raise ValueError(f"Cannot confirm target humanoid mapping: {report}")
    return mapping


def _bake_base(target, layer, output_ticks, base_ticks, base):
    """Bake evaluated FBX local TRS, including motion on non-skeleton parents."""
    if base is None:
        return
    ticks = [time_from_ticks(t) for t in base_ticks]
    output_times = [time_from_ticks(t) for t in output_ticks]
    old = target.scene.GetCurrentAnimationStack()
    target.set_stack(base)
    for node in target.nodes[1:]:
        for prop, evaluate in ((node.LclTranslation, node.EvaluateLocalTranslation),
                               (node.LclRotation, node.EvaluateLocalRotation),
                               (node.LclScaling, node.EvaluateLocalScaling)):
            values = np.array([tuple(evaluate(t))[:3] for t in ticks])
            if np.max(np.abs(values - np.asarray(tuple(prop.Get())))) > 1e-7:
                write_curves(layer, prop, output_times, values)
    target.set_stack(old)


def _local_tracks(target, wanted, nodes, base, base_ticks, weights, operation, available):
    basis = target.axis_to_canonical()
    wanted[:, :, :3, 3] = wanted[:, :, :3, 3] @ basis / target.meters_per_unit
    wanted[:, :, :3, :3] = basis.T @ wanted[:, :, :3, :3] @ basis
    index = {b.name: i for i, b in enumerate(target.bones)}
    rest = {n.GetUniqueID(): fbx_matrix_np(n.EvaluateGlobalTransform()) for n in target.nodes}
    if base is not None:
        target.set_stack(base)
    tracks = {}
    for name in nodes:
        node = target.bone_by_name[name].node
        parent = node.GetParent()
        ancestor = parent
        while ancestor is not None and ancestor.GetName() not in index:
            ancestor = ancestor.GetParent()
        if ancestor is None:
            parent_world = np.tile(rest[parent.GetUniqueID()] if parent else np.eye(4), (len(wanted), 1, 1))
        else:
            relation = np.linalg.solve(rest[ancestor.GetUniqueID()], rest[parent.GetUniqueID()])
            parent_world = wanted[:, index[ancestor.GetName()]] @ relation
        local = np.linalg.solve(parent_world, wanted[:, index[name]])
        if base is not None:
            original = [node.EvaluateLocalTransform(time_from_ticks(t)) for t in base_ticks]
            if operation == "append" and target.bone_by_name[name].parent is None:
                start = np.array(tuple(original[0].GetT())[:3])
                bias = q_to_matrix(q_from_fbx_matrix(original[0])) @ q_to_matrix(q_from_matrix(local[0, :3, :3])).T
                local[:, :3, 3] = (local[:, :3, 3] - local[0, :3, 3]) @ bias.T + start
                local[:, :3, :3] = bias @ local[:, :3, :3]
            for i, (matrix, weight) in enumerate(zip(original, weights * available[name])):
                q = q_slerp(q_from_fbx_matrix(matrix), q_from_matrix(local[i, :3, :3]), float(weight))
                local[i, :3, :3] = q_to_matrix(q)
                local[i, :3, 3] = np.array(tuple(matrix.GetT())[:3]) * (1 - weight) + local[i, :3, 3] * weight
        tracks[name] = node, local
    return tracks


def _verify_edit(path, take_name, ticks, original, base, base_ticks, tracks):
    worst_position = worst_angle = 0.0
    worst_node = worst_frame = None
    with FbxFile(path) as check:
        new = check.take(take_name)
        if check.take_ticks(new) != (ticks[0], ticks[-1]):
            raise RuntimeError("Output take span changed after SDK export")
        check.set_stack(new)
        if base:
            original.set_stack(base)
        time = [time_from_ticks(t) for t in ticks]
        prior = [time_from_ticks(t) for t in base_ticks]
        comparisons = [(name, bone.node, original.bone_by_name[name].node, tracks.get(name, {}))
                       for name, bone in check.bone_by_name.items() if base is not None or name in tracks]
        for i, t in enumerate(time):
            for name, node, source, changes in comparisons:
                if i in changes:
                    wanted = changes[i]
                    q = q_from_matrix(wanted[:3, :3])
                    p = wanted[:3, 3]
                else:
                    value = source.EvaluateLocalTransform(prior[i])
                    q = q_from_fbx_matrix(value)
                    p = np.array(tuple(value.GetT())[:3])
                got = node.EvaluateLocalTransform(t)
                worst_position = max(worst_position, float(np.linalg.norm(p - np.array(tuple(got.GetT())[:3]))) * check.meters_per_unit)
                dot = abs(float(np.dot(q, q_from_fbx_matrix(got))))
                angle = float(np.degrees(2 * np.arccos(np.clip(dot, 0, 1))))
                if angle > worst_angle:
                    worst_angle, worst_node, worst_frame = angle, name, i
        if worst_position > 0.001 or worst_angle > 1.0:
            raise RuntimeError(f"Output local pose mismatch: {worst_position:.6g} m, {worst_angle:.6g} deg "
                               f"at {worst_node!r}, frame {worst_frame}")
        if not set(original.stack_names()) <= set(check.stack_names()):
            raise RuntimeError("Existing FBX takes were lost during editing")
    return {"max_local_position_m": worst_position, "max_local_rotation_deg": worst_angle}


def apply_job(job_path):
    job_path = Path(job_path).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8-sig"))
    source, dest = job["source"], job["target"]
    path = lambda name: (job_path.parent / name).resolve()
    output = path(job["output"])
    original = path(dest["fbx"])
    take_name = job["output_take"]
    if output.suffix.lower() != ".fbx" or output == original or not take_name:
        raise ValueError("An FBX copy and a unique output take name are required")
    derived = output.with_suffix(".umf")
    quality_file = output.with_suffix(".quality.json")
    if any(f.exists() for f in (output, derived, quality_file)):
        raise FileExistsError(f"Edit output already exists: {output}")
    mode = job["operation"]
    if mode not in ("new_take", "replace", "blend", "append"):
        raise ValueError(f"Unknown edit operation {mode!r}")
    policy = job.get("time_policy", "preserve_duration")
    if policy not in {"preserve_duration", "fit"}:
        raise ValueError(f"Unknown time policy {policy!r}")
    root_policy = job.get("root_policy", "preserve_target" if mode in {"replace", "blend"} else
                          ("align" if mode == "append" else "transfer"))
    if root_policy not in {"preserve_target", "align", "transfer"}:
        raise ValueError(f"Unknown root policy {root_policy!r}")
    doc = UMFDocument.load(path(source["umf"]))
    if issues := doc.validate():
        raise ValueError(f"Invalid source UMF: {issues}")
    standard = doc.skeleton()
    solver_mode = job.get("solver", "limb_ik")
    solver_record = doc.manifest.get("x_extensions", {}).get("solver")
    if solver_record and not solver_record["verified"]:
        raise ValueError("Source UMF did not pass the three source-rig replays")
    raw = None
    if solver_record:
        raw, validation = verify_solver_archive(path(source["umf"]))
        if not validation["verified"]:
            raise ValueError("Source UMF solver archive failed the three original-rig replays")
    body_rig = Rig(standard, {n: n for n in standard.names})
    slots = _mask(job.get("mask", "all"), standard)
    full_spine = {"Spine1", "Spine2", "Spine3"} <= slots
    sfps = float(doc.manifest["timebase"]["fps"])
    original_time = doc.timestamps if doc.timestamps is not None else np.arange(len(doc.local_rotation)) / sfps
    if raw is not None and (len(raw["timestamps"]) != len(original_time) or not np.allclose(
            raw["timestamps"] - raw["timestamps"][0], original_time, rtol=0, atol=1e-8)):
        raise ValueError("UMF and solver clocks disagree")
    a, b = _range(source.get("range"), len(original_time))
    missing_slots = set()
    if doc.valid_mask is not None:
        missing_slots = {n for n in slots if not doc.valid_mask[a:b, standard.index[n]].any()}
        slots -= missing_slots
    source_span = _time_end(original_time, b, sfps) - original_time[a]
    style = job.get("style", {})
    styled = _style(doc, slots, style, a, b)
    root_track = doc.root_translation.copy()
    stride = float(style.get("stride_scale", 1.0))
    if not np.isfinite(stride) or stride <= 0:
        raise ValueError("Style stride scale must be positive")
    if stride != 1.0:
        if "motion_root" not in slots or root_policy == "preserve_target":
            raise ValueError("Stride editing requires a transferred motion_root")
        horizontal = root_track[a:b][:, [0, 2]] - root_track[a, [0, 2]]
        root_track[a:b, 0] += horizontal[:, 0] * (stride - 1) * float(style.get("strength", 1.0))
        root_track[a:b, 2] += horizontal[:, 1] * (stride - 1) * float(style.get("strength", 1.0))
    style_edit = {"settings": style, "source_before": _segment_style(doc, a, b),
                  "source_after": _segment_style(doc, a, b, rotations=styled, roots=root_track)}
    worlds, positions = standard.fk_sequence(styled, root_track, doc.root_rotation, doc.local_translation)
    rotations = np.array([[q_from_matrix(m[:3, :3]) for m in frame] for frame in worlds])
    clip = SourceClip("edited", standard, original_time, positions, rotations, sfps, valid_mask=doc.valid_mask)
    output.parent.mkdir(parents=True, exist_ok=True)
    rate = ticks_per_second()
    with FbxFile(original) as target, TemporaryDirectory(prefix=".edit-", dir=output.parent) as tmp:
        skeleton = target.canonical_rest_skeleton()
        target_map = _target_mapping(skeleton, path(dest["profile"]) if "profile" in dest else None)
        if take_name in target.stack_names():
            raise ValueError(f"Output take already exists: {take_name!r}")
        base = None if mode == "new_take" else target.take(dest.get("take"))
        if mode != "new_take" and base is None:
            raise ValueError("This operation requires a target take")
        old_ticks = target.sample_ticks(base) if base is not None else []
        transition = job.get("transition_frames", 0)
        if type(transition) is not int or transition < 0:
            raise ValueError("Transition frame count must be a non-negative integer")
        step = rate / target.fps_fraction
        if mode in ("replace", "blend"):
            start, end = _range(dest.get("range"), len(old_ticks))
            ticks = list(old_ticks)
        elif mode == "append":
            start = len(old_ticks) - transition
            end = start + max(1, round(source_span * target.fps))
            if start < 0 or end <= len(old_ticks):
                raise ValueError("Overlap must be shorter than the appended clip")
            ticks = old_ticks + [old_ticks[-1] + round(step * (i + 1)) for i in range(end - len(old_ticks))]
        else:
            final_tick = round(float(original_time[b - 1] - original_time[a]) * rate)
            last_index = last_sample_index(final_tick, target.fps_fraction)
            ticks = [round(i * step) for i in range(last_index)] + [final_tick]
            start, end = 0, len(ticks)
        selected_seconds = (np.asarray(ticks[start:end]) - ticks[start]) / rate
        duration = ((ticks[end] - ticks[start]) / rate if end < len(ticks) else
                    float((ticks[end - 1] - ticks[start] + step) / rate))
        clock_tolerance = 1.5 / rate
        source_format = doc.manifest.get("provenance", {}).get("source_format")
        if source_format in {"glb", "gltf"}:
            clock_tolerance += float(np.spacing(np.float32(max(1.0, abs(original_time[-1]))))) * 2
        elif source_format == "bvh":
            clock_tolerance += (b - a) * 0.5e-8
        if mode in ("replace", "blend") and policy == "preserve_duration" and abs(duration - source_span) > clock_tolerance:
            raise ValueError(f"Source ({source_span:.9f} s) and destination ({duration:.9f} s) durations differ. "
                             "Use time_policy=fit or select equivalent ranges")
        if policy == "fit":
            selected_seconds *= source_span / duration
        sampled = _sample_clip(clip, selected_seconds + original_time[a], a, b)
        if raw is not None and np.array_equal(styled, doc.local_rotation) and np.array_equal(root_track, doc.root_translation):
            controls = resample(raw, sampled.time, a, b)
        else:
            controls = extract(sampled, body_rig)
        native_rig = Rig(skeleton, target_map)
        goals = job.get("ik_goals")
        if goals and (solver_mode != "full_body_ik" or job.get("mask", "all") != "all" or mode != "new_take"):
            raise ValueError("Explicit full-body goals require full_body_ik on a complete new take")
        projection = solve(native_rig, controls, solver_mode, goals=goals)
        if solver_mode == "full_body_ik" and not projection["solver"]["full_body"]["converged"]:
            raise ValueError(f"Full-body goals exceed the residual tolerance: {projection['solver']['full_body']}")
        contact_quality = lock_foot_contacts(skeleton, projection, target_map, slots, target.fps) if job.get("foot_lock") else []
        wanted, _ = skeleton.fk_sequence(projection["local_rotation"], projection["root_translation"],
                                         projection["root_rotation"], projection["local_translation"])
        nodes = {n for n, slot in target_map.items() if slot in slots}
        if full_spine:
            nodes.update(projection["spine_distribution"])
        root_node = skeleton.chain(next(n for n, slot in target_map.items() if slot == "Hips"))[0]
        if root_policy == "preserve_target":
            nodes.discard(root_node)
        elif mode in ("append", "new_take") or "motion_root" in slots:
            nodes.add(root_node)
        if not nodes:
            raise ValueError("Edit mask has no mapped, animated target bones")
        alpha = float(job.get("weight", 1.0)) if mode == "blend" else 1.0
        if not 0 <= alpha <= 1 or (mode in ("replace", "blend") and transition * 2 >= end - start):
            raise ValueError("Invalid blend weight or transition longer than the selection")
        weight = np.full(end - start, alpha)
        if transition:
            weight[:transition] = alpha * np.arange(transition) / transition
            if mode in ("replace", "blend"):
                weight[-transition:] = alpha * np.arange(transition - 1, -1, -1) / transition
        prior = [old_ticks[min(i, len(old_ticks) - 1)] for i in range(len(ticks))] if base else []
        available = {n: np.ones(len(sampled.time), dtype=bool) for n in nodes}
        if sampled.valid_mask is not None:
            for name in nodes - projection["spine_distribution"].keys() - {root_node}:
                available[name] = sampled.valid_mask[:, standard.index[target_map[name]]]
        local = _local_tracks(target, wanted, nodes, base, prior[start:end], weight,
                              "append" if root_policy == "align" else mode if mode != "append" else "transfer", available)
        _, layer = create_take(target.scene, take_name, ticks)
        _bake_base(target, layer, ticks, prior, base)
        limit_samples = write_pose_tracks(target.scene, layer, ticks[start:end], local,
                                         local_space=True, respect_limits=True)
        staged_fbx = Path(tmp) / output.name
        skin_quality = {}
        export_scene(target.manager, target.ios, target.scene, staged_fbx, native=target, skin_quality=skin_quality)
        changes = {n: dict(zip(range(start, end), pose)) for n, (_, pose) in local.items()}
        quality = _verify_edit(staged_fbx, take_name, ticks, target, base, prior, changes)
        with closing(read_fbx(staged_fbx, take_name)) as readback:
            composed = next(readback)
            read_rig = Rig(composed.skeleton, target_map)
            read_controls = extract(composed, read_rig)
            read_validation, read_errors = verify_replay(composed, read_rig, read_controls)
            if not read_validation["verified"]:
                raise RuntimeError(f"Edited take {take_name!r} failed solver replay after FBX readback")
            projected = solve(body_rig, read_controls)
            profile = CharacterProfile("edited", "Edited MetaHuman motion", cst_skeleton=standard,
                                       morphology=doc.manifest.get("morphology", {}), fingerprint=fingerprint(standard))
            derived_doc = build_umf(profile, projected, float(composed.fps), {"format": "umf"})
        derived_doc.manifest["provenance"]["derived_from"] = [doc.manifest["id"]]
        derived_doc.manifest["x_extensions"] = {"motion_bridge_edit": job, "alignment_recipe": RECIPE}
        if issues := derived_doc.validate():
            raise RuntimeError(f"Derived UMF failed validation: {issues}")
        staged_umf = Path(tmp) / derived.name
        staged_umf.mkdir()
        derived_doc.manifest["x_extensions"]["solver"] = archive_solver(
            staged_umf, read_rig, read_controls, read_validation, read_errors)
        active_chains = {label for label, chain in CHAINS.items() if set(chain) <= slots}
        if active_chains and mode == "new_take" and not goals and not contact_quality and np.all(weight == 1):
            with FbxFile(staged_fbx) as check:
                fit, curves = readback_fit(check, take_name, ticks[start:end], controls, native_rig, active_chains)
            curves["output_timestamps"] = np.asarray(ticks[start:end], dtype=np.float64) / rate
            np.savez_compressed(staged_umf / "target_fit.npz", **curves)
            write_json(staged_umf / "target_fit.json", fit)
            quality["trajectory_report"] = str(derived / "target_fit.json")
            quality["trajectory_curves"] = str(derived / "target_fit.npz")
        archive_native(staged_umf, composed)
        derived_doc.save(staged_umf)
        report = style_report(UMFDocument.load(staged_umf), recompute=True)
        style_edit["output_segment"] = _segment_style(derived_doc, start, end)
        write_json(staged_umf / "style.json", report)
        quality.update(take=take_name, operation=mode, target_range=[start, end], frames=len(ticks), skin=skin_quality,
                       alignment_recipe=RECIPE, solver_mode=solver_mode, solver=projection["solver"],
                       source_solver_status="verified" if solver_record else "estimated",
                       selected_bones=sorted(nodes), missing_source_slots=sorted(missing_slots),
                       spine_distribution=projection["spine_distribution"], root_policy=root_policy, style=report,
                       limited_rotation_samples=limit_samples, contact_lock=contact_quality, style_edit=style_edit,
                       source_range=[a, b], source_duration_s=source_span, target_duration_s=duration,
                       time_policy=policy, transition_frames=transition,
                       output=str(output), derived_umf=str(derived))
        staged_report = Path(tmp) / quality_file.name
        write_json(staged_report, quality)
        published = []
        try:
            for staged, destination in ((staged_umf, derived), (staged_report, quality_file), (staged_fbx, output)):
                staged.rename(destination)
                published.append((staged, destination))
        except OSError:
            for staged, destination in reversed(published):
                destination.rename(staged)
            raise
    return quality
