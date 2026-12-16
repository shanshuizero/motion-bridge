"""fbxpipe.advanced - multi-take, fingers/face extension, foot ground lock, mesh merge."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

from fbxpipe.core import FbxFile, ticks_per_second
from fbxpipe.pipeline import STANDARD_BIND_FBX as MESH_TARGET, _read_modules, aim_children
from umf.core import IDENTITY_Q, Skeleton, load_cst_template, q_conj, q_from_matrix, q_mul, q_to_matrix



def face_map(source: Skeleton) -> Dict[str, str]:
    out = {}
    for n in source.names:
        ln = n.lower()
        if "eye" in ln and ("left" in ln or "_l" in ln or ln.endswith("l")):
            out[n] = "Eye_L"
        elif "eye" in ln and ("right" in ln or "_r" in ln or ln.endswith("r")):
            out[n] = "Eye_R"
        elif "jaw" in ln:
            out[n] = "Jaw"
    return out


def finger_map_from_profile(profile) -> Dict[str, str]:
    stats = profile.mapping_stats or {}
    fm = stats.get("finger_mapped") or {}
    return dict(fm) if isinstance(fm, dict) else {}


def source_full_positions(source_fbx: FbxFile, stack, profile, scale: float,
                          frames: List[int]):
    """Return CST positions for core + available fingers/face."""
    from umf.profile import CharacterProfile
    raw = source_fbx.skeleton()
    local, root_t, root_r, _ = source_fbx.sample_local_rotations(raw, frames, stack=stack)
    cst_local = profile.apply_animation(local)
    cst = profile.cst_skeleton
    _, core_pos = cst.fk_sequence(cst_local, root_t * scale, root_r)
    data, _ = source_fbx.sample_world(frames, stack=stack)
    fmap = finger_map_from_profile(profile)
    fmap.update(face_map(raw))
    out = {n: core_pos[:, cst.index[n]] for n in cst.names}
    for src, cst_name in fmap.items():
        if src in data:
            p = data[src]["p"] * float(scale)
            out[cst_name] = p
    return out, root_t * scale, root_r, raw, frames


def aim_full(tgt_skel: Skeleton, src_positions: Dict[str, np.ndarray]) -> np.ndarray:
    """Aim target full CST; joints without mapped source stay at rest."""
    from umf.core import q_from_to
    T = len(next(iter(src_positions.values())))
    tgt_child = aim_children(tgt_skel)
    out = np.tile(IDENTITY_Q, (T, len(tgt_skel.joints), 1))
    for ti in range(T):
        parent_world = {}
        for i in tgt_skel._order:
            j = tgt_skel.joints[i]
            pa = parent_world.get(j.parent, IDENTITY_Q.copy()) if j.parent else IDENTITY_Q.copy()
            base = q_mul(pa, np.asarray(j.rest_q, dtype=float))
            local = IDENTITY_Q.copy()
            joint_world = base
            child = tgt_child.get(j.name)
            if (child is not None and j.name in src_positions and child in src_positions):
                off = np.asarray(tgt_skel.by_name[child].rest_t, dtype=float)
                cur = q_to_matrix(base) @ off
                a = src_positions[j.name][ti]
                b = src_positions[child][ti]
                des = np.asarray(b) - np.asarray(a)
                if np.linalg.norm(cur) > 1e-9 and np.linalg.norm(des) > 1e-9:
                    jw = q_mul(q_from_to(cur, des), base)
                    local = q_mul(q_conj(np.asarray(j.rest_q, dtype=float)),
                                  q_mul(q_conj(pa), jw))
                    joint_world = jw
            out[ti, i] = local
            parent_world[j.name] = joint_world
    return out


def ground_lock(tgt_skel: Skeleton, tgt_local: np.ndarray, root_t: np.ndarray):
    """Shift root Y so the lowest foot/ball/toe/heel is at y=0 each frame."""
    frames = len(root_t)
    rt = np.asarray(root_t, dtype=float).copy()
    names = [n for n in ("Foot_L", "Foot_R", "Ball_L", "Ball_R", "Toe_L", "Toe_R",
                         "Heel_L", "Heel_R") if n in tgt_skel.index]
    shifts = []
    for f in range(frames):
        _, pos = tgt_skel.fk_sequence(tgt_local[f:f + 1], rt[f:f + 1],
                                      np.tile(IDENTITY_Q, (1, 1)))
        y = min(float(pos[0, tgt_skel.index[n]][1]) for n in names) if names else float(pos[0, :, 1].min())
        rt[f, 1] -= y
        shifts.append(-y)
    return rt, {"frames": frames, "max_shift_m": round(float(max(abs(s) for s in shifts)), 6) if shifts else 0.0}


def merge_takes_mesh(target_fbx: Path, out_fbx: Path, takes: List[dict],
                     modules: dict, *, time_mode, fps, keep_target_takes=False, skeleton_only=False):
    from fbxpipe.writer_full import add_pose_take, create_skeleton_scene, export_scene, native_tracks, set_time_mode

    with FbxFile(target_fbx) as target:
        scene = target.scene
        existing = target.stack_names()
        skeleton_nodes = None
        if skeleton_only:
            scene, skeleton_nodes = create_skeleton_scene(target.manager, target.skeleton())
            scene.GetGlobalSettings().SetSystemUnit(target.scene.GetGlobalSettings().GetSystemUnit())
            scene.GetGlobalSettings().SetAxisSystem(target.scene.GetGlobalSettings().GetAxisSystem())
            existing = []
        names = [take["name"] for take in takes]
        if len(set(names)) != len(names):
            raise ValueError("Source contains duplicate animation take names")
        if keep_target_takes:
            collisions = set(existing).intersection(names)
            if collisions:
                raise ValueError(f"New take names already exist: {sorted(collisions)}")
        else:
            for name in existing:
                if not scene.RemoveAnimStack(name):
                    raise RuntimeError(f"Unable to remove target take {name!r}")
            set_time_mode(scene, time_mode, fps)
        checks = []
        for take in takes:
            tracks = native_tracks(target, take["skeleton"], take["worlds"], take["nodes"])
            if skeleton_nodes is not None:
                tracks = {n: (skeleton_nodes[n], pose) for n, (_, pose) in tracks.items()}
            add_pose_take(scene, take["name"], take["ticks"], tracks, translation_nodes=take.get("translation_nodes"))
            checks.append((take["name"], take["ticks"], tracks))
        skin_quality = {}
        quality = export_scene(target.manager, target.ios, scene, out_fbx, checks,
                               native=None if skeleton_only else target, skin_quality=skin_quality)
        return quality, skin_quality


def retarget_mesh(source_fbx: Path, target_mesh_fbx: Path, profile_path: Path | None,
                  out_fbx: Path, all_takes: bool = True,
                  ground: bool = False, extend: str = "full",
                  take_name=None, keep_target_takes=False, standard_path=None, skeleton_only=False, modules=None,
                  solver_mode="limb_ik", body_only=False, calibrate_pose=False,
                  motion_direct=False, target_profile_path=None):
    from contextlib import closing, nullcontext
    from tempfile import TemporaryDirectory

    from fbxpipe.edit import _target_mapping
    from fbxpipe.alignment import is_authored_male170
    from fbxpipe.library import file_hash, write_json
    from fbxpipe.readers import read_fbx
    from fbxpipe.solver import (BODY_GUIDES, CERVICAL_SLOTS, CHAINS, SLOTS, Rig, MOTION_RECIPE, RELATIVE_RECIPE, RECIPE, GRAPH_HASH, extract,
                                load_controls, matrices, solve, verify_replay)
    from fbxpipe.motion_analysis import RECIPE as MOTION_ANALYSIS, compare as compare_motion, describe as describe_motion
    from fbxpipe.core import fbx_matrix_np, q_from_fbx_matrix, t_from_fbx_matrix, time_from_ticks
    from fbxpipe.pose_calibration import polish, report as pose_report
    from fbxpipe.trajectory import readback_fit, tpose_comparison
    from umf.profile import CharacterProfile
    from umf.semantic import profile_mapping, resolve
    import json

    if Path(out_fbx).resolve() in {Path(source_fbx).resolve(), Path(target_mesh_fbx).resolve()}:
        raise ValueError("FBX output must differ from the input and target")
    if motion_direct:
        body_only = calibrate_pose = True
        solver_mode = "full_body_ik"
    elif profile_path is None:
        raise ValueError("A source Profile is required unless motion-direct is enabled")
    if calibrate_pose and (not body_only or solver_mode != "full_body_ik" or ground):
        raise ValueError("Pose calibration requires body-only full-body IK without framewise ground locking")
    modules = modules or _read_modules()
    prof = CharacterProfile.load(Path(profile_path)) if profile_path else None
    overrides = profile_mapping(prof, allow_partial=body_only) if prof else {}
    with FbxFile(source_fbx) as source, FbxFile(target_mesh_fbx) as target:
        if not source.stacks:
            raise ValueError(f"No animation takes: {source_fbx}")
        take_name = source.take(take_name).GetName() if take_name is not None or not all_takes else None
        time_mode, fps = source.time_mode(), source.fps
        source_count = len(source.bones)
        target_skeleton = target.canonical_rest_skeleton()
        if standard_path:
            bundle = Path(standard_path)
            CharacterProfile.load(bundle / "profile.json")
            if (bundle / "solver_rig.json").exists():
                contract = json.loads((bundle / "solver_rig.json").read_text(encoding="utf-8"))
                if contract["graph_hash"] != GRAPH_HASH:
                    raise ValueError("The standard bundle uses a different solver graph")
    slots = set(load_cst_template(extend).names)
    if body_only:
        slots.intersection_update(BODY_GUIDES)
    target_map = {n: slot for n, slot in _target_mapping(target_skeleton,
                  Path(target_profile_path) if target_profile_path else None, modules).items() if slot in slots}
    target_rig = Rig(target_skeleton, target_map, single_toe_heading=motion_direct)
    feet = [target_skeleton.index[n] for n, slot in target_map.items() if slot.startswith(("Ball_", "Toe_"))]
    takes = []
    folder = Path(profile_path).parent if profile_path else None
    archive = folder / "solver.npz" if folder else None
    provenance = {}
    if archive and archive.is_file() and not motion_direct:
        provenance = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["provenance"]
        if provenance.get("source_sha256") != file_hash(source_fbx):
            raise ValueError("Solver archive belongs to a different source file")
    reference = provenance.get("reference_frame")
    with closing(read_fbx(source_fbx, take_name, reference, prof.source.get("skeleton_root") if prof else None)) as clips:
        for clip in clips:
            mapping = overrides
            if motion_direct and is_authored_male170(clip.skeleton.names):
                known = _target_mapping(clip.skeleton, None, modules)
                mapping = {n: s for n,s in known.items() if s not in overrides.values()}
                mapping.update(overrides)
            source_map, diagnostics = resolve(clip.skeleton, clip.semantics, mapping, allow_partial=body_only)
            if diagnostics["missing_required"] or diagnostics["hierarchy_conflicts"]:
                raise ValueError(f"Cannot confirm source chain for {clip.name!r}: {diagnostics}")
            guide = prof.source.get("tpose_guide") if prof and not motion_direct else None
            rig = Rig(clip.skeleton, source_map, guide)
            if archive and archive.is_file() and not motion_direct and provenance.get("source_take") == clip.name:
                controls = load_controls(folder, None if body_only else rig)
                if not np.array_equal(controls["timestamps"], clip.time):
                    raise ValueError("Solver archive clock differs from the source")
                if body_only and (not {"cervical_observed", "clavicle_observed", "foot_inferred_plant",
                                       "clean_body_positions_m"} <= controls.keys()
                                  or str(controls["rig_hash"]) != rig.rig_hash):
                    controls = extract(clip, rig)
            else:
                controls = extract(clip, rig, motion_direct=motion_direct)
            validation, _ = verify_replay(clip, rig, controls)
            if not validation["verified"]:
                summary = {m: {k: v for k,v in r.items() if k != "constraints"}
                           for m,r in validation.items() if isinstance(r, dict)}
                raise ValueError(f"Source replay did not meet 1 mm / 1 degree for {clip.name}: {summary}")
            pose = solve(target_rig, controls, solver_mode, body_only=body_only)
            if solver_mode == "full_body_ik" and not pose["solver"]["full_body"]["converged"]:
                raise RuntimeError(f"Full-body solve did not converge for {clip.name}: {pose['solver']}")
            worlds = pose["world"]
            pose_plan = None
            if ground and feet:
                worlds[:, :, 1, 3] -= worlds[:, feet, 1, 3].min(axis=1)[:, None]
            nodes = {target_skeleton.names[i] for i in np.flatnonzero(pose["valid_mask"].any(axis=0))}
            nodes.update(pose["spine_distribution"])
            if calibrate_pose:
                worlds, pose_plan = polish(rig, target_rig, clip, controls, worlds, support=pose["valid_mask"])
                nodes.update(pose_plan["animated_nodes"])
            ticks = [round(t * ticks_per_second()) for t in clip.time]
            take = {"name": "Take 001" if skeleton_only else clip.name, "skeleton": target_skeleton, "worlds": worlds,
                          "nodes": sorted(nodes), "ticks": ticks, "solver": pose["solver"],
                          "source_replay": validation, "controls": controls,
                          "pose_plan": pose_plan,
                          "support": pose["valid_mask"] if body_only else None,
                          "source_slots": rig.slots,
                          "relative_limb_targets": pose["relative_limb_targets"] if body_only else None,
                          "aligned_spine": pose["aligned_spine"],
                          "translation_nodes": {target_skeleton.names[target_rig.root]} if body_only else None}
            if motion_direct:
                ids = [SLOTS.index(s) for s in BODY_GUIDES]
                source_m = controls["fk_positions_m"][:, ids] + rig.rest[rig.anchor] @ rig.basis
                rotations = np.broadcast_to(np.eye(3), (*source_m.shape[:2],3,3)).copy()
                raw_rot = matrices(clip.rotations)
                for j, slot in enumerate(BODY_GUIDES):
                    if slot in rig.ids:
                        rotations[:, j] = rig.basis.T @ raw_rot[:, rig.ids[slot]] @ rig.basis
                leg = [np.linalg.norm(np.diff(controls["relative_reference_limb_points_m"][j], axis=0),axis=1).sum()
                       for j,label in enumerate(CHAINS) if label.startswith("leg") and controls["limb_valid"][:, j].any()]
                source_support = controls["foot_inferred_plant"].astype(bool)
                for win in pose_plan["windows"]:
                    source_support[win["start"]:win["end"]+1, "LR".index(win["foot"])] = True
                features, fields = describe_motion(source_m, controls["valid"][:, ids].astype(bool), clip.time,
                    matrices(controls["foot_orientation_xyzw"]), controls["foot_orientation_valid"].astype(bool),
                    float(np.mean(leg)) if leg else float(np.ptp(rig.rest[:,1])), rotations=rotations,
                    plants=source_support)
                fields.update(clean_character_reference_m=controls["clean_body_positions_m"][:, ids],
                              clean_limb_m=controls["clean_limb_points_m"], clean_root_travel_m=controls["clean_root_displacement_m"],
                              source_foot_inferred_plant=controls["foot_inferred_plant"], source_limb_valid=controls["limb_valid"])
                take["motion_source"] = features, fields
            else:
                take["tpose_comparison"] = tpose_comparison(rig, target_rig, guide=guide)
            takes.append(take)
    output = Path(out_fbx)
    curves_path = output.with_suffix(".trajectory.npz")
    report_path = output.with_suffix(".trajectory.json")
    pose_path = output.with_suffix(".pose.json")
    pose_arrays_path = output.with_suffix(".pose.npz")
    motion_path = output.with_suffix(".motion.json")
    motion_arrays_path = output.with_suffix(".motion.npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".trajectory-", dir=output.parent) as staging:
        stage = Path(staging)
        staged_fbx = stage / output.name
        quality, skin_quality = merge_takes_mesh(target_mesh_fbx, staged_fbx, takes, modules,
            time_mode=time_mode, fps=fps, keep_target_takes=keep_target_takes, skeleton_only=skeleton_only)
        trajectories, archive_arrays = [], {}
        poses, pose_arrays = [], {}
        motions, motion_arrays = [], {}
        bind_context = FbxFile(target_mesh_fbx) if body_only else nullcontext()
        with FbxFile(staged_fbx) as readback, bind_context as bind:
            unkeyed_quality = []
            attachment_quality = []
            cervical_quality = []
            for i, take in enumerate(takes):
                measured, arrays = readback_fit(readback, take["name"], take["ticks"], take["controls"],
                                                target_rig, body_only=body_only,
                                                relative_targets=take["relative_limb_targets"],
                                                aligned_spine=take["aligned_spine"])
                if body_only:
                    if not measured["foot_orientation_fit_passed"]:
                        raise RuntimeError(f"Rigid foot orientation diverged on FBX readback: {measured['foot_orientation']}")
                    if not calibrate_pose and (not measured["body_direction_fit_passed"] or (solver_mode != "fk" and
                            any(not entry["fit_passed"] for entry in measured["chains"].values()))):
                        raise RuntimeError(f"Body-only retarget trajectory fit failed: {measured}")
                    if not calibrate_pose and not ground and measured["pelvis_relative_curve_max_error_m"] > .001:
                        raise RuntimeError("Root motion did not reproduce the source pelvis displacement")
                    layer = readback.take(take["name"]).GetMember(0)
                    excluded = sorted(set(readback.bone_by_name) - set(take["nodes"]))
                    root = target_skeleton.names[target_rig.root]
                    all_times = list(map(time_from_ticks, take["ticks"]))
                    offsets = {}
                    compensated = []
                    held_error = 0.
                    slots_quality = {}
                    for name, node in readback.bone_by_name.items():
                        if name == root:
                            continue
                        matrix = fbx_matrix_np(bind.bone_by_name[name].node.EvaluateLocalTransform())
                        values = np.array([fbx_matrix_np(node.node.EvaluateLocalTransform(t)) for t in all_times])
                        rest, local = matrix[:3, 3], values[:, :3, 3]
                        observed = take["support"][:, target_skeleton.index[name]].astype(bool)
                        held_error = max(held_error, float(np.abs(values[~observed]-matrix).max(initial=0.)))
                        if name in {target_rig.slots.get(slot) for slot in CERVICAL_SLOTS}:
                            slot = next(s for s in CERVICAL_SLOTS if target_rig.slots.get(s) == name)
                            relative = matrix[:3,:3].T @ values[:, :3,:3]
                            turn = np.degrees(np.arccos(np.clip((np.trace(relative,axis1=-2,axis2=-1)-1.)*.5,-1.,1.)))
                            source_turn = take["controls"]["cervical_source_rotvec_rad"][:, CERVICAL_SLOTS.index(slot)]
                            slots_quality[slot] = {"source": take["source_slots"].get(slot), "target": name,
                                "observed_frames": int(observed.sum()),
                                "max_source_local_delta_deg": float(np.degrees(np.linalg.norm(source_turn,axis=-1)).max()),
                                "first_target_local_delta_deg": float(turn[0]), "max_target_local_delta_deg": float(turn.max())}
                        curves = [node.node.LclTranslation.GetCurve(layer, axis) for axis in "XYZ"]
                        if any(curve is not None and curve.KeyGetCount() for curve in curves):
                            compensated.append(name)
                        scale = readback.meters_per_unit
                        offsets[name] = {"parent": node.parent, "rest_offset_m": (rest*scale).tolist(),
                                         "max_offset_error_m": float(np.linalg.norm(local-rest, axis=-1).max()*scale),
                                         "max_length_error_m": float(np.abs(np.linalg.norm(local, axis=-1)-np.linalg.norm(rest)).max()*scale)}
                    worst = max((item["max_offset_error_m"] for item in offsets.values()), default=0.)
                    if worst > 1e-6:
                        raise RuntimeError(f"Non-root local position differs from the target bind by {worst:.6g} m")
                    if held_error > 1e-5:
                        raise RuntimeError(f"A joint without source observations changed its local bind pose: {held_error:.6g}")
                    attachment_quality.append({"take": take["name"], "translation_carrier": root,
                                               "pivot_compensation_nodes": compensated,
                                               "max_unsupported_local_matrix_delta": held_error,
                                               "max_non_root_offset_error_m": worst, "joints": offsets})
                    if "Head" in target_rig.ids and "Spine3" in target_rig.ids:
                        chest, head = (target_rig.ids[s] for s in ("Spine3", "Head"))
                        nodes = [readback.bone_by_name[target_skeleton.names[i]].node for i in (chest, head)]
                        sdk = matrices([[q_from_fbx_matrix(node.EvaluateGlobalTransform(t)) for node in nodes] for t in all_times])
                        axes = readback.axis_to_canonical()
                        sdk = axes @ sdk @ axes.T
                        reference = target_rig.bind[chest, :3,:3].T @ target_rig.bind[head, :3,:3]
                        rotation = reference.T @ sdk[:,0].swapaxes(-1,-2) @ sdk[:,1]
                        bend = np.degrees(np.arccos(np.clip((np.trace(rotation,axis1=-2,axis2=-1)-1.)*.5,-1.,1.)))
                        cervical_quality.append({"take": take["name"], "joints": slots_quality,
                            "first_chest_to_head_delta_deg": float(bend[0]), "max_chest_to_head_delta_deg": float(bend.max())})
                    max_delta = 0.
                    for name in excluded:
                        node = readback.bone_by_name[name].node
                        for prop in (node.LclTranslation, node.LclRotation, node.LclScaling):
                            for axis in "XYZ":
                                curve = prop.GetCurve(layer, axis)
                                if curve is not None and curve.KeyGetCount():
                                    raise RuntimeError(f"Unexpected animation on excluded joint {name!r}")
                        rest = fbx_matrix_np(bind.bone_by_name[name].node.EvaluateLocalTransform())
                        for tick in (take["ticks"][0], take["ticks"][len(take["ticks"])//2], take["ticks"][-1]):
                            actual = fbx_matrix_np(node.EvaluateLocalTransform(time_from_ticks(tick)))
                            max_delta = max(max_delta, float(np.max(np.abs(actual-rest))))
                    if max_delta > 1e-6:
                        raise RuntimeError(f"Excluded local pose changed: {max_delta:.6g}")
                    unkeyed_quality.append({"take": take["name"], "excluded_nodes": excluded,
                                            "excluded_animation_keys": 0, "max_local_matrix_delta": max_delta})
                prefix = f"take_{i:03d}"
                if calibrate_pose:
                    axes = readback.axis_to_canonical()
                    nodes = [readback.bone_by_name[n].node for n in target_skeleton.names]
                    def sample(node, time):
                        matrix = node.EvaluateGlobalTransform(time)
                        return np.r_[t_from_fbx_matrix(matrix), q_from_fbx_matrix(matrix)]
                    series = np.array([[sample(node, t) for node in nodes] for t in all_times])
                    points = series[..., :3] @ axes.T * readback.meters_per_unit
                    orientation = axes @ matrices(series[..., 3:]) @ axes.T
                    fit, frames = pose_report(target_rig, take["pose_plan"], points, take["controls"]["timestamps"], orientation)
                    poses.append({"take": take["name"], "array_prefix": prefix, **fit})
                    pose_arrays.update({f"{prefix}_{name}": value for name, value in frames.items()})
                if motion_direct:
                    ids = [target_rig.ids.get(s, target_rig.root) for s in BODY_GUIDES]
                    valid = np.broadcast_to([s in target_rig.ids for s in BODY_GUIDES], (len(points),len(ids)))
                    sole = np.broadcast_to(np.eye(3), (len(points),2,3,3)).copy()
                    sole_valid = np.zeros(sole.shape[:2], dtype=bool)
                    support = np.zeros_like(sole_valid)
                    for j, side in enumerate("LR"):
                        key = f"Foot_{side}"
                        if f"{key}_readback_sole_axes" in arrays:
                            sole[:, j] = arrays[f"{key}_readback_sole_axes"]
                            sole_valid[:, j] = arrays[f"{key}_orientation_valid"]
                    for win in take["pose_plan"]["windows"]:
                        support[win["start"]:win["end"]+1, "LR".index(win["foot"])] = True
                    spans = [np.linalg.norm(np.diff(target_rig.rest[[target_rig.ids[s] for s in chain]],
                                                    axis=0),axis=1).sum() for key,chain in CHAINS.items()
                             if key.startswith("leg") and all(s in target_rig.ids for s in chain)]
                    target_features, target_fields = describe_motion(points[:,ids] @ target_rig.basis, valid,
                        take["controls"]["timestamps"], sole, sole_valid, float(np.mean(spans)) if spans else 0.,
                        rotations=target_rig.basis.T @ orientation[:,ids] @ target_rig.basis, plants=support)
                    source_features, source_fields = take["motion_source"]
                    motions.append({"take": take["name"], "array_prefix": prefix,
                        "foot_evidence": take["controls"]["foot_orientation_method"].tolist(),
                        "source_slots": take["source_slots"], "target_slots": target_rig.slots,
                        "support_evidence": "source_kinematic_windows_and_target_constraint_schedule",
                        "features": compare_motion(source_features, target_features, source_fields, target_fields)})
                    for key, values in (("source",source_fields),("output",target_fields)):
                        motion_arrays.update({f"{prefix}_{key}_{name}": value for name,value in values.items()})
                trajectories.append({"take": take["name"], "arrays_prefix": prefix, "fit": measured,
                                     **({"tpose_comparison": take["tpose_comparison"]} if not motion_direct else {})})
                archive_arrays.update({f"{prefix}_{name}": value for name, value in arrays.items()})
        np.savez_compressed(stage / curves_path.name, **archive_arrays)
        write_json(stage / report_path.name, {"solver_mode": solver_mode, "curves_npz": curves_path.name, "takes": trajectories})
        deliverables = [curves_path, report_path]
        if calibrate_pose:
            write_json(stage / pose_path.name, {"curves_npz": pose_arrays_path.name, "takes": poses})
            np.savez_compressed(stage / pose_arrays_path.name, **pose_arrays)
            deliverables.extend((pose_path, pose_arrays_path))
        if motion_direct:
            write_json(stage / motion_path.name, {"recipe": MOTION_ANALYSIS, "source_sha256": file_hash(source_fbx),
                "source_fbx": str(source_fbx), "target_bind_fbx": str(target_mesh_fbx),
                "source_profile": str(profile_path) if profile_path else None, "curves_npz": motion_arrays_path.name,
                "space": "right_handed_Y_up_X_left_Z_forward_character_reference", "takes": motions})
            np.savez_compressed(stage / motion_arrays_path.name, **motion_arrays)
            deliverables.extend((motion_path, motion_arrays_path))
        for destination in (*deliverables, output):
            (stage / destination.name).replace(destination)
    return {"takes": [t["name"] for t in takes], "frames": [len(t["ticks"]) for t in takes],
            "body_only": body_only, "unkeyed_joint_quality": unkeyed_quality,
            "attachment_quality": attachment_quality,
            "cervical_quality": cervical_quality,
            **({"target_projection_recipe": MOTION_RECIPE if motion_direct else RELATIVE_RECIPE} if body_only else {}),
            **({"motion_report": str(motion_path), "motion_curves": str(motion_arrays_path)} if motion_direct else {}),
            **({"pose_report": str(pose_path), "pose_curves": str(pose_arrays_path), "pose_calibration": poses}
               if calibrate_pose else {}),
            "ground_lock": ground, "extend": extend, "alignment_recipe": RECIPE,
            "source_joints": source_count, "fps": fps, "quality": quality, "skin": skin_quality, "output": str(out_fbx),
            "solver_mode": solver_mode, "solver_graph_hash": GRAPH_HASH, "target_rig_hash": target_rig.rig_hash,
            "solver": [t["solver"] for t in takes], "source_replay": [t["source_replay"] for t in takes],
            "trajectory_report": str(report_path), "trajectory_curves": str(curves_path)}



