"""Versioned standards, multi-format intake and semantic motion projection."""
import hashlib
import json
import csv
from collections import Counter
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from fbxpipe.alignment import (CHAINS, RECIPE, body_basis, canonical_axes, is_authored_male170,
                               limb_frames, strict_pose_report, strict_tpose, transfer_limb_rotations)
from fbxpipe.core import FbxFile, build_skeleton_from_global, fbx
from fbxpipe.pipeline import _read_modules, build_cst_world
from fbxpipe.readers import SourceClip, read_bvh, read_fbx
from fbxpipe.skinning import is_metahuman_skin, reconcile_bind_poses, skinned_meshes
from fbxpipe.writer_full import add_pose_take, create_skeleton_scene, export_scene, native_tracks
from fbxpipe.solver import (Rig, GRAPH_HASH, MODES, RELATIVE_RECIPE, RECIPE as SOLVER_RECIPE,
                           digest, extract, solve, verify_replay, load_controls)
from fbxpipe.trajectory import source_trajectory, tpose_comparison
from umf.contacts import detect, summarize
from umf.core import IDENTITY_Q, Skeleton, measure_morphology, q_conj, q_from_matrix, q_mul, q_slerp, q_to_matrix
from umf.io import UMFDocument, build_umf
from umf.profile import CharacterProfile
from umf.semantic import profile_mapping, resolve
from umf.style import analyze


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint(skeleton):
    return hashlib.sha256(json.dumps(skeleton.to_dict(), sort_keys=True).encode()).hexdigest()


def tpose_guide(path):
    path = Path(path).resolve()
    with FbxFile(path) as file:
        skeleton = file.canonical_rest_skeleton()
    mapping, diagnostic = resolve(skeleton)
    slots = {slot: name for name, slot in mapping.items()}
    if diagnostic["missing_required"] or diagnostic["hierarchy_conflicts"] or not {"Neck", "Clavicle_L", "Clavicle_R"} <= slots.keys():
        raise ValueError(f"Invalid humanoid T-pose guide: {path}")
    _, rest = skeleton.fk()
    basis = body_basis(skeleton, slots, rest)
    rig = Rig(skeleton, mapping)
    pos = {slot: rest[skeleton.index[name]] @ basis for slot, name in slots.items()}
    hips = pos["Hips"]
    drops, hip_offsets, clavicle_offsets, limbs = [], [], [], {}
    for label, chain in CHAINS.items():
        a, b, c = (pos[slot] for slot in chain)
        chord = (c-a) / np.linalg.norm(c-a)
        bend = (b-a) - chord * ((b-a) @ chord)
        pole = canonical_axes(label)[:, 1]
        measured = bend / np.linalg.norm(bend) if np.linalg.norm(bend) > 1e-6 else None
        if measured is not None and measured @ pole < 0:
            raise ValueError(f"Reversed bend plane in T-pose guide {path}: {label}")
        limbs[label] = {"nodes": [slots[slot] for slot in chain], "points_from_pelvis_m": (np.stack((a,b,c))-hips).tolist(),
                        "measured_pole": measured.tolist() if measured is not None else None,
                        "strict_pole": pole.tolist(),
                        "calibration": {slot: rig.calibration[slot].tolist() for slot in chain},
                        "neutral_roll_rad": rig.reference_planes[label]["roll_rad"].tolist()
                            if rig.reference_planes[label]["reliable"] else [0., 0.]}
        side = label[-1]
        if label.startswith("leg"):
            hip_offsets.append(float((a[1]-hips[1]) / (np.linalg.norm(b-a) + np.linalg.norm(c-b))))
            tip = pos.get(f"Ball_{side}", pos.get(f"Toe_{side}"))
            if tip is None:
                raise ValueError(f"Missing Biped forefoot observation: {label}")
            yz = (tip-c)[1:]
            if yz[1] <= 1e-6 or np.linalg.norm(yz) < 1e-6:
                raise ValueError(f"T-pose guide forefoot points away from +Z: {label}")
            drops.append(float(-yz[0] / np.linalg.norm(yz)))
        else:
            clav = pos[f"Clavicle_{side}"]
            clavicle_offsets.append(float(abs(clav[0]-pos["Neck"][0]) / np.linalg.norm(a-clav)))
    strict, _, _ = strict_tpose(skeleton, slots)
    return {"file": str(path), "sha256": file_hash(path), "native_joint_count": len(skeleton.joints),
            "strict_native_rotations": {name: strict[i, :3, :3].tolist() for i, name in enumerate(skeleton.names)},
            "hip_socket_y_per_leg_length": float(np.mean(hip_offsets)),
            "clavicle_root_x_per_clavicle_length": float(np.mean(clavicle_offsets)),
            "forefoot_sagittal_drop": float(np.mean(drops)), "limbs": limbs}


def file_hash(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def archive_solver(folder, rig, controls, validation, errors):
    write_json(folder / "solver_rig.json", rig.record())
    np.savez_compressed(folder / "solver.npz", **controls)
    load_controls(folder, rig)
    write_json(folder / "solver_validation.json", validation)
    with (folder / "solver_replay.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "timestamp_s", *errors])
        writer.writerows(zip(range(len(controls["timestamps"])), controls["timestamps"], *errors.values()))
    trajectory, arrays = source_trajectory(controls)
    write_json(folder / "trajectory.json", trajectory)
    np.savez_compressed(folder / "trajectory.npz", **arrays)
    return {"recipe": SOLVER_RECIPE, "graph_hash": GRAPH_HASH, "rig_hash": rig.rig_hash,
            "payload": "solver.npz", "rig": "solver_rig.json", "validation": "solver_validation.json",
            "trajectory": "trajectory.npz", "trajectory_report": "trajectory.json",
            "verified": validation["verified"], "modes": list(MODES)}


def load_solver_rig(folder):
    record = json.loads((Path(folder) / "solver_rig.json").read_text(encoding="utf-8"))
    if record["graph_hash"] != GRAPH_HASH:
        raise ValueError("Solver graph changed. Reingest the original animation to update the archive.")
    native_params = record["native_skeleton"]
    if digest(native_params) != record.get("native_rest_hash"):
        raise ValueError("Missing or invalid full-precision solver rig. Reingest the original animation.")
    skeleton = Skeleton.from_dict(native_params)
    rig = Rig(skeleton, {entry["node"]: slot for slot, entry in record["joints"].items()}, record.get("tpose_guide"))
    if rig.rig_hash != record["rig_hash"]:
        raise ValueError("Solver rig metadata does not match its fingerprint")
    return rig


def verify_solver_archive(folder):
    """Re-run the three solvers against the separately archived SDK/format observations."""
    folder = Path(folder)
    rig = load_solver_rig(folder)
    skeleton = rig.skeleton
    controls = load_controls(folder, rig)
    with np.load(folder / "native.npz", allow_pickle=False) as native:
        if (tuple(native["joint_names"]) != tuple(skeleton.names)
                or not np.array_equal(native["timestamps"], controls["timestamps"])):
            raise ValueError("Native observations and solver rig/clock disagree")
        clip = SourceClip(folder.name, skeleton, native["timestamps"], native["world_position"],
                          native["world_rotation"], None, valid_mask=native.get("valid_mask"))
    validation, _ = verify_replay(clip, rig, controls)
    return controls, validation


def archive_native(folder, clip):
    samples = {"valid_mask": clip.valid_mask} if clip.valid_mask is not None else {}
    np.savez_compressed(folder / "native.npz", joint_names=np.asarray(clip.skeleton.names, dtype=str),
                        timestamps=np.asarray(clip.time, dtype=np.float64),
                        world_position=clip.positions.astype(np.float32),
                        world_rotation=clip.rotations.astype(np.float32), **samples)


def style_report(doc, *, recompute=False):
    skel = doc.skeleton()
    worlds, pos = skel.fk_sequence(doc.local_rotation, doc.root_translation, doc.root_rotation, doc.local_translation)
    masks = doc.valid_mask
    count = len(pos)
    metrics = {}
    support = {}
    if "Spine3" in skel.index and "Hips" in skel.index:
        chest, hips = [skel.index[n] for n in ("Spine3", "Hips")]
        # A synthesized spine slot can still define the chest frame from its parents.
        usable = np.ones(count, dtype=bool) if masks is None else masks[:, hips].astype(bool)
        vectors = pos[:, chest] - pos[:, hips]
        forward = np.array([q_to_matrix(q)[:, 2] for q in doc.root_rotation])
        lean = np.degrees(np.arctan2(np.sum(vectors * forward, axis=1), vectors[:, 1]))
        if usable.any():
            metrics["lean_deg"] = float(np.mean(lean[usable]))
            support["lean_deg"] = int(usable.sum())
        rest_worlds, _ = skel.fk()
        chest_basis = worlds[:, chest, :3, :3] @ rest_worlds[chest, :3, :3].T
        for side in "LR":
            labels = [f"{name}_{side}" for name in ("UpperArm", "LowerArm", "Hand")]
            if any(name not in skel.index for name in labels):
                continue
            shoulder, elbow, hand = [skel.index[n] for n in labels]
            use = np.ones(count, dtype=bool) if masks is None else masks[:, [shoulder, elbow, hand]].all(axis=1)
            if use.sum() >= 2:
                relative = (chest_basis.transpose(0, 2, 1) @
                            (pos[:, hand] - pos[:, shoulder])[..., None])[:, :, 0]
                arm_length = np.linalg.norm(skel.joints[elbow].rest_t) + np.linalg.norm(skel.joints[hand].rest_t)
                if arm_length > 1e-8:
                    metrics[f"arm_swing_{side}"] = float(np.ptp(relative[use, 2]) / arm_length)
                    support[f"arm_swing_{side}"] = int(use.sum())
    missing = sorted({"lean_deg", "arm_swing_L", "arm_swing_R"} - metrics.keys())
    summary = doc.manifest.get("style", {}).get("params", {})
    contacts = doc.manifest.get("contacts", {})
    if recompute:
        fps = doc.manifest["timebase"]["fps"]
        morph = doc.manifest.get("morphology", {})
        evidence = detect(skel, pos, fps, height=morph.get("height_m", 1.7), valid_mask=masks, timestamps=doc.timestamps)
        lr = doc.local_rotation / np.linalg.norm(doc.local_rotation, axis=-1, keepdims=True)
        summary = analyze(skel, lr, doc.root_translation, doc.root_rotation, fps, evidence, morph,
                          timestamps=doc.timestamps, local_translation=doc.local_translation)["params"]
        contacts = summarize(evidence)
    return {"analyzer": "motion-bridge-kinematic-1.1", "status": "ok" if count > 1 and not missing else "partial",
            "frames": count, "metrics": metrics,
            "units": {"lean_deg": "degrees", "arm_swing_L": "arm_length", "arm_swing_R": "arm_length"},
            "valid_frame_fraction": {k: v / count for k, v in support.items()},
            "missing": missing, "missing_reasons": {k: "insufficient_valid_samples" for k in missing},
            "summary": summary, "contacts": contacts}


def standard_reference(source, native, modules, tier="full"):
    if is_authored_male170(native.names):
        world, _ = native.fk()
        skeleton, slots, template = build_cst_world(source, modules, tier)
        return skeleton, slots, template, world, world
    native_slots = {slot: node for slot, node in modules["cst_slots"].items() if node in native.index}
    native_slots.update({n: n for n in native.names if n in ("Hips", "Head", "Spine1", "Spine2", "Spine3", "Neck")})
    if "root" in native.index:
        native_slots["motion_root"] = "root"
    world, anatomical, _ = strict_tpose(native, native_slots)
    reference = {n: (anatomical[i, :3, 3], q_from_matrix(anatomical[i, :3, :3])) for i, n in enumerate(native.names)}
    original, slots, template = build_cst_world(source, modules, tier, reference_world=reference)
    rest_world, pos = original.fk()
    rotation = {n: q_from_matrix(rest_world[i, :3, :3]) for i, n in enumerate(original.names)}
    for n in ("motion_root", "Hips", "Spine1", "Spine2", "Spine3", "Neck", "Head", "HeadEnd"):
        if n in rotation:
            rotation[n] = IDENTITY_Q
    for n in original.names:
        if n.startswith(("Heel_", "Eye_")) or n == "Jaw":
            rotation[n] = IDENTITY_Q
    skeleton = build_skeleton_from_global(original.names, {j.name: j.parent for j in original.joints},
                                         dict(zip(original.names, pos)), rotation)
    return skeleton, slots, template, world, anatomical


def save_alignment(folder, skeleton, mapping, *, export_source=False, authored=False, guide=None):
    slots = {slot: node for node, slot in mapping.items()}
    rest, rest_pos = skeleton.fk()
    basis = body_basis(skeleton, slots, rest_pos)
    frames = limb_frames(skeleton, slots, rest_pos, basis)
    tpose, anatomical, evidence = (rest, rest, None) if authored else strict_tpose(skeleton, slots, guide=guide)
    write_json(folder / "alignment.json", {"recipe": RECIPE, "body_basis_in_source_world": basis.tolist(),
        "reference_pose_mode": "authored_fbx_rest" if authored else "aligned",
        **({"tpose_guide": guide} if guide is not None else {}),
        "limb_local_calibration": {
            slot: {"node": slots[slot], "anatomical_axes_in_native_joint": (rest[skeleton.index[slots[slot]], :3, :3].T @ frame).tolist()}
            for slot, frame in frames.items()}, "aligned_tpose": "aligned_tpose.npz",
        "strict_pose_calibration": {slot: (tpose[skeleton.index[node], :3, :3].T @
                                           anatomical[skeleton.index[node], :3, :3]).tolist()
                                   for slot, node in slots.items()},
        "strict_pose_report": "strict_pose_quality.json"})
    np.savez_compressed(folder / "aligned_tpose.npz", joint_names=np.asarray(skeleton.names, dtype=str),
                        world_matrices=tpose, anatomical_world_matrices=anatomical, meters_per_unit=np.float64(1.0))
    if authored:
        return None
    report = strict_pose_report(anatomical, slots, skeleton.names, evidence)
    if not report["passed"]:
        raise RuntimeError(f"Strict T-pose failed: {report}")
    if export_source:
        pose = posed_skeleton(skeleton, anatomical)
        sdk = fbx()
        manager = sdk.FbxManager.Create()
        try:
            ios = sdk.FbxIOSettings.Create(manager, sdk.IOSROOT)
            manager.SetIOSettings(ios)
            scene, _ = create_skeleton_scene(manager, pose)
            scene.GetGlobalSettings().SetSystemUnit(sdk.FbxSystemUnit.m)
            scene.GetGlobalSettings().SetAxisSystem(sdk.FbxAxisSystem.MayaYUp)
            export_scene(manager, ios, scene, folder / "source_tpose.fbx")
        finally:
            manager.Destroy()
        report = verify_strict_fbx(folder / "source_tpose.fbx", pose, slots, evidence)
    write_json(folder / "strict_pose_quality.json", report)
    return evidence


def posed_skeleton(skeleton, world):
    return build_skeleton_from_global(skeleton.names, {j.name: j.parent for j in skeleton.joints},
        dict(zip(skeleton.names, world[:, :3, 3])), dict(zip(skeleton.names, [q_from_matrix(m[:3, :3]) for m in world])))


def verify_strict_fbx(path, expected, slots=None, evidence=None):
    with FbxFile(path) as f:
        skeleton = f.canonical_rest_skeleton()
        world, _ = skeleton.fk()
        reference, _ = expected.fk()
        error = float(np.max(np.abs(world[[skeleton.index[n] for n in expected.names]]-reference)))
        report = ({"passed": True, "reference_pose_mode": "authored_fbx_rest", "checked_joints": len(skeleton.names)}
                  if evidence is None else strict_pose_report(world, slots, skeleton.names, evidence))
        report["max_sdk_matrix_error"] = error
        if not report["passed"] or error > 1e-6:
            raise RuntimeError(f"Strict T-pose SDK readback failed for {path}: {report}")
    return report


def build_standard(target, modules_path, out, height=1.7):
    target, out = Path(target).resolve(), Path(out)
    if out.exists():
        raise FileExistsError(f"Standard output already exists: {out}")
    if height <= 0 or not np.isfinite(height):
        raise ValueError("Standard height must be positive")
    modules = _read_modules(modules_path)
    with FbxFile(target) as source:
        native = source.canonical_rest_skeleton()
        authored = is_authored_male170(native.names)
        _, native_pos = native.fk()
        skeleton, slots, template, t_world, a_world = standard_reference(source, native, modules)
        t_pos = t_world[:, :3, 3]
        for joint in skeleton.joints:
            original = template.by_name[joint.name]
            joint.semantic, joint.side, joint.tier = original.semantic, original.side, original.tier
            joint.role, joint.skinning, joint.source_name = original.role, original.skinning, slots[joint.name]
        _, rest = skeleton.fk()
        foot_slots = [n for n in skeleton.names if n.startswith(("Heel_", "Toe_", "Ball_"))]
        ground = float(min(rest[skeleton.index[n], 1] for n in foot_slots))
        head = skeleton.index["HeadEnd"]
        if rest[head, 1] <= ground:
            raise ValueError("Standard target height is degenerate")
        scale = 1.0 if authored else height / (rest[head, 1] - ground)
        if not authored:
            for joint in skeleton.joints:
                if joint.name == "Hips":
                    joint.rest_t -= np.array([0.0, ground, 0.0])
                joint.rest_t *= scale
        skeleton.template_id = "MetaHuman-CST-Male170-Authored" if authored else "MetaHuman-CST-4"
        original_count = len(source.bones)
        original_unit = source.meters_per_unit
        pose_count = source.scene.GetPoseCount()
        skins = list(skinned_meshes(source))
        skinned = len(skins)
        if authored:
            mesh_count = sum(node.GetMesh() is not None for node in source.nodes)
            influences = {skin.GetCluster(i).GetLink().GetName() for _, _, deformers in skins
                          for skin in deformers for i in range(skin.GetClusterCount())
                          if skin.GetCluster(i).GetLink() is not None}
        repair_bind = is_metahuman_skin(source)
        authored_bind = reconcile_bind_poses(source) if authored and skinned else {}
        if authored_bind.get("conflicting_entries"):
            raise ValueError("The authored standard has inconsistent FBX bind records")
    native_hash = fingerprint(native)
    _, rest = skeleton.fk()
    standard_hash = fingerprint(skeleton)
    target_hash = file_hash(target)
    profile = CharacterProfile(profile_id=f"metahuman.{standard_hash[:12]}", name="MetaHuman standard",
        template_id=skeleton.template_id, source_skeleton=native, cst_skeleton=skeleton,
        mapping={**{bone: slot for slot, bone in slots.items() if bone in native.index},
                 **({"root": "motion_root"} if "root" in native.index else {})},
        morphology=measure_morphology(skeleton, height_m=height), fingerprint=standard_hash,
        source={"format": "fbx", "file": str(target), "sha256": target_hash, "joint_count": original_count,
                "native_fingerprint": native_hash, "native_meters_per_unit": original_unit,
                "bind_working_fbx": "native_bind.fbx" if skinned else None, "rig_rest_record": "rig_rest.json",
                "reference_pose_mode": "authored_fbx_rest" if authored else "aligned",
                "mapped_cst_slots": sorted(n for n,bone in slots.items() if bone in native.index),
                "module_mapping_sha256": file_hash(modules_path), "alignment_recipe": RECIPE})
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".standard-", dir=out.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        bind_quality = authored_bind.copy()
        if repair_bind:
            from fbxpipe.core import ticks_per_second
            with FbxFile(target) as source:
                original_stack = source.scene.GetCurrentAnimationStack()
                ticks = [0, round(ticks_per_second() / source.fps_fraction)]
                tracks = native_tracks(source, native, np.repeat(t_world[None], 2, axis=0), native.names)
                add_pose_take(source.scene, "AlignedTPose", ticks, tracks)
                source.scene.SetCurrentAnimationStack(original_stack)
                export_scene(source.manager, source.ios, source.scene, bundle / "native_bind.fbx",
                             [("AlignedTPose", ticks, tracks)], native=source, skin_quality=bind_quality)
        elif skinned:
            copyfile(target, bundle / "native_bind.fbx")
        if skinned:
            profile.source["bind_working_sha256"] = file_hash(bundle / "native_bind.fbx")
            if authored and profile.source["bind_working_sha256"] != target_hash:
                raise RuntimeError("The authored binding FBX copy differs from the input")
        t_skeleton = posed_skeleton(native, t_world)
        a_skeleton = posed_skeleton(native, a_world)
        metadata = {b["name"]: b for b in modules.get("bones", [])}
        bones = []
        for i, joint in enumerate(native.joints):
            t_joint = t_skeleton.by_name[joint.name]
            bones.append({**metadata.get(joint.name, {}), "name": joint.name, "parent": joint.parent,
                          "a_pose": {"t": joint.rest_t.tolist(), "q": joint.rest_q.tolist(), "world": native_pos[i].tolist()},
                          "t_pose": {"t": t_joint.rest_t.tolist(), "q": t_joint.rest_q.tolist(), "world": t_pos[i].tolist()}})
        module_record = modules
        if authored:
            for bone in bones:
                name = bone["name"]
                slot = profile.mapping.get(name)
                linked = name in influences
                bone.update(cst_slot=slot, skinned=linked,
                            deform=bone.get("deform", linked),
                            module=bone.get("module", "core" if slot else "body_helpers"),
                            subtype=bone.get("subtype", "marker" if slot and not linked else "body_helper"),
                            mirror=bone.get("mirror") if bone.get("mirror") in native.index else None)
            by_module = Counter(bone["module"] for bone in bones)
            by_subtype = Counter(bone["subtype"] for bone in bones)
            module_record = {"source": {"coordinate": modules.get("source", {}).get("coordinate", {}),
                                         "mesh_count": mesh_count, "skinned_bone_count": sum(b["skinned"] for b in bones),
                                         "deform_bone_count": sum(b["deform"] for b in bones)},
                             "modules": {name: {**definition, "count": by_module[name]}
                                         for name, definition in modules["modules"].items()},
                             "summary": {"by_module": dict(by_module), "by_subtype": dict(by_subtype)}}
        write_json(bundle / "rig_rest.json", {**module_record, "bones": bones,
                   "cst_slots": {slot: name for slot,name in slots.items() if name in native.index},
                   "source": {**module_record.get("source", {}), "file": str(target), "sha256": target_hash,
                              "bone_count": original_count, "ground_shift_m": 0.0},
                   "pose_modes": {"a": "native_evaluated_rest", "t": "authored_fbx_rest" if authored else RECIPE}})
        profile.source["rig_rest_sha256"] = file_hash(bundle / "rig_rest.json")
        binding_rig = Rig(native, profile.mapping)
        profile.source.update(solver_graph_hash=GRAPH_HASH, solver_rig_hash=binding_rig.rig_hash)
        profile.save(bundle / "profile.json")
        write_json(bundle / "solver_rig.json", binding_rig.record())
        native_evidence = save_alignment(bundle, native, profile.mapping, authored=authored)
        write_json(bundle / "cst.json", skeleton.to_dict())
        pose = build_umf(profile, {"timestamps": np.zeros(1), "local_rotation": np.tile(IDENTITY_Q, (1, len(rest), 1)),
                                    "root_translation": np.zeros((1, 3)), "root_rotation": IDENTITY_Q[None],
                                    "valid_mask": np.array([[not authored or slots[n] in native.index
                                                             for n in skeleton.names]], dtype=np.uint8)}, 30.0)
        pose.save(bundle / "reference.umf")
        sdk = fbx()
        manager = sdk.FbxManager.Create()
        try:
            ios = sdk.FbxIOSettings.Create(manager, sdk.IOSROOT)
            manager.SetIOSettings(ios)
            for reference, file_name in ((skeleton, "canonical_tpose.fbx"), (t_skeleton, "metahuman_aligned_tpose.fbx"),
                                         (a_skeleton, "metahuman_anatomical_tpose.fbx")):
                scene, _ = create_skeleton_scene(manager, reference)
                scene.GetGlobalSettings().SetSystemUnit(sdk.FbxSystemUnit.m)
                scene.GetGlobalSettings().SetAxisSystem(sdk.FbxAxisSystem.MayaYUp)
                export_scene(manager, ios, scene, bundle / file_name)
        finally:
            manager.Destroy()
        native_slots = {slot: node for node, slot in profile.mapping.items()}
        strict_report = verify_strict_fbx(bundle / "metahuman_anatomical_tpose.fbx", a_skeleton, native_slots, native_evidence)
        write_json(bundle / "strict_pose_quality.json", strict_report)
        cst_evidence = None if authored else strict_tpose(skeleton, {n: n for n in skeleton.names})[2]
        write_json(bundle / "canonical_strict_pose_quality.json", verify_strict_fbx(bundle / "canonical_tpose.fbx",
                   skeleton, {n: n for n in skeleton.names}, cst_evidence))
        with FbxFile(bundle / "canonical_tpose.fbx") as check:
            observed = check.rest_world()
            error = max(float(np.linalg.norm(observed[n][0] - rest[skeleton.index[n]])) for n in skeleton.names)
            if len(check.bones) != len(skeleton.joints) or check.meters_per_unit != 1.0 or error > 0.001:
                raise RuntimeError(f"Standard FBX readback mismatch: position error {error} m")
        report = {"fingerprint": standard_hash, "alignment_recipe": RECIPE, "solver_graph_hash": GRAPH_HASH,
                  "source_bones": original_count, "joints": len(skeleton.joints),
                  "source_sha256": target_hash, "native_skinned_meshes": skinned, "native_pose_count": pose_count,
                  "skin": bind_quality,
                  "native_meters_per_unit": original_unit, "native_fingerprint": native_hash,
                  "reference_scale": scale,
                  "reference_pose_mode": profile.source["reference_pose_mode"], "nominal_label_height_m": height,
                  "head_end_height_above_heel_m": float(rest[head, 1]-min(rest[skeleton.index[n], 1] for n in foot_slots)),
                  "height_m": float(rest[head, 1]), "ground_y_m": float(min(rest[skeleton.index[n], 1] for n in foot_slots)),
                  "max_readback_position_m": error}
        write_json(bundle / "quality.json", report)
        bundle.rename(out)
    return {**report, "output": str(out)}


def spine_distribution(source, source_slots, target, target_slots):
    """Interpolate accumulated rest-relative rotation along unequal spine chains."""
    tip = next((slot for slot in ("Neck", "Head") if slot in source_slots and slot in target_slots), None)
    if tip is None:
        return {}

    def coordinates(skeleton, slots):
        chain = skeleton.chain(slots[tip])
        if slots["Hips"] not in chain[:-1]:
            return [], np.empty(0)
        chain = chain[chain.index(slots["Hips"]):]
        lengths = np.array([np.linalg.norm(skeleton.by_name[n].rest_t) for n in chain[1:]])
        if np.any(lengths <= 1e-9):
            return [], np.empty(0)
        distance = np.r_[0.0, np.cumsum(lengths)]
        return chain, distance / distance[-1]

    src_chain, src_pos = coordinates(source, source_slots)
    dst_chain, dst_pos = coordinates(target, target_slots)
    if not src_chain or not dst_chain or len(src_chain) == len(dst_chain):
        return {}
    result = {}
    for node, value in zip(dst_chain[1:-1], dst_pos[1:-1]):
        right = int(np.searchsorted(src_pos, value, side="right"))
        left = right - 1
        weight = float((value - src_pos[left]) / (src_pos[right] - src_pos[left]))
        result[node] = (src_chain[left], src_chain[right], weight)
    return result


def project(clip: SourceClip, source_map, target: Skeleton, target_map):
    """Transfer calibrated world rotation changes while keeping the target rest lengths."""
    source = clip.skeleton
    reverse = {slot: node for node, slot in source_map.items()}
    target_reverse = {slot: node for node, slot in target_map.items()}
    if "Hips" not in reverse or "Hips" not in target_reverse:
        raise ValueError("Renaming a rig requires a confirmed Hips mapping")
    spine = spine_distribution(source, reverse, target, target_reverse)
    sw, sp = source.fk()
    tw, tp = target.fk()
    world_change, limb_rotations, fixed_offsets = transfer_limb_rotations(clip, reverse, target, target_reverse, sw, tw)
    turn = q_from_matrix(world_change)
    turn_inverse = q_conj(turn)
    sq = np.array([q_from_matrix(m[:3, :3]) for m in sw])
    tq = np.array([q_from_matrix(m[:3, :3]) for m in tw])
    anchor = source.index[reverse.get("motion_root", reverse["Hips"])]
    source_hips = source.index[reverse["Hips"]]
    target_hips = target.index[target_reverse["Hips"]]

    def hip_height(positions, skeleton, hips, slots):
        feet = [positions[skeleton.index[slots[n]], 1] for n in ("Foot_L", "Foot_R") if n in slots]
        return positions[hips, 1] - (min(feet) if feet else np.min(positions[:, 1]))

    ratio = hip_height(tp, target, target_hips, target_reverse) / max(hip_height(sp, source, source_hips, reverse), 1e-6)
    root_name = target.chain(target_reverse["Hips"])[0]
    root_index = target.index[root_name]
    roots = tp[root_index] + ((clip.positions[:, anchor] - sp[anchor]) @ world_change.T) * ratio
    frames = len(clip.time)
    local = np.tile(IDENTITY_Q, (frames, len(target.joints), 1))
    root_r = np.tile(IDENTITY_Q, (frames, 1))
    shifts = np.zeros((frames, len(target.joints), 3))
    valid = np.zeros((frames, len(target.joints)), dtype=np.uint8)
    world_q = np.empty_like(local)
    for i in target._order:
        joint = target.joints[i]
        slot = target_map.get(joint.name)
        source_node = reverse.get(slot)
        if i == root_index and joint.name == "motion_root":
            source_node = source.names[anchor]
        p = target.index[joint.parent] if joint.parent is not None else None
        actual_parent = world_q[:, p] if p is not None else np.repeat(IDENTITY_Q[None], frames, axis=0)
        if source_node is None and joint.name not in spine:
            world_q[:, i] = np.array([q_mul(q, joint.rest_q) for q in actual_parent])
            continue
        if joint.name in spine:
            low, high, weight = spine[joint.name]
            left, right = source.index[low], source.index[high]
            q_left, q_right = q_conj(sq[left]), q_conj(sq[right])
            desired = np.array([q_mul(q_mul(turn, q_slerp(q_mul(a, q_left), q_mul(b, q_right), weight)),
                                      q_mul(turn_inverse, tq[i]))
                                for a, b in zip(clip.rotations[:, left], clip.rotations[:, right])])
        else:
            s = source.index[source_node]
            correction = q_mul(q_conj(sq[s]), q_mul(turn_inverse, tq[i]))
            desired = np.array([q_mul(q_mul(turn, q), correction) for q in clip.rotations[:, s]])
        if slot in limb_rotations:
            aligned, available = limb_rotations[slot]
            desired[available] = aligned[available]
        world_q[:, i] = desired
        valid[:, i] = source_node is not None
        if i == root_index:
            root_r[:] = [q_mul(q, q_conj(joint.rest_q)) for q in desired]
        else:
            local[:, i] = [q_mul(q_conj(joint.rest_q), q_mul(q_conj(pq), dq))
                           for pq, dq in zip(actual_parent, desired)]
            slot_of_parent = target_map.get(joint.parent)
            source_parent = reverse.get(slot_of_parent)
            if (joint.name not in fixed_offsets and source_parent is not None and source_node is not None
                    and source.by_name[source_node].parent == source_parent):
                s = source.index[source_node]
                si = source.index[source_parent]
                offset = (sw[si, :3, :3].T @ (sp[s] - sp[si]))
                posed = clip.positions[:, s] - clip.positions[:, si]
                local_t = np.array([q_to_matrix(q).T @ d for q, d in zip(clip.rotations[:, si], posed)])
                base_change = tw[p, :3, :3].T @ world_change @ sw[si, :3, :3]
                shifts[:, i] = ((local_t - offset) @ base_change.T) * ratio
    return {"local_rotation": local, "root_translation": roots, "root_rotation": root_r, "spine_distribution": spine,
            "local_translation": shifts, "valid_mask": valid, "timestamps": clip.time - clip.time[0]}


def ingest(path, standard, out, *, take=None, skeleton=None, overrides=None, reference_frame=None,
           unit_scale=1.0, z_up=False, source_profile=None, tpose_reference=None, body_only=False):
    path, out = Path(path), Path(out)
    if out.exists():
        raise FileExistsError(f"Ingest output already exists: {out}")
    bundle_path = Path(standard)
    standard = CharacterProfile.load(bundle_path / "profile.json")
    if standard.source.get("solver_graph_hash", GRAPH_HASH) != GRAPH_HASH:
        raise ValueError("Standard uses an older solver graph. Rebuild the standard before ingesting.")
    if standard.source.get("alignment_recipe", RECIPE) != RECIPE:
        raise ValueError("Standard uses an older T-pose recipe. Rebuild the standard before ingesting.")
    target = standard.cst_skeleton
    cst_rig = Rig(target, {n: n for n in target.names})
    binding_rig = load_solver_rig(bundle_path) if (bundle_path / "solver_rig.json").is_file() else cst_rig
    suffix = path.suffix.lower()
    if suffix == ".fbx":
        clips = read_fbx(path, take, reference_frame, skeleton)
    elif suffix == ".bvh":
        if take is not None and take != path.stem:
            raise ValueError(f"BVH contains a single take named {path.stem!r}")
        clips = [read_bvh(path, unit_scale, z_up)]
    elif suffix in (".glb", ".gltf"):
        from fbxpipe.gltf import read_gltf
        clips = read_gltf(path, take, skeleton)
    else:
        raise ValueError(f"Unsupported input format: {suffix}")
    if reference_frame is not None and suffix != ".fbx":
        raise ValueError("Explicit reference sample currently applies to FBX takes")
    sha = file_hash(path)
    guide = tpose_guide(tpose_reference) if tpose_reference else None
    approved = CharacterProfile.load(Path(source_profile)) if source_profile else None
    overrides = overrides or {}
    confirmed = {node: slot for node, slot in profile_mapping(approved, allow_partial=body_only).items()
                 if slot not in overrides.values()} if approved else {}
    confirmed.update(overrides)
    results = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ingest-", dir=out.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        for i, clip in enumerate(clips):
            seed = fingerprint(clip.skeleton)
            if approved and approved.fingerprint != seed:
                raise ValueError("Saved source Profile does not match the imported reference skeleton")
            mapping, report = resolve(clip.skeleton, clip.semantics, confirmed, allow_partial=body_only)
            if report["missing_required"] or report["hierarchy_conflicts"]:
                raise ValueError(f"Cannot confirm humanoid mapping for {path.name}/{clip.name}: {report}")
            source_rig = Rig(clip.skeleton, mapping, guide)
            controls = extract(clip, source_rig)
            validation, errors = verify_replay(clip, source_rig, controls)
            motion = solve(cst_rig, controls, "full_body_ik" if body_only else "limb_ik", body_only=body_only)
            report["spine_distribution"] = motion["spine_distribution"]
            src_meta = {"format": suffix[1:], "file": str(path.resolve()), "fps_rational": str(clip.fps)}
            if clip.fps.denominator == 1:
                src_meta["fps_rational"] += "/1"
            doc = build_umf(standard, motion, float(clip.fps), src_meta)
            profile_id = f"source.{seed[:12]}"
            doc.manifest["provenance"].update(source_sha256=sha, source_take=clip.name,
                source_start_sec=float(clip.time[0]), source_skeleton_hash=seed, reference_frame=reference_frame,
                mapping_profile_id=profile_id, pipeline_version="motion-bridge 1.3.0")
            doc.manifest["views"] = {
                "authoritative": "native",
                "native": {"skeleton_hash": seed, "payload": "native.npz", "recipe": "source_world_samples_v1"},
                "reference": {"skeleton_hash": standard.fingerprint, "payload": "data.npz",
                              "derived_from": "native", "recipe": RECIPE},
            }
            if issues := doc.validate():
                raise ValueError(f"Invalid UMF: {issues}")
            safe_take = re.sub(r"[^\w-]+", "_", clip.name)[:80]
            sub = f"{i:03d}-{safe_take}.umf"
            loc = bundle / sub
            loc.mkdir()
            doc.manifest["x_extensions"] = {"solver": archive_solver(loc, source_rig, controls, validation, errors)}
            doc.manifest["x_extensions"]["solver"].update(tpose_comparison="tpose_comparison.json",
                source_tpose="source_tpose.fbx", strict_pose_quality="strict_pose_quality.json", body_only=body_only)
            if body_only:
                doc.manifest["x_extensions"]["solver"]["target_projection_recipe"] = RELATIVE_RECIPE
            comparison = tpose_comparison(source_rig, binding_rig, guide=guide)
            comparison["source_reference"] = "selected_fbx_sample" if reference_frame is not None else "decoded_format_rest"
            comparison["reference_frame"] = reference_frame
            write_json(loc / "tpose_comparison.json", comparison)
            doc.save(loc)
            save_alignment(loc, clip.skeleton, mapping, export_source=True, guide=guide)
            archive_native(loc, clip)
            source_data = {"format": suffix[1:], "file": str(path.resolve()), "take": clip.name,
                           "skeleton_root": skeleton}
            if guide is not None:
                source_data["tpose_guide"] = guide
            CharacterProfile(profile_id=profile_id, name=path.stem, source=source_data,
                             source_skeleton=clip.skeleton, cst_skeleton=target, mapping=mapping,
                             morphology={"bone_lengths": clip.skeleton.bone_lengths()},
                             mapping_stats=report, fingerprint=seed).save(loc / "profile.json")
            write_json(loc / "style.json", style_report(UMFDocument.load(loc), recompute=True))
            write_json(loc / "mapping.json", {"mapping": mapping, **report})
            results.append({"take": clip.name, "frames": len(clip.time), "fps": float(clip.fps),
                            "source_span_s": [float(clip.time[0]), float(clip.time[-1])], "umf": str(out / sub),
                            "mapped": report["mapped"], "verified": validation["verified"]})
        if not results:
            raise ValueError(f"No usable animation in {path}")
        write_json(bundle / "intake.json", {"source": str(path.resolve()), "takes": results})
        bundle.rename(out)
    return results


def analyze_umf(path, output=None):
    doc = UMFDocument.load(Path(path))
    if errors := doc.validate():
        raise ValueError(f"Invalid UMF: {errors}")
    report = style_report(doc, recompute=True)
    solver = doc.manifest.get("x_extensions", {}).get("solver")
    if solver:
        load_controls(path)
        report["solver"] = json.loads((Path(path) / "solver_validation.json").read_text(encoding="utf-8"))
    write_json(output or Path(path) / "style.json", report)
    return report
