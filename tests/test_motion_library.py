"""Three-format reference, ingest and edit regression on independent local fixtures."""
from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fbxpipe.core import FbxFile, fbx, ticks_per_second
from fbxpipe.alignment import CHAINS, aligned_tpose, canonical_axes, strict_pose_report, strict_tpose
from fbxpipe.edit import _segment_style, _style, apply_job
from fbxpipe.gltf import _accessor, _sample, read_gltf
from fbxpipe.library import build_standard, ingest, project, verify_solver_archive, write_json
from fbxpipe.pipeline import MODULES, TARGET_FBX
from fbxpipe.pose_calibration import polish, report as pose_report
from fbxpipe.readers import SourceClip, read_bvh, read_fbx
from fbxpipe.solver import Rig, extract, quaternions, roll_matrices, solve, stabilize_arm, verify_replay
from fbxpipe.trajectory import derivatives
from fbxpipe.writer_full import add_pose_take, create_skeleton_scene, export_scene
from umf.bvh import write_bvh
from umf.contacts import lock_foot_contacts
from umf.core import IDENTITY_Q, Joint, Skeleton, load_cst_template, q_axis_angle, q_to_matrix
from umf.io import UMFDocument


def make_gltf(path, skel, q, root):
    from pygltflib import GLTF2

    stage = bytearray()
    views, accessors = [], []
    def store(array, kind):
        array = np.asarray(array, dtype="<f4")
        data = array.tobytes()
        views.append({"buffer": 0, "byteOffset": len(stage), "byteLength": len(data)})
        accessors.append({"bufferView": len(views) - 1, "componentType": 5126,
                          "count": len(array), "type": kind})
        stage.extend(data)
        return len(accessors) - 1

    times = store(np.arange(len(root)) / 30, "SCALAR")
    samplers = [{"input": times, "output": store(root, "VEC3"), "interpolation": "LINEAR"}]
    channels = [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]
    for i in range(len(skel.joints)):
        if not np.allclose(q[:, i], IDENTITY_Q):
            samplers.append({"input": times, "output": store(q[:, i], "VEC4"), "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": i, "path": "rotation"}})
    nodes = [{"name": joint.name, "translation": joint.rest_t.tolist(),
              "children": [skel.index[n] for n in skel.children(joint.name)]} for joint in skel.joints]
    model = GLTF2.from_json(json.dumps({"asset": {"version": "2.0"}, "scene": 0,
        "scenes": [{"nodes": [0]}], "nodes": nodes, "skins": [{"joints": list(range(len(nodes)))}],
        "animations": [{"name": "Base", "samplers": samplers, "channels": channels}],
        "buffers": [{"byteLength": len(stage)}], "bufferViews": views, "accessors": accessors}))
    model.set_binary_blob(bytes(stage))
    model.save_binary(str(path))


def make_motions(folder):
    template = load_cst_template("core")
    source = Skeleton([replace(j, rest_q=IDENTITY_Q.copy()) for j in template.joints], template.template_id)
    n = 160
    time = np.arange(n) / 30
    rotation = np.tile(IDENTITY_Q, (n, len(source.joints), 1))
    translation = np.stack((0.1 * time, 0.02 * np.sin(time), 0.3 * time), axis=1)
    for name, axis, amount in (("UpperArm_L", "Y", 0.55), ("LowerArm_L", "Z", 0.3),
                                ("UpperArm_R", "Y", -0.35), ("Thigh_R", "X", 0.22)):
        rotation[:, source.index[name]] = [q_axis_angle(axis, amount * np.sin(4 * t)) for t in time]
    worlds, positions = source.fk_sequence(rotation, translation)
    bvh, glb, fbx_path = (folder / f"fixture.{suffix}" for suffix in ("bvh", "glb", "fbx"))
    write_bvh(bvh, source, rotation, translation, np.tile(IDENTITY_Q, (n, 1)), 30)
    make_gltf(glb, source, rotation, translation)
    sdk = fbx()
    manager = sdk.FbxManager.Create()
    try:
        ios = sdk.FbxIOSettings.Create(manager, sdk.IOSROOT)
        manager.SetIOSettings(ios)
        scene, nodes = create_skeleton_scene(manager, source)
        scene.GetGlobalSettings().SetSystemUnit(sdk.FbxSystemUnit.m)
        scene.GetGlobalSettings().SetTimeMode(sdk.FbxTime.EMode.eFrames30)
        ticks = [round(t * ticks_per_second()) for t in time]
        tracks = {name: (nodes[name], worlds[:, source.index[name]]) for name in source.names}
        add_pose_take(scene, "Base", ticks, tracks)
        export_scene(manager, ios, scene, fbx_path, [("Base", ticks, tracks)])
    finally:
        manager.Destroy()
    return source, positions, (fbx_path, glb, bvh)


def interpolation_cases():
    from pygltflib import GLTF2

    time = np.array([0.0, 2.0])
    at = np.array([0.5, 1.0, 2.0])
    assert np.allclose(_sample(time, np.array([[0], [4]]), at, "STEP", False), [[0], [0], [4]])
    cubic = np.array([[0.0], [2.0], [5.0], [0.0], [4.0], [0.0]])
    assert np.allclose(_sample(time, cubic, at[1:2], "CUBICSPLINE", False), [[4.25]])
    sparse = GLTF2.from_json(json.dumps({"asset": {"version": "2.0"},
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 32, "byteStride": 16},
                        {"buffer": 0, "byteOffset": 32, "byteLength": 1},
                        {"buffer": 0, "byteOffset": 36, "byteLength": 12}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC3",
                       "sparse": {"count": 1, "indices": {"bufferView": 1, "componentType": 5121},
                                  "values": {"bufferView": 2}}}]}))
    raw = np.asarray([1, 2, 3, 999, 4, 5, 6, 999], dtype="<f4").tobytes()
    raw += b"\x01\x00\x00\x00" + np.asarray([7, 8, 9], dtype="<f4").tobytes()
    assert np.array_equal(_accessor(sparse, [raw], 0), [[1, 2, 3], [7, 8, 9]])


def planted_leg_case():
    skeleton = Skeleton([Joint("Hips", None), Joint("Thigh_L", "Hips", rest_t=np.array([0., 0.9, 0.])),
        Joint("Calf_L", "Thigh_L", rest_t=np.array([0., -0.4, .15])),
        Joint("Foot_L", "Calf_L", rest_t=np.array([0., -0.4, -.15]))])
    root = np.zeros((40, 3))
    root[:, 0] = np.arange(40) * .002
    root[16:26, 1] = .3
    motion = {"root_translation": root, "root_rotation": np.tile(IDENTITY_Q, (40, 1)),
              "local_rotation": np.tile(IDENTITY_Q, (40, 4, 1)),
              "local_translation": np.zeros((40, 4, 3)), "timestamps": np.arange(40)/30}
    report = lock_foot_contacts(skeleton, motion, {n: n for n in skeleton.names}, set(skeleton.names), 30)
    assert report and all(x["max_after_m"] < 1e-5 < x["max_before_m"] for x in report), report
    _, positions = skeleton.fk_sequence(motion["local_rotation"], root, motion["root_rotation"])
    assert np.all(positions[16:26, skeleton.index["Foot_L"], 1] > .35)


def spine_chain_case():
    def rig(count):
        chain = ["Hips", *[f"back_{i}" for i in range(count)], "Head"]
        joints = [Joint("Hips", None)] + [Joint(n, parent, rest_t=np.array([0., 1. / (count + 1), 0.]))
                  for parent, n in zip(chain, chain[1:])]
        return Skeleton(joints)

    source = rig(2)
    turns = np.array([q_axis_angle("Y", angle) for angle in np.linspace(0, .6, 4)])
    _, rest = source.fk()
    clip = SourceClip("twist", source, np.zeros(1), rest[None], turns[None], Fraction(30))
    for count in (3, 5):
        target = rig(count)
        mapping = {"Hips": "Hips", "Head": "Head"}
        pose = project(clip, mapping, target, mapping)
        assert len(pose["spine_distribution"]) == count
        world, positions = target.fk(pose["local_rotation"][0], pose["root_translation"][0], pose["root_rotation"][0])
        assert np.allclose(world[:, :3, :3], [q_to_matrix(q_axis_angle("Y", a)) for a in np.linspace(0, .6, count + 2)])
        assert np.allclose(positions, target.fk()[1])
        assert pose["valid_mask"].sum() == 2


def limb_alignment_case():
    from fbxpipe.core import build_skeleton_from_global
    from umf.core import q_from_matrix

    target = load_cst_template("core")
    rest, joints = target.fk()
    mapping = {n: n for n in target.names}
    yaw = q_to_matrix(q_axis_angle("Y", np.radians(90)))
    source = build_skeleton_from_global(target.names, {j.name: j.parent for j in target.joints},
        dict(zip(target.names, joints @ yaw.T)),
        {j.name: q_from_matrix(yaw @ rest[i, :3, :3]) for i, j in enumerate(target.joints)})
    _, aligned = aligned_tpose(source, mapping)
    _, anatomical, evidence = strict_tpose(source, mapping)
    assert strict_pose_report(anatomical, mapping, source.names, evidence)["passed"]
    forward_shift = anatomical.copy()
    for label, chain in CHAINS.items():
        if label.startswith("arm"):
            forward_shift[[source.index[n] for n in chain], 2, 3] += .05
    assert not strict_pose_report(forward_shift, mapping, source.names, evidence)["passed"]
    side = source.index["Hand_L"]
    anatomical[side, :3, :3] = anatomical[side, :3, :3] @ np.diag([1., -1., -1.])
    assert not strict_pose_report(anatomical, mapping, source.names, evidence)["passed"]
    _, source_rest = source.fk()
    motion = source_rest.copy()
    for label, chain in CHAINS.items():
        a, b, c = [target.index[n] for n in chain]
        ref = canonical_axes(label)
        direction = yaw @ ref[:, 0]
        pole = yaw @ ref[:, 1]
        motion[b] = motion[a] + .31 * direction + .08 * pole
        motion[c] = motion[b] + .19 * direction - .12 * pole
        assert np.allclose((aligned[b] - aligned[a]) / np.linalg.norm(aligned[b] - aligned[a]), ref[:, 0], atol=1e-6)
        assert np.allclose((aligned[c] - aligned[b]) / np.linalg.norm(aligned[c] - aligned[b]), ref[:, 0], atol=1e-6)
    # The measured positions intentionally disagree with the rotations of the native bind.
    sw, _ = source.fk()
    rotations = np.asarray([q_from_matrix(m[:3, :3]) for m in sw])
    clip = SourceClip("bend", source, np.zeros(1), motion[None], rotations[None], Fraction(30))
    fixed = project(clip, mapping, target, mapping)
    _, got = target.fk(fixed["local_rotation"][0], fixed["root_translation"][0], fixed["root_rotation"][0],
                       fixed["local_translation"][0])
    for chain in CHAINS.values():
        i = [source.index[n] for n in chain]
        u = np.diff(motion[i], axis=0) @ yaw
        v = np.diff(got[i], axis=0)
        assert np.allclose(u / np.linalg.norm(u, axis=1, keepdims=True),
                           v / np.linalg.norm(v, axis=1, keepdims=True), atol=1e-6)
        assert np.allclose(np.linalg.norm(v, axis=1), np.linalg.norm(np.diff(joints[i], axis=0), axis=1), atol=1e-6)


def test_library(folder):
    standard = folder / "standard"
    first = build_standard(TARGET_FBX, MODULES, standard)
    second = build_standard(TARGET_FBX, MODULES, folder / "again")
    assert first["fingerprint"] == second["fingerprint"]
    assert abs(first["height_m"] - 1.7) < 1e-6
    assert abs(first["ground_y_m"]) < 1e-6
    source, positions, (fbx_path, glb, bvh) = make_motions(folder)
    clips = [list(read_fbx(fbx_path))[0], list(read_gltf(glb))[0], read_bvh(bvh, 1.0)]
    for clip in clips:
        assert len(clip.time) == len(positions)
        indices = [clip.skeleton.index[n] for n in source.names]
        assert np.max(np.abs(clip.positions[:, indices] - positions)) < 2e-5
    outcomes = []
    for target in (fbx_path, glb, bvh):
        result = ingest(target, standard, folder / target.suffix[1:])[0]
        umf = Path(result["umf"])
        doc = UMFDocument.load(umf)
        assert doc.validate() == [], doc.validate()
        assert doc.valid_mask.shape == (160, 63)
        _, replay = verify_solver_archive(umf)
        assert replay["verified"], replay
        assert (umf / "tpose_comparison.json").is_file() and (umf / "trajectory.npz").is_file()
        assert json.loads((umf / "strict_pose_quality.json").read_text(encoding="utf-8"))["passed"]
        assert (umf / "style.json").is_file()
        with np.load(umf / doc.manifest["views"]["native"]["payload"], allow_pickle=False) as native:
            names = native["joint_names"].tolist()
            indices = [names.index(n) for n in source.names]
            assert np.max(np.abs(native["world_position"][:, indices] - positions)) < 2e-5
        job = folder / f"{target.suffix[1:]}.job.json"
        parameters = {"source": {"umf": str(umf), "range": [10, 42]},
            "target": {"fbx": str(fbx_path), "take": "Base", "range": [120, 152]},
            "operation": "replace", "mask": "left_arm", "transition_frames": 4,
            "style": {"arm_swing_scale": 1.3, "strength": 0.6}, "output_take": "LeftArmEdit",
            "output": f"{target.suffix[1:]}-edit.fbx"}
        write_json(job, parameters)
        outcome = apply_job(job)
        assert outcome["target_range"] == [120, 152]
        assert outcome["frames"] == 160
        assert set(outcome["selected_bones"]) == {"Clavicle_L", "UpperArm_L", "LowerArm_L", "Hand_L"}
        assert outcome["max_local_position_m"] < 1e-5
        assert outcome["max_local_rotation_deg"] < 1e-3
        with FbxFile(outcome["output"]) as reread:
            assert set(reread.stack_names()) == {"Base", "LeftArmEdit"}
        outcomes.append(outcome)
    assert np.ptp([item["style"]["metrics"]["arm_swing_L"] for item in outcomes]) < 1e-4
    swing, lean = [], []
    for weight in (0., .5, 1.):
        rotations = _style(doc, {"UpperArm_L", "Spine1"},
                           {"arm_swing_scale": 1.3, "lean_degrees": 8.0, "strength": weight}, 10, 42)
        if weight == 0:
            assert np.array_equal(rotations, doc.local_rotation)
        metrics = _segment_style(doc, 10, 42, rotations=rotations)
        swing.append(metrics["arm_swing_L"])
        lean.append(metrics["lean_deg"])
    assert np.all(np.diff(swing) > 0), swing
    assert np.all(np.diff(lean) > 0), lean
    for mode, planned_frames in (("blend", 160), ("append", 188), ("new_take", 32)):
        parameters["operation"] = mode
        parameters["output"] = f"{mode}.fbx"
        parameters["weight"] = 0.5
        write_json(job, parameters)
        assert apply_job(job)["frames"] == planned_frames
    short = doc.timestamps[:3].copy()
    short[-1] = short[1] + (short[2] - short[1]) / 4
    with np.load(umf / "data.npz", allow_pickle=False) as payload:
        arrays = {key: payload[key][:3] for key in payload.files}
    arrays["timestamps"] = short
    clipped = folder / "off-grid.umf"
    clipped.mkdir()
    np.savez_compressed(clipped / "data.npz", **arrays)
    doc.manifest["timebase"].update(frame_count=3, timestamps=short.tolist(), duration_sec=float(short[-1]))
    # This manually edited fixture only has standard motion channels, as in a legacy UMF.
    doc.manifest["x_extensions"].pop("solver")
    write_json(clipped / "manifest.json", doc.manifest)
    parameters["source"] = {"umf": str(clipped)}
    parameters["output"] = "off-grid-output.fbx"
    parameters["transition_frames"] = 0
    write_json(job, parameters)
    result = apply_job(job)
    with FbxFile(result["output"]) as reread:
        ticks = reread.sample_ticks(reread.take("LeftArmEdit"))
        assert len(ticks) == 3
        assert ticks[-1] == round(float(short[-1]) * ticks_per_second())


def solver_constraints_case():
    skeleton = load_cst_template("core")
    rig = Rig(skeleton, {n: n for n in skeleton.names})
    local = np.tile(IDENTITY_Q, (1, len(skeleton.names), 1))
    local[0, skeleton.index["LowerArm_L"]] = q_axis_angle("Y", .5)
    world, pos = skeleton.fk_sequence(local)
    clip = SourceClip("bend", skeleton, np.zeros(1), pos, quaternions(world[..., :3, :3]), Fraction(30))
    archive = extract(clip, rig)
    validation, _ = verify_replay(clip, rig, archive)
    assert validation["verified"], validation
    hand = rig.ids["Hand_L"]
    goal = solve(rig, archive, "full_body_ik")["world"][:, hand, :3, 3] + [0., .003, 0.]
    edited = solve(rig, archive, "full_body_ik", goals={"Hand_L": goal})
    report = edited["solver"]["full_body"]
    assert report["converged"] and report["iterations"][0] > 0, report
    archive["limb_pole"][0, 0] *= -1
    broken, _ = verify_replay(clip, rig, archive)
    assert broken["fk"]["passed"] and not broken["limb_ik"]["passed"] and not broken["verified"], broken


def stable_arm_plane_case():
    # A nearly straight middle frame has an ambiguous pole and a spurious 95-degree axial sample.
    angles = np.radians([80., 175., 80.])
    frames = roll_matrices(angles)
    strong = np.array([True, False, True])
    frame, residual, neutral, mode = stabilize_arm(frames, angles, strong, strong.astype(float),
        np.ones(3, dtype=bool), np.arange(3)/30, {"reliable": True, "roll_rad": angles[0]})
    assert np.allclose(frame, np.eye(3), atol=1e-9) and np.allclose(residual, 0), frame
    assert neutral == angles[0] and mode == "native_reference_plane"


def body_only_case():
    source = load_cst_template("full")
    head = source.by_name["Head"]
    target = Skeleton([replace(j, parent="neck_helper", rest_t=j.rest_t*.5) if j.name == head.name else
                       replace(j, rest_t=j.rest_t + [.01, -.02, .025]) if j.name in ("Clavicle_L", "Thigh_L") else
                       replace(j, rest_t=j.rest_t*1.15) if j.name.startswith(("Calf_", "Foot_")) else
                       replace(j, rest_q=q_axis_angle("Z", .13)) if j.name == "UpperArm_L" else j
                       for j in source.joints] + [Joint("neck_helper", head.parent, rest_t=head.rest_t*.5)])
    source_rig = Rig(source, {n: n for n in source.names})
    target_rig = Rig(target, {n: n for n in source.names})
    time = np.arange(9) / 30
    rotations = np.tile(IDENTITY_Q, (len(time), len(source.names), 1))
    rotations[:, source.index["Thumb1_L"]] = q_axis_angle("Y", .5)
    rotations[:, source.index["Toe_L"]] = q_axis_angle("X", .5)
    world, position = source.fk_sequence(rotations, np.zeros((len(time), 3)))
    for name in ("Head", "HeadEnd"):
        position[:, source.index[name], 2] += .2 * time
    hips = source.index["Hips"]
    descendants = [i for i, name in enumerate(source.names) if "Hips" in source.chain(name)]
    position[:, descendants, 1] += time[:, None] * .1
    clip = SourceClip("body", source, time, position, quaternions(world[..., :3, :3]), Fraction(30))
    controls = extract(clip, source_rig)
    pose = solve(target_rig, controls, "full_body_ik", body_only=True)
    result = pose["world"]
    assert np.allclose(result[0], target_rig.bind, atol=1e-8)
    assert pose["solver"]["full_body"]["converged"]
    for i, parent in enumerate(target_rig.parents):
        if parent >= 0:
            actual = result[:, parent, :3, :3].transpose(0,2,1) @ (result[:, i, :3, 3]-result[:, parent, :3, 3])[..., None]
            assert np.allclose(actual[..., 0], target_rig.offsets[i], atol=1e-9)
    pelvis = result[:, target.index["Hips"], :3, 3]
    def leg_length(rig):
        return sum(np.linalg.norm(np.diff(rig.rest[[rig.ids[s] for s in CHAINS[f"leg_{side}"]]], axis=0), axis=-1).sum()
                   for side in "LR")
    assert np.allclose(pelvis-pelvis[0], (position[:, hips]-position[0, hips]) @ source_rig.basis @ target_rig.basis.T
                       * (leg_length(target_rig)/leg_length(source_rig)))
    for parent in ("Neck", "neck_helper"):
        i = target.index[parent]
        assert not pose["valid_mask"][:, i].any()
        assert np.allclose(pose["local_rotation"][:, i], IDENTITY_Q)
    excluded = [target.index[n] for n in ("Thumb1_L", "Toe_L", "Ball_L")]
    assert not pose["valid_mask"][:, excluded].any()
    assert np.allclose(pose["local_rotation"][:, excluded], IDENTITY_Q)
    features = derivatives(time**3, time)
    assert np.allclose(features["jerk_mps3"][3:-3], 6.)


def whole_body_calibration_case():
    skeleton = load_cst_template("full")
    rig = Rig(skeleton, {n: n for n in skeleton.names})
    time = np.arange(8) / 30
    rotations = np.tile(IDENTITY_Q, (len(time), len(skeleton.names), 1))
    reference, positions = skeleton.fk_sequence(rotations)
    clip = SourceClip("planted", skeleton, time, positions, quaternions(reference[..., :3, :3]), Fraction(30))
    controls = extract(clip, rig)
    rotations[:, rig.ids["UpperArm_L"]] = q_axis_angle("Y", .32)
    seed, _ = skeleton.fk_sequence(rotations)
    seed[:, :, 1, 3] += .06
    calibrated, plan = polish(rig, rig, clip, controls, seed)
    summary, arrays = pose_report(rig, plan, calibrated[..., :3, 3], time)
    assert summary["after_rms_m"] < .55 * summary["before_rms_m"]
    assert summary["contact_after"]["plant_height_error_rms_m"] < summary["contact_before"]["plant_height_error_rms_m"]
    assert {"sternum", "abdomen", "neck_base", "toe_L", "toe_R"} <= set(arrays["landmarks"])
    local, offsets = rig.localize(calibrated[..., :3, :3], calibrated[..., :3, 3])
    nonroot = [i for i,p in enumerate(rig.parents) if p >= 0]
    assert np.allclose(offsets[:, nonroot], rig.offsets[nonroot])
    assert np.allclose(local[:, rig.ids["Toe_L"]], rig.rest_local[rig.ids["Toe_L"]])


def posed_fbx_default_case():
    from unittest.mock import patch
    from fbxpipe.core import build_skeleton_from_global
    from fbxpipe.solver import angle

    target = load_cst_template("full")
    mapping = {n: n for n in target.names}
    delta = np.tile(IDENTITY_Q, (2, len(target.names), 1))
    for side, sign in (("L", 1), ("R", -1)):
        delta[:, target.index[f"UpperArm_{side}"]] = q_axis_angle("Z", -.95*sign)
        delta[:, target.index[f"LowerArm_{side}"]] = q_axis_angle("Y", .6*sign)
    world, points = target.fk_sequence(delta)
    motion = quaternions(world[..., :3, :3])
    source = build_skeleton_from_global(target.names, {j.name: j.parent for j in target.joints},
                                       dict(zip(target.names, points[0])), dict(zip(target.names, motion[0])))
    rig = Rig(source, mapping)
    clip = SourceClip("posed_default", source, np.arange(2)/30, points, motion, Fraction(30))
    controls = extract(clip, rig)
    assert str(controls["relative_reference_mode"]) == "estimated_strict_from_posed_default"
    verification, _ = verify_replay(clip, rig, controls)
    assert verification["verified"]
    dst = Rig(target, mapping)
    solved = solve(dst, controls, "full_body_ik", body_only=True)["world"][0, :, :3, 3]
    for side in "LR":
        indices = [rig.ids[s] for s in CHAINS[f"arm_{side}"]]
        measured = np.diff(points[0, indices], axis=0) @ rig.basis
        recovered = np.diff(solved[indices], axis=0) @ dst.basis
        assert np.max(angle(measured, recovered)) < .001
    with patch("fbxpipe.solver.strict_tpose", side_effect=AssertionError("motion-direct entered T-pose synthesis")):
        direct = extract(clip, rig, motion_direct=True)
        verified, _ = verify_replay(clip, rig, direct)
        actual = solve(dst, direct, "full_body_ik", body_only=True)["world"][0, :, :3, 3]
    assert verified["verified"] and str(direct["relative_reference_mode"]) == "observed-body-motion-v1"
    for side in "LR":
        indices = [rig.ids[s] for s in CHAINS[f"arm_{side}"]]
        assert np.max(angle(np.diff(points[0, indices], axis=0) @ rig.basis,
                            np.diff(actual[indices], axis=0) @ dst.basis)) < .001


def missing_observations_case():
    from umf.semantic import resolve

    target = load_cst_template("full")
    source = Skeleton([j for j in target.joints if not ({"Head", "UpperArm_R"} & set(target.chain(j.name)))])
    mapping, diagnostic = resolve(source, allow_partial=True)
    assert not diagnostic["missing_required"] and {"Head", "UpperArm_R", "Hand_R"} <= set(diagnostic["missing_optional"])
    source_rig, target_rig = Rig(source, mapping), Rig(target, {n:n for n in target.names})
    t = np.arange(6)/30
    q = np.tile(IDENTITY_Q, (len(t), len(source.names),1))
    q[:,source.index["UpperArm_L"]] = [q_axis_angle("Z", a) for a in np.linspace(0., .4, len(t))]
    world, points = source.fk_sequence(q)
    valid = np.ones(points.shape[:2], dtype=np.uint8)
    valid[2,source.index["UpperArm_L"]] = 0
    clip = SourceClip("partial", source, t, points, quaternions(world[..., :3, :3]), Fraction(30), valid_mask=valid)
    controls = extract(clip, source_rig)
    seed = solve(target_rig, controls, "full_body_ik", body_only=True)
    done, plan = polish(source_rig, target_rig, clip, controls, seed["world"], support=seed["valid_mask"])
    local, offsets = target_rig.localize(done[..., :3, :3],done[..., :3, 3])
    for name in ("Neck", "Head", "UpperArm_R", "LowerArm_R", "Hand_R"):
        i = target.index[name]
        assert name not in plan["animated_nodes"] and not seed["valid_mask"][:,i].any()
        assert np.allclose(local[:,i], target_rig.rest_local[i]) and np.allclose(offsets[:,i],target_rig.offsets[i])
    i = target.index["UpperArm_L"]
    assert np.allclose(local[2,i],target_rig.rest_local[i]) and not np.allclose(local[-1,i],target_rig.rest_local[i])


def shoulder_and_sole_case():
    from fbxpipe.solver import angle, matrices, unit

    standard = load_cst_template("full")
    target = Skeleton([replace(j, rest_t=j.rest_t*1.3) if j.name.startswith("UpperArm_") else j
                       for j in standard.joints])
    foot = "Foot_L"
    source = Skeleton([j for j in standard.joints if foot not in standard.chain(j.name)[:-1]] + [
        Joint(f"Toe{i}", foot, rest_t=np.array([x, -.035, .12]))
        for i, x in enumerate(np.linspace(.055, -.055, 5))])
    source_rig = Rig(source, {n: n for n in standard.names})
    target_rig = Rig(target, {n: n for n in target.names})
    clock = np.arange(5)/30
    q = np.tile(IDENTITY_Q, (len(clock), len(source.names), 1))
    for k, amount in enumerate(np.linspace(0., .12, len(clock))):
        q[k, source.index["Clavicle_L"]] = q_axis_angle("Y", amount)
        q[k, source.index["Calf_L"]] = q_axis_angle("X", .3*amount)
        q[k, source.index[foot]] = quaternions(matrices(q_axis_angle("Y", 2*amount)) @
            matrices(q_axis_angle("X", 3*amount)) @ matrices(q_axis_angle("Z", -amount)))
        q[k, source.index["Toe0"]] = q_axis_angle("X", 5*amount)
    world, points = source.fk_sequence(q)
    clip = SourceClip("whole_foot", source, clock, points, quaternions(world[..., :3, :3]), Fraction(30))
    controls = extract(clip, source_rig)
    assert controls["foot_orientation_method"][0] == "multi_toe_forefoot" and controls["foot_toe_root_count"][0] == 5
    sole = world[0,source.index[foot],:3,:3] @ source_rig.foot_frames[foot]
    one_toe = points[0,source.index["Toe0"]]-points[0,source.index[foot]]
    assert angle(sole[:,2], unit(one_toe)) > 15
    controls["relative_reference_mode"] = np.array("authored_guide")
    seed = solve(target_rig, controls, "full_body_ik", body_only=True)
    done, _ = polish(source_rig, target_rig, clip, controls, seed["world"], support=seed["valid_mask"])
    local, offsets = target_rig.localize(done[..., :3, :3], done[..., :3, 3])
    i, a = (target.index[s] for s in (foot, "Clavicle_L"))
    assert np.allclose(target_rig.basis.T @ done[:, i, :3,:3] @ target_rig.foot_frames[foot],
                       matrices(controls["foot_orientation_xyzw"][:,0]), atol=1e-8)
    assert np.allclose(offsets[:,1:], target_rig.offsets[1:], atol=1e-8)
    assert np.allclose(local[0,a], target_rig.rest_local[a]) and not np.allclose(local[-1,a], local[0,a])
    assert np.allclose(local[:,target.index["Toe_L"]], target_rig.rest_local[target.index["Toe_L"]])


def trajectory_impulse_case():
    from fbxpipe.solver import despike_tracks

    clock = np.arange(33)/24
    curve = np.stack((clock, .1*np.sin(2*np.pi*clock), np.zeros_like(clock)), axis=-1)[:, None]
    noisy = curve.copy()
    noisy[15, 0, 2] = .012
    clean = despike_tracks(noisy, clock, np.ones(noisy.shape[:2], bool), .8)
    assert abs(clean[15, 0, 2]) < .006
    assert np.allclose(clean[[0, -1]], curve[[0, -1]])
    assert np.ptp(clean[:, 0, 1]) == np.ptp(curve[:, 0, 1])


def foot_plane_observations_case():
    from fbxpipe.motion_analysis import describe
    from fbxpipe.solver import BODY_GUIDES

    clock = np.arange(8)/30
    p = np.zeros((len(clock),len(BODY_GUIDES),3))
    valid = np.zeros(p.shape[:2], bool)
    def set_point(slot, point):
        i = BODY_GUIDES.index(slot)
        p[:,i] = point
        valid[:,i] = True
    for slot, point in {"Thigh_L":[0.,1.8,-.3], "Calf_L":[0.,1.,.2], "Foot_L":[0.,0.,0.],
                        "Toe_L":[0.,.2/np.sqrt(3.),.2], "Heel_L":[0.,0.,-.1]}.items():
        set_point(slot, point)
    i = BODY_GUIDES.index("Toe_L")
    p[4:, i, 0] = .2
    valid[-1,BODY_GUIDES.index("Heel_L")] = False
    sole = np.broadcast_to(np.eye(3), (len(clock),2,3,3))
    summary, arrays = describe(p, valid, clock, sole, np.ones(sole.shape[:2],bool), 1.)
    assert np.allclose(arrays["foot_L_leg_plane_pitch"], 30.)
    assert np.allclose(arrays["foot_L_toe_ankle_knee_ground"][:4], 0.)
    assert np.allclose(arrays["foot_L_toe_ankle_knee_ground"][4:], 45.)
    assert summary["foot_L_toe_ankle_heel"]["valid_frames"] == len(clock)-1
    assert np.isnan(arrays["foot_L_toe_ankle_heel_velocity"][-2:]).all()
    assert summary["groups"]["knee_ankle_toe_L"]["complete_frames"] == len(clock)
    assert summary["groups"]["heel_ankle_toe_L"]["complete_frames"] == len(clock)-1
    assert summary["groups"]["leg_foot_L"]["complete_frames"] == 0
    assert summary["groups"]["leg_foot_L"]["joint_observed_frames"] == [8, 8, 8, 0, 8]


def v2_plane_observations_case():
    from rig_v2.chain_planes import angular_rates, frame, pole_step, signed_angle

    clock = np.arange(21) / 30.
    wrapped = (179. + 30. * clock + 180.) % 360. - 180.
    wrapped[10] = np.nan
    rates = angular_rates(wrapped, clock)
    np.testing.assert_allclose(rates[[2, 8, 12, 19], 0], 30.)
    assert np.isnan(rates[[9, 10, 11], 0]).all() and np.isnan(rates[7:14, 2]).all()

    horizontal = np.array([[0., 0., 1.]])
    plane_normal = np.array([[-3., 2., 0.]]) / np.sqrt(13.)
    foot = np.sqrt(3.)/2. * horizontal + .5 * np.cross(plane_normal, horizontal) + .4 * plane_normal
    np.testing.assert_allclose(signed_angle(horizontal, foot, plane_normal), 30.)

    basis, _ = frame(np.array([[1., 0., 0.], [0., 1., 0.], [0., 1., 0.]]),
                     np.array([[0., 0., 1.], [0., 0., 1.], [1., 0., 0.]]))
    np.testing.assert_allclose(pole_step(basis, np.ones(3, bool))[1:], [0., 90.])
    assert np.isnan(pole_step(basis, np.array([True, False, True]))).all()


if __name__ == "__main__":
    interpolation_cases()
    planted_leg_case()
    spine_chain_case()
    limb_alignment_case()
    solver_constraints_case()
    stable_arm_plane_case()
    body_only_case()
    whole_body_calibration_case()
    shoulder_and_sole_case()
    trajectory_impulse_case()
    foot_plane_observations_case()
    v2_plane_observations_case()
    posed_fbx_default_case()
    missing_observations_case()
    with TemporaryDirectory() as directory:
        test_library(Path(directory))
    print("PASS three-format intake and edits, standard, style weights, unequal spines and contact IK")
