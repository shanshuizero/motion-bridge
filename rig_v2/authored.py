"""Build a fingerless V2 biped and animated IK guides from the authored base FBX."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fbxpipe.alignment import axes
from fbxpipe.core import FbxFile, fbx, fbx_matrix_np, time_from_ticks
from fbxpipe.library import file_hash
from fbxpipe.writer_full import export_scene
from .cli import export_job, ik_plane, make_scene, write_json
from .solve import Pose, unit
from .spec import definition, hash_definition


def read_reference(source, rig):
    aliases = {"motion_root": "root", "pelvis_forward_ref": "pelvi_front",
               "chest_forward_ref": "chest_front"}
    for side in "lr":
        aliases.update({f"{role}_{side}": f"{native}_{side}" for role, native in (
            ("palm_center", "hand_mid"), ("hand_tip", "hand_end"), ("palm_normal_ref", "hand_down"),
            ("elbow_pole_ref", "arm_back"), ("knee_pole_ref", "leg_front"), ("toe_tip", "toes_end"),
            ("heel", "heel"),
        )})
    with FbxFile(source) as file:
        nodes = {node.GetName(): node for node in file.nodes}
        if len(nodes) != len(file.nodes):
            raise ValueError("The authored rig requires unique FBX node names")
        aliases["head_top"] = next((name for name in ("head_end", "hend_end", "head_top") if name in nodes), "head_end")
        names = {n: aliases.get(n, n) for n in (*rig["joints"], *aliases)}
        missing = set(names.values()) - nodes.keys()
        if missing:
            raise ValueError(f"Missing required reference nodes: {sorted(missing)}")
        if file.meters_per_unit != 1.0 or not np.allclose(file.axis_to_canonical(), np.eye(3)):
            raise ValueError("Expected the authored metre, Y-up FBX reference")
        for name, joint in rig["joints"].items():
            parent = nodes[names[name]].GetParent()
            expected = names[joint["parent"]] if joint["parent"] else file.root.GetName()
            if parent.GetName() != expected:
                raise ValueError(f"Unexpected parent for {names[name]}: {parent.GetName()}")
        positions = {n: fbx_matrix_np(nodes[native].EvaluateGlobalTransform())[:3, 3]
                     for n, native in names.items()}
        if not all(np.isfinite(p).all() for p in positions.values()):
            raise ValueError("Non-finite reference joint")
        head_height = float(positions["head_top"][1])
        if abs(head_height - 1.70) > .002 or abs(positions["motion_root"][1]) > .002:
            raise ValueError(f"Uncalibrated reference height or ground: {head_height} m")
        sdk = fbx()
        semantic_names = {native: name for name, native in names.items()}
        marker_parents = {}
        for name in (n for n in aliases if n not in rig["joints"]):
            node = nodes[names[name]]
            parent = node.GetParent().GetName()
            attribute = node.GetNodeAttribute()
            if (attribute is None or attribute.GetAttributeType() != sdk.FbxNodeAttribute.EType.eSkeleton
                    or parent not in semantic_names):
                raise ValueError(f"Expected an authored marker joint with a known parent: {names[name]}")
            marker_parents[name] = semantic_names[parent]
        criteria = sdk.FbxCriteria.ObjectType(sdk.FbxConstraintSingleChainIK.ClassId)
        distances = {}
        for i, joint in enumerate(("ankle_l", "wrist_l", "ankle_r", "wrist_r"), 1):
            name = f"ikHandle{i}"
            if name in nodes:
                p = fbx_matrix_np(nodes[name].EvaluateGlobalTransform())[:3, 3]
                distances[name] = {"expected_end": joint, "gap_m": float(np.linalg.norm(p - positions[joint])),
                                   "node_type": nodes[name].GetNodeAttribute().GetAttributeType().name}
        report = {"path": str(source), "sha256": file_hash(source), "metres_per_unit": file.meters_per_unit,
                  "source_joint_names": names, "source_head_end_y_m": head_height,
                  "source_marker_parents": marker_parents,
                  "source_mesh_count": sum(node.GetMesh() is not None for node in file.nodes),
                  "source_root_local_scale": list(nodes[names["motion_root"]].LclScaling.Get()),
                  "source_skeleton_nodes_with_nonzero_rotate": sum(
                      bool(np.linalg.norm(list(b.node.LclRotation.Get())) > 1e-5) for b in file.bones),
                  "source_native_chain_constraints": file.scene.GetSrcObjectCount(criteria),
                  "source_controls": distances}
    positions["head_top"][1] = 1.70
    return positions, report


def fit_definition(source):
    neutral = Pose(definition())
    rig = definition()
    rig["joints"] = {n: d for n, d in rig["joints"].items() if d["family"] != "finger"}
    points, report = read_reference(source, rig)
    upper = np.array([0., 1., 0.])
    forward = np.array([0., 0., 1.])
    basis = {"motion_root": np.eye(3)}
    torso = ("pelvis", "lumbar_lower", "lumbar_upper", "thorax_lower", "chest",
             "neck_base", "neck_upper", "head", "head_top")
    for start, end in zip(torso, torso[1:]):
        basis[start] = axes(points[end] - points[start], forward)
    for name in ("jaw", "eye_l", "eye_r"):
        basis[name] = neutral.world[name][:3, :3]

    hold = {"sternum", "face_frame", "nose_tip", "sacrum", "eye_gaze_l", "eye_gaze_r"}
    default_markers = rig["markers"]
    rig["markers"] = {}
    old_meshes = rig["proxy_meshes"]
    rig["proxy_meshes"] = {}
    for side in "lr":
        def n(part):
            return f"{part}_{side}"

        for limb, names, pole in (("arm", ("upper_arm", "forearm", "wrist"), "elbow"),
                                  ("leg", ("thigh", "shin", "ankle"), "knee")):
            start, mid, end = map(n, names)
            guide = points[n(pole + "_pole_ref")] - points[start]
            basis[start] = axes(points[mid] - points[start], guide)
            basis[mid] = axes(points[end] - points[mid], guide)
            lengths = [float(np.linalg.norm(points[b] - points[a])) for a, b in ((start, mid), (mid, end))]
            control = rig["controls"][n(pole + "_pole")]
            control["reference_direction_world"] = unit(guide).tolist()
            control["display_distance_m"] = float(np.linalg.norm(guide))
            rig["chains"][n(limb + "_basic")]["segment_lengths_m"] = lengths
        basis[n("clavicle")] = axes(points[n("upper_arm")] - points[n("clavicle")], upper)
        basis[n("ankle")] = axes(points[n("ball")] - points[n("ankle")], upper)
        basis[n("ball")] = axes(points[n("toe_tip")] - points[n("ball")], upper)
        basis[n("wrist")] = axes(points[n("hand_tip")] - points[n("palm_center")],
                                points[n("palm_normal_ref")] - points[n("palm_center")])

    for name, record in rig["joints"].items():
        if not np.allclose(basis[name].T @ basis[name], np.eye(3)) or np.linalg.det(basis[name]) < 0.99999:
            raise ValueError(f"Invalid right-handed reference basis for {name}")
        record["reference_position_m"] = points[name].tolist()
        record["reference_axes"] = basis[name].tolist()

    def marker(name, parent, point, kind, frame=None):
        frame = basis[parent] if frame is None else frame
        current = {"parent": parent, "kind": kind,
                   "local_position_m": (basis[parent].T @ (point - points[parent])).tolist(),
                   "local_axes": (basis[parent].T @ frame).tolist()}
        if name in report["source_marker_parents"]:
            current.update(fbx_joint=True, fbx_parent=report["source_marker_parents"][name])
        rig["markers"][name] = current

    def proxy(name, parent, center, radii, family, frame):
        rig["proxy_meshes"][name] = {"parent": parent, "geometry": "ellipsoid", "family": family,
                                    "local_center_m": (basis[parent].T @ (center - points[parent])).tolist(),
                                    "local_axes": (basis[parent].T @ frame).tolist(), "radii_m": list(radii)}

    for name in default_markers:
        if name in hold:
            record = default_markers[name]
            before, _ = neutral.frame(name)
            marker(name, record["parent"], before[:3, 3], record["kind"], before[:3, :3])
    marker("head_top", "head", points["head_top"], "extent")
    for parent in ("pelvis", "chest"):
        name = parent + "_forward_ref"
        marker(name, parent, points[name], "direction_reference")

    for name, record in old_meshes.items():
        if record["family"] != "body":
            continue
        parent = record["parent"]
        raw = neutral.world[parent]
        center = raw[:3, 3] + raw[:3, :3] @ record["local_center_m"]
        radii, frame = record["radii_m"], raw[:3, :3] @ record["local_axes"]
        if name == "head_surface":
            radii, frame = (.081, .104, .078), np.eye(3)
            center[1] = 1.70 - radii[1]
        proxy(name, parent, center, radii, "body", frame)

    rig["ik_planes"] = {}
    for side, sign in (("l", 1.), ("r", -1.)):
        def n(part):
            return f"{part}_{side}"

        for name, parent, kind in (("palm_center", "wrist", "palm_landmark"),
                                   ("palm_normal_ref", "wrist", "direction_reference"),
                                   ("hand_tip", "wrist", "extent"), ("elbow_pole_ref", "upper_arm", "pole_reference"),
                                   ("knee_pole_ref", "thigh", "pole_reference"), ("heel", "ankle", "sole_patch"),
                                   ("toe_tip", "ball", "sole_patch")):
            marker(n(name), n(parent), points[n(name)], kind)
        marker(n("palm_frame"), n("wrist"), points[n("palm_center")], "palm", basis[n("wrist")])
        heel, ball, toe = (points[n(i)].copy() for i in ("heel", "ball", "toe_tip"))
        for p in (heel, ball, toe):
            p[1] = 0.
        foot = axes(toe - heel, upper)
        sole = np.column_stack((np.cross(upper, foot[:, 0]), upper, foot[:, 0]))
        marker(n("sole_frame"), n("ankle"), (heel + toe) / 2, "sole", sole)
        for name, lateral in (("ball_medial", -sign * .038), ("ball_lateral", sign * .038)):
            marker(n(name), n("ball"), ball + sole[:, 0] * lateral, "sole_patch", sole)
        for name, a, b, width, depth, family in (
            ("shoulder_surface", "clavicle", "upper_arm", .038, .041, "arm"),
            ("upper_arm_surface", "upper_arm", "forearm", .045, .048, "arm"),
            ("forearm_surface", "forearm", "wrist", .035, .036, "arm"),
            ("hand_surface", "wrist", "hand_tip", .023, .046, "hand"),
            ("thigh_surface", "thigh", "shin", .072, .069, "leg"),
            ("shin_surface", "shin", "ankle", .054, .051, "leg"),
        ):
            start, end = points[n(a)], points[n(b)]
            proxy(n(name), n(a), (start + end) / 2, (.55 * np.linalg.norm(end - start), width, depth),
                  family, axes(end - start, basis[n(a)][:, 1]))
        for name, parent, a, b, thickness in (
            ("hindfoot", "ankle", heel, ball + .023 * foot[:, 0], .029),
            ("forefoot", "ball", ball - .028 * foot[:, 0], toe, .022),
        ):
            proxy(n(name), n(parent), (a + b) / 2 + upper * thickness,
                  (.56 * np.linalg.norm(b - a), thickness, .048), "foot", foot)

        for limb, pole, color in (("arm", "elbow", (.14, .52, .94)), ("leg", "knee", (.21, .74, .39))):
            chain = n(limb + "_basic")
            rig["ik_planes"][n(pole)] = {
                "chain": chain, "pole_control": n(pole + "_pole"),
                "goal_control": n("hand_ik" if limb == "arm" else "foot_ik"),
                "length_m": sum(rig["chains"][chain]["segment_lengths_m"]),
                "half_width_m": .15 if limb == "arm" else .18, "rgb": color,
            }
        rig["chains"][n("arm_complete")]["points"] = [n(k) for k in
            ("clavicle", "upper_arm", "forearm", "wrist", "palm_frame", "hand_tip")]
        rig["chains"][n("arm_distal")]["points"] = [n(k) for k in ("forearm", "wrist", "palm_frame", "hand_tip")]
        rig["chains"][n("arm_complete")]["constraints"].remove("digit_contact")
        rig["chains"][n("arm_distal")]["constraints"][-1] = "hand_tip_heading"

    rig["chains"] = {n: d for n, d in rig["chains"].items() if d["operator"] != "finger_fk"}
    flex_axes = rig["constraint_profiles"]["primary_flexion_axis"]
    for role in ("digit_base", "digit_hinge"):
        del flex_axes[role]
    rig["reference"].update(pose="authored_t_pose_with_elbow_knee_prebend", surface_profile="fingerless_proxy_m",
                            fbx_rotation_storage="pre_rotation", fbx_unit_root="MotionBridge_UnitRoot")
    rig["provenance"] = {"source_sha256": report["sha256"], "source_aliases": report["source_joint_names"]}
    return rig, report


def check_job(rig):
    pose = Pose(rig)
    frames = []
    for i in range(73):
        phase = 2 * np.pi * i / 72
        weight = .5 - .5 * np.cos(phase)
        requests = []
        for key, descriptor in rig["ik_planes"].items():
            chain = descriptor["chain"]
            start, _, end = (pose.world[n][:3, 3] for n in rig["chains"][chain]["points"])
            arm = key.startswith("elbow")
            sign = 1. if key.endswith("_l") else -1.
            side_phase = 1. if sign > 0. else -.7
            offset = np.array([0., -.095, .072 * side_phase]) if arm else np.array([sign * .028, .05, .095 * side_phase])
            target = end - weight * (.065 if arm else .095) * unit(end - start) + weight * offset
            requests.append({"chain": chain, "goal_m": target.tolist()})
        frames.append({"limb_ik": requests})
    return {"schema": "motion-bridge.rig-v2-pose-job@1.0.0", "fps": 30,
            "takes": [{"name": "Limb_IK_Plane_Check", "frames": frames}]}


def check_reference(path, rig):
    pose = Pose(rig)
    marker_joints = {n: d["fbx_parent"] for n, d in rig["markers"].items() if d.get("fbx_joint")}
    expected_parents = dict(pose.parents)
    expected_parents.update({"mark_" + n: p if p in pose.parents else "mark_" + p for n, p in marker_joints.items()})
    with FbxFile(path) as file:
        if file.meters_per_unit != 1 or file.stacks or {b.name: b.parent for b in file.bones} != expected_parents:
            raise RuntimeError("Reference FBX topology, units or take set differs from the rig")
        largest_default_rotate = max(float(np.linalg.norm(list(b.node.LclRotation.Get()))) for b in file.bones)
        if largest_default_rotate > 1e-9:
            raise RuntimeError(f"Reference has nonzero default rotation channels: {largest_default_rotate} degrees")
        nodes = {node.GetName(): node for node in file.nodes}
        frames = {n: pose.world[n] for n in pose.world}
        frames.update({"mark_" + n: pose.frame(n)[0] for n in rig["markers"]})
        frames.update({"plane_" + n: ik_plane(pose, d)[0] for n, d in rig["ik_planes"].items()})
        max_error = 0.
        for name, wanted in frames.items():
            node = nodes[name]
            actual = fbx_matrix_np(node.EvaluateGlobalTransform())
            if not np.allclose(list(node.LclScaling.Get()), [1., 1., 1.], rtol=0, atol=1e-10):
                raise RuntimeError(f"Unfrozen exported scale on {name}")
            max_error = max(max_error, float(np.max(np.abs(actual - wanted))))
        plane_and_proxy_names = {"plane_" + n for n in rig["ik_planes"]} | {"geo_" + n for n in rig["proxy_meshes"]}
        if plane_and_proxy_names != {n for n, node in nodes.items() if node.GetMesh() is not None} or max_error > 1e-6:
            raise RuntimeError(f"Reference mesh inventory or matrix mismatch: {max_error}")
        for key in rig["ik_planes"]:
            node = nodes["plane_" + key]
            if node.GetMesh().GetPolygonCount() != 1 or node.GetMaterialCount() != 1:
                raise RuntimeError(f"Invalid exported IK plane: {key}")
        foot_bottom = {}
        for part in ("hindfoot_l", "hindfoot_r", "forefoot_l", "forefoot_r"):
            node = nodes["geo_" + part]
            mesh = node.GetMesh()
            matrix = fbx_matrix_np(node.EvaluateGlobalTransform())
            points = np.array([tuple(mesh.GetControlPointAt(i))[:3] for i in range(mesh.GetControlPointsCount())])
            foot_bottom[part] = float((points @ matrix[1, :3] + matrix[1, 3]).min())
        if max(abs(y) for y in foot_bottom.values()) > 1e-6:
            raise RuntimeError(f"Foot proxy floor mismatch: {foot_bottom}")
        return {"head_top_y_m": float(fbx_matrix_np(nodes["mark_head_top"].EvaluateGlobalTransform())[1, 3]),
                "meters_per_unit": file.meters_per_unit, "max_matrix_error": max_error, "unit_scale": True,
                "foot_proxy_min_y_m": foot_bottom,
                "joints": len(pose.parents), "fbx_skeleton_nodes": len(file.bones),
                "authored_marker_bones": len(marker_joints), "markers": len(rig["markers"]),
                "max_default_local_rotate_deg": largest_default_rotate,
                "proxy_meshes": len(rig["proxy_meshes"]), "plane_meshes": len(rig["ik_planes"])}


def check_demo(path, rig):
    results = {}
    with FbxFile(path) as file:
        stack = file.take("Limb_IK_Plane_Check")
        file.set_stack(stack)
        times = [time_from_ticks(t) for t in file.sample_ticks(stack)]
        nodes = {n.GetName(): n for n in file.nodes}

        def track(name):
            return np.stack([fbx_matrix_np(nodes[name].EvaluateGlobalTransform(t)) for t in times])

        for name, desc in rig["ik_planes"].items():
            plane = track("plane_" + name)
            goal = track("guide_" + desc["goal_control"])[:, :3, 3]
            pole = track("guide_" + desc["pole_control"])[:, :3, 3]
            chain = rig["chains"][desc["chain"]]
            a, b, c = (track(n)[:, :3, 3] for n in chain["points"])
            frame = plane[:, :3, :3]
            p = (b - a)[:, None] @ frame
            y = p[:, 0, 1]
            lengths = np.stack((np.linalg.norm(b-a, axis=1), np.linalg.norm(c-b, axis=1)), axis=1)
            report = {
                "frames": len(times),
                "max_anchor_error_m": float(np.linalg.norm(plane[:, :3, 3] - a, axis=1).max()),
                "max_middle_out_of_plane_m": float(np.abs(p[:, 0, 2]).max()),
                "min_signed_bend_m": float(y.min()),
                "max_segment_length_error_m": float(np.abs(lengths - chain["segment_lengths_m"]).max()),
                "max_goal_error_m": float(np.linalg.norm(goal - c, axis=1).max()),
                "max_pole_out_of_plane_m": float(np.abs(np.sum((pole - a)*frame[:, :, 2], axis=1)).max()),
                "plane_world_rotation_range_deg": float(np.degrees(np.arccos(np.clip(
                    (np.trace(frame[0].T @ frame, axis1=1, axis2=2) - 1) / 2, -1, 1))).max()),
            }
            if (min(y) <= 0 or report["plane_world_rotation_range_deg"] < 1. or
                    max(value for key, value in report.items() if key.startswith("max_")) >= 1e-6):
                raise RuntimeError(f"FBX IK plane readback failed for {name}: {report}")
            results[name] = report
    return results


def build(source, out):
    source, out = source.resolve(), out.resolve()
    if out.exists():
        raise FileExistsError(out)
    rig, report = fit_definition(source)
    job = check_job(rig)
    out.parent.mkdir(parents=True, exist_ok=True)
    sdk = fbx()
    manager = sdk.FbxManager.Create()
    try:
        ios = sdk.FbxIOSettings.Create(manager, sdk.IOSROOT)
        manager.SetIOSettings(ios)
        with TemporaryDirectory(prefix=".biped-", dir=out.parent) as temporary:
            stage = Path(temporary) / out.name
            stage.mkdir()
            reference = stage / "unified_biped_reference.fbx"
            scene, _ = make_scene(manager, rig)
            export_scene(manager, ios, scene, reference)
            scene.Destroy()
            summary = check_reference(reference, rig)
            demo = stage / "unified_biped_ik_check.fbx"
            result = export_job(manager, ios, rig, job, demo)
            plane_readback = check_demo(demo, rig)
            frames = result["poses"]["Limb_IK_Plane_Check"]
            maximum_plane_error = max(p["middle_out_of_plane_m"] for f in frames for p in f["ik_planes"].values())
            minimum_bend = min(p["signed_bend_toward_pole_m"] for f in frames for p in f["ik_planes"].values())
            maximum_reach_error = max(p["reach_residual_m"] for f in frames for p in f["limb_ik_seed"])
            if max(maximum_plane_error, maximum_reach_error) >= 1e-6 or minimum_bend <= 0:
                raise RuntimeError("IK check failed to preserve the intended bend planes or end goals")
            write_json(stage / "rig.json", rig)
            write_json(stage / "ik-check-job.json", job)
            write_json(stage / "quality.json", {
                "source": report, "reference": summary, "rig_sha256": hash_definition(rig),
                "max_plane_residual_m": maximum_plane_error, "min_signed_bend_m": minimum_bend,
                "max_reach_error_m": maximum_reach_error, "sdk_readback": result["sdk_readback"],
                "sdk_plane_readback": plane_readback, "frames": frames,
            })
            stage.rename(out)
    finally:
        manager.Destroy()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    options = parser.parse_args()
    print(build(options.source, options.out))


if __name__ == "__main__":
    main()
