"""Build the independent V2 FBX and run fixed-offset pose jobs with FBX SDK."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from fbxpipe.alignment import axes
from fbxpipe.core import FbxFile, fbx, fbx_matrix_np, ticks_per_second
from fbxpipe.writer_full import add_pose_take, create_skeleton_scene, export_scene, set_rest_rotation, set_time_mode
from umf.core import q_from_matrix

from .solve import Pose, solve_tasks
from .spec import definition, hash_definition, skeleton


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def set_transform(node, translation, basis, *, pre_rotation=False):
    sdk = fbx()
    node.LclTranslation.Set(sdk.FbxDouble3(*translation))
    set_rest_rotation(node, q_from_matrix(np.asarray(basis)), pre_rotation=pre_rotation)


def null(scene, parent, name):
    sdk = fbx()
    node = sdk.FbxNode.Create(scene, name)
    display = sdk.FbxNull.Create(scene, name)
    node.SetNodeAttribute(display)
    parent.AddChild(node)
    return node


def ellipsoid_points(radii, slices=12, rings=6):
    rx, ry, rz = radii
    points = [(0., ry, 0.)]
    for ring in range(1, rings):
        phi = np.pi*ring/rings
        for slice_ in range(slices):
            theta = 2*np.pi*slice_/slices
            points.append((rx*np.sin(phi)*np.cos(theta), ry*np.cos(phi), rz*np.sin(phi)*np.sin(theta)))
    return np.array([*points, (0., -ry, 0.)])


def add_mesh(scene, parent, name, definition):
    sdk = fbx()
    mesh = sdk.FbxMesh.Create(scene, name)
    node = sdk.FbxNode.Create(scene, name)
    node.SetNodeAttribute(mesh)
    parent.AddChild(node)
    set_transform(node, definition["local_center_m"], definition["local_axes"])
    slices, rings = 12, 6
    points = ellipsoid_points(definition["radii_m"], slices, rings)
    mesh.InitControlPoints(len(points))
    for index, point in enumerate(points):
        mesh.SetControlPointAt(sdk.FbxVector4(*point), index)
    bottom = len(points)-1

    def polygon(vertices):
        mesh.BeginPolygon()
        for index in vertices:
            mesh.AddPolygon(index)
        mesh.EndPolygon()

    for i in range(slices):
        j = (i+1) % slices
        polygon((0, 1+j, 1+i))
        for ring in range(rings-2):
            a = 1+ring*slices
            polygon((a+i, a+j, a+slices+j, a+slices+i))
        a = bottom-slices
        polygon((a+i, a+j, bottom))
    mesh.GenerateNormals()


def ik_plane(pose, descriptor, solved_pole=None):
    chain = pose.rig["chains"][descriptor["chain"]]
    start, middle, end = (pose.world[n][:3, 3] for n in chain["points"])
    mount = chain["reference_frame"]
    chord = end - start
    if np.linalg.norm(chord) < 1e-9:
        chord = pose.world[chain["points"][0]][:3, 0]
    frame = pose.world[mount][:3, :3]
    control = pose.rig["controls"][descriptor["pole_control"]]
    pole = (frame @ pose.rest[mount][:3, :3].T @ control["reference_direction_world"]
            if solved_pole is None else np.asarray(solved_pole))
    if np.linalg.norm(np.cross(chord, pole)) < 1e-9:
        pole = frame[:, np.argmin(np.abs(frame.T @ chord))]
    matrix = np.eye(4)
    matrix[:3, :3] = axes(chord, pole)
    matrix[:3, 3] = start
    offset = matrix[:3, :3].T @ (middle - start)
    return matrix, {"middle_out_of_plane_m": abs(float(offset[2])), "signed_bend_toward_pole_m": float(offset[1])}


def add_ik_planes(scene, rig, pose):
    sdk = fbx()
    group = null(scene, scene.GetRootNode(), "IK_PLANE_GUIDES")
    for name, descriptor in rig["ik_planes"].items():
        node = sdk.FbxNode.Create(scene, "plane_" + name)
        group.AddChild(node)
        mesh = sdk.FbxMesh.Create(scene, node.GetName())
        node.SetNodeAttribute(mesh)
        length, width = descriptor["length_m"], descriptor["half_width_m"]
        mesh.InitControlPoints(4)
        for i, (x, y) in enumerate(((0, -width), (length, -width), (length, width), (0, width))):
            mesh.SetControlPointAt(sdk.FbxVector4(x, y, 0), i)
        mesh.BeginPolygon(0)
        for index in range(4):
            mesh.AddPolygon(index)
        mesh.EndPolygon()
        mesh.GenerateNormals()
        material = sdk.FbxSurfaceLambert.Create(scene, name + "_guide")
        material.Diffuse.Set(sdk.FbxDouble3(*descriptor["rgb"]))
        material.TransparencyFactor.Set(0.68)
        node.AddMaterial(material)
        matrix, _ = ik_plane(pose, descriptor)
        set_transform(node, matrix[:3, 3], matrix[:3, :3])


def make_scene(manager, rig, *, hide_locators=False):
    sdk = fbx()
    pre_rotation = rig["reference"].get("fbx_rotation_storage") == "pre_rotation"
    scene, nodes = create_skeleton_scene(manager, skeleton(rig), pre_rotation=pre_rotation)
    settings = scene.GetGlobalSettings()
    settings.SetSystemUnit(sdk.FbxSystemUnit.m)
    settings.SetAxisSystem(sdk.FbxAxisSystem.MayaYUp)
    set_time_mode(scene, sdk.FbxTime.EMode.eFrames30, 30)
    for name, desc in rig["proxy_meshes"].items():
        add_mesh(scene, nodes[desc["parent"]], "geo_" + name, desc)
    pose = Pose(rig)
    marker_nodes = {}
    for name, desc in rig["markers"].items():
        exported_name = "mark_" + name
        parent_name = desc.get("fbx_parent", desc["parent"])
        parent = nodes.get(parent_name) or marker_nodes[parent_name]
        if desc.get("fbx_joint"):
            node = sdk.FbxNode.Create(scene, exported_name)
            attribute = sdk.FbxSkeleton.Create(scene, exported_name)
            attribute.SetSkeletonType(sdk.FbxSkeleton.EType.eLimbNode)
            node.SetNodeAttribute(attribute)
            parent.AddChild(node)
            local = np.linalg.solve(pose.frame(parent_name)[0], pose.frame(name)[0])
            set_transform(node, local[:3, 3], local[:3, :3], pre_rotation=pre_rotation)
        else:
            node = null(scene, parent, exported_name)
            set_transform(node, desc["local_position_m"], desc["local_axes"])
        marker_nodes[name] = node

    controls = null(scene, scene.GetRootNode(), "V2_CONTROL_GUIDES")
    for name, desc in rig["controls"].items():
        node = null(scene, controls, "guide_" + name)
        matrix, _ = pose.frame(desc["drives"])
        position = matrix[:3, 3].copy()
        if desc["type"] == "pole_point":
            position += desc["display_distance_m"] * np.asarray(desc["reference_direction_world"])
        set_transform(node, position, matrix[:3, :3])
    if hide_locators:
        # Keep the named landmarks addressable without drawing their FBX Nulls.
        controls.Visibility.Set(0.)
        controls.Show.Set(False)
        for group in (*nodes.values(),controls):
            for i in range(group.GetChildCount()):
                child = group.GetChild(i)
                if child.GetNodeAttribute().GetAttributeType() == sdk.FbxNodeAttribute.EType.eNull:
                    child.Visibility.Set(0.)
                    child.Show.Set(False)
    if rig.get("ik_planes"):
        add_ik_planes(scene, rig, pose)
    unit_root_name = rig["reference"].get("fbx_unit_root")
    if unit_root_name:
        root = scene.GetRootNode()
        children = [root.GetChild(i) for i in range(root.GetChildCount())]
        unit_root = null(scene, root, unit_root_name)
        for child in children:
            unit_root.AddChild(child)
    return scene, nodes


def geometry_quality(rig, pose):
    max_offset = max(float(np.linalg.norm(np.linalg.solve(pose.world[parent], pose.world[joint])[:3, 3]
                                           - np.linalg.solve(pose.rest[parent], pose.rest[joint])[:3, 3]))
                     for joint, parent in pose.parents.items() if parent)
    max_axes = max(float(np.max(np.abs(matrix[:3, :3].T @ matrix[:3, :3] - np.eye(3))))
                   for matrix in pose.world.values())
    rest = rig["joints"]
    budgets = {}
    for joint, parent in pose.parents.items():
        native_basis = pose.rest[parent][:3, :3].T @ pose.rest[joint][:3, :3] if parent else pose.rest[joint][:3, :3]
        relative = native_basis.T @ pose.local[joint][:3, :3]
        angle = float(np.degrees(np.arccos(np.clip((np.trace(relative)-1)/2, -1, 1))))
        if angle > rest[joint]["reference_rotation_budget_deg"] + 1e-5:
            budgets[joint] = angle
    return {"max_non_root_local_offset_error_m": max_offset, "max_rotation_orthogonality_error": max_axes,
            "rotation_budget_excess_joint_angles_deg": budgets}


def validate_reference(path, rig):
    sdk = fbx()
    pose = Pose(rig)
    mirror = np.array([-1, 1, 1])
    neutral_mirror = max(float(np.linalg.norm(world[:3, 3] * mirror - pose.frame(name[:-2]+"_r")[0][:3, 3]))
                         for name in (*pose.world, *rig["markers"]) if name.endswith("_l")
                         for world, _ in [pose.frame(name)])
    foot_ground = max(abs(pose.frame(f"{name}_{side}")[0][1, 3]) for side in ("l", "r")
                      for name in ("heel", "sole_frame", "ball_medial", "ball_lateral", "toe_tip"))
    height = float(pose.frame("head_top")[0][1, 3])
    assert max(neutral_mirror, foot_ground, abs(height-1.70)) < 1e-9
    hand_down = max(float(np.linalg.norm(pose.frame("palm_frame_"+side)[0][:3, 1] - [0, -1, 0]))
                    for side in ("l", "r"))
    thumb_plane = 0.0
    for side in ("l", "r"):
        points = np.stack([pose.frame(n)[0][:3, 3] for n in rig["chains"]["finger_thumb_"+side]["points"][1:]])
        thumb_plane = max(thumb_plane, float(np.linalg.svd(points[1:] - points[0], compute_uv=False)[-1]))
    assert max(hand_down, thumb_plane) < 1e-9
    with FbxFile(path) as file:
        assert file.meters_per_unit == 1.0
        axis = file.scene.GetGlobalSettings().GetAxisSystem()
        assert axis == sdk.FbxAxisSystem.MayaYUp
        assert {b.name: b.parent for b in file.bones} == pose.parents
        raw = {node.GetName(): node for node in file.nodes}
        geometry_names = {"geo_" + name for name in rig["proxy_meshes"]}
        assert geometry_names == {name for name, node in raw.items() if node.GetMesh() is not None}
        for name, proxy in rig["proxy_meshes"].items():
            node = raw["geo_" + name]
            assert node.GetParent().GetName() == proxy["parent"]
            assert node.GetMesh().GetPolygonCount() == 72
            assert node.GetMesh().GetDeformerCount() == 0
        matrices = {"mark_" + name: pose.frame(name)[0] for name in rig["markers"]}
        for name, marker in rig["markers"].items():
            assert raw["mark_" + name].GetParent().GetName() == marker["parent"]
        assert all("guide_" + name in raw for name in rig["controls"])
        assert not file.stacks
        readback = max(float(np.max(np.abs(fbx_matrix_np(raw[name].EvaluateGlobalTransform()) - expected)))
                       for name, expected in (pose.world | matrices).items())
        assert readback < 1e-6
    return {"head_top_m": height, "neutral_mirror_error_m": neutral_mirror, "foot_ground_error_m": foot_ground,
            "thumb_coplanarity_residual_m": thumb_plane, "palm_down_axis_error": hand_down,
            "rest_sdk_matrix_max_element_error": readback, "metres_per_unit": 1.0,
            "counts": {key: len(rig[key]) for key in ("joints", "markers", "proxy_meshes", "chains", "controls")},
            "coordinate_system": rig["world"]}


def run_frame(rig, frame):
    pose = Pose(rig, frame.get("fk_deg"), frame.get("root_m", (0, 0, 0)))
    limbs = []
    for request in frame.get("limb_ik", []):
        limbs.append(pose.seed_limb(request["chain"], request["goal_m"], request.get("pole_m")))
    quality = {"limb_ik_seed": limbs}
    if "whole_body" in frame:
        quality["whole_body"] = solve_tasks(pose, **frame["whole_body"])
    quality.update(geometry_quality(rig, pose))
    return pose, quality


def sample_jobs(rig):
    neutral = Pose(rig)
    goals = {
        "arm_basic_l": [.47, 1.33, .29], "arm_basic_r": [-.47, 1.33, .29],
        "leg_basic_l": [.11, .13, .19], "leg_basic_r": [-.11, .13, -.14],
    }
    achievable = [{"chain": name, "goal_m": goal} for name, goal in goals.items()]
    limb_frames = [{}, {"limb_ik": achievable},
                   {"limb_ik": [{"chain": "arm_basic_l", "goal_m": [1.5, 1.43, .08]}]}]
    full_frames = []
    for i in range(31):
        t = min(i / 11, (30 - i) / 11, 1)
        strength = t*t*(3 - 2*t)
        tasks = []
        hand_points = []
        for side, sign in (("l", 1), ("r", -1)):
            palm = "palm_frame_" + side
            goal = np.asarray([sign*.18, 1.30, .37])
            target = (1-strength)*neutral.frame(palm)[0][:3, 3] + strength*goal
            hand_points.append(target)
            tasks.append({"kind": "position", "point": palm, "target": target.tolist(), "weight": 7})
            sole = "sole_frame_" + side
            tasks.append({"kind": "position", "point": sole,
                          "target": neutral.frame(sole)[0][:3, 3].tolist(), "weight": 20})
            for axis in ([0, 0, 1], [0, 1, 0]):
                tasks.append({"kind": "direction", "point": sole, "local_axis": axis, "target": axis, "weight": 2})
            normal = [-sign*strength, -(1-strength), 0]
            tasks.append({"kind": "direction", "point": palm, "local_axis": [0, 1, 0],
                          "target": normal, "weight": .4})
        tasks.append({"kind": "relative_position", "point": "palm_frame_l", "from": "palm_frame_r",
                      "frame": "chest", "target": (neutral.world["chest"][:3, :3].T @
                                                   (hand_points[0] - hand_points[1])).tolist(), "weight": 2})
        tasks.append({"kind": "direction", "point": "face_frame", "local_axis": [0, 0, 1],
                      "target": [.12*strength, -.09*strength, 1], "weight": 2})
        full_frames.append({"fk_deg": {"lumbar_lower": [0, 0, 3*strength]},
                            "limb_ik": [{"chain": "arm_basic_" + side,
                                         "goal_m": (target - np.array([sign*.05, 0, 0])).tolist()}
                                        for side, sign, target in zip(("l", "r"), (1, -1), hand_points)] if strength else [],
                            "whole_body": {"tasks": tasks, "root_translation": True,
                                           "active": [n for n in rig["joints"] if rig["joints"][n]["family"] == "body"
                                                      and n not in ("ball_l", "ball_r")]}})
    return {"schema": "motion-bridge.rig-v2-pose-job@1.0.0", "fps": 30, "takes": [
        {"name": "FK", "frames": [{}, {"fk_deg": {"lumbar_upper": [0, 8, 0], "upper_arm_l": [0, 0, -18],
                                              "forearm_l": [0, 0, -35], "index_1_l": [0, 0, -24]}}, {}]},
        {"name": "Limb_IK", "frames": limb_frames}, {"name": "Full_Body_IK", "frames": full_frames},
    ]}


def export_job(manager, ios, rig, job, path):
    if job["schema"] != "motion-bridge.rig-v2-pose-job@1.0.0" or job["fps"] != 30:
        raise ValueError("Expected the V2 pose-job schema and 30 fps")
    names = [take["name"] for take in job["takes"]]
    if not names or len(names) != len(set(names)) or not all(names):
        raise ValueError("Provide uniquely named takes")
    scene, nodes = make_scene(manager, rig)
    verify = []
    quality = {}
    for take in job["takes"]:
        frames = take["frames"]
        if not frames:
            raise ValueError(f"Take {take['name']} has no frames")
        poses, reports = zip(*(run_frame(rig, frame) for frame in frames))
        ticks = [round(i * ticks_per_second() / job["fps"]) for i in range(len(frames))]
        tracks = {name: (node, np.stack([p.world[name] for p in poses])) for name, node in nodes.items()}
        translated_guides = set()
        for key, desc in rig.get("ik_planes", {}).items():
            chain = desc["chain"]
            end = rig["chains"][chain]["points"][-1]
            plane_name = "plane_" + key
            goal_name = "guide_" + desc["goal_control"]
            pole_name = "guide_" + desc["pole_control"]
            samples = {plane_name: [], goal_name: [], pole_name: []}
            for pose, report, request in zip(poses, reports, frames):
                pole = next((s["pole_direction_world"] for s in reversed(report["limb_ik_seed"])
                             if s["chain"] == chain), None)
                matrix, metrics = ik_plane(pose, desc, pole)
                report.setdefault("ik_planes", {})[key] = metrics
                goal = pose.world[end].copy()
                goal[:3, 3] = next((r["goal_m"] for r in reversed(request.get("limb_ik", []))
                                    if r["chain"] == chain), goal[:3, 3])
                pole_matrix = matrix.copy()
                pole_matrix[:3, 3] += matrix[:3, 1] * rig["controls"][desc["pole_control"]]["display_distance_m"]
                samples[plane_name].append(matrix)
                samples[goal_name].append(goal)
                samples[pole_name].append(pole_matrix)
            tracks.update({n: (scene.FindNodeByName(n), np.stack(values)) for n, values in samples.items()})
            translated_guides.update(samples)
        add_pose_take(scene, take["name"], ticks, tracks, translation_nodes={"motion_root", *translated_guides})
        marker_tracks = {"mark_" + n: (scene.FindNodeByName("mark_" + n), np.stack([p.frame(n)[0] for p in poses]))
                         for n, desc in rig["markers"].items() if desc.get("fbx_joint")}
        verify.append((take["name"], ticks, tracks | marker_tracks))
        quality[take["name"]] = list(reports)
    readback = export_scene(manager, ios, scene, path, verify)
    scene.Destroy()
    return {"rig_sha256": hash_definition(rig), "fps": job["fps"], "poses": quality, "sdk_readback": readback}


def validate_limb_edges(rig):
    reference = Pose(rig)
    origin = reference.world["upper_arm_l"][:3, 3]
    wrist_goal = origin + [.48, 0, 0]
    inward = Pose(rig).seed_limb("arm_basic_l", wrist_goal)
    reversed_pole = Pose(rig).seed_limb("arm_basic_l", wrist_goal, origin + [0, 0, 1])
    collinear = Pose(rig).seed_limb("arm_basic_l", wrist_goal, origin + [1, 0, 0])
    collapsed = Pose(rig).seed_limb("arm_basic_l", origin)
    assert inward["pole_direction_world"][2] < -.999 and reversed_pole["pole_direction_world"][2] > .999
    assert all(result["pole_alignment_cosine"] > .999 and result["reach_residual_m"] < 1e-6
               for result in (inward, reversed_pole, collinear))
    assert collinear["pole_fallback"] and abs(collapsed["reach_residual_m"] - .025) < 1e-6

    variant = deepcopy(rig)
    for name, joint in variant["joints"].items():
        if "upper_arm_l" in reference.ancestors[name]:
            point = np.asarray(joint["reference_position_m"])
            joint["reference_position_m"] = (point - [.2*(point[0] - origin[0]), 0, 0]).tolist()
    short_pose = Pose(variant)
    short_arm = short_pose.seed_limb("arm_basic_l", wrist_goal)
    assert abs(short_arm["reach_residual_m"] - .068) < 1e-6
    assert geometry_quality(variant, short_pose)["max_non_root_local_offset_error_m"] < 1e-9
    return {"reference_arm": inward, "reversed_pole": reversed_pole, "collinear_pole": collinear,
            "coincident_wrist_goal": collapsed, "short_arm_same_wrist_goal": short_arm}


def build(manager, ios, output, rig):
    output.mkdir(parents=True, exist_ok=True)
    scene, _ = make_scene(manager, rig)
    canonical = output / "unified_v2_reference.fbx"
    export_scene(manager, ios, scene, canonical)
    scene.Destroy()
    reference = validate_reference(canonical, rig)
    job = sample_jobs(rig)
    quality = export_job(manager, ios, rig, job, output / "unified_v2_solver_demo.fbx")
    limb_checks = quality["poses"]["Limb_IK"][1]["limb_ik_seed"]
    assert len(limb_checks) == 4 and all(
        item["reach_residual_m"] < 1e-6 and item["middle_error_m"] < 1e-6
        and item["pole_alignment_cosine"] > .999 for item in limb_checks)
    assert quality["poses"]["Limb_IK"][2]["limb_ik_seed"][0]["reach_residual_m"] > .5
    for report in quality["poses"]["Full_Body_IK"]:
        tasks = report["whole_body"]["tasks"]
        assert all(t.get("error_m", 0) < .001 and t.get("error_deg", 0) < 1 for t in tasks)
        assert report["max_non_root_local_offset_error_m"] < 1e-9
    edge_cases = validate_limb_edges(rig)
    write_json(output / "rig-v2.json", rig)
    write_json(output / "sample-jobs.json", job)
    write_json(output / "quality.json", {"reference": reference, "limb_edge_cases": edge_cases, **quality})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    builder = modes.add_parser("build")
    builder.add_argument("--out", type=Path, required=True)
    solver = modes.add_parser("solve")
    solver.add_argument("--job", type=Path, required=True)
    solver.add_argument("--rig", type=Path)
    solver.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    rig_file = getattr(options, "rig", None)
    rig = json.loads(rig_file.read_text(encoding="utf-8-sig")) if rig_file else definition()
    if rig["schema"] != "motion-bridge.biped-rig@2.0.0":
        raise ValueError("Expected the V2 biped-rig schema")
    sdk = fbx()
    manager = sdk.FbxManager.Create()
    try:
        ios = sdk.FbxIOSettings.Create(manager, sdk.IOSROOT)
        manager.SetIOSettings(ios)
        if options.mode == "build":
            build(manager, ios, options.out, rig)
        else:
            job = json.loads(options.job.read_text(encoding="utf-8-sig"))
            quality = export_job(manager, ios, rig, job, options.out)
            write_json(options.out.with_suffix(".quality.json"), quality)
    finally:
        manager.Destroy()
    print(options.out.resolve())


if __name__ == "__main__":
    main()
