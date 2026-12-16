"""Independent biped skeleton, anatomical observations, and solver controls."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from fbxpipe.alignment import axes
from fbxpipe.core import build_skeleton_from_global
from umf.core import q_from_matrix


FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SIDES = ("l", "r")


def definition():
    joints = {}
    markers = {}
    proxies = {}
    chains = {}
    controls = {}

    def joint(name, parent, point, aim, guide=(0, 0, 1), limit=120, family="body"):
        x = np.asarray(aim, dtype=float) - point
        basis = axes(x, guide)
        assert np.isfinite(basis).all() and np.linalg.det(basis) > .999999
        joints[name] = {
            "parent": parent, "reference_position_m": list(point), "reference_axes": basis.tolist(),
            "family": family, "reference_rotation_budget_deg": limit,
        }

    def landmark(name, parent, point, kind, axes_world=None):
        bone = joints[parent]
        basis = np.asarray(bone["reference_axes"])
        rest = np.asarray(bone["reference_position_m"])
        markers[name] = {
            "parent": parent, "local_position_m": (basis.T @ (np.asarray(point)-rest)).tolist(),
            "local_axes": (basis.T @ (basis if axes_world is None else axes_world)).tolist(), "kind": kind,
        }

    def mesh(name, parent, center, radii, family, secondary=None):
        bone = joints[parent]
        basis = np.asarray(bone["reference_axes"])
        rest = np.asarray(bone["reference_position_m"])
        proxies[name] = {
            "parent": parent, "local_center_m": (basis.T @ (np.asarray(center)-rest)).tolist(),
            "local_axes": (np.eye(3) if secondary is None else basis.T @ secondary).tolist(),
            "radii_m": list(radii), "family": family, "geometry": "ellipsoid",
        }

    def segment(name, parent, end, width, depth, family):
        a = np.asarray(joints[parent]["reference_position_m"])
        b = np.asarray(joints[end]["reference_position_m"])
        mesh(name, parent, (a+b)/2, (.56*np.linalg.norm(b-a), width, depth), family)

    def chain(name, points, frame, operator, constraints, fallback):
        chains[name] = {
            "points": points, "reference_frame": frame, "operator": operator,
            "constraints": constraints, "missing_evidence": fallback,
        }

    joint("motion_root", None, (0, 0, 0), (1, 0, 0), (0, 1, 0), 180, "carrier")
    joint("pelvis", "motion_root", (0, .90, 0), (0, 1.00, 0), limit=55)
    joint("lumbar_lower", "pelvis", (0, 1.00, -.012), (0, 1.095, -.016), limit=36)
    joint("lumbar_upper", "lumbar_lower", (0, 1.095, -.016), (0, 1.20, -.020), limit=36)
    joint("thorax_lower", "lumbar_upper", (0, 1.20, -.020), (0, 1.31, -.018), limit=36)
    joint("chest", "thorax_lower", (0, 1.31, -.018), (0, 1.45, -.008), limit=48)
    joint("neck_base", "chest", (0, 1.45, -.008), (0, 1.49, .004), limit=48)
    joint("neck_upper", "neck_base", (0, 1.49, .004), (0, 1.535, .009), limit=42)
    joint("head", "neck_upper", (0, 1.535, .009), (0, 1.70, .011), limit=70)
    joint("jaw", "head", (0, 1.548, .032), (0, 1.508, .077), limit=42, family="face")
    face = np.eye(3)  # World +Z forward and +Y up in the neutral pose.
    landmark("sternum", "chest", (0, 1.365, .085), "body_surface", face)
    landmark("head_top", "head", (0, 1.70, .011), "extent")
    landmark("face_frame", "head", (0, 1.597, .085), "orientation", face)
    landmark("nose_tip", "head", (0, 1.584, .106), "face_surface")
    landmark("sacrum", "pelvis", (0, .911, -.062), "body_surface")

    mesh("pelvis_surface", "pelvis", (0, .92, 0), (.107, .082, .142), "body")
    mesh("lower_abdomen", "lumbar_lower", (0, 1.035, .004), (.108, .082, .127), "body")
    mesh("upper_abdomen", "lumbar_upper", (0, 1.145, .006), (.101, .085, .136), "body")
    mesh("ribcage_lower", "thorax_lower", (0, 1.242, .004), (.114, .094, .156), "body")
    mesh("ribcage_upper", "chest", (0, 1.351, .004), (.122, .095, .169), "body")
    mesh("neck_surface", "neck_base", (0, 1.486, .005), (.077, .054, .054), "body")
    mesh("head_surface", "head", (0, 1.596, .008), (.104, .078, .081), "body")

    chain("trunk", ["pelvis", "lumbar_lower", "lumbar_upper", "thorax_lower", "chest"], "pelvis",
          "fk_arc", ["curve_swing", "curve_twist", "sternum_direction"], "fit_available_arc")
    chain("trunk_cervical", chains["trunk"]["points"] + ["neck_base", "neck_upper"], "pelvis",
          "fk_arc", ["curve_swing", "curve_twist", "pelvis_neck_direction"], "fit_available_arc")
    chain("thorax_head", ["sternum", "neck_base", "neck_upper", "head", "head_top"], "chest",
          "pose_tasks", ["chest_neck_direction", "head_position", "head_relative_orientation"], "use_authored_neutral")
    chain("neck_head", ["neck_base", "neck_upper", "head", "head_top"], "chest",
          "pose_tasks", ["cervical_arc", "head_swing", "head_twist"], "hold_head_relative_neutral")
    chain("head_face", ["neck_base", "neck_upper", "head", "face_frame", "nose_tip"], "chest",
          "orientation", ["head_swing", "face_forward", "face_up", "eye_target_if_observed"], "head_rotation_prior")
    controls["body_root"] = {"type": "root_pose", "drives": "motion_root", "space": "world"}
    controls["head_look"] = {"type": "frame_goal", "drives": "face_frame", "space": "chest"}

    for side in SIDES:
        sign = 1 if side == "l" else -1
        def n(base):
            return f"{base}_{side}"

        def xyz(x, y, z):
            return (sign*x, y, z)

        joint(n("eye"), "head", xyz(.032, 1.610, .067), xyz(.032, 1.610, .101),
              (0, 1, 0), 42, "face")
        landmark(n("eye_gaze"), n("eye"), xyz(.032, 1.610, .088), "gaze", face)
        shoulder, elbow, wrist = xyz(.195, 1.406, 0), xyz(.465, 1.406, 0), xyz(.710, 1.406, 0)
        joint(n("clavicle"), "chest", xyz(.052, 1.425, .015), shoulder, (0, 1, 0), 42)
        joint(n("upper_arm"), n("clavicle"), shoulder, elbow, (0, 0, -1), 155)
        joint(n("forearm"), n("upper_arm"), elbow, wrist, (0, 0, -1), 156)
        hand_axes = axes((sign, 0, 0), (0, -1, 0))
        joint(n("wrist"), n("forearm"), wrist, xyz(.800, 1.406, 0), (0, -1, 0), 100)
        landmark(n("palm_frame"), n("wrist"), xyz(.766, 1.406, 0), "palm", hand_axes)
        landmark(n("palm_index"), n("wrist"), xyz(.784, 1.406, .032), "palm_landmark")
        landmark(n("palm_pinky"), n("wrist"), xyz(.775, 1.406, -.031), "palm_landmark")
        segment(n("shoulder_surface"), n("clavicle"), n("upper_arm"), .038, .041, "arm")
        segment(n("upper_arm_surface"), n("upper_arm"), n("forearm"), .043, .050, "arm")
        segment(n("forearm_surface"), n("forearm"), n("wrist"), .035, .036, "arm")
        mesh(n("palm_surface"), n("wrist"), xyz(.759, 1.406, 0), (.058, .019, .044), "hand")

        finger_shapes = {
            "thumb": tuple((x, 1.40 - .14*(x-.744) - .04*(z-.040), z)
                           for x, z in ((.744, .040), (.777, .057), (.798, .074), (.820, .080))),
            "index": ((.801, 1.406, .030), (.833, 1.406, .030), (.854, 1.406, .030), (.873, 1.406, .030)),
            "middle": ((.808, 1.406, .009), (.847, 1.406, .009), (.873, 1.406, .009), (.893, 1.406, .009)),
            "ring": ((.804, 1.406, -.012), (.840, 1.406, -.012), (.863, 1.406, -.012), (.881, 1.406, -.012)),
            "pinky": ((.793, 1.406, -.032), (.820, 1.406, -.032), (.839, 1.406, -.032), (.854, 1.406, -.032)),
        }
        tips = []
        for finger, points in finger_shapes.items():
            projected = [xyz(*point) for point in points]
            fingers = [n(f"{finger}_{i}") for i in range(1, 4)]
            for i, name in enumerate(fingers):
                parent = n("wrist") if i == 0 else fingers[i-1]
                joint(name, parent, projected[i], projected[i+1], (0, -1, 0), 105, "finger")
                radius = .0105 - .002*i
                center = (np.asarray(projected[i])+projected[i+1])/2
                mesh(f"proxy_{name}", name, center,
                     (.56*np.linalg.norm(np.asarray(projected[i+1])-projected[i]), radius, radius), "finger")
            tip = n(f"{finger}_tip")
            landmark(tip, fingers[-1], projected[-1], "fingertip")
            tips.append(tip)
            chain(n(f"finger_{finger}"), [n("palm_frame"), *fingers, tip], n("palm_frame"), "finger_fk",
                  ["curl", "spread", "fingertip_contact"], "hold_unobserved_digits")

        chain(n("arm_complete"), [n(i) for i in
              ("clavicle", "upper_arm", "forearm", "wrist", "palm_frame")] + tips, "chest", "pose_tasks",
              ["shoulder_mount", "elbow_plane", "relative_wrist", "palm_orientation", "digit_contact"],
              "select_available_subchains")
        chain(n("arm_basic"), [n(i) for i in ("upper_arm", "forearm", "wrist")], n("clavicle"), "two_bone",
              ["wrist_position", "elbow_pole", "elbow_flexion", "reachable_chord"], "use_neutral_or_last_reliable_pole")
        chain(n("arm_distal"), [n(i) for i in ("forearm", "wrist", "palm_frame")] + tips,
              n("forearm"), "orientation", ["forearm_roll", "palm_normal", "palm_forward", "digit_heading"],
              "use_wrist_axis_prior_with_uncertainty")

        thigh, knee, ankle = xyz(.093, .892, 0), xyz(.093, .465, 0), xyz(.093, .083, 0)
        ball = xyz(.093, .037, .122)
        joint(n("thigh"), "pelvis", thigh, knee, (0, 0, 1), 140)
        joint(n("shin"), n("thigh"), knee, ankle, (0, 0, 1), 157)
        joint(n("ankle"), n("shin"), ankle, ball, (0, 1, 0), 85)
        joint(n("ball"), n("ankle"), ball, xyz(.093, .029, .195), (0, 1, 0), 72)
        landmark(n("heel"), n("ankle"), xyz(.093, 0, -.056), "sole_patch")
        landmark(n("sole_frame"), n("ankle"), xyz(.093, 0, .055), "sole", face)
        landmark(n("ball_medial"), n("ball"), xyz(.056, 0, .131), "sole_patch")
        landmark(n("ball_lateral"), n("ball"), xyz(.129, 0, .117), "sole_patch")
        landmark(n("toe_tip"), n("ball"), xyz(.077, 0, .199), "sole_patch")
        segment(n("thigh_surface"), n("thigh"), n("shin"), .072, .069, "leg")
        segment(n("shin_surface"), n("shin"), n("ankle"), .057, .050, "leg")
        mesh(n("hindfoot"), n("ankle"), xyz(.093, .032, .044), (.047, .032, .104), "foot", face)
        mesh(n("forefoot"), n("ball"), xyz(.093, .025, .148), (.047, .025, .060), "foot", face)
        chain(n("leg_complete"), [n(i) for i in ("thigh", "shin", "ankle", "ball", "toe_tip")], "pelvis",
              "pose_tasks", ["hip_mount", "knee_plane", "ankle_goal", "sole_frame", "support_event"],
              "select_available_subchains")
        chain(n("leg_basic"), [n(i) for i in ("thigh", "shin", "ankle")], "pelvis",
              "two_bone", ["ankle_position", "knee_pole", "knee_flexion", "reachable_chord"],
              "use_neutral_or_last_reliable_pole")
        chain(n("leg_distal"), [n(i) for i in ("shin", "ankle", "ball", "toe_tip")], n("shin"),
              "pose_tasks", ["ankle_bend", "calf_sole_angle", "foot_roll", "ground_heading"], "use_ankle_axis_prior")
        chain(n("foot"), [n(i) for i in ("ankle", "ball", "toe_tip")], n("sole_frame"), "support",
              ["heel_ball_toe_phase", "sole_normal", "ground_heading", "support_anchor"],
              "estimate_without_hard_lock")
        chain(n("heel_ankle_toe"), [n(i) for i in ("heel", "ankle", "toe_tip")], "world",
              "support", ["foot_pitch", "sole_heading", "heel_toe_contact"], "estimate_without_hard_lock")
        chain(n("knee_ankle_toe"), [n(i) for i in ("shin", "ankle", "toe_tip")], n("thigh"),
              "pose_tasks", ["leg_plane_dorsiflexion", "ground_heading"], "use_ankle_axis_prior")
        controls[n("hand_ik")] = {"type": "point_goal", "drives": n("wrist"), "chain": n("arm_basic"), "space": "world"}
        controls[n("elbow_pole")] = {
            "type": "pole_point", "drives": n("forearm"), "chain": n("arm_basic"), "space": n("clavicle"),
            "reference_direction_world": [0, 0, -1], "display_distance_m": .25,
        }
        controls[n("palm_target")] = {"type": "frame_goal", "drives": n("palm_frame"), "space": n("forearm")}
        controls[n("foot_ik")] = {"type": "point_goal", "drives": n("ankle"), "chain": n("leg_basic"), "space": "world"}
        controls[n("knee_pole")] = {
            "type": "pole_point", "drives": n("shin"), "chain": n("leg_basic"), "space": "pelvis",
            "reference_direction_world": [0, 0, 1], "display_distance_m": .25,
        }
        controls[n("sole_target")] = {"type": "frame_goal", "drives": n("sole_frame"), "space": "world"}
        controls[n("ball_roll")] = {"type": "fk_rotation", "drives": n("ball"), "space": n("ankle")}

    chain("hands_relationship", ["palm_frame_l", "palm_frame_r"], "chest", "coupled",
          ["relative_offset", "palm_facing", "contact_event", "object_frame"], "keep_observed_one_hand")
    chain("feet_relationship", ["sole_frame_l", "sole_frame_r"], "world", "coupled",
          ["stance_width", "stance_heading", "single_double_support"], "no_unverified_lock")
    chain("full_body", ["pelvis", "sternum", "neck_base", "head",
                        "upper_arm_l", "wrist_l", "upper_arm_r", "wrist_r",
                        "thigh_l", "ankle_l", "thigh_r", "ankle_r"], "world", "dls",
          ["root_path", "relative_body_pose", "end_effectors", "hand_relationships", "support_contacts"],
          "disclose_unobserved_and_unsatisfied_constraints")
    controls["sternum_goal"] = {"type": "frame_goal", "drives": "sternum", "space": "pelvis"}
    controls["pelvis_balance"] = {"type": "point_goal", "drives": "pelvis", "space": "world"}

    assert all(j["parent"] is None or j["parent"] in joints for j in joints.values())
    assert all(n in joints or n in markers for c in chains.values() for n in c["points"])
    profiles = {
        "motion_root": "free_root", "pelvis": "pelvis_rotation", "jaw": "jaw_hinge",
        **{n: "trunk_swing_twist" for n in ("lumbar_lower", "lumbar_upper", "thorax_lower",
                                             "chest", "neck_base", "neck_upper", "head")},
    }
    for side in SIDES:
        profiles.update({f"{bone}_{side}": profile for bone, profile in (
            ("clavicle", "shoulder_girdle"), ("upper_arm", "ball_joint"), ("forearm", "elbow_and_roll"),
            ("wrist", "wrist_swing"), ("thigh", "ball_joint"), ("shin", "knee_hinge"),
            ("ankle", "ankle_swing"), ("ball", "foot_roll"), ("eye", "gaze_swing"))})
    for name, joint_ in joints.items():
        joint_["constraint_profile"] = ("digit_base" if name.split("_")[1] == "1" else "digit_hinge"
                                        ) if joint_["family"] == "finger" else profiles[name]
    return {
        "schema": "motion-bridge.biped-rig@2.0.0",
        "units": {"length": "m", "angle": "degree"},
        "world": {"up": "+Y", "forward": "+Z", "character_left": "+X", "handedness": "right"},
        "reference": {"pose": "symmetric_t_pose", "ground_y_m": 0, "head_top_height_m": 1.70,
                      "joint_primary_local_axis": "+X", "surface_profile": "synthetic_neutral_v1"},
        "joints": joints, "markers": markers, "proxy_meshes": proxies, "chains": chains,
        "controls": controls,
        "constraint_profiles": {
            "scope": "production_authoring_metadata",
            "axes": "joint_locals_at_reference",
            "primary_flexion_axis": {"elbow_and_roll": "-Z", "knee_hinge": "-Z",
                                     "digit_base": "+Z", "digit_hinge": "+Z", "foot_roll": "+Z"},
            "twist_distribution": {"elbow_and_roll": "fit_target_forearm_roll_along_X",
                                   "knee_hinge": "prefer_target_hinge_and_limit_axial_roll"},
            "limit_source": "target_joint_and_controller_profile",
            "prototype": "non_root_offsets_fixed_rotation_budgets_reported",
        },
        "interaction": {
            "evaluation_order": ["reference_fk", "limb_seed_ik", "whole_body_tasks", "target_readback"],
            "default_ownership": "one_joint_one_pose_state",
            "fk_entry": "local_rotation_vector_degrees_by_joint",
            "task_deduplication": ["owner", "kind", "point", "reference_frame", "time_window"],
            "surface_proxies": "rigid_children_for_visualization_and_future_collision",
        },
    }


def hash_definition(rig):
    payload = json.dumps(rig, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def skeleton(rig):
    data = rig["joints"]
    # Insertion order is the authored order. The runtime skeleton resolves parent order.
    return build_skeleton_from_global(
        list(data), {n: j["parent"] for n, j in data.items()},
        {n: np.asarray(j["reference_position_m"]) for n, j in data.items()},
        {n: q_from_matrix(np.asarray(j["reference_axes"])) for n, j in data.items()},
    )
