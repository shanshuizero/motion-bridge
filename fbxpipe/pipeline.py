"""fbxpipe.pipeline - pure FBX SDK pipeline:
  * extract CST info from a standard MetaHuman T-pose FBX
  * build a normalized CST CharacterProfile from any biped FBX
  * retarget an animation FBX onto the MetaHuman standard skeleton and write a new FBX

No Blender / Maya is used.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from fbxpipe.core import FbxFile, build_skeleton_from_global, fbx, fbx_matrix_np, ticks_per_second
from fbxpipe.alignment import is_authored_male170
from umf.core import (IDENTITY_Q, Joint, Skeleton, load_cst_template,
                      q_conj, q_from_matrix, q_mul, q_norm, q_slerp,
                      q_to_matrix)
from umf.mapping import auto_map
from umf.normalize import (_height_ground, _rebuild_from_world, _synthesize_cst,
                           map_fingers, normalize_skeleton)
from umf.profile import CharacterProfile, build_profile

BASE = Path(__file__).resolve().parents[1]   # motion-bridge
ROOT = BASE.parent                          # workspace
DATA = ROOT / "umf-data"
PROFILES = DATA / "profiles"
MODULES = DATA / "metahuman" / "metahuman_cst_modules.json"
TARGET_FBX = DATA / "exports" / "metahuman" / "MetaHuman_strict_Tpose.fbx"
STANDARD_BIND_FBX = Path(r"D:\cursor_work\transform_animation\metahuman\base_body\base_rig_male_170cm.fbx")
DEFAULT_STANDARD_BUNDLE = DATA / "motion-bridge-male170-authored" / "standard"


def _read_modules(path: Path = MODULES) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cst_slot_nodes(names, modules):
    slots = dict(modules["cst_slots"])
    if is_authored_male170(names):
        slots.update(motion_root="root", Spine3="spine_04", HeadEnd="head_end",
                     Toe_L="top_l", Toe_R="top_r", Heel_L="heel_l", Heel_R="heel_r")
    return slots


# ---------------------------------------------------------------------------
# CST from MetaHuman FBX
# ---------------------------------------------------------------------------
def _synth_markers(world: Dict[str, Tuple[np.ndarray, np.ndarray]], tier: str):
    tpl = load_cst_template(tier, include_markers=True)
    # HeadEnd
    if "HeadEnd" in [j.name for j in tpl.joints]:
        head = world.get("Head") or world.get("head")
        skull = world.get("FACIAL_C_Skull")
        if head is not None:
            top = skull[0][1] if skull is not None else head[0][1] + 0.18
            world["HeadEnd"] = (np.array([head[0][0], top, head[0][2]]), IDENTITY_Q.copy())
    for s, S in (("l", "L"), ("r", "R")):
        foot = world.get(f"foot_{s}")
        ball = world.get(f"ball_{s}")
        if foot is not None and ball is not None and f"Heel_{S}" in [j.name for j in tpl.joints]:
            f, b = foot[0], ball[0]
            fwd = b - f
            fwd[1] = 0
            n = np.linalg.norm(fwd)
            if n > 1e-9:
                fwd /= n
            world[f"Heel_{S}"] = (np.array([f[0] - fwd[0] * 0.07, 0.0, f[2] - fwd[2] * 0.07]),
                                  IDENTITY_Q.copy())
    world.setdefault("motion_root", (np.zeros(3), IDENTITY_Q.copy()))
    return tpl


def build_cst_world(fbx_file: FbxFile, modules: dict, tier: str = "full", *, reference_world=None):
    world = fbx_file.canonical_rest_world() if reference_world is None else dict(reference_world)
    tpl = _synth_markers(world, tier)
    slots = cst_slot_nodes(world, modules)
    pos, qs, parents, srcs = {}, {}, {}, {}
    for j in tpl.joints:
        src = slots.get(j.name)
        if src and src in world:
            pos[j.name], qs[j.name] = world[src]
            srcs[j.name] = src
        elif j.name in world:
            pos[j.name], qs[j.name] = world[j.name]
            srcs[j.name] = j.name
        elif j.parent and j.parent in pos:
            # fallback: continue parent direction a short distance
            pp = pos[j.parent]
            pq = qs[j.parent]
            pos[j.name] = pp + q_to_matrix(pq) @ np.array([0.0, 0.05, 0.0])
            qs[j.name] = pq
            srcs[j.name] = None
        else:
            pos[j.name] = np.zeros(3)
            qs[j.name] = IDENTITY_Q.copy()
            srcs[j.name] = None
        parents[j.name] = j.parent
    order = [j.name for j in tpl.joints]
    skel = build_skeleton_from_global(order, parents, pos, qs)
    return skel, srcs, tpl


def cst_info_from_fbx(target_fbx: str | Path, out_json: str | Path,
                      modules: dict = None, tier: str = "full") -> dict:
    modules = modules or _read_modules()
    f = FbxFile(target_fbx)
    skel, srcs, tpl = build_cst_world(f, modules, tier)
    world = {j.name: skel.fk()[1][skel.index[j.name]] for j in skel.joints}
    joints = []
    for j in skel.joints:
        joints.append({
            "name": j.name, "parent": j.parent,
            "source_bone": srcs.get(j.name),
            "world": [round(float(v), 6) for v in world[j.name]],
            "rest_t": [round(float(v), 6) for v in j.rest_t],
            "rest_q": [round(float(v), 6) for v in j.rest_q],
        })
    sym = []
    for j in skel.joints:
        if j.name.endswith("_L") and j.name[:-2] + "_R" in world:
            a, b = world[j.name], world[j.name[:-2] + "_R"]
            sym.append(float(max(abs(a[1] - b[1]), abs(a[2] - b[2]))))
    nearest = [j.name for j in tpl.joints if srcs.get(j.name) is None]
    info = {
        "source_fbx": str(target_fbx), "tier": tier,
        "bone_count_fbx": len(f.bones), "cst_joint_count": len(skel.joints),
        "fps": f.fps, "unit": "m",
        "slots": {j.name: srcs.get(j.name) for j in tpl.joints},
        "synthesized": nearest,
        "symmetry_max_non_lateral_m": round(max(sym), 6) if sym else None,
        "joints": joints,
    }
    Path(out_json).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    f.close()
    return info


# ---------------------------------------------------------------------------
# Profile from arbitrary FBX
# ---------------------------------------------------------------------------
def build_profile_from_fbx(source_fbx: str | Path, name: str, height: float = 1.7,
                           mapping_overrides: Optional[Dict[str, str]] = None,
                           out_path: Optional[str | Path] = None):
    f = FbxFile(source_fbx)
    raw_skeleton = f.skeleton()
    norm_src, norm_info = normalize_skeleton(raw_skeleton, target_height=height)
    mapping, stats = auto_map(norm_src)
    if mapping_overrides:
        for s, c in mapping_overrides.items():
            if s in norm_src.index:
                mapping[s] = c
    fingers = map_fingers(norm_src)
    prof = build_profile(norm_src, mapping, name=name, gender="neutral", height_m=height,
                         source_info={"format": "fbx", "file": str(source_fbx),
                                      "joint_count": len(norm_src.joints)},
                         notes=[f"normalized scale={norm_info['scale']}",
                                f"ground_shift={norm_info['ground_shift_m']}",
                                f"fingers_mapped={len(fingers)}"])
    syn = _synthesize_cst(prof, norm_src)
    prof.mapping_stats = {**stats, "finger_mapped": fingers, "synthesized": syn,
                          "normalization": norm_info, "source_fbx": str(source_fbx)}
    prof.morphology["source_height_m"] = norm_info["source_height_m"]
    prof.morphology["normalized_scale"] = norm_info["scale"]
    prof.morphology["has_fingers"] = len(fingers) > 0
    if out_path is None:
        PROFILES.mkdir(parents=True, exist_ok=True)
        out_path = PROFILES / f"profile.{name}.{abs(hash(str(source_fbx))) & 0xffffff:06x}.json"
    prof.save(Path(out_path))
    sidecar = {
        "profile": str(out_path), "source_fbx": str(source_fbx),
        "normalization": norm_info, "mapping": prof.mapping,
        "finger_mapping": fingers, "synthesized": syn,
        "raw_joint_count": len(raw_skeleton.joints),
    }
    Path(str(out_path).replace(".json", ".normalize.json")).write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
    f.close()
    return prof, Path(out_path), sidecar


# ---------------------------------------------------------------------------
# Retarget
# ---------------------------------------------------------------------------
def aim_children(skeleton):
    """The CST head can aim at a direct cranial tip only."""
    from umf.cranial import cranial_landmarks
    result = {}
    for joint in skeleton.joints:
        if joint.parent is not None and joint.parent!="Head":
            result.setdefault(joint.parent,joint.name)
    if "Head" in skeleton.index:
        tip = cranial_landmarks(skeleton,{n:n for n in skeleton.names})["crown"]
        if tip and skeleton.by_name[tip].parent=="Head":
            result["Head"]=tip
    return result


def aim_retarget(src_skel: Skeleton, src_pos: np.ndarray,
                 tgt_skel: Skeleton) -> np.ndarray:
    """Aim target bone directions to source world directions; target rest preserved."""
    from umf.core import q_from_to
    T = src_pos.shape[0]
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
            if child is not None and child in src_skel.index:
                off = np.asarray(tgt_skel.by_name[child].rest_t, dtype=float)
                cur = q_to_matrix(base) @ off
                a = src_pos[ti, src_skel.index[j.name]]
                b = src_pos[ti, src_skel.index[child]]
                des = np.asarray(b) - np.asarray(a)
                if np.linalg.norm(cur) > 1e-9 and np.linalg.norm(des) > 1e-9:
                    swing = q_from_to(cur, des)
                    joint_world = q_mul(swing, base)
                    local = q_mul(q_conj(np.asarray(j.rest_q, dtype=float)),
                                  q_mul(q_conj(pa), joint_world))
            out[ti, i] = local
            parent_world[j.name] = joint_world
    return out


def _quat_to_euler_xyz(q: np.ndarray) -> Tuple[float, float, float]:
    """Quaternion (xyzw) -> FBX Euler XYZ degrees."""
    x, y, z, w = [float(v) for v in q]
    # rotation matrix
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m00 = 1 - 2 * (yy + zz); m01 = 2 * (xy - wz); m02 = 2 * (xz + wy)
    m10 = 2 * (xy + wz); m11 = 1 - 2 * (xx + zz); m12 = 2 * (yz - wx)
    m20 = 2 * (xz - wy); m21 = 2 * (yz + wx); m22 = 1 - 2 * (xx + yy)
    sy = max(-1.0, min(1.0, -m20))
    ey = math.asin(sy)
    if abs(math.cos(ey)) > 1e-8:
        ex = math.atan2(m21, m22)
        ez = math.atan2(m10, m00)
    else:
        ex = math.atan2(-m12, m11)
        ez = 0.0
    return math.degrees(ex), math.degrees(ey), math.degrees(ez)


class _CurveWriter:
    def __init__(self, scene, layer):
        self.fbx = fbx()
        self.scene = scene
        self.layer = layer
        self.times = []

    def add(self, node, prop, channel: str, frame: int, value: float):
        c = prop.GetCurve(self.layer, channel, True)
        t = self.fbx.FbxTime()
        t.SetFrame(int(frame), self.fbx.FbxTime.EMode.eFrames30)
        idx = c.KeyAdd(t)[0]
        c.KeySetValue(idx, float(value))


def _write_full_cst_fbx(target_fbx: Path, out_fbx: Path, tgt_skel: Skeleton,
                        tgt_local: np.ndarray, root_t: np.ndarray,
                        modules: dict, fps: float = 30.0):
    """Write the full MetaHuman FBX skeleton, animating only the CST core nodes.

    Desired local matrices are computed from the target CST world pose, so target
    bind/axis/rotation-order quirks are bypassed.
    """
    f = fbx()
    fdata = FbxFile(str(target_fbx))
    scene = fdata.scene
    scene.GetGlobalSettings().SetTimeMode(f.FbxTime.EMode.eFrames30)
    slots = modules["cst_slots"]
    fbx_by_name = {b.name: b.node for b in fdata.bones}
    tpl = load_cst_template("core", include_markers=True)
    # target CST world pose (with root translation)
    worlds, _ = tgt_skel.fk_sequence(
        tgt_local, root_t, np.tile(IDENTITY_Q, (len(tgt_local), 1)))
    from umf.core import q_from_matrix
    frames = tgt_local.shape[0]
    # map CST name -> FBX node (motion_root -> root)
    cst_node = {}
    for j in tpl.joints:
        if j.name == "motion_root":
            cst_node[j.name] = fbx_by_name.get("root")
        else:
            src = slots.get(j.name)
            cst_node[j.name] = fbx_by_name.get(src) if src else None
    root_node = fbx_by_name.get("root")
    # static world transform of the root node parent (e.g. Armature object)
    root_parent_world = np.eye(4)
    if root_node is not None:
        pn = root_node.GetParent()
        if pn is not None and pn != scene.GetRootNode():
            from fbxpipe.core import fbx_matrix_np
            root_parent_world = fbx_matrix_np(pn.EvaluateGlobalTransform())
    # animation stack
    stack = f.FbxAnimStack.Create(scene, "Take 001")
    layer = f.FbxAnimLayer.Create(scene, "BaseLayer")
    stack.AddMember(layer)
    scene.SetCurrentAnimationStack(stack)
    # desired parent world matrix: identity for root, else parent CST world
    for j in tpl.joints:
        node = cst_node.get(j.name)
        if node is None:
            continue
        # per-frame local = parent_world^-1 * desired_world
        for fi in range(frames):
            if j.parent is None:
                pw = root_parent_world if j.name == "motion_root" else np.eye(4)
            else:
                pw = np.array(worlds[fi, tgt_skel.index[j.parent]], dtype=float)
            w = np.array(worlds[fi, tgt_skel.index[j.name]], dtype=float)
            local = np.linalg.inv(pw) @ w if abs(np.linalg.det(pw)) > 1e-12 else np.eye(4)
            loc_t = local[:3, 3]
            loc_q = q_from_matrix(local[:3, :3])
            e = _quat_to_euler_xyz(loc_q)
            if fi == 0:
                node.LclTranslation.Set(f.FbxDouble3(float(loc_t[0]), float(loc_t[1]), float(loc_t[2])))
                node.LclRotation.Set(f.FbxDouble3(float(e[0]), float(e[1]), float(e[2])))
                node.LclScaling.Set(f.FbxDouble3(1.0, 1.0, 1.0))
                node.SetRotationOrder(f.FbxNode.EPivotSet.eSourcePivot,
                                      f.EFbxRotationOrder.eEulerXYZ)
            t = f.FbxTime()
            t.SetFrame(fi, f.FbxTime.EMode.eFrames30)
            for ch, val in zip("XYZ", e):
                c = node.LclRotation.GetCurve(layer, ch, True)
                ki = c.KeyAdd(t)[0]
                c.KeySetValue(ki, float(val))
            if j.parent is None:
                for ch, val in zip("XYZ", loc_t):
                    c = node.LclTranslation.GetCurve(layer, ch, True)
                    ki = c.KeyAdd(t)[0]
                    c.KeySetValue(ki, float(val))
    # export
    ex = f.FbxExporter.Create(fdata.manager, "")
    if not ex.Initialize(str(out_fbx), -1, fdata.ios):
        raise RuntimeError("FBX exporter init failed")
    ok = ex.Export(scene)
    ex.Destroy()
    fdata.close()
    if not ok:
        raise RuntimeError("FBX export failed")


def _write_cst_fbx(out_fbx: Path, tgt_skel: Skeleton, tgt_local: np.ndarray,
                   root_t: np.ndarray, fps: float = 30.0):
    """Write a clean CST-skeleton FBX (no target pre/post/pivot quirks)."""
    f = fbx()
    manager = f.FbxManager.Create()
    ios = f.FbxIOSettings.Create(manager, f.IOSROOT)
    manager.SetIOSettings(ios)
    scene = f.FbxScene.Create(manager, "retarget")
    scene.GetGlobalSettings().SetTimeMode(f.FbxTime.EMode.eFrames30)
    root = scene.GetRootNode()
    nodes = {}
    for j in tgt_skel.joints:
        node = f.FbxNode.Create(scene, j.name)
        attr = f.FbxSkeleton.Create(scene, j.name)
        attr.SetSkeletonType(f.FbxSkeleton.EType.eLimbNode)
        node.SetNodeAttribute(attr)
        parent_node = root if j.parent is None else nodes[j.parent]
        parent_node.AddChild(node)
        nodes[j.name] = node
        node.LclTranslation.Set(f.FbxDouble3(float(j.rest_t[0]), float(j.rest_t[1]), float(j.rest_t[2])))
        e = _quat_to_euler_xyz(np.asarray(j.rest_q, dtype=float))
        node.LclRotation.Set(f.FbxDouble3(float(e[0]), float(e[1]), float(e[2])))
        node.SetRotationOrder(f.FbxNode.EPivotSet.eSourcePivot, f.EFbxRotationOrder.eEulerXYZ)
    stack = f.FbxAnimStack.Create(scene, "Take 001")
    layer = f.FbxAnimLayer.Create(scene, "BaseLayer")
    stack.AddMember(layer)
    scene.SetCurrentAnimationStack(stack)
    frames = tgt_local.shape[0]
    for j in tgt_skel.joints:
        node = nodes[j.name]
        for fi in range(frames):
            t = f.FbxTime()
            t.SetFrame(fi, f.FbxTime.EMode.eFrames30)
            e = _quat_to_euler_xyz(q_norm(q_mul(np.asarray(j.rest_q, dtype=float),
                                                tgt_local[fi, tgt_skel.index[j.name]])))
            for ch, val in zip("XYZ", e):
                c = node.LclRotation.GetCurve(layer, ch, True)
                ki = c.KeyAdd(t)[0]
                c.KeySetValue(ki, float(val))
        if j.parent is None:
            for fi in range(frames):
                t = f.FbxTime()
                t.SetFrame(fi, f.FbxTime.EMode.eFrames30)
                p = np.asarray(j.rest_t, dtype=float) + np.asarray(root_t[fi], dtype=float)
                for ch, val in zip("XYZ", p):
                    c = node.LclTranslation.GetCurve(layer, ch, True)
                    ki = c.KeyAdd(t)[0]
                    c.KeySetValue(ki, float(val))
    out = Path(out_fbx)
    ex = f.FbxExporter.Create(manager, "")
    if not ex.Initialize(str(out), -1, ios):
        raise RuntimeError("FBX exporter init failed")
    ok = ex.Export(scene)
    ex.Destroy()
    manager.Destroy()
    if not ok:
        raise RuntimeError("FBX export failed")


def _write_target_fbx(target_fbx: Path, out_fbx: Path, tgt_skel: Skeleton,
                      tgt_local: np.ndarray, root_t: np.ndarray,
                      modules: dict, fps: float = 30.0):
    f = FbxFile(str(target_fbx))
    scene = f.scene
    # remove existing anim stack? target strict T has none
    stack = f.fbx.FbxAnimStack.Create(scene, "Take 001")
    layer = f.fbx.FbxAnimLayer.Create(scene, "BaseLayer")
    stack.AddMember(layer)
    scene.SetCurrentAnimationStack(stack)
    slots = modules["cst_slots"]
    tpl_core = load_cst_template("core", include_markers=True)
    fbx_by_name = {b.name: b.node for b in f.bones}
    root_node = fbx_by_name.get("root")
    root_rest_t = None
    if root_node is not None:
        root_rest_t = np.array([root_node.LclTranslation.Get()[i] for i in range(3)], dtype=float)
    frames = tgt_local.shape[0]
    # rotations for mapped CST joints
    for j in tpl_core.joints:
        if j.name == "motion_root":
            continue
        src_bone = slots.get(j.name)
        node = fbx_by_name.get(src_bone) if src_bone else None
        if node is None:
            continue
        node.SetRotationOrder(f.fbx.FbxNode.EPivotSet.eSourcePivot, f.fbx.EFbxRotationOrder.eEulerXYZ)
        for fi in range(frames):
            rq = np.asarray(j.rest_q, dtype=float)
            local = tgt_local[fi, tgt_skel.index[j.name]]
            e = _quat_to_euler_xyz(q_norm(q_mul(rq, local)))
            for ch, val in zip("XYZ", e):
                _CurveWriter(scene, layer).add(node, node.LclRotation, ch, fi, val)
            node.LclTranslation.Set(f.fbx.FbxDouble3(float(j.rest_t[0]), float(j.rest_t[1]), float(j.rest_t[2])))
    # root translation
    if root_node is not None and root_rest_t is not None:
        for fi in range(frames):
            p = root_rest_t + np.asarray(root_t[fi], dtype=float)
            for ch, val in zip("XYZ", p):
                _CurveWriter(scene, layer).add(root_node, root_node.LclTranslation, ch, fi, float(val))
    # export
    exporter = f.fbx.FbxExporter.Create(f.manager, "")
    if not exporter.Initialize(str(out_fbx), -1, f.ios):
        raise RuntimeError("FBX exporter init failed")
    ok = exporter.Export(scene)
    exporter.Destroy()
    f.close()
    if not ok:
        raise RuntimeError("FBX export failed")


def retarget_fbx(source_fbx: str | Path, target_fbx: str | Path,
                 profile_path: str | Path, out_fbx: str | Path,
                 modules: dict = None, out_umf_dir: Optional[str | Path] = None,
                 out_json: Optional[str | Path] = None, take_name: Optional[str] = None,
                 solver_mode="limb_ik") -> dict:
    from fbxpipe.advanced import retarget_mesh
    output = retarget_mesh(source_fbx, target_fbx, profile_path, out_fbx,
                           all_takes=False, ground=False, extend="core", take_name=take_name,
                           skeleton_only=True, modules=modules, solver_mode=solver_mode)
    quality = output["quality"][0]
    summary = {
        "source_fbx": str(source_fbx), "target_fbx": str(target_fbx),
        "profile": str(profile_path), "out_fbx": str(out_fbx),
        "frames": quality["frames"], "fps": output["fps"],
        "source_joints": output["source_joints"],
        "target_cst_joints": len(load_cst_template("core").joints),
        "animation_direction": output["alignment_recipe"],
        "solver_mode": output["solver_mode"],
        "source_replay": output["source_replay"],
        "trajectory_report": output["trajectory_report"], "trajectory_curves": output["trajectory_curves"],
        "cst_joints_animated": quality["nodes"] - 1,
        "quality": quality,
    }
    if out_json:
        Path(out_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Preview / metrics of retargeted FBX
# ---------------------------------------------------------------------------
def inspect_retargeted_fbx(path: str | Path) -> dict:
    with FbxFile(path) as f:
        seconds = ticks_per_second()
        return {"bones": len(f.bones), "fps": f.fps,
                "fps_rational": [f.fps_fraction.numerator, f.fps_fraction.denominator],
                "frames": [f.start_frame, f.end_frame], "stacks": len(f.stacks),
                "meters_per_unit": f.meters_per_unit,
                "takes": [{"name": s.GetName(), "frames": f._range(s)[1] + 1,
                           "time_span_s": [t / seconds for t in f.take_ticks(s)]} for s in f.stacks]}

