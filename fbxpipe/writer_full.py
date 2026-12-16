"""Bake target poses through the FBX scene's actual transform hierarchy."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fbxpipe.core import FbxFile, fbx, fbx_matrix_np, q_from_fbx_matrix, ticks_per_second, time_from_ticks
from fbxpipe.skinning import compare_skin, is_metahuman_skin, reconcile_bind_poses, skin_snapshot
from umf.core import IDENTITY_Q, q_from_matrix, q_to_matrix


def _rotation(angles):
    sdk = fbx()
    matrix = sdk.FbxAMatrix()
    matrix.SetR(sdk.FbxVector4(*angles))
    return fbx_matrix_np(matrix)[:3, :3]


def set_time_mode(scene, mode, fps):
    settings = scene.GetGlobalSettings()
    settings.SetTimeMode(mode)
    if mode == fbx().FbxTime.EMode.eCustom:
        fbx().FbxPropertyDouble1(settings.FindProperty("CustomFrameRate")).Set(float(fps))


def create_take(scene, name, ticks):
    sdk = fbx()
    stack = sdk.FbxAnimStack.Create(scene, name)
    layer = sdk.FbxAnimLayer.Create(scene, name + "_Layer")
    stack.AddMember(layer)
    scene.SetCurrentAnimationStack(stack)
    span = sdk.FbxTimeSpan()
    span.Set(time_from_ticks(ticks[0]), time_from_ticks(ticks[-1]))
    stack.SetLocalTimeSpan(span)
    return stack, layer


def write_curves(layer, property_, times, values):
    sdk = fbx()
    method = sdk.FbxAnimCurveDef.EInterpolationType.eInterpolationLinear
    for index, axis in enumerate("XYZ"):
        curve = property_.GetCurve(layer, axis, True)
        curve.KeyModifyBegin()
        for time, value in zip(times, values[:, index]):
            key = curve.KeyAdd(time)[0]
            curve.KeySetValue(key, float(value))
            curve.KeySetInterpolation(key, method)
        curve.KeyModifyEnd()


def add_pose_take(scene, name, ticks, tracks, *, translation_nodes=None):
    """Write native-space world transforms without editing pivots or bind channels.

    Tracks are keyed by actual FBX nodes (as values of a name -> (node, poses) map).
    """
    if not tracks or len(ticks) == 0 or any(a >= b for a, b in zip(ticks, ticks[1:])):
        raise ValueError("A take requires bone tracks and strictly increasing time samples")
    stack, layer = create_take(scene, name, ticks)
    write_pose_tracks(scene, layer, ticks, tracks, translation_nodes=translation_nodes)
    return stack


def write_pose_tracks(scene, layer, ticks, tracks, *, local_space=False, respect_limits=False, translation_nodes=None,
                      replace_interval=False):
    sdk = fbx()
    pivot = sdk.FbxNode.EPivotSet.eSourcePivot
    times = [time_from_ticks(tick) for tick in ticks]
    limited_samples = 0

    def depth(item):
        node = item[0].GetParent()
        count = 0
        while node is not None:
            count += 1
            node = node.GetParent()
        return count

    for node, poses in sorted(tracks.values(), key=depth):
        if len(poses) != len(times) or not np.isfinite(poses).all():
            raise ValueError(f"Invalid pose track for {node.GetName()!r}")
        parent = node.GetParent()
        active = node.GetRotationActive()
        xyz = sdk.FbxEuler.EOrder.eOrderXYZ
        order_value = node.GetRotationOrder(pivot).value if active else xyz.value
        if order_value not in [item.value for item in sdk.FbxEuler.EOrder]:
            raise ValueError(f"Unsupported FBX rotation order on {node.GetName()!r}")
        sequence = sdk.FbxEuler.EOrder(order_value)
        order = sdk.FbxRotationOrder(sequence)
        middle_axis = "XYZ".index(sequence.name[-2])
        lower = np.full(3, -np.inf)
        upper = np.full(3, np.inf)
        if active and respect_limits:
            for i, axis in enumerate("XYZ"):
                if getattr(node, "RotationMin" + axis).Get():
                    lower[i] = tuple(node.RotationMin.Get())[i]
                if getattr(node, "RotationMax" + axis).Get():
                    upper[i] = tuple(node.RotationMax.Get())[i]
        pre = _rotation(tuple(node.GetPreRotation(pivot))[:3]) if active else np.eye(3)
        post = _rotation(tuple(node.GetPostRotation(pivot))[:3]) if active else np.eye(3)
        r_offset = np.asarray(tuple(node.GetRotationOffset(pivot))[:3])
        r_pivot = np.asarray(tuple(node.GetRotationPivot(pivot))[:3])
        s_offset = np.asarray(tuple(node.GetScalingOffset(pivot))[:3])
        s_pivot = np.asarray(tuple(node.GetScalingPivot(pivot))[:3])
        # Nonzero FBX pivots can require channel compensation to keep the evaluated offset fixed.
        key_translation = (translation_nodes is None or node.GetName() in translation_nodes or
                           any(np.any(v) for v in (r_offset, r_pivot, s_offset, s_pivot)))
        props = (node.LclTranslation, node.LclRotation) if key_translation else (node.LclRotation,)
        curves = [prop.GetCurve(layer, axis, True) for prop in props for axis in "XYZ"]
        previous = None
        if replace_interval and all(c.KeyGetCount() for c in curves[-3:]):
            first_curve = curves[-3]
            if (first_curve.KeyGetTime(0).Get() < ticks[0] or
                    first_curve.KeyGetTime(first_curve.KeyGetCount()-1).Get() > ticks[-1]):
                previous = np.array([c.Evaluate(times[0])[0] for c in curves[-3:]])
        for curve in curves:
            curve.KeyModifyBegin()
            if replace_interval:
                for old in reversed(range(curve.KeyGetCount())):
                    tick = curve.KeyGetTime(old).Get()
                    if ticks[0] <= tick <= ticks[-1]:
                        curve.KeyRemove(old)
        for time, pose in zip(times, poses):
            if local_space or parent is None or parent == scene.GetRootNode():
                translation = pose[:3, 3]
                rotation = pose[:3, :3]
            else:
                parent_world = parent.EvaluateGlobalTransform(time, pivot, False, True)
                translation = np.linalg.solve(fbx_matrix_np(parent_world), pose[:, 3])[:3]
                rotation = q_to_matrix(q_from_fbx_matrix(parent_world)).T @ pose[:3, :3]
            local_rotation = q_to_matrix(q_from_matrix(rotation))
            q = q_from_matrix(pre.T @ local_rotation @ post)
            matrix = sdk.FbxAMatrix()
            matrix.SetQ(sdk.FbxQuaternion(*q))
            angles = sdk.FbxVector4()
            order.M2V(angles, matrix)
            angles = np.array(tuple(angles)[:3])
            if previous is not None:
                angles += 360.0 * np.rint((previous - angles) / 360.0)
                if not respect_limits:
                    # Both Euler branches represent the same keyed orientation.
                    # Choose the nearest branch to prevent an in-between flip.
                    alternate = angles + 180.
                    alternate[middle_axis] = 180. - angles[middle_axis]
                    alternate += 360. * np.rint((previous-alternate)/360.)
                    if np.linalg.norm(alternate-previous) < np.linalg.norm(angles-previous):
                        angles = alternate
            clamped = np.clip(angles, lower, upper)
            if not np.array_equal(clamped, angles):
                angles = clamped
                order.V2M(matrix, sdk.FbxVector4(*angles))
                local_rotation = pre @ fbx_matrix_np(matrix)[:3, :3] @ post.T
                if local_space:
                    pose[:3, :3] = local_rotation
                limited_samples += 1
            previous = angles
            scale = np.asarray(tuple(node.EvaluateLocalScaling(time))[:3]) if np.any(s_pivot) else 1.0
            offset_after_rotation = -r_pivot + s_offset + s_pivot - scale * s_pivot
            translation = translation - r_offset - r_pivot - local_rotation @ offset_after_rotation
            values = (*translation, *angles) if key_translation else angles
            for curve, value in zip(curves, values):
                key = curve.KeyAdd(time)[0]
                curve.KeySetValue(key, float(value))
                curve.KeySetInterpolation(key, sdk.FbxAnimCurveDef.EInterpolationType.eInterpolationLinear)
        for curve in curves:
            curve.KeyModifyEnd()
    return limited_samples


def cst_tracks(tf, skeleton, deltas, root_translation, slots):
    """Resolve mapped CST FK results into native-space FBX node tracks."""
    worlds, _ = skeleton.fk_sequence(deltas, root_translation,
                                      np.tile(IDENTITY_Q, (len(root_translation), 1)))
    result = {}
    basis = tf.axis_to_canonical()
    for joint in skeleton.joints:
        name = slots.get(joint.name) if joint.name != "motion_root" else "root"
        if name not in tf.bone_by_name or name in result:
            continue
        node = tf.bone_by_name[name].node
        matrices = worlds[:, skeleton.index[joint.name]].copy()
        matrices[:, :3, 3] = matrices[:, :3, 3] @ basis / tf.meters_per_unit
        matrices[:, :3, :3] = basis.T @ matrices[:, :3, :3] @ basis
        if joint.name == "motion_root":
            rest = node.EvaluateGlobalTransform()
            matrices[:, :3, :3] = matrices[:, :3, :3] @ q_to_matrix(q_from_fbx_matrix(rest))
        result[name] = node, matrices
    return result


def native_tracks(file, skeleton, worlds, names):
    basis = file.axis_to_canonical()
    result = {}
    for name in names:
        poses = worlds[:, skeleton.index[name]].copy()
        poses[:, :3, 3] = poses[:, :3, 3] @ basis / file.meters_per_unit
        poses[:, :3, :3] = basis.T @ poses[:, :3, :3] @ basis
        result[name] = (file.bone_by_name[name].node, poses)
    return result


def validate_take(file, take_name, ticks, tracks):
    """Compare exported SDK transforms at the exact written times."""
    with FbxFile(file) as result:
        stack = result.take(take_name)
        if result.take_ticks(stack) != (ticks[0], ticks[-1]):
            raise RuntimeError(f"FBX time span mismatch for take {take_name!r}")
        result.scene.SetCurrentAnimationStack(stack)
        names = list(tracks)
        times = [time_from_ticks(t) for t in ticks]
        actual = np.empty((len(names), len(times), 3))
        expected = np.empty_like(actual)
        max_rotation = 0.0
        nodes = {node.GetName(): node for node in result.nodes}
        for i, key in enumerate(names):
            _, wanted = tracks[key]
            node = nodes[key]
            expected[i] = wanted[:, :3, 3]
            for frame, time in enumerate(times):
                got = node.EvaluateGlobalTransform(time)
                actual[i, frame] = tuple(got.GetT())[:3]
                q1 = q_from_matrix(wanted[frame, :3, :3])
                q2 = q_from_fbx_matrix(got)
                angle = np.degrees(2.0 * np.arccos(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0)))
                max_rotation = max(max_rotation, float(angle))
        errors = np.linalg.norm(actual - expected, axis=2) * result.meters_per_unit
        index, frame = np.unravel_index(errors.argmax(), errors.shape)
        max_direction = 0.0
        for i, key in enumerate(names):
            parent = nodes[key].GetParent()
            while parent is not None and parent.GetName() not in tracks:
                parent = parent.GetParent()
            if parent is None:
                continue
            j = names.index(parent.GetName())
            a = actual[i] - actual[j]
            b = expected[i] - expected[j]
            product = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            valid = product > 1e-12
            if valid.any():
                angles = np.degrees(np.arccos(np.clip(np.sum(a[valid] * b[valid], axis=1) / product[valid], -1, 1)))
                max_direction = max(max_direction, float(angles.max()))
        report = {"take": take_name, "frames": len(times), "nodes": len(names),
                  "max_position_m": float(errors.max()), "p95_position_m": float(np.percentile(errors, 95)),
                  "max_direction_deg": max_direction, "max_rotation_deg": max_rotation,
                  "worst_node": names[index], "worst_frame": int(frame),
                  "time_span_s": [ticks[0] / ticks_per_second(), ticks[-1] / ticks_per_second()]}
        if report["max_position_m"] > 0.001 or max(max_direction, max_rotation) > 1.0:
            raise RuntimeError(f"FBX pose validation failed: {report}")
        return report


def export_scene(manager, ios, scene, out_fbx, takes=(), *, native=None, skin_quality=None):
    """Publish a complete file only after independent SDK readback."""
    from fbxpipe.alignment import is_authored_male170

    out_fbx = Path(out_fbx)
    out_fbx.parent.mkdir(parents=True, exist_ok=True)
    repair_bind = native is not None and is_metahuman_skin(native)
    audit_skin = native is not None and (repair_bind or is_authored_male170(native.bone_by_name))
    if audit_skin:
        before_skin = skin_snapshot(native)
        before_bind = reconcile_bind_poses(native, repair=repair_bind)
    with TemporaryDirectory(prefix=".fbx-", dir=out_fbx.parent) as staging:
        path = Path(staging) / out_fbx.name
        exporter = fbx().FbxExporter.Create(manager, "")
        try:
            if not exporter.Initialize(str(path), -1, ios) or not exporter.Export(scene):
                raise RuntimeError(f"FBX export failed: {out_fbx}: {exporter.GetStatus().GetErrorString()}")
        finally:
            exporter.Destroy()
        quality = [validate_take(path, *take) for take in takes]
        if audit_skin:
            with FbxFile(path) as result:
                skin_check = compare_skin(before_skin, skin_snapshot(result))
                after_bind = reconcile_bind_poses(result)
                if after_bind["conflicting_entries"] or after_bind["bind_poses"] != before_bind["bind_poses"]:
                    raise RuntimeError(f"MetaHuman bind poses failed SDK export verification: {after_bind}")
            if skin_quality is not None:
                skin_quality.update(skin_check, source_bind_poses=before_bind, output_bind_poses=after_bind)
        path.replace(out_fbx)
    return quality


def set_rest_rotation(node, quaternion, *, pre_rotation=False):
    sdk = fbx()
    matrix = sdk.FbxAMatrix()
    matrix.SetQ(sdk.FbxQuaternion(*quaternion))
    angles = tuple(matrix.GetR())[:3]
    if pre_rotation:
        pivot = sdk.FbxNode.EPivotSet.eSourcePivot
        node.SetPivotState(pivot, sdk.FbxNode.EPivotState.ePivotActive)
        node.SetRotationActive(True)
        node.SetRotationOrder(pivot, sdk.EFbxRotationOrder.eEulerXYZ)
        node.SetPreRotation(pivot, sdk.FbxVector4(*angles))
        node.LclRotation.Set(sdk.FbxDouble3(0., 0., 0.))
    else:
        node.LclRotation.Set(sdk.FbxDouble3(*angles))


def create_skeleton_scene(manager, skeleton, *, pre_rotation=False):
    sdk = fbx()
    scene = sdk.FbxScene.Create(manager, "skeleton")
    nodes = {}
    for index in skeleton._order:
        joint = skeleton.joints[index]
        node = sdk.FbxNode.Create(scene, joint.name)
        attribute = sdk.FbxSkeleton.Create(scene, joint.name)
        attribute.SetSkeletonType(sdk.FbxSkeleton.EType.eLimbNode)
        node.SetNodeAttribute(attribute)
        parent = scene.GetRootNode() if joint.parent is None else nodes[joint.parent]
        parent.AddChild(node)
        nodes[joint.name] = node
        node.LclTranslation.Set(sdk.FbxDouble3(*joint.rest_t))
        set_rest_rotation(node, joint.rest_q, pre_rotation=pre_rotation)
    return scene, nodes


def write_full_skeleton(target_fbx, out_fbx, tgt_skel, tgt_local, root_t, modules,
                        *, ticks, time_mode, fps):
    sdk = fbx()
    with FbxFile(target_fbx) as target:
        manager = sdk.FbxManager.Create()
        try:
            ios = sdk.FbxIOSettings.Create(manager, sdk.IOSROOT)
            manager.SetIOSettings(ios)
            scene, nodes = create_skeleton_scene(manager, target.skeleton())
            settings = scene.GetGlobalSettings()
            original = target.scene.GetGlobalSettings()
            settings.SetAxisSystem(original.GetAxisSystem())
            settings.SetSystemUnit(original.GetSystemUnit())
            set_time_mode(scene, time_mode, fps)
            wanted = cst_tracks(target, tgt_skel, tgt_local, root_t, modules["cst_slots"])
            tracks = {name: (nodes[name], poses) for name, (_, poses) in wanted.items()}
            name = "Take 001"
            add_pose_take(scene, name, ticks, tracks)
            return export_scene(manager, ios, scene, out_fbx, [(name, ticks, tracks)])[0]
        finally:
            manager.Destroy()
