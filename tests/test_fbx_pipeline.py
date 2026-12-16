"""SDK-level FBX round-trip fixtures. Run with the project's FBX Python."""
from fractions import Fraction
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fbxpipe.core import FbxFile, fbx, fbx_matrix_np, q_from_fbx_matrix, ticks_per_second, time_from_ticks
from fbxpipe.skinning import compare_skin, reconcile_bind_poses, skin_snapshot
from fbxpipe.writer_full import add_pose_take, export_scene, set_time_mode
from umf.core import q_to_matrix


def make_fixture(path, mode, rate):
    sdk = fbx()
    manager = sdk.FbxManager.Create()
    try:
        ios = sdk.FbxIOSettings.Create(manager, sdk.IOSROOT)
        manager.SetIOSettings(ios)
        scene = sdk.FbxScene.Create(manager, "roundtrip")
        scene.GetGlobalSettings().SetAxisSystem(sdk.FbxAxisSystem.MayaYUp)
        scene.GetGlobalSettings().SetSystemUnit(sdk.FbxSystemUnit.cm)
        set_time_mode(scene, mode, rate)
        container = sdk.FbxNode.Create(scene, "Armature")
        scene.GetRootNode().AddChild(container)
        container.LclTranslation.Set(sdk.FbxDouble3(5.0, 4.0, -3.0))
        container.LclRotation.Set(sdk.FbxDouble3(3.0, 18.0, 4.0))

        def bone(name, parent):
            node = sdk.FbxNode.Create(scene, name)
            attr = sdk.FbxSkeleton.Create(scene, name)
            attr.SetSkeletonType(sdk.FbxSkeleton.EType.eLimbNode)
            node.SetNodeAttribute(attr)
            parent.AddChild(node)
            return node

        root = bone("root", container)
        helper = bone("helper", root)
        tip = bone("tip", helper)
        helper.LclTranslation.Set(sdk.FbxDouble3(0.0, 35.0, 0.0))
        tip.LclTranslation.Set(sdk.FbxDouble3(0.0, 20.0, 0.0))
        pivot = sdk.FbxNode.EPivotSet.eSourcePivot
        tip.SetRotationActive(True)
        tip.SetPivotState(pivot, sdk.FbxNode.EPivotState.ePivotActive)
        tip.SetRotationOrder(pivot, sdk.EFbxRotationOrder.eEulerYZX)
        tip.SetPreRotation(pivot, sdk.FbxVector4(15, 0, -15))
        tip.SetPostRotation(pivot, sdk.FbxVector4(0, 35, 20))
        tip.SetRotationPivot(pivot, sdk.FbxVector4(4, 3, 5))
        tip.SetRotationOffset(pivot, sdk.FbxVector4(1, 2, 3))
        tip.SetScalingPivot(pivot, sdk.FbxVector4(3, 8, 4))
        tip.SetScalingOffset(pivot, sdk.FbxVector4(7, 6, 5))
        tip.LclScaling.Set(sdk.FbxDouble3(1.1, 0.8, 0.9))

        mesh_node = sdk.FbxNode.Create(scene, "fixture_mesh")
        mesh = sdk.FbxMesh.Create(scene, "fixture_mesh")
        mesh_node.SetNodeAttribute(mesh)
        scene.GetRootNode().AddChild(mesh_node)
        mesh.InitControlPoints(3)
        for i, p in enumerate(((0, 40, 0), (5, 45, 0), (0, 50, 5))):
            mesh.SetControlPointAt(sdk.FbxVector4(*p), i)
        mesh.BeginPolygon()
        for i in range(3):
            mesh.AddPolygon(i)
        mesh.EndPolygon()
        skin = sdk.FbxSkin.Create(scene, "fixture_skin")
        for node, weights in ((root, (1., .4, 0.)), (tip, (0., .6, 1.))):
            cluster = sdk.FbxCluster.Create(scene, node.GetName() + "_skin")
            cluster.SetLink(node)
            cluster.SetLinkMode(sdk.FbxCluster.ELinkMode.eNormalize)
            cluster.SetTransformMatrix(mesh_node.EvaluateGlobalTransform())
            cluster.SetTransformLinkMatrix(node.EvaluateGlobalTransform())
            for i, weight in enumerate(weights):
                if weight:
                    cluster.AddControlPointIndex(i, weight)
            skin.AddCluster(cluster)
        mesh.AddDeformer(skin)

        expected = {}
        for name, start, sign in (("negative", -3, 1), ("positive", 6, -1)):
            ticks = [round(Fraction(start + i) * ticks_per_second() / rate) for i in range(5)]
            stack = sdk.FbxAnimStack.Create(scene, name)
            layer = sdk.FbxAnimLayer.Create(scene, name + "_Layer")
            stack.AddMember(layer)
            span = sdk.FbxTimeSpan()
            span.Set(time_from_ticks(ticks[0]), time_from_ticks(ticks[-1]))
            stack.SetLocalTimeSpan(span)
            tracks = [(root.LclTranslation, "X", 10.0), (root.LclRotation, "Z", 13.0),
                      (tip.LclRotation, "X", 15.0), (tip.LclRotation, "Y", 6.0)]
            for prop, axis, stride in tracks:
                curve = prop.GetCurve(layer, axis, True)
                for i, tick in enumerate(ticks):
                    key = curve.KeyAdd(time_from_ticks(tick))[0]
                    curve.KeySetValue(key, sign * (i + 1) * stride)
                    curve.KeySetInterpolation(key, sdk.FbxAnimCurveDef.EInterpolationType.eInterpolationLinear)
            expected[name] = ticks
        export_scene(manager, ios, scene, path)
        return expected
    finally:
        manager.Destroy()


def deform_points(file, stack, tick):
    file.set_stack(file.take(stack))
    sdk = fbx()
    mesh = next(n.GetMesh() for n in file.nodes if n.GetMesh() is not None)
    points = np.array([(*tuple(mesh.GetControlPointAt(i))[:3], 1.0) for i in range(mesh.GetControlPointsCount())])
    skin = mesh.GetDeformer(0, sdk.FbxDeformer.EDeformerType.eSkin)
    result = np.zeros_like(points)
    for i in range(skin.GetClusterCount()):
        cluster = skin.GetCluster(i)
        mesh_bind = sdk.FbxAMatrix()
        joint_bind = sdk.FbxAMatrix()
        cluster.GetTransformMatrix(mesh_bind)
        cluster.GetTransformLinkMatrix(joint_bind)
        moving = fbx_matrix_np(cluster.GetLink().EvaluateGlobalTransform(time_from_ticks(tick)))
        delta = moving @ np.linalg.solve(fbx_matrix_np(joint_bind), fbx_matrix_np(mesh_bind))
        for index, weight in zip(cluster.GetControlPointIndices(), cluster.GetControlPointWeights()):
            result[index] += weight * (delta @ points[index])
    return result[:, :3] * file.meters_per_unit


def test_roundtrip(folder, mode, rate):
    source = folder / "input.fbx"
    result = folder / "output.fbx"
    expected = make_fixture(source, mode, rate)
    with FbxFile(source) as f:
        assert f.fps_fraction == rate
        assert set(f.stack_names()) == set(expected)
        all_tracks = []
        for name, ticks in expected.items():
            original = f.take(name)
            assert np.max(np.abs(np.asarray(f.sample_ticks(original)) - ticks)) <= 1
            sampled, _ = f.sample_world(stack=original)
            # The animated X is independently known before the container transform.
            sign = 1 if name == "negative" else -1
            parent = fbx_matrix_np(f.bone_by_name["root"].node.GetParent().EvaluateGlobalTransform())
            known = np.stack([(parent @ [sign * (i + 1) * 10.0, 0, 0, 1])[:3] for i in range(5)])
            assert np.allclose(sampled["root"]["p"], known, atol=1e-6)
            f.set_stack(original)
            tracks = {}
            for bone_name in ("root", "tip"):
                node = f.bone_by_name[bone_name].node
                poses = []
                for tick in ticks:
                    raw = node.EvaluateGlobalTransform(time_from_ticks(tick))
                    pose = fbx_matrix_np(raw)
                    pose[:3, :3] = q_to_matrix(q_from_fbx_matrix(raw))
                    poses.append(pose)
                tracks[bone_name] = node, np.stack(poses)
            all_tracks.append((name + "_baked", ticks, tracks))
        for name, ticks, tracks in all_tracks:
            add_pose_take(f.scene, name, ticks, tracks)
        reports = export_scene(f.manager, f.ios, f.scene, result, all_tracks)
    assert all(item["max_position_m"] < 1e-5 for item in reports), reports
    with FbxFile(source) as source_file, FbxFile(result) as output:
        assert set(output.stack_names()) == {"negative", "positive", "negative_baked", "positive_baked"}
        assert output.meters_per_unit == 0.01
        for name, ticks in expected.items():
            for tick in (ticks[0], ticks[2], ticks[-1]):
                before = deform_points(source_file, name, tick)
                after = deform_points(output, name + "_baked", tick)
                assert np.max(np.abs(before - after)) < 1e-5


def test_conflicting_bind_pose(folder):
    sdk = fbx()
    before, after = folder / "bind-input.fbx", folder / "bind-output.fbx"
    takes = make_fixture(before, sdk.FbxTime.EMode.eFrames30, Fraction(30))
    with FbxFile(before) as file:
        original = skin_snapshot(file)
        expected = deform_points(file, "positive", takes["positive"][2])
        file.scene.SetCurrentAnimationStack(None)
        root = file.bone_by_name["root"].node
        matrix = root.EvaluateGlobalTransform()
        matrix.SetT(sdk.FbxVector4(120, 0, 0))
        pose = sdk.FbxPose.Create(file.manager, "ConflictingBindPose")
        pose.SetIsBindPose(True)
        assert pose.Add(root, sdk.FbxMatrix(matrix)) >= 0
        assert file.scene.AddPose(pose)
        report = reconcile_bind_poses(file, repair=True)
        assert report["conflicting_entries"] == 1 and report["max_position_delta_m"] > 1.0
        export_scene(file.manager, file.ios, file.scene, after)
    with FbxFile(after) as file:
        assert reconcile_bind_poses(file)["conflicting_entries"] == 0
        compare_skin(original, skin_snapshot(file))
        assert np.allclose(expected, deform_points(file, "positive", takes["positive"][2]), atol=1e-8)


if __name__ == "__main__":
    sdk = fbx()
    for mode, rate in ((sdk.FbxTime.EMode.eFrames24, Fraction(24)),
                       (sdk.FbxTime.EMode.eFrames30, Fraction(30)),
                       (sdk.FbxTime.EMode.eNTSCFullFrame, Fraction(30000, 1001))):
        with TemporaryDirectory() as folder:
            test_roundtrip(Path(folder), mode, rate)
            print(f"PASS {rate} fps, two nonzero-origin takes, native pivots and skinned vertices")
    with TemporaryDirectory() as folder:
        test_conflicting_bind_pose(Path(folder))
    print("PASS corrected conflicting bind records with unchanged cluster data and deformation")
