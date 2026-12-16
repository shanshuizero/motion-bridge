"""Bake the four independent RP guide chains of the authored V2 FBX using the SDK."""
import argparse
from pathlib import Path

import numpy as np

from fbxpipe.alignment import axes, two_bone_ik
from fbxpipe.core import FbxFile, fbx, fbx_matrix_np, time_from_ticks
from fbxpipe.writer_full import _rotation, export_scene, write_pose_tracks
from rig_v2.solve import unit


def world(node, time):
    return fbx_matrix_np(node.EvaluateGlobalTransform(time))


def read_chains(file):
    constraints = [file.scene.GetSrcObject(i) for i in range(file.scene.GetSrcObjectCount())]
    constraints = [c for c in constraints if c.GetClassId().GetName().startswith("FbxConstraint")]
    pins = {c.GetConstrainedObject().GetName(): c for c in constraints
            if isinstance(c, fbx().FbxConstraintPosition) and c.GetConstrainedObject()}
    attachments = {c.GetConstrainedObject().GetName(): c for c in constraints
                   if isinstance(c, fbx().FbxConstraintParent) and c.GetConstrainedObject()}
    solvers = [c for c in constraints if isinstance(c, fbx().FbxConstraintSingleChainIK)]
    if (len(constraints) != 8 + len(attachments) or len(pins) != 4 or len(solvers) != 4):
        raise ValueError("Expected four V2 RP chains, four effector pins and optional marker parent constraints")
    chains = []
    ends = set()
    for ik in solvers:
        first, end, handle = ik.GetFirstJointObject(), ik.GetEndJointObject(), ik.GetEffectorObject()
        if not all((first, end, handle)) or handle.GetName() not in pins:
            raise ValueError(f"Incomplete IK links on {ik.GetName()}")
        mid = end.GetParent()
        pin = pins.pop(handle.GetName())
        if (mid.GetParent() != first or ik.GetConstraintPoleVectorCount() != 1
                or pin.GetConstraintSourceCount() != 1 or fbx().FbxPropertyEnum(ik.SolverType).Get() != 0
                or fbx().FbxPropertyEnum(ik.PoleVectorType).Get() != 1):
            raise ValueError(f"Expected a two-segment RP chain with one pole object on {ik.GetName()}")
        pole, goal = ik.GetPoleVectorObject(0), pin.GetConstraintSource(0)
        if not (pole and goal):
            raise ValueError(f"Unconnected guide on {ik.GetName()}")
        weight = pin.FindProperty(goal.GetName() + ".Weight")
        if (not ik.Active.Get() or not pin.Active.Get() or ik.Weight.Get() != 100 or pin.Weight.Get() != 100
                or ik.GetPoleVectorObjectWeight(pole) <= 0
                or (weight.IsValid() and fbx().FbxPropertyDouble1(weight).Get() <= 0)
                or abs(ik.Twist.Get()) > 1e-6 or not all(v.Get() for v in (pin.AffectX, pin.AffectY, pin.AffectZ))
                or np.linalg.norm(list(pin.Translation.Get())) > 1e-8):
            raise ValueError("Expected active full-weight V2 IK, zero twist and an XYZ pin with zero offset")
        name = end.GetName()
        if name not in {"wrist_l", "wrist_r", "ankle_l", "ankle_r"} or name in ends:
            raise ValueError(f"Unexpected or repeated V2 endpoint {name}")
        ends.add(name)
        kind = "elbow" if name.startswith("wrist") else "knee"
        marker = file.scene.FindNodeByName(f"mark_{kind}_pole_ref_{name[-1]}")
        attachment = attachments.pop(marker.GetName(), None) if marker else None
        if attachment:
            driver = attachment.GetConstraintSource(0) if attachment.GetConstraintSourceCount() == 1 else None
            axes_enabled = all(getattr(attachment, "Affect" + channel + axis).Get()
                               for channel in ("Translation","Rotation") for axis in "XYZ")
            if (driver not in (first, mid) or not axes_enabled or not attachment.Active.Get()
                    or attachment.Weight.Get() != 100 or any(getattr(attachment, "AffectScaling"+a).Get() for a in "XYZ")):
                raise ValueError(f"Expected one fully driving rigid parent constraint on {marker.GetName()}")
            weight = attachment.FindProperty(driver.GetName() + ".Weight")
            if weight.IsValid() and fbx().FbxPropertyDouble1(weight).Get() <= 0:
                raise ValueError(f"Inactive parent constraint source on {marker.GetName()}")
        elif not marker or marker.GetParent() not in (first, mid):
            raise ValueError(f"Missing attached {kind} reference on {name}")
        chains.append((first, mid, end, handle, pole, goal, marker, ik, pin))
    if attachments:
        raise ValueError(f"Unexpected constrained nodes: {sorted(attachments)}")
    outputs = {node.GetUniqueID() for chain in chains for node in (*chain[:4], chain[6])}
    for first, _, _, _, pole, goal, *_ in chains:
        for driver in (pole, goal, first.GetParent()):
            parent = driver
            while parent:
                if parent.GetUniqueID() in outputs:
                    raise ValueError(f"Coupled IK chains or feedback through {driver.GetName()}")
                parent = parent.GetParent()
    return chains, constraints


def solved_tracks(chain, times, attachment):
    first, mid, end, handle, pole, goal, marker, _, _ = chain
    bones = [first, mid, end]
    # Infinity reads default properties even when the first keyed pose is already bent.
    rest = [fbx_matrix_np(n.EvaluateGlobalTransform()) for n in bones]
    arm, forearm = np.diff([m[:3, 3] for m in rest], axis=0)
    reference_normal = unit(np.cross(arm + forearm, arm))
    reference_frames = [axes(v, reference_normal) for v in (arm, forearm)]
    lengths = np.linalg.norm([arm, forearm], axis=1)
    tracks = {n.GetName(): (n, []) for n in (first, mid, end, marker, handle)}
    if attachment:
        driver = attachment.GetConstraintSource(0)
        parent = bones.index(driver)
        offset = np.eye(4)
        offset[:3, :3] = _rotation(list(attachment.GetRotationOffset(driver))[:3])
        offset[:3, 3] = list(attachment.GetTranslationOffset(driver))[:3]
    else:
        parent = bones.index(marker.GetParent())
    for t in times:
        raw = [world(n, t) for n in bones]
        if not np.allclose([m[:3, :3].T @ m[:3, :3] for m in raw], np.eye(3), atol=1e-5):
            raise ValueError("The V2 RP solver requires rigid joint transforms")
        actual_lengths = np.linalg.norm(np.diff([m[:3, 3] for m in raw], axis=0), axis=1)
        if not np.allclose(lengths, actual_lengths, rtol=1e-6, atol=1e-9):
            raise ValueError(f"Animated segment length on {end.GetName()} at {t.GetSecondDouble()} s")
        start = raw[0][:3, 3]
        target = world(goal, t)[:3, 3]
        chord = target - start
        direction = unit(chord)
        pole_vector = world(pole, t)[:3, 3] - start
        projected = pole_vector - direction * np.dot(direction, pole_vector)
        if np.linalg.norm(projected) <= lengths.sum() * 1e-7:
            raise ValueError(f"Undefined pole plane for {end.GetName()} at {t.GetSecondDouble()} s")
        bend = unit(projected)
        elbow, endpoint = two_bone_ik(start, target, lengths, bend)
        normal = unit(np.cross(direction, bend))
        solved = []
        for i, segment in enumerate((elbow-start, endpoint-elbow)):
            pose = np.eye(4)
            pose[:3, :3] = axes(segment, normal) @ reference_frames[i].T @ rest[i][:3, :3]
            pose[:3, 3] = (start, elbow)[i]
            solved.append(pose)
        wrist = solved[1] @ np.linalg.solve(raw[1], raw[2])
        marker_local = offset if attachment else np.linalg.solve(raw[parent], world(marker, t))
        mark = solved[parent] @ marker_local
        effector = world(handle, t)
        effector[:3, 3] = target
        for node, pose in zip((*bones, marker, handle), (*solved, wrist, mark, effector)):
            tracks[node.GetName()][1].append(pose)
    return {name: (node, np.stack(frames)) for name, (node, frames) in tracks.items()}


def bake(source, output, take=None):
    if Path(source).resolve() == Path(output).resolve():
        raise ValueError("Choose a separate output for the bake")
    with FbxFile(source) as file:
        if not take and len(file.stacks) != 1:
            raise ValueError("Select one animation take with --take")
        stack = file.take(take)
        file.scene.SetCurrentAnimationStack(stack)
        if stack.GetMemberCount() != 1:
            raise ValueError("Flatten the selected take to a single animation layer before baking")
        layer = stack.GetMember(0)
        ticks = file.sample_ticks(stack)
        times = [time_from_ticks(tick) for tick in ticks]
        chains, constraints = read_chains(file)
        if len({n.GetName() for n in file.nodes}) != len(file.nodes):
            raise ValueError("The V2 reference requires unique FBX node names")
        for constraint in constraints:
            prop = constraint.GetFirstProperty()
            while prop.IsValid():
                curve = prop.GetCurveNode(layer)
                if curve and any(curve.GetCurveCount(i) for i in range(curve.GetChannelsCount())):
                    raise ValueError(f"Animated constraint setting: {constraint.GetName()}.{prop.GetName()}")
                prop = constraint.GetNextProperty(prop)
        attachments = {c.GetConstrainedObject().GetName(): c for c in constraints
                       if isinstance(c, fbx().FbxConstraintParent)}
        tracks, keyed, translated = {}, {}, set()
        for chain in chains:
            first, mid, _, handle = chain[:4]
            marker_name = chain[6].GetName()
            outputs = [first, mid, handle]
            if marker_name in attachments:
                outputs.append(chain[6])
            for node in outputs:
                props = (node.LclRotation, node.LclTranslation)
                if any(c and c.KeyGetCount() for p in props for a in "XYZ" for c in [p.GetCurve(layer, a)]):
                    raise ValueError(f"{node.GetName()} has authored FK/effector keys. Use the controller-only take or the Maya-baked skeleton.")
            tracks.update(solved_tracks(chain, times, attachments.get(marker_name)))
            for name in (first.GetName(), mid.GetName(), handle.GetName()):
                keyed[name] = tracks[name]
            translated.add(handle.GetName())
            if marker_name in attachments:
                keyed[marker_name] = tracks[marker_name]
                translated.add(marker_name)
        for other in file.stacks:
            if other != stack:
                other.Destroy()
        for constraint in constraints:
            constraint.Destroy()
        file.scene.GetAnimationEvaluator().Reset()
        write_pose_tracks(file.scene, layer, ticks, keyed, translation_nodes=translated)
        return export_scene(file.manager, file.ios, file.scene, output, [(stack.GetName(), ticks, tracks)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--take")
    args = parser.parse_args()
    print(bake(args.input, args.output, args.take))
