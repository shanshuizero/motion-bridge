"""fbxpipe.core - minimal pure FBX SDK helpers (no Blender/Maya).

Run with:
  D:\\GAT\\Python\\GDesktop310\\.venv\\Scripts\\python.exe -m fbxpipe.cli ...
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from typing import Dict, List, Optional, Tuple

import numpy as np


def fbx():
    import fbx as _fbx
    return _fbx


def q_from_fbx_matrix(mat) -> np.ndarray:
    q = mat.GetQ()
    v = np.array([q.GetAt(0), q.GetAt(1), q.GetAt(2), q.GetAt(3)], dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0])


def t_from_fbx_matrix(mat) -> np.ndarray:
    return np.array([mat.GetT()[0], mat.GetT()[1], mat.GetT()[2]], dtype=float)


def fbx_matrix_np(mat) -> np.ndarray:
    """Convert SDK storage to NumPy's column-vector convention."""
    return np.array([[mat.Get(c, r) for c in range(4)] for r in range(4)], dtype=float)


def time_from_ticks(ticks: int):
    time = fbx().FbxTime()
    time.Set(int(ticks))
    return time


def ticks_per_second() -> int:
    time = fbx().FbxTime()
    time.SetSecondDouble(1.0)
    return time.Get()


def last_sample_index(duration_ticks: int, fps: Fraction) -> int:
    frames = Fraction(duration_ticks, ticks_per_second()) * fps
    nearest = round(frames)
    # Native takes may have a small precision error in stored rate or span metadata.
    if nearest and abs(frames - nearest) < Fraction(1, 1000):
        return nearest
    return ceil(frames)


@dataclass
class Bone:
    name: str
    parent: Optional[str]
    node: object
    depth: int


class FbxFile:
    def __init__(self, path: str, *, motion_only=False):
        self.fbx = fbx()
        self.path = str(path)
        self.manager = self.fbx.FbxManager.Create()
        self.ios = self.fbx.FbxIOSettings.Create(self.manager, self.fbx.IOSROOT)
        self.manager.SetIOSettings(self.ios)
        if motion_only:
            # Keep the transform hierarchy and animation. Source materials and
            # embedded textures do not participate in bone evaluation.
            for name in ("IMP_FBX_MATERIAL", "IMP_FBX_TEXTURE", "IMP_FBX_EXTRACT_EMBEDDED_DATA"):
                setting = getattr(self.fbx, name, None)
                if setting is not None:
                    self.ios.SetBoolProp(setting, False)
        imp = self.fbx.FbxImporter.Create(self.manager, "imp")
        try:
            if not imp.Initialize(self.path, -1, self.ios):
                raise RuntimeError(f"FBX load failed: {self.path}: {imp.GetStatus().GetErrorString()}")
            self.scene = self.fbx.FbxScene.Create(self.manager, "scene")
            if not imp.Import(self.scene):
                raise RuntimeError(f"FBX import failed: {self.path}: {imp.GetStatus().GetErrorString()}")
        except Exception:
            imp.Destroy()
            self.close()
            raise
        imp.Destroy()
        self.root = self.scene.GetRootNode()
        self.bones: List[Bone] = []
        self.nodes = []
        self._walk(self.root, 0)
        self.bone_by_name = {b.name: b for b in self.bones}
        self.stacks = []
        animation_stack = self.fbx.FbxAnimStack
        criteria = self.fbx.FbxCriteria.ObjectType(animation_stack.ClassId)
        n_stacks = self.scene.GetSrcObjectCount(criteria)
        self.stack = self.scene.GetCurrentAnimationStack()
        if n_stacks == 1 and isinstance(self.stack, animation_stack):
            self.stacks.append(self.stack)
        else:
            for i in range(n_stacks):
                st = self.scene.GetSrcObject(criteria, i)
                if st:
                    self.stacks.append(st if isinstance(st, animation_stack) else self.fbx.cast(st, animation_stack))
        if self.stack is None and self.stacks:
            self.stack = self.stacks[0]
        self.fps_fraction = self._fps()
        self.fps = float(self.fps_fraction)
        self.meters_per_unit = self.scene.GetGlobalSettings().GetSystemUnit().GetScaleFactor() / 100.0
        self.start_frame, self.end_frame = self._range(self.stack)

    def stack_names(self):
        return [s.GetName() for s in self.stacks]

    def set_stack(self, stack):
        self.stack = stack
        self.scene.SetCurrentAnimationStack(stack)
        self.start_frame, self.end_frame = self._range(stack)

    def _walk(self, node, depth):
        self.nodes.append(node)
        attr = node.GetNodeAttribute()
        if attr is not None:
            try:
                kind = attr.GetAttributeType()
            except Exception:
                kind = None
            if kind == self.fbx.FbxNodeAttribute.EType.eSkeleton:
                name = node.GetName()
                parent = node.GetParent()
                while parent is not None and parent != self.root:
                    a = parent.GetNodeAttribute()
                    is_bone = False
                    if a is not None:
                        try:
                            is_bone = a.GetAttributeType() == self.fbx.FbxNodeAttribute.EType.eSkeleton
                        except Exception:
                            is_bone = False
                    if is_bone:
                        break
                    parent = parent.GetParent()
                pname = parent.GetName() if parent is not None and parent != self.root else None
                if pname is not None and pname not in [b.name for b in self.bones]:
                    pname = None
                self.bones.append(Bone(name=name, parent=pname, node=node, depth=depth))
        for i in range(node.GetChildCount()):
            self._walk(node.GetChild(i), depth + 1)

    def _fps(self) -> Fraction:
        gs = self.scene.GetGlobalSettings()
        mode = gs.GetTimeMode()
        if mode == self.fbx.FbxTime.EMode.eCustom:
            rate = self.fbx.FbxPropertyDouble1(gs.FindProperty("CustomFrameRate")).Get()
        else:
            rate = self.fbx.FbxTime.GetFrameRate(mode)
            if mode == self.fbx.FbxTime.EMode.eFrames30Drop and rate <= 0:
                rate = 30.0
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError(f"Invalid FBX frame rate {rate}: {self.path}")
        return Fraction(str(rate)).limit_denominator(1_000_000)

    def take(self, name: Optional[str] = None):
        """Resolve a stack by exact name, rejecting ambiguous names."""
        if name is None:
            return self.stack
        matches = [stack for stack in self.stacks if stack.GetName() == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one FBX take named {name!r}, found {len(matches)}: {self.path}")
        return matches[0]

    def take_ticks(self, stack=None) -> Tuple[int, int]:
        stack = self.stack if stack is None else stack
        if stack is None:
            return 0, 0
        span = stack.GetLocalTimeSpan()
        start, stop = span.GetStart().Get(), span.GetStop().Get()
        if stop < start:
            raise ValueError(f"Invalid time span for take {stack.GetName()!r}: {self.path}")
        return start, stop

    def _range(self, stack=None) -> Tuple[int, int]:
        start, stop = self.take_ticks(stack)
        return 0, last_sample_index(stop - start, self.fps_fraction)

    def time_mode(self):
        return self.scene.GetGlobalSettings().GetTimeMode()

    def time_at(self, frame: int, stack=None):
        start, stop = self.take_ticks(stack)
        if frame == self._range(stack)[1] and frame != 0:
            return time_from_ticks(stop)
        offset = round(frame * ticks_per_second() / self.fps_fraction)
        return time_from_ticks(start + offset)

    def sample_ticks(self, stack=None) -> List[int]:
        return [self.time_at(frame, stack).Get() for frame in range(self._range(stack)[1] + 1)]

    def axis_to_canonical(self) -> np.ndarray:
        """Get the SDK axis conversion without changing the imported scene."""
        sdk = self.fbx
        axis = self.scene.GetGlobalSettings().GetAxisSystem()
        canonical = sdk.FbxAxisSystem.MayaYUp
        if (axis.GetUpVector(), axis.GetFrontVector(), axis.GetCoorSystem()) == (
                canonical.GetUpVector(), canonical.GetFrontVector(), canonical.GetCoorSystem()):
            return np.eye(3)
        manager = sdk.FbxManager.Create()
        try:
            probe = sdk.FbxScene.Create(manager, "axis_conversion")
            probe.GetGlobalSettings().SetAxisSystem(axis)
            nodes = []
            for vector in np.eye(3):
                node = sdk.FbxNode.Create(probe, "axis")
                node.LclTranslation.Set(sdk.FbxDouble3(*vector))
                probe.GetRootNode().AddChild(node)
                nodes.append(node)
            canonical.ConvertScene(probe)
            return np.stack([t_from_fbx_matrix(node.EvaluateGlobalTransform()) for node in nodes], axis=1)
        finally:
            manager.Destroy()

    def close(self):
        if self.manager is not None:
            # Release Python wrappers before the SDK frees and reuses their addresses.
            self.stack = self.stacks = None
            self.bones = self.bone_by_name = self.nodes = None
            self.root = self.scene = self.ios = None
            self.manager.Destroy()
            self.manager = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    # -- rest ---------------------------------------------------------------
    def rest_world(self):
        old = self.scene.GetCurrentAnimationStack()
        self.scene.SetCurrentAnimationStack(None)
        out = {}
        for b in self.bones:
            m = b.node.EvaluateGlobalTransform()
            out[b.name] = (t_from_fbx_matrix(m), q_from_fbx_matrix(m))
        self.scene.SetCurrentAnimationStack(old)
        return out

    def canonical_rest_world(self):
        from umf.core import q_from_matrix, q_to_matrix
        basis = self.axis_to_canonical()
        return {name: (basis @ position * self.meters_per_unit,
                       q_from_matrix(basis @ q_to_matrix(rotation) @ basis.T))
                for name, (position, rotation) in self.rest_world().items()}

    def canonical_rest_skeleton(self):
        if len(self.bones) != len(self.bone_by_name):
            raise ValueError(f"Duplicate FBX bone names require an unambiguous rig: {self.path}")
        world = self.canonical_rest_world()
        return build_skeleton_from_global(list(world), {b.name: b.parent for b in self.bones},
                                         {n: p for n, (p, _) in world.items()}, {n: q for n, (_, q) in world.items()})

    def rest_global_matrices(self):
        old = self.scene.GetCurrentAnimationStack()
        self.scene.SetCurrentAnimationStack(None)
        out = {b.name: fbx_matrix_np(b.node.EvaluateGlobalTransform()) for b in self.bones}
        self.scene.SetCurrentAnimationStack(old)
        return out

    def skeleton(self):
        """Build umf Skeleton from the FBX bind/rest pose."""
        from umf.core import Joint, Skeleton
        rest = self.rest_world()
        order = self._topo_order()
        # world matrices once
        joints = []
        pos = {n: rest[n][0] for n in rest}
        qs = {n: rest[n][1] for n in rest}
        from umf.core import q_conj, q_mul, q_to_matrix, q_norm
        for name in order:
            b = self.bone_by_name[name]
            p = b.parent
            if p is None:
                rt = pos[name]
                rq = qs[name]
            else:
                rq = q_norm(q_mul(q_conj(qs[p]), qs[name]))
                rt = q_to_matrix(q_conj(qs[p])) @ (pos[name] - pos[p])
            joints.append(Joint(name=name, parent=p, rest_t=rt, rest_q=rq))
        return Skeleton(joints, "FBX", {"up_axis": "Y", "forward_axis": "Z",
                                        "handedness": "right", "unit": "m"})

    def _topo_order(self):
        names = [b.name for b in self.bones]
        out = []
        seen = set()

        def visit(n):
            if n in seen:
                return
            b = self.bone_by_name[n]
            if b.parent and b.parent in self.bone_by_name:
                visit(b.parent)
            seen.add(n)
            out.append(n)

        for n in names:
            visit(n)
        return out

    # -- animation ----------------------------------------------------------
    def sample_world(self, frames: List[int] = None, stack=None, *, names=None):
        old = self.scene.GetCurrentAnimationStack()
        stack = self.stack if stack is None else stack
        if frames is None:
            _, end = self._range(stack)
            frames = list(range(0, end + 1))
        bones = self.bone_by_name if names is None else {name:self.bone_by_name[name] for name in names}
        out = {name: {"p": [], "q": []} for name in bones}
        try:
            if stack is not None:
                self.scene.SetCurrentAnimationStack(stack)
            ev = self.scene.GetAnimationEvaluator()
            for frame in frames:
                time = self.time_at(frame, stack)
                for name, bone in bones.items():
                    matrix = ev.GetNodeGlobalTransform(bone.node, time)
                    out[name]["p"].append(t_from_fbx_matrix(matrix))
                    out[name]["q"].append(q_from_fbx_matrix(matrix))
        finally:
            self.scene.SetCurrentAnimationStack(old)
        return ({n: {key: np.asarray(values, dtype=float) for key, values in data.items()}
                 for n, data in out.items()}, frames)

    def sample_local_rotations(self, skeleton, frames: List[int] = None, stack=None):
        """Return source local rotations [T,S,4] in UMF semantics."""
        from umf.core import IDENTITY_Q, q_conj, q_mul, q_norm
        data, frames = self.sample_world(frames, stack=stack)
        names = skeleton.names
        T = len(frames)
        out = np.tile(IDENTITY_Q, (T, len(names), 1))
        for ti in range(T):
            for name in names:
                b = skeleton.by_name[name]
                world_q = data[name]["q"][ti]
                parent_q = data[b.parent]["q"][ti] if b.parent else IDENTITY_Q
                out[ti, skeleton.index[name]] = q_norm(
                    q_mul(q_conj(np.asarray(b.rest_q)), q_mul(q_conj(parent_q), world_q)))
        root = skeleton.joints[0] if skeleton.joints else None
        root_name = root.name if root else None
        if root_name:
            rest = self.rest_world()[root_name]
            root_t = data[root_name]["p"] - rest[0]
        else:
            root_t = np.zeros((T, 3))
        root_r = out[:, 0, :] if len(names) else np.tile(IDENTITY_Q, (T, 1))
        return out, root_t, root_r, frames


def build_skeleton_from_global(order, parents, pos, qs):
    from umf.core import Joint, Skeleton, q_conj, q_mul, q_norm, q_to_matrix
    joints = []
    for name in order:
        p = parents.get(name)
        if p is None:
            rt, rq = pos[name], qs[name]
        else:
            rq = q_norm(q_mul(q_conj(qs[p]), qs[name]))
            rt = q_to_matrix(q_conj(qs[p])) @ (pos[name] - pos[p])
        joints.append(Joint(name=name, parent=p, rest_t=rt, rest_q=rq))
    return Skeleton(joints, "FBX", {"up_axis": "Y", "forward_axis": "Z",
                                    "handedness": "right", "unit": "m"})
