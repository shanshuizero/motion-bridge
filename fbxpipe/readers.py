"""Decode source clips into meter-scale Y-up poses before semantic mapping."""
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from fbxpipe.core import FbxFile, build_skeleton_from_global, ticks_per_second
from umf.bvh import parse_bvh
from umf.core import IDENTITY_Q, q_from_euler_channels, q_from_matrix, q_to_matrix


@dataclass
class SourceClip:
    name: str
    skeleton: object
    time: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray
    fps: Fraction
    semantics: dict = field(default_factory=dict)
    valid_mask: np.ndarray | None = None


def from_world(name, names, parents, rest, poses, time, fps, semantics=None):
    if len(set(names)) != len(names):
        raise ValueError("Duplicate source node names require a disambiguated skeleton")
    def rotations(matrices):
        axes = matrices[..., :3, :3]
        product = axes.swapaxes(-1, -2) @ axes
        distorted = np.max(np.abs(product - np.eye(3)), axis=(-2, -1)) > 1e-6
        if distorted.any():
            axes = axes.copy()
            u, _, v = np.linalg.svd(axes[distorted])
            u[:, :, -1] *= np.sign(np.linalg.det(u @ v))[:, None]
            axes[distorted] = u @ v
        return axes

    rest_q = dict(zip(names, map(q_from_matrix, rotations(rest))))
    rest_p = {n: rest[i, :3, 3] for i, n in enumerate(names)}
    skeleton = build_skeleton_from_global(names, parents, rest_p, rest_q)
    samples = np.array([[q_from_matrix(m) for m in frame] for frame in rotations(poses)])
    return SourceClip(name, skeleton, np.asarray(time), poses[:, :, :3, 3], samples, fps, semantics or {})


def read_fbx(path, take=None, reference_frame=None, skeleton_root=None):
    with FbxFile(path) as source:
        if not source.stacks:
            raise ValueError(f"No animation takes in {path}")
        if len(source.bone_by_name) != len(source.bones):
            raise ValueError(f"Duplicate FBX bone names in {path}")
        names = [b.name for b in source.bones]
        parents = {b.name: b.parent for b in source.bones}
        roots = [n for n in names if parents[n] is None]
        if skeleton_root is not None:
            if skeleton_root not in roots:
                raise ValueError(f"FBX skeleton root must be one of {roots}")
            selection = {skeleton_root}
            for name in names:
                if parents[name] in selection:
                    selection.add(name)
            names = [n for n in names if n in selection]
        elif len(roots) != 1:
            raise ValueError(f"Expected one FBX skeleton root or --skeleton: {roots}")
        basis = source.axis_to_canonical()
        scale = source.meters_per_unit
        raw = source.rest_world()
        rest = build_skeleton_from_global(names, parents,
            {n: scale * basis @ raw[n][0] for n in names},
            {n: q_from_matrix(basis @ q_to_matrix(raw[n][1]) @ basis.T) for n in names})
        stacks = [source.take(take)] if take is not None else source.stacks
        if len({s.GetName() for s in stacks}) != len(stacks):
            raise ValueError(f"Duplicate source take names in {path}")
        for stack in stacks:
            data, frames = source.sample_world(stack=stack)
            time = np.array(source.sample_ticks(stack), dtype=np.float64) / ticks_per_second()
            positions = np.stack([data[n]["p"] for n in names], axis=1) @ basis.T * scale
            if np.array_equal(basis, np.eye(3)):
                rotations = np.stack([data[n]["q"] for n in names], axis=1)
            else:
                rotations = np.stack([np.array([q_from_matrix(basis @ q_to_matrix(q) @ basis.T)
                                                 for q in data[n]["q"]]) for n in names], axis=1)
            pose = rest
            if reference_frame is not None:
                if reference_frame < 0 or reference_frame >= len(time) or len(time) < 2:
                    raise ValueError("Reference frame index must select one sample in a multi-frame take")
                pose = build_skeleton_from_global(names, parents,
                    dict(zip(names, positions[reference_frame])), dict(zip(names, rotations[reference_frame])))
                keep = np.arange(len(time)) != reference_frame
                time, positions, rotations = time[keep], positions[keep], rotations[keep]
            yield SourceClip(stack.GetName(), pose, time, positions, rotations, source.fps_fraction)


def read_bvh(path, unit_scale, z_up=False):
    if not np.isfinite(unit_scale) or unit_scale <= 0.0:
        raise ValueError("BVH unit scale must be positive")
    data = parse_bvh(path, include_end_sites=True)
    joints = data["joints"]
    names = [j.name for j in joints]
    parents = {j.name: j.parent for j in joints}
    order = {name: i for i, name in enumerate(names)}
    rest = np.tile(np.eye(4), (len(names), 1, 1))
    poses = np.tile(np.eye(4), (data["n_frames"], len(names), 1, 1))
    col = 0
    for i, j in enumerate(joints):
        rest[i, :3, 3] = j.offset * unit_scale
        poses[:, i, :3, 3] = rest[i, :3, 3]
        axes, rotation_columns = [], []
        for channel in j.channels:
            axis = "XYZ".index(channel[0].upper())
            if channel.lower().endswith("position"):
                poses[:, i, axis, 3] += data["frames"][:, col] * unit_scale
            elif channel.lower().endswith("rotation"):
                axes.append("XYZ"[axis])
                rotation_columns.append(col)
            else:
                raise ValueError(f"Unsupported BVH channel {channel!r}")
            col += 1
        if axes:
            for frame, values in enumerate(np.radians(data["frames"][:, rotation_columns])):
                poses[frame, i, :3, :3] = q_to_matrix(q_from_euler_channels(axes, values))
        if j.parent is not None:
            parent = order[j.parent]
            rest[i] = rest[parent] @ rest[i]
            poses[:, i] = poses[:, parent] @ poses[:, i]
    if z_up:
        transform = np.eye(4)
        transform[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        rest = transform @ rest @ transform.T
        poses = transform @ poses @ transform.T
    step = data["frame_time"]
    return from_world(Path(path).stem, names, parents, rest, poses, np.arange(len(poses)) * step,
                      Fraction(1 / step).limit_denominator(100_000))
