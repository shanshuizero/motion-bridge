"""Sample skeletal glTF 2.0 animations without a DCC."""
from base64 import b64decode
from fractions import Fraction
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np

from fbxpipe.readers import from_world
from umf.core import IDENTITY_Q, q_slerp, q_to_matrix


def _buffers(asset, path):
    for buffer in asset.buffers:
        uri = buffer.uri
        if uri is None:
            yield asset.binary_blob()
        elif uri.startswith("data:") and ";base64," in uri:
            yield b64decode(uri.split(",", 1)[1], validate=True)
        else:
            location = urlsplit(uri)
            if location.scheme or location.netloc:
                raise ValueError(f"Unsupported glTF buffer URI: {uri}")
            yield (path.parent / unquote(location.path)).read_bytes()


def _accessor(asset, buffers, index):
    accessor = asset.accessors[index]
    dtypes = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[accessor.type]
    dtype = np.dtype(dtypes[accessor.componentType])

    def read(view_index, offset, count, size, item):
        view = asset.bufferViews[view_index]
        start = (view.byteOffset or 0) + (offset or 0)
        packed = size * item.itemsize
        stride = view.byteStride or packed
        end = start + max(0, count - 1) * stride + packed
        if count < 1 or stride < packed or (offset or 0) < 0 or end > (view.byteOffset or 0) + view.byteLength:
            raise ValueError(f"Accessor {index} exceeds its glTF buffer view")
        return np.ndarray((count, size), dtype=item, buffer=buffers[view.buffer], offset=start,
                          strides=(stride, item.itemsize)).copy()

    result = (np.zeros((accessor.count, width), dtype=dtype) if accessor.bufferView is None else
              read(accessor.bufferView, accessor.byteOffset, accessor.count, width, dtype))
    sparse = accessor.sparse
    if sparse is not None:
        indices = sparse.indices
        values = sparse.values
        i = read(indices.bufferView, indices.byteOffset, sparse.count, 1,
                 np.dtype(dtypes[indices.componentType])).ravel()
        if np.any(i < 0) or np.any(i >= accessor.count) or np.any(np.diff(i.astype(np.int64)) <= 0):
            raise ValueError(f"Invalid indices in sparse accessor {index}")
        result[i] = read(values.bufferView, values.byteOffset, sparse.count, width, dtype)
    return result.astype(np.float64)


def _sample(times, values, wanted, interpolation, is_rotation):
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid glTF sampler times")
    if interpolation not in {"STEP", "LINEAR", "CUBICSPLINE"}:
        raise ValueError(f"Unsupported glTF interpolation {interpolation!r}")
    if interpolation == "CUBICSPLINE":
        values = values.reshape(len(times), 3, -1)
        keys = values[:, 1]
    else:
        keys = values
        if len(keys) != len(times):
            raise ValueError("glTF channel value count does not match key count")
    t = np.clip(wanted, times[0], times[-1])
    lo = np.searchsorted(times, t, side="right") - 1
    hi = np.minimum(lo + 1, len(times) - 1)
    dt = times[hi] - times[lo]
    f = np.divide(t - times[lo], dt, out=np.zeros_like(t), where=dt > 0)
    u = f[:, None]
    if interpolation == "STEP":
        result = keys[lo]
    elif interpolation == "CUBICSPLINE":
        result = ((2*u**3 - 3*u**2 + 1) * keys[lo] + (-2*u**3 + 3*u**2) * keys[hi]
                  + (u**3 - 2*u**2 + u) * dt[:, None] * values[lo, 2]
                  + (u**3 - u**2) * dt[:, None] * values[hi, 0])
    elif is_rotation:
        result = np.array([q_slerp(keys[i], keys[j], float(k)) for i, j, k in zip(lo, hi, f)])
    else:
        result = keys[lo] * (1 - u) + keys[hi] * u
    if not np.isfinite(result).all():
        raise ValueError("Non-finite glTF animation values")
    if is_rotation:
        norms = np.linalg.norm(result, axis=1)
        if np.any(norms < 1e-12):
            raise ValueError("Zero quaternion in glTF rotation channel")
        result = result / norms[:, None]
    return result


def read_gltf(path, take=None, skeleton=None, fps=30):
    try:
        from pygltflib import GLTF2
    except ImportError as exc:
        raise RuntimeError("GLB/glTF input requires pygltflib==1.16.5") from exc
    path = Path(path)
    asset = GLTF2().load(str(path))
    buffers = list(_buffers(asset, path))
    vrm = (asset.extensions or {}).get("VRMC_vrm", {})
    tags = vrm.get("humanoid", {}).get("humanBones", {})
    skins = asset.skins or []
    if skeleton is not None:
        matches = [skin for i, skin in enumerate(skins) if str(i) == skeleton or skin.name == skeleton]
        if len(matches) != 1:
            raise ValueError(f"Expected one glTF skin named {skeleton!r}")
        skins = matches
    joint_sets = {frozenset(skin.joints) for skin in skins}
    if len(joint_sets) > 1:
        raise ValueError("Multiple glTF skeletons require --skeleton (skin name or index)")
    if skins:
        for skin in skins:
            if skin.inverseBindMatrices is not None:
                inverse_bind = _accessor(asset, buffers, skin.inverseBindMatrices)
                if inverse_bind.shape != (len(skin.joints), 16) or not np.isfinite(inverse_bind).all():
                    raise ValueError("Invalid glTF inverse bind matrices")
        selected = sorted(next(iter(joint_sets)))
    elif tags:
        selected = sorted({value["node"] for value in tags.values()})
    else:
        raise ValueError("GLB/glTF has no skeletal skin or VRM humanoid nodes")
    if not selected:
        raise ValueError("GLB/glTF skeletal skin has no joints")
    nodes = asset.nodes
    named = {i: node.name or f"node_{i}" for i, node in enumerate(nodes)}
    for i in selected:
        if sum(named[i] == named[j] for j in selected) > 1:
            named[i] = f"{named[i]}@{i}"
    parent = {}
    for i, node in enumerate(nodes):
        for j in node.children or []:
            if j in parent:
                raise ValueError(f"Multiple parents for glTF node {j}")
            parent[j] = i

    def ancestors(i):
        chain = [i]
        while chain[-1] in parent:
            p = parent[chain[-1]]
            if p in chain:
                raise ValueError(f"Cycle in glTF node hierarchy at {p}")
            chain.append(p)
        return chain

    chains = {i: ancestors(i) for i in selected}
    relevant = sorted({j for chain in chains.values() for j in chain}, key=lambda i: len(ancestors(i)))
    selected = [i for i in relevant if i in chains]
    parents = {named[i]: next((named[j] for j in chains[i][1:] if j in chains), None) for i in selected}
    names = [named[i] for i in selected]
    semantics = {slot: named[value["node"]] for slot, value in tags.items() if value["node"] in selected}
    animations = [(a.name or f"animation_{i}", a) for i, a in enumerate(asset.animations or [])]
    if take is not None:
        animations = [(n, a) for n, a in animations if n == take]
    if not animations or len(set(n for n, _ in animations)) != len(animations):
        raise ValueError(f"Missing or ambiguous glTF animation: {take!r}")

    def pose_set(time, channels):
        result = {}
        for i in relevant:
            node = nodes[i]
            local = np.tile(np.eye(4), (len(time), 1, 1))
            if node.matrix is not None:
                local[:] = np.array(node.matrix).reshape(4, 4).T
            else:
                translation, rotation, scale = [channels.get((i, key), np.tile(default, (len(time), 1)))
                    for key, default in (("translation", node.translation or [0, 0, 0]),
                                         ("rotation", node.rotation or IDENTITY_Q),
                                         ("scale", node.scale or [1, 1, 1]))]
                local[:, :3, 3] = translation
                local[:, :3, :3] = np.array([q_to_matrix(q) for q in rotation]) * scale[:, None, :]
            result[i] = result[parent[i]] @ local if i in parent else local
        return np.stack([result[i] for i in selected], axis=1)

    rest = pose_set([0.0], {})[0]
    for name, animation in animations:
        channels = {}
        for channel in animation.channels:
            i, key = channel.target.node, channel.target.path
            if i not in relevant or key not in ("translation", "rotation", "scale"):
                continue
            sampler = animation.samplers[channel.sampler]
            if (i, key) in channels or nodes[i].matrix is not None:
                raise ValueError(f"Conflicting glTF animation channel: {name}/{i}/{key}")
            channels[i, key] = (_accessor(asset, buffers, sampler.input).ravel(),
                                 _accessor(asset, buffers, sampler.output), sampler.interpolation or "LINEAR")
        if not channels:
            raise ValueError(f"No skeletal TRS animation in glTF take {name!r}")
        start = min(t[0] for t, _, _ in channels.values())
        stop = max(t[-1] for t, _, _ in channels.values())
        precision = float(np.spacing(np.float32(max(1.0, abs(start), abs(stop)))))
        time = start + np.arange(int(np.floor((stop - start + precision) * fps)) + 1) / fps
        if stop - time[-1] > precision:
            time = np.r_[time, stop]
        else:
            time[-1] = stop
        samples = {key: _sample(t, v, time, interp, key[1] == "rotation")
                   for key, (t, v, interp) in channels.items()}
        yield from_world(name, names, parents, rest, pose_set(time, samples), time, Fraction(fps), semantics)
