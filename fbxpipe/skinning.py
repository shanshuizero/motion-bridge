"""Verify FBX skin data and reconcile the MetaHuman bind-pose records."""
from hashlib import sha256

import numpy as np

from .core import fbx, fbx_matrix_np


def skinned_meshes(file):
    skin_type = fbx().FbxDeformer.EDeformerType.eSkin
    for node in file.nodes:
        mesh = node.GetMesh()
        if mesh is not None and (count := mesh.GetDeformerCount(skin_type)):
            yield node, mesh, [mesh.GetDeformer(i, skin_type) for i in range(count)]


def is_metahuman_skin(file):
    return {"root", "pelvis", "spine_05", "FACIAL_C_FacialRoot"} <= file.bone_by_name.keys() and next(
        skinned_meshes(file), None) is not None


def reconcile_bind_poses(file, *, repair=False):
    """Use the cluster bind matrices for shared links, with evaluated rest for ancestors."""
    sdk = fbx()
    authoritative = {}
    mesh_count = cluster_count = bind_count = conflict_count = 0
    max_error = max_translation = 0.0

    def register(node, matrix):
        key = node.GetUniqueID()
        value = fbx_matrix_np(matrix)
        if not np.isfinite(value).all():
            raise ValueError(f"Invalid skin bind matrix for {node.GetName()!r}")
        if key in authoritative and np.max(np.abs(fbx_matrix_np(authoritative[key]) - value)) > 1e-5:
            raise ValueError(f"Inconsistent Skin Cluster binds for {node.GetName()!r}")
        authoritative[key] = sdk.FbxMatrix(matrix)

    for node, _, skins in skinned_meshes(file):
        mesh_count += 1
        for skin in skins:
            for i in range(skin.GetClusterCount()):
                cluster = skin.GetCluster(i)
                link = cluster.GetLink()
                if link is None:
                    raise ValueError(f"Skin Cluster has no link on {node.GetName()!r}")
                mesh_bind, link_bind = sdk.FbxAMatrix(), sdk.FbxAMatrix()
                cluster.GetTransformMatrix(mesh_bind)
                cluster.GetTransformLinkMatrix(link_bind)
                register(node, mesh_bind)
                register(link, link_bind)
                cluster_count += 1

    for i in range(file.scene.GetPoseCount()):
        pose = file.scene.GetPose(i)
        if not pose.IsBindPose():
            continue
        bind_count += 1
        entries = []
        changed = False
        for j in range(pose.GetCount()):
            node = pose.GetNode(j)
            key = node.GetUniqueID()
            if key not in authoritative:
                authoritative[key] = sdk.FbxMatrix(node.EvaluateGlobalTransform())
            desired = authoritative[key]
            delta = fbx_matrix_np(pose.GetMatrix(j)) - fbx_matrix_np(desired)
            difference = float(np.max(np.abs(delta)))
            max_error = max(max_error, difference)
            max_translation = max(max_translation, float(np.linalg.norm(delta[:3, 3])) * file.meters_per_unit)
            if difference > 1e-5 or pose.IsLocalMatrix(j):
                changed = True
                conflict_count += 1
            entries.append((node, desired))
        if repair and changed:
            for j in range(pose.GetCount() - 1, -1, -1):
                pose.Remove(j)
            for node, matrix in entries:
                if pose.Add(node, matrix, False, True) < 0:
                    raise RuntimeError(f"Cannot update bind pose {pose.GetName()!r} for {node.GetName()!r}")
    return {"skinned_meshes": mesh_count, "skin_clusters": cluster_count, "bind_poses": bind_count,
            "conflicting_entries": conflict_count, "max_matrix_delta": max_error,
            "max_position_delta_m": max_translation}


def skin_snapshot(file):
    """Record topology, weights, links and cluster bind matrices for SDK round trips."""
    def path(node):
        parts = []
        while node is not None and node != file.root:
            parts.append(node.GetName())
            node = node.GetParent()
        return "/".join(reversed(parts))

    def digest(values):
        return sha256(values.tobytes()).hexdigest()

    result = {}
    sdk = fbx()
    for node, mesh, skins in skinned_meshes(file):
        mesh_path = path(node)
        points = np.array([tuple(mesh.GetControlPointAt(i))[:3] for i in range(mesh.GetControlPointsCount())], dtype="<f8")
        polygons = np.array([mesh.GetPolygonVertex(i, j) for i in range(mesh.GetPolygonCount())
                             for j in range(mesh.GetPolygonSize(i))], dtype="<i4")
        sizes = np.array([mesh.GetPolygonSize(i) for i in range(mesh.GetPolygonCount())], dtype="<i4")
        clusters = []
        for skin in skins:
            for i in range(skin.GetClusterCount()):
                cluster = skin.GetCluster(i)
                mesh_bind, link_bind = sdk.FbxAMatrix(), sdk.FbxAMatrix()
                cluster.GetTransformMatrix(mesh_bind)
                cluster.GetTransformLinkMatrix(link_bind)
                clusters.append((skin.GetSkinningType().name, cluster.GetLinkMode().name, path(cluster.GetLink()),
                                 digest(np.asarray(cluster.GetControlPointIndices(), dtype="<i4")),
                                 digest(np.asarray(cluster.GetControlPointWeights(), dtype="<f8")),
                                 fbx_matrix_np(mesh_bind), fbx_matrix_np(link_bind)))
        if mesh_path in result:
            raise ValueError(f"Ambiguous skinned mesh path: {mesh_path!r}")
        result[mesh_path] = (digest(points), digest(sizes), digest(polygons), clusters)
    return result


def compare_skin(source, result):
    if source.keys() != result.keys():
        raise RuntimeError("Skin round trip changed the skinned mesh paths")
    error = 0.0
    for name, before in source.items():
        after = result[name]
        if before[:3] != after[:3] or len(before[3]) != len(after[3]):
            raise RuntimeError(f"Skin round trip changed topology or cluster count: {name}")
        for a, b in zip(before[3], after[3]):
            if a[:5] != b[:5]:
                raise RuntimeError(f"Skin round trip changed links or weights: {name}/{a[2]}")
            error = max(error, *(float(np.max(np.abs(x - y))) for x, y in zip(a[5:], b[5:])))
    if error > 1e-8:
        raise RuntimeError(f"Skin round trip changed cluster bind matrices: {error:.6g}")
    return {"skinned_meshes": len(source), "skin_clusters": sum(len(item[3]) for item in source.values()),
            "max_cluster_bind_matrix_delta": error}
