"""Run FK, two-bone IK and weighted whole-body IK on one fixed-offset pose."""
from __future__ import annotations

import numpy as np

from fbxpipe.alignment import axes as anatomical_axes, two_bone_ik
from umf.core import q_to_matrix


def vector(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError("Expected a finite three-vector")
    return result


def unit(value):
    length = np.linalg.norm(value)
    if length < 1e-10:
        raise ValueError("Zero-length direction")
    return value / length


def rotation(rotvec):
    angle = np.linalg.norm(rotvec)
    if angle < 1e-14:
        return np.eye(3)
    return q_to_matrix(np.r_[rotvec * (np.sin(angle / 2) / angle), np.cos(angle / 2)])


class Pose:
    def __init__(self, rig, fk_deg=None, root_m=(0, 0, 0)):
        self.rig = rig
        self.parents = {n: j["parent"] for n, j in rig["joints"].items()}
        self.ancestors = {}
        self.rest = {}
        self.local = {}
        self.root_m = vector(root_m).copy()
        fk_deg = fk_deg or {}
        if set(fk_deg) - self.parents.keys():
            raise ValueError("Unknown FK joint")
        for name, joint in rig["joints"].items():
            parent = self.parents[name]
            self.ancestors[name] = (name, *(self.ancestors[parent] if parent else ()))
            world = np.eye(4)
            world[:3, :3] = joint["reference_axes"]
            world[:3, 3] = joint["reference_position_m"]
            self.rest[name] = world
            local = np.linalg.solve(self.rest[parent], world) if parent else world.copy()
            local[:3, :3] = local[:3, :3] @ rotation(np.radians(vector(fk_deg.get(name, (0, 0, 0)))))
            self.local[name] = local
        self.evaluate()

    def evaluate(self):
        self.world = {}
        for name, parent in self.parents.items():
            local = self.local[name]
            self.world[name] = self.world[parent] @ local if parent else local.copy()
            if not parent:
                self.world[name][:3, 3] += self.root_m

    def frame(self, name):
        if name in self.world:
            return self.world[name], self.ancestors[name]
        marker = self.rig["markers"][name]
        parent = marker["parent"]
        local = np.eye(4)
        local[:3, :3] = marker["local_axes"]
        local[:3, 3] = marker["local_position_m"]
        return self.world[parent] @ local, self.ancestors[parent]

    def seed_limb(self, name, goal_m, pole_m=None):
        chain = self.rig["chains"][name]
        if chain["operator"] != "two_bone":
            raise ValueError(f"{name} is not a two-bone chain")
        first, middle, end = chain["points"]
        mount = chain["reference_frame"]
        start = self.world[first][:3, 3]
        goal = vector(goal_m)
        if np.linalg.norm(goal - start) < 1e-9:
            direction = self.world[first][:3, 0]
            solve_goal = start + direction * 1e-9
        else:
            direction = unit(goal - start)
            solve_goal = goal
        control = next(c for c in self.rig["controls"].values()
                       if c.get("chain") == name and c["type"] == "pole_point")
        neutral = self.world[mount][:3, :3] @ self.rest[mount][:3, :3].T @ control["reference_direction_world"]
        options = [neutral] if pole_m is None else [vector(pole_m) - start, neutral]
        axes = self.world[mount][:3, :3]
        options.append(axes[:, np.argmin(np.abs(axes.T @ direction))])
        for index, candidate in enumerate(options):
            pole = candidate - direction * np.dot(candidate, direction)
            if np.linalg.norm(pole) > 1e-9:
                pole = unit(pole)
                break
        lengths = [np.linalg.norm(self.local[j][:3, 3]) for j in (middle, end)]
        elbow, wrist = two_bone_ik(start, solve_goal, lengths, pole)
        reference_chord = self.rest[end][:3, 3] - self.rest[first][:3, 3]
        reference_normal = unit(np.cross(reference_chord, control["reference_direction_world"]))
        normal = np.cross(direction, pole)
        for joint, child, segment in ((first, middle, elbow - start), (middle, end, wrist - elbow)):
            reference_segment = self.rest[child][:3, 3] - self.rest[joint][:3, 3]
            reference_axes = anatomical_axes(reference_segment, np.cross(reference_normal, reference_segment))
            target_axes = anatomical_axes(segment, np.cross(normal, segment))
            world_axes = target_axes @ reference_axes.T @ self.rest[joint][:3, :3]
            parent_axes = self.world[self.parents[joint]][:3, :3]
            self.local[joint][:3, :3] = parent_axes.T @ world_axes
            self.evaluate()
        solved_middle = self.world[middle][:3, 3]
        bend = solved_middle - start
        projected = bend - direction * np.dot(bend, direction)
        alignment = float(unit(projected) @ pole) if np.linalg.norm(projected) > 1e-7 else None
        return {"chain": name, "reach_residual_m": float(np.linalg.norm(self.world[end][:3, 3] - goal)),
                "pole_direction_world": pole.tolist(), "pole_fallback": index != 0,
                "pole_alignment_cosine": alignment,
                "middle_error_m": float(np.linalg.norm(solved_middle - elbow)), "segment_lengths_m": lengths}


def solve_tasks(pose, tasks, active, root_translation=False, iterations=40, damping=.05):
    """SO(3) updates with an analytic, weighted DLS Jacobian and backtracking."""
    if not tasks or len(set(active)) != len(active) or set(active) - pose.parents.keys():
        raise ValueError("Provide tasks and distinct, known active joints")
    active = list(active)
    count = 3 * len(active) + 3 * bool(root_translation)
    if not count or iterations < 0 or not np.isfinite(damping) or damping <= 0:
        raise ValueError("Invalid solver parameters")
    compiled = []
    for task in tasks:
        kind = task["kind"]
        if kind not in ("position", "direction", "relative_position"):
            raise ValueError(f"Unknown task kind {kind!r}")
        target = vector(task["target"])
        axis = None
        if kind == "direction":
            target = unit(target)
            axis = unit(vector(task["local_axis"]))
        weight = float(task.get("weight", 1))
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("A task requires a positive, finite weight")
        compiled.append((task, kind, target, axis, np.sqrt(weight)))

    def point_jacobian(point, owners, angular):
        jac = np.empty_like(angular)
        jac[:] = 0
        for i, joint in enumerate(active):
            if joint in owners:
                block = slice(3*i, 3*i+3)
                pivot = pose.world[joint][:3, 3]
                jac[:, block] = np.cross(angular[:, block].T, point - pivot).T
        if root_translation:
            jac[:, -3:] = np.eye(3)
        return jac

    def measure(jacobian=False):
        axes = {}
        for name in {task[key] for task, *_ in compiled for key in ("point", "from", "frame") if key in task}:
            frame, owners = pose.frame(name)
            angular = np.zeros((3, count))
            if jacobian:
                for i, joint in enumerate(active):
                    if joint in owners:
                        angular[:, 3*i:3*i+3] = pose.world[joint][:3, :3]
            axes[name] = frame, owners, angular
        values, residuals, blocks = [], [], []
        for task, kind, target, axis, weight in compiled:
            matrix, owners, angular = axes[task["point"]]
            if kind == "direction":
                value = matrix[:3, :3] @ axis
                if jacobian:
                    jac = np.cross(angular.T, value).T
            else:
                value = matrix[:3, 3]
                if jacobian:
                    jac = point_jacobian(value, owners, angular)
                if kind == "relative_position":
                    origin, origin_owners, origin_angular = axes[task["from"]]
                    if jacobian:
                        jac -= point_jacobian(origin[:3, 3], origin_owners, origin_angular)
                    value = value - origin[:3, 3]
            if "frame" in task:
                frame, frame_owners, frame_angular = axes[task["frame"]]
                if kind == "position":
                    if jacobian:
                        jac -= point_jacobian(frame[:3, 3], frame_owners, frame_angular)
                    value = value - frame[:3, 3]
                if jacobian:
                    jac = frame[:3, :3].T @ (jac - np.cross(frame_angular.T, value).T)
                value = frame[:3, :3].T @ value
            values.append(value)
            residuals.append(weight * (target - value))
            if jacobian:
                blocks.append(weight * jac)
        return values, np.concatenate(residuals), np.concatenate(blocks) if jacobian else None

    _, residual, jac = measure(True)
    initial = float(residual @ residual)
    cost = initial
    used = 0
    for _ in range(iterations):
        if cost < 1e-14:
            break
        normal = jac @ jac.T + damping**2 * np.eye(len(residual))
        step = jac.T @ np.linalg.solve(normal, residual)
        step *= min(1, .24 / max(np.max(np.abs(step)), 1e-12))
        roots = pose.root_m.copy()
        rotations = [pose.local[n][:3, :3].copy() for n in active]
        accepted = False
        for fraction in (1, .5, .25, .125):
            for i, (name, old) in enumerate(zip(active, rotations)):
                pose.local[name][:3, :3] = old @ rotation(fraction * step[3*i:3*i+3])
            if root_translation:
                pose.root_m = roots + fraction * step[-3:]
            pose.evaluate()
            _, proposed, _ = measure()
            result = float(proposed @ proposed)
            if result < cost - 1e-15:
                cost = result
                used += 1
                accepted = True
                break
        if not accepted:
            for name, old in zip(active, rotations):
                pose.local[name][:3, :3] = old
            pose.root_m = roots
            pose.evaluate()
            break
        _, residual, jac = measure(True)

    values, _, _ = measure()
    reports = []
    for (task, kind, target, _, _), value in zip(compiled, values):
        delta = float(np.linalg.norm(target - value))
        if kind == "direction":
            delta = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(value, target)), value @ target)))
        reports.append({"task": task.get("name", task["point"]), "kind": kind,
                        "error_deg" if kind == "direction" else "error_m": delta,
                        "achieved": value.tolist(), "target": target.tolist()})
    return {"initial_cost": initial, "final_cost": cost, "accepted_steps": used, "tasks": reports}
