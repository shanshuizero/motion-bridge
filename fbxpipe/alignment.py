"""Build a shared anatomical T-pose frame from evaluated FBX/BVH/glTF joints."""
import re

import numpy as np

from umf.core import q_from_matrix, q_from_to, q_to_matrix
from umf.cranial import cranial_landmarks


RECIPE = "cst-maya-anatomical-ik-v5"
CHAINS = {f"{limb}_{side}": tuple(f"{name}_{side}" for name in names)
          for side in "LR" for limb, names in (("arm", ("UpperArm", "LowerArm", "Hand")),
                                               ("leg", ("Thigh", "Calf", "Foot")))}


def is_authored_male170(names):
    """Recognize the reduced, authored MetaHuman base rig and its file copies."""
    names = set(names)
    return {"root", "pelvis", "spine_04", "head_end", "top_l", "top_r", "heel_l", "heel_r"} <= names and "spine_05" not in names


def axes(primary, pole):
    x = np.asarray(primary, dtype=float)
    x = x / np.linalg.norm(x)
    z = np.cross(x, pole)
    z /= np.linalg.norm(z)
    return np.column_stack((x, np.cross(z, x), z))


def canonical_axes(chain):
    if chain.startswith("arm"):
        return axes((1 if chain.endswith("L") else -1, 0, 0), (0, 0, -1))
    return axes((0, -1, 0), (0, 0, 1))


def two_bone_ik(start, goal, lengths, pole, *, straight=False):
    """Solve middle and end positions with a unit pole perpendicular to the target chord."""
    chord = goal-start
    raw = np.linalg.norm(chord, axis=-1)
    direction = chord / np.maximum(raw[..., None], 1e-12)
    first, second = np.moveaxis(np.asarray(lengths, dtype=float), -1, 0)
    span = np.clip(raw, np.abs(first-second), first+second)
    along = (first**2 - second**2 + span**2) / (2. * np.maximum(span, 1e-8))
    bend = np.sqrt(np.maximum(first**2 - along**2, 0.))
    bend = np.where(straight, 0., bend)
    return start + along[..., None]*direction + bend[..., None]*pole, start + span[..., None]*direction


def body_basis(skeleton, slots, positions):
    """Character heading from labelled left/right joints, projected onto the Y-up ground."""
    for part in ("Thigh", "UpperArm"):
        left, right = (slots.get(f"{part}_{side}") for side in "LR")
        if left and right:
            across = positions[skeleton.index[left]] - positions[skeleton.index[right]]
            across[1] = 0.0
            if np.linalg.norm(across) > 1e-6:
                return axes(across, (0, 1, 0))
    return np.eye(3)


def limb_frames(skeleton, slots, positions, basis):
    """Record the anatomy basis in world coordinates at the native reference pose."""
    result = {}
    for label, chain in CHAINS.items():
        if any(slot not in slots for slot in chain):
            continue
        ref = basis @ canonical_axes(label)
        for parent, child in zip(chain, chain[1:]):
            p, c = [skeleton.index[slots[n]] for n in (parent, child)]
            direction = positions[c] - positions[p]
            if np.linalg.norm(direction) > 1e-8:
                result[parent] = q_to_matrix(q_from_to(ref[:, 0], direction)) @ ref
        tip = chain[-1]
        if chain[1] in result:
            result[tip] = result[chain[1]] if label.startswith("arm") else basis @ axes((0, 0, 1), (0, 1, 0))
    return result


def aligned_tpose(skeleton, slots):
    """Return the strict pose in native joint axes for the skinned FBX take."""
    world, _, _ = strict_tpose(skeleton, slots)
    return world, world[:, :3, 3]


def anatomical_tip(skeleton, name):
    return next((child for child in skeleton.children(name)
                 if re.search(r"(?:nub|end(?:site)?|tip)(?:_[lr])?$", child, re.IGNORECASE)), None)


def align_toes(skeleton, slots, rest, basis, forefeet, marks, original, desired, evidence):
    """Straighten every physical toe ray while retaining the authored forefoot width."""
    foot_frame = axes((0., 0., 1.), (0., 1., 0.))
    up = np.array([0., 1., 0.])
    stats = {}
    for side, foot, end, _ in forefeet:
        f, anchor = slots[foot], slots[end]
        terminal = slots.get(f"Toe_{side}", anchor)
        path = skeleton.chain(terminal)
        main = path[path.index(anchor):] if anchor in path else [anchor]
        while True:
            tips = [name for name in skeleton.children(main[-1]) if "toe" in name.lower()]
            if len(tips) != 1:
                break
            main.append(tips[0])
        rays = {}
        for i in skeleton._order:
            node = skeleton.joints[i]
            parent = node.parent
            if parent not in (f, anchor) and parent not in rays:
                continue
            if node.name not in main and "toe" not in node.name.lower():
                continue
            key = re.sub(r"\b[lr]\b|_[lr]$", "", node.name.lower())
            rays[node.name] = {"parent": parent, "key": key,
                "length": float(np.linalg.norm(rest[i]-rest[skeleton.index[parent]])),
                "offset": (desired[f] @ original[f].T) @ (rest[i]-rest[skeleton.index[anchor]])}
        stats[side] = (f, anchor, main, rays)

    mirror = np.array([-1., 1., 1.])
    for side, (foot, anchor, main, rays) in stats.items():
        other = stats.get("R" if side == "L" else "L")
        paired = {v["key"]: v for v in other[3].values()} if other else {}
        segments, root_offsets = [], {}
        ball = slots.get(f"Ball_{side}") == anchor
        roots = {name: (row["parent"], rest[skeleton.index[name]]-rest[skeleton.index[row["parent"]]])
                 for name,row in rays.items() if row["parent"] in (foot, anchor) and
                 (name != anchor or not ball) and (row["parent"] != anchor or ball)}
        reference_axis = np.array([1., 0., 0.])
        axis_source = "native_world_x"
        if len(roots) > 1:
            samples = np.stack([delta for _,delta in roots.values()])
            foot_side = -original[foot][:, 2]
            if foot_side @ basis[:, 0] < 0:
                foot_side = -foot_side
            axis = max((basis[:, 0], foot_side), key=lambda v: np.ptp(samples@v))
            spread = np.ptp(samples@axis)
            if spread > 1e-6 and np.ptp(samples[:, 0]) < .5*spread:
                reference_axis = axis
                axis_source = "anatomical_transverse"
        for name, row in rays.items():
            parent = row["parent"]
            opposite = paired.get(row["key"])
            segment_length = (row["length"] + (opposite or row)["length"])*.5
            if name != anchor:
                if name not in roots:
                    marks[name] = marks[parent] + segment_length*foot_frame[:, 0]
                    segments.append([parent, name])
                else:
                    offset = (row["offset"] + (opposite["offset"]*mirror if opposite else row["offset"]))*.5
                    offset[1] = 0.
                    marks[name] = marks[anchor] + offset
                    marks[name][2] = max(marks[name][2], marks[foot][2])
            if name in roots:
                reference, delta = roots[name]
                signed_x = float(delta@reference_axis)
                marks[name][0] = marks[reference][0] + signed_x
                root_offsets[name] = (reference, signed_x, float(delta[0]))
            children = [n for n in skeleton.children(name) if n in rays]
            child = next((n for n in children if n in main), children[0] if children else None)
            edge = rest[skeleton.index[child]]-rest[skeleton.index[name]] if child else np.zeros(3)
            if np.linalg.norm(edge) > 1e-9:
                dorsal = up if np.linalg.norm(np.cross(edge, up)) > 1e-9 else foot_frame[:, 0]
                original[name] = axes(edge, dorsal)
            else:
                original[name] = original.get(parent, original[foot])
            desired[name] = foot_frame
        if anchor not in rays:
            child = next((n for n in main[1:] if n in rays), None)
            edge = rest[skeleton.index[child]]-rest[skeleton.index[anchor]] if child else np.zeros(3)
            dorsal = up if np.linalg.norm(np.cross(edge, up)) > 1e-9 else foot_frame[:, 0]
            original[anchor] = axes(edge, dorsal) if np.linalg.norm(edge) > 1e-9 else original[foot]
            desired[anchor] = foot_frame
        evidence["toe_rays"][side] = {"segments": segments, "main_path": [foot, *main],
                                       "axis_path": [foot, anchor] if ball else [foot],
                                       "root_offsets": root_offsets, "root_axis_source": axis_source, "nodes": list(rays)}


def align_fingers(skeleton, slots, rest, hand, side, marks, original, desired, evidence):
    """Place anatomical finger paths in their bend planes and aim each joint down its segment."""
    wrist = slots[hand]
    wrist_pos = rest[skeleton.index[wrist]]
    transport = desired[wrist] @ original[wrist].T
    hand_data = {}
    for part in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        mapped = [slots[f"{part}{i}_{side}"] for i in range(1, 4) if f"{part}{i}_{side}" in slots]
        if not mapped:
            continue
        path = skeleton.chain(mapped[-1])
        if wrist not in path or any(node not in path for node in mapped):
            continue
        path = path[path.index(wrist)+1:]
        tip = anatomical_tip(skeleton, path[-1])
        if tip:
            path.append(tip)
        raw = rest[[skeleton.index[n] for n in path]]
        points = (raw-wrist_pos) @ transport.T + marks[wrist]
        first = path.index(mapped[0])
        normal = np.array([0., 0., 1.])
        plane_nodes = path[first:]
        before_angles = []
        previous_raw = previous_fit = None
        if part == "Thumb":
            with_wrist = len(plane_nodes) == 3
            plane_nodes = [wrist, *plane_nodes] if with_wrist else plane_nodes
            measured = np.vstack((marks[wrist], points[first:])) if with_wrist else points[first:]
            _, _, frame = np.linalg.svd(measured-measured[0], full_matrices=True)
            normal = frame[-1]
            vectors = np.diff(measured, axis=0)
            before_angles = [float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)), a@b)))
                             for a,b in zip(vectors, vectors[1:])]
            if with_wrist:
                radial = points[first]-marks[wrist]
                corrected = radial-(radial@normal)*normal
                if np.linalg.norm(corrected) > 1e-9:
                    points[first] = marks[wrist]+corrected*(np.linalg.norm(radial)/np.linalg.norm(corrected))
                    previous_raw, previous_fit = radial, points[first]-marks[wrist]
        else:
            points[:first+1, 1] = marks[wrist][1]
        for i in range(first, len(path)-1):
            edge = transport @ (raw[i+1]-raw[i])
            projected = edge-(edge@normal)*normal
            if previous_fit is not None and min(np.linalg.norm(previous_fit), np.linalg.norm(edge)) > 1e-9:
                direction = previous_fit/np.linalg.norm(previous_fit)
                cross = np.cross(previous_raw, edge)
                bend = np.arctan2(np.linalg.norm(cross), previous_raw@edge)
                bend *= -1. if normal@cross < 0. else 1.
                projected = np.cos(bend)*direction + np.sin(bend)*np.cross(normal,direction)
            if np.linalg.norm(projected) < 1e-9:
                projected = np.cross(normal, desired[wrist][:, 1])
                if np.linalg.norm(projected) < 1e-9:
                    projected = np.cross(normal, desired[wrist][:, 2])
                if projected @ desired[wrist][:, 0] < 0:
                    projected *= -1.
            points[i+1] = points[i]+projected*(np.linalg.norm(edge)/np.linalg.norm(projected))
            if part == "Thumb":
                previous_raw, previous_fit = edge, points[i+1]-points[i]
        edges = []
        for i, node in enumerate(path):
            marks[node] = points[i]
            if i+1 < len(path) and np.linalg.norm(points[i+1]-points[i]) > 1e-9:
                edge = points[i+1]-points[i]
                pole = np.cross(normal, edge)
                if np.linalg.norm(pole) < 1e-9:
                    pole = desired[wrist][:, 1]
                desired[node] = axes(edge, pole)
                original[node] = (q_to_matrix(q_from_to(transport.T @ edge, raw[i+1]-raw[i]))
                                  @ transport.T @ desired[node])
                edges.append([node, path[i+1]])
            elif i:
                previous = path[i-1]
                original[node] = original.get(previous, original[wrist])
                desired[node] = desired.get(previous, desired[wrist])
        hand_data[part] = {"plane_nodes": plane_nodes, "edges": edges, "normal": normal.tolist(),
                           "native_bend_deg": before_angles, "terminal_evidence": tip or "last_anatomical_joint"}
    evidence["fingers"][side] = hand_data


def strict_tpose(skeleton, slots, guide=None):
    """Build mirrored anatomical landmarks and carry native axes separately."""
    bind, rest = skeleton.fk()
    basis = body_basis(skeleton, slots, rest)
    native = limb_frames(skeleton, slots, rest, basis)
    position = {slot: rest[skeleton.index[name]] @ basis for slot, name in slots.items()}
    hips = slots.get("Hips")
    origin = position.get("Hips", np.zeros(3))
    position = {slot: point - origin for slot, point in position.items()}
    mirror = np.array([-1., 1., 1.])
    up = np.array([0., 1., 0.])
    forward = np.array([0., 0., 1.])
    marks, desired, original = {}, {}, {}
    evidence = {"center_nodes": [], "forefoot_slots": {}, "palm_basis": {}, "toe_rays": {}, "limb_ik": {}, "fingers": {}}

    def paired(part):
        return np.mean([position[f"{part}_{s}"] * (mirror if s == "R" else 1.)
                        for s in "LR" if f"{part}_{s}" in position], axis=0)

    def set_frame(slot, target_frame, source_frame):
        name = slots[slot]
        desired[name], original[name] = target_frame, source_frame

    def length(first, second, sides):
        return float(np.mean([np.linalg.norm(position[f"{second}_{s}"] - position[f"{first}_{s}"]) for s in sides]))

    if hips:
        head = slots.get("Head", slots.get("Neck", hips))
        end = cranial_landmarks(skeleton,slots,rest,confirmed_crown=slots.get("HeadEnd"))["crown"] or head
        path = skeleton.chain(end)
        if hips in path:
            path = path[path.index(hips):]
            marks[hips] = np.zeros(3)
            for parent, child in zip(path, path[1:]):
                edge = rest[skeleton.index[child]] - rest[skeleton.index[parent]]
                marks[child] = marks[parent] + up * np.linalg.norm(edge)
                original[parent] = q_to_matrix(q_from_to(basis @ up, edge)) @ basis
                desired[parent] = np.eye(3)
            original[path[-1]] = original.get(path[-2], basis) if len(path) > 1 else basis
            desired[path[-1]] = np.eye(3)
            evidence["center_nodes"] = path

    for limb, parts in (("leg", ("Thigh", "Calf", "Foot")), ("arm", ("UpperArm", "LowerArm", "Hand"))):
        sides = [s for s in "LR" if all(f"{part}_{s}" in slots for part in parts)]
        if not sides:
            continue
        base = paired(parts[0])
        base[0] = abs(base[0])
        if limb == "leg" and hips in marks:
            base[2] = marks[hips][2]
        lengths = [length(a, b, sides) for a, b in zip(parts, parts[1:])]
        if guide is not None and limb == "leg" and hips in marks:
            base[1] = marks[hips][1] + guide["hip_socket_y_per_leg_length"] * sum(lengths)
        clavicles = [s for s in sides if f"Clavicle_{s}" in slots] if limb == "arm" else []
        clav_reach = length("Clavicle", "UpperArm", clavicles) if clavicles else 0.
        for side in sides:
            convention = canonical_axes(f"{limb}_{side}")
            start = base * (mirror if side == "R" else 1.)
            if limb == "arm":
                if slots.get("Neck") in marks:
                    start[1] = marks[slots["Neck"]][1]
                hip_slot = slots.get(f"Thigh_{side}")
                start[2] = marks.get(hip_slot, marks.get(hips, np.zeros(3)))[2]
                if clavicles:
                    clavicle = paired("Clavicle") * (mirror if side == "R" else 1.)
                    if guide is not None:
                        clavicle[0] = convention[0, 0] * clav_reach * guide["clavicle_root_x_per_clavicle_length"]
                    clavicle[1:] = start[1:]
                    clav = f"Clavicle_{side}"
                    if clav in slots:
                        marks[slots[clav]] = clavicle
                    start = clavicle + convention[:, 0]*clav_reach
            goal = start + convention[:, 0]*sum(lengths)
            middle, end = two_bone_ik(start, goal, lengths, convention[:, 1], straight=True)
            evidence["limb_ik"][f"{limb}_{side}"] = lengths
            for part, point in zip(parts, (start, middle, end)):
                slot = f"{part}_{side}"
                marks[slots[slot]] = point
                if slot in native:
                    frame = axes(forward, up) if part == "Foot" else convention
                    set_frame(slot, frame, native[slot])

    for side in "LR":
        sign = 1. if side == "L" else -1.
        hand, upper, lower, clavicle = (f"{part}_{side}" for part in ("Hand", "UpperArm", "LowerArm", "Clavicle"))
        if hand in slots and slots[hand] in marks:
            digit_slots = [s for s in slots if s.endswith(f"_{side}") and
                           s.startswith(("Thumb", "Index", "Middle", "Ring", "Pinky"))]
            knuckles = [position[s] for s in digit_slots if s.endswith(f"1_{side}") and not s.startswith("Thumb")]
            long = np.mean(knuckles, axis=0)-position[hand] if knuckles else position[hand]-position[lower]
            thumb_side = next((position[f"{s}_{side}"] for s in ("Index1", "Thumb1") if f"{s}_{side}" in position), None)
            pinky = position.get(f"Pinky1_{side}")
            dorsal = sign * np.cross(thumb_side-pinky, long) if thumb_side is not None and pinky is not None else np.zeros(3)
            measured = np.linalg.norm(dorsal) > 1e-9 and np.linalg.norm(long) > 1e-9
            target_frame = axes((sign, 0., 0.), up)
            source_frame = axes(long, dorsal) if measured else q_to_matrix(q_from_to(target_frame[:, 0], long)) @ target_frame
            set_frame(hand, target_frame, basis @ source_frame)
            evidence["palm_basis"][side] = "finger_landmarks" if measured else "forearm_transport"
            align_fingers(skeleton, slots, rest, hand, side, marks, original, desired, evidence)
        if clavicle in slots and upper in slots and slots[upper] in marks:
            v = marks[slots[upper]] - marks[slots[clavicle]]
            old = position[upper]-position[clavicle]
            if min(np.linalg.norm(v), np.linalg.norm(old)) > 1e-9:
                frame = axes(v, (0, 0, -1))
                set_frame(clavicle, frame, basis @ q_to_matrix(q_from_to(v, old)) @ frame)

    forefeet = []
    for side in "LR":
        foot, ball, toe = (f"{p}_{side}" for p in ("Foot", "Ball", "Toe"))
        end = ball if ball in slots else toe if toe in slots else None
        if end and foot in slots and slots[foot] in marks:
            edge = position[end]-position[foot]
            if np.linalg.norm(edge) > 1e-9:
                forefeet.append((side, foot, end, edge))
    if forefeet:
        ankle_length = np.mean([np.linalg.norm(edge) for _, _, _, edge in forefeet])
        drop = (guide["forefoot_sagittal_drop"] if guide is not None else
                np.clip(np.mean([-edge[1]/np.linalg.norm(edge) for _, _, _, edge in forefeet]), 0., .8))
        if guide is not None:
            evidence["forefoot_guide_drop"] = drop
        lead = np.array([0., -drop, np.sqrt(1.-drop*drop)])
        for side, foot, end, edge in forefeet:
            foot_name, end_name = slots[foot], slots[end]
            marks[end_name] = marks[foot_name] + ankle_length*lead
            evidence["forefoot_slots"][side] = end
            frame = axes(lead, up)
            dorsal = up if np.linalg.norm(np.cross(edge, up)) > 1e-9 else forward
            set_frame(foot, frame, basis @ axes(edge, dorsal))
        align_toes(skeleton, slots, rest, basis, forefeet, marks, original, desired, evidence)

    soles = [marks[slots[end]][1] for end in evidence["forefoot_slots"].values()]
    soles.extend(marks[slots[s]][1] for s in ("Foot_L", "Foot_R") if s in slots and slots[s] in marks)
    shift = min(soles, default=0.)
    if "motion_root" in slots and slots["motion_root"] != hips:
        marks[slots["motion_root"]] = np.array([0., shift, 0.])
        set_frame("motion_root", np.eye(3), basis)

    world = bind.copy()
    canonical = bind.copy()
    for i in skeleton._order:
        joint = skeleton.joints[i]
        name = joint.name
        if joint.parent is None:
            world[i, :3, :3] = basis.T @ bind[i, :3, :3]
            world[i, :3, 3] = rest[i] @ basis - origin - shift*up
        else:
            parent = skeleton.index[joint.parent]
            unbind = bind[parent, :3, :3].T
            world[i, :3, :3] = world[parent, :3, :3] @ unbind @ bind[i, :3, :3]
            world[i, :3, 3] = world[parent, :3, 3] + world[parent, :3, :3] @ unbind @ (rest[i]-rest[parent])
        if name in marks:
            world[i, :3, 3] = marks[name]-shift*up
        if name in desired:
            world[i, :3, :3] = desired[name] @ original[name].T @ bind[i, :3, :3]
        canonical[i] = world[i]
        if name in desired:
            canonical[i, :3, :3] = desired[name]

    return world, canonical, evidence


def strict_pose_report(world, slots, joint_names, evidence):
    """Validate positions and signed anatomical axes in Maya world coordinates."""
    index = {n: i for i, n in enumerate(joint_names)}
    matrices = {slot: world[index[name]] for slot, name in slots.items() if name in index}
    marks = {slot: m[:3, 3] for slot, m in matrices.items()}
    report = {"space": "MayaYUp_RH_X-left_Y-up_Z-forward_m", "center_nodes": evidence["center_nodes"],
              "center_yz_error_m": max((abs(float(world[index[n], 0, 3])) for n in evidence["center_nodes"]), default=0.),
              "arms": {}, "legs": {}, "fingers": {}, "mirror_errors_m": {}, "missing_evidence": []}
    offsets = {child: (world[index[child], :3, 3]-world[index[parent], :3, 3])[[0,2]].tolist()
               for parent, child in zip(evidence["center_nodes"], evidence["center_nodes"][1:])}
    report["center_parent_xz_offsets_m"] = offsets
    report["center_max_parent_xz_error_m"] = max((float(np.linalg.norm(x)) for x in offsets.values()), default=0.)
    mirror = np.array([-1., 1., 1.])
    for slot, p in marks.items():
        pair = slot[:-1]+"R"
        checked = slot == "Hand_L" or slot.startswith(("Clavicle", "UpperArm", "LowerArm", "Thigh", "Calf", "Foot", "Ball"))
        if checked and slot.endswith("_L") and pair in marks:
            report["mirror_errors_m"][slot[:-2]] = float(np.linalg.norm(p*mirror-marks[pair]))
    passed = max(report["center_yz_error_m"], report["center_max_parent_xz_error_m"],
                 max(report["mirror_errors_m"].values(), default=0.)) <= 1e-6
    for s in "LR":
        arm, leg = f"arm_{s}", f"leg_{s}"
        if all(n in matrices for n in CHAINS[arm]):
            a, b, c = CHAINS[arm]
            points = [marks[n] for n in (a,b,c)]
            palm_points = [marks[f"{part}1_{s}"] for part in ("Index", "Middle", "Ring", "Pinky")
                           if f"{part}1_{s}" in marks]
            ref = canonical_axes(arm)
            index1, pinky1 = marks.get(f"Index1_{s}"), marks.get(f"Pinky1_{s}")
            signed_dorsal = None
            if index1 is not None and pinky1 is not None:
                vector = (1. if s == "L" else -1.) * np.cross(index1-pinky1, ref[:, 0])
                if np.linalg.norm(vector) > 1e-9:
                    signed_dorsal = float(vector[1] / np.linalg.norm(vector))
            arm_data = {"points_xz_error_m": float(np.ptp(np.array(points)[:, 1])),
                        "palm_xz_error_m": max([abs(float(p[1]-marks[c][1])) for p in palm_points], default=0.),
                        "palm_normal": (-matrices[c][:3, 1]).tolist(),
                        "palm_evidence": evidence["palm_basis"].get(s, "unavailable"),
                        "pole_xz_error": abs(float(matrices[a][1, 1])),
                        "axis_match": float(min(np.min(np.sum(matrices[n][:3, :2]*ref[:, :2], axis=0)) for n in (a,b))),
                        "palm_down_dot": float(matrices[c][1, 1]), "palm_outward_dot": float(matrices[c][:3, 0] @ ref[:, 0]),
                        "palm_landmark_dorsal_dot": signed_dorsal, "pole": matrices[a][:3, 1].tolist()}
            for reference in (f"Thigh_{s}", "Hips"):
                if reference in marks:
                    arm_data[f"arm_z_to_{reference}_m"] = float(max(abs(p[2]-marks[reference][2]) for p in points))
            for reference in ("Neck", f"Clavicle_{s}"):
                if reference in marks:
                    arm_data[f"shoulder_y_to_{reference}_m"] = abs(float(points[0][1]-marks[reference][1]))
            passed &= (max(arm_data["points_xz_error_m"],arm_data["palm_xz_error_m"],arm_data["pole_xz_error"]) <= 1e-6
                       and min(arm_data["axis_match"],arm_data["palm_down_dot"],arm_data["palm_outward_dot"]) >= 1-1e-8
                       and (signed_dorsal is None or signed_dorsal > 0.)
                       and all(v <= 1e-6 for k,v in arm_data.items() if k.startswith(("arm_z_to_", "shoulder_y_to_"))))
            report["arms"][s] = arm_data
            if arm_data["palm_evidence"] != "finger_landmarks":
                report["missing_evidence"].append(f"palm_{s}_finger_landmarks")
        if all(n in matrices for n in CHAINS[leg]):
            a,b,c = CHAINS[leg]
            end = evidence["forefoot_slots"].get(s)
            names = list(CHAINS[leg]) + ([end] if end == f"Ball_{s}" else [])
            foot_dir = marks[end]-marks[c] if end else None
            ref = canonical_axes(leg)
            leg_data = {"points_yz_error_m": float(np.ptp([marks[n][0] for n in names])),
                        "pole_yz_error": abs(float(matrices[a][0, 1])), "pole": matrices[a][:3, 1].tolist(),
                        "pole_forward_dot": float(matrices[a][2, 1]), "forefoot_slot": end,
                        "forefoot_forward_m": float(foot_dir[2]) if end else None,
                        "ankle_axis_forward_z": float(matrices[c][2, 0]),
                        "axis_match": float(min(np.min(np.sum(matrices[n][:3, :2]*ref[:, :2], axis=0)) for n in (a,b)))}
            passed &= (max(leg_data["points_yz_error_m"],leg_data["pole_yz_error"]) <= 1e-6
                       and min(leg_data["pole_forward_dot"],leg_data["axis_match"]) >= 1-1e-8
                       and leg_data["ankle_axis_forward_z"] > 0.
                       and (not end or leg_data["forefoot_forward_m"] > 0.))
            if end and "forefoot_guide_drop" in evidence:
                sagittal = foot_dir[1:]
                delta = abs(float(-sagittal[0] / np.linalg.norm(sagittal)) - evidence["forefoot_guide_drop"])
                leg_data["forefoot_guide_sagittal_drop_error"] = delta
                passed &= delta <= 1e-6
            report["legs"][s] = leg_data
            if not end:
                report["missing_evidence"].append(f"forefoot_{s}")
    for label, lengths in evidence["limb_ik"].items():
        markers = np.array([marks[slot] for slot in CHAINS[label]])
        edges = np.diff(markers, axis=0)
        length_error = float(np.max(np.abs(np.linalg.norm(edges, axis=1)-lengths)))
        closure = abs(float(np.linalg.norm(markers[-1]-markers[0])-sum(lengths)))
        forward_min = float(np.min(edges @ canonical_axes(label)[:, 0]))
        group = report["arms" if label.startswith("arm") else "legs"][label[-1]]
        group.update(ik_lengths_m=list(lengths), ik_max_length_error_m=length_error,
                     ik_full_reach_error_m=closure, ik_min_forward_segment_m=forward_min)
        passed &= length_error <= 1e-6 and closure <= 1e-6 and forward_min > 0.
    for side, data in evidence["toe_rays"].items():
        def point(name):
            return world[index[name], :3, 3]
        root_path = np.array([point(name) for name in data["axis_path"]])
        segments = np.array([point(b)-point(a) for a,b in data["segments"]]).reshape(-1,3)
        x = float(np.ptp(root_path[:, 0]))
        segment_xy = float(np.max(np.abs(segments[:, :2]), initial=0.))
        minimum_z = float(np.min(segments[:, 2])) if len(segments) else None
        toe_roots = {name: {"reference": ref, "native_world_dx_m": raw, "target_dx_m": offset,
                           "observed_dx_m": float(point(name)[0]-point(ref)[0])}
                     for name, (ref, offset, raw) in data["root_offsets"].items()}
        root_error = max((abs(r["target_dx_m"]-r["observed_dx_m"]) for r in toe_roots.values()), default=0.)
        report["legs"][side].update(toe_main_path=data["main_path"], toe_ray_segments=len(segments),
            foot_axis_yz_error_m=x, toe_ray_xy_error_m=segment_xy, toe_ray_min_z_m=minimum_z,
            toe_roots=toe_roots, toe_root_axis_source=data["root_axis_source"], toe_max_root_x_error_m=root_error)
        passed &= max(x, segment_xy, root_error) <= 1e-6 and (minimum_z is None or minimum_z >= -1e-9)
    for side, fingers in evidence["fingers"].items():
        report["fingers"][side] = {}
        for digit, data in fingers.items():
            points = world[[index[n] for n in data["plane_nodes"]], :3, 3]
            centered = points-points[0]
            normal = np.asarray(data["normal"])
            if digit == "Thumb":
                normal = np.linalg.svd(centered, full_matrices=True)[2][-1]
            plane_error = float(np.max(np.abs(centered @ normal)))
            dots = []
            for a,b in data["edges"]:
                delta = world[index[b], :3, 3]-world[index[a], :3, 3]
                dots.append(float(world[index[a], :3, 0] @ delta / max(np.linalg.norm(delta), 1e-12)))
            aim = min(dots, default=1.)
            vectors = np.diff(points, axis=0)
            bends = [float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b))) for a,b in zip(vectors,vectors[1:])]
            bend_error = max((abs(a-b) for a,b in zip(bends,data["native_bend_deg"])), default=0.)
            report["fingers"][side][digit] = {"plane_nodes": data["plane_nodes"], "plane_normal": normal.tolist(),
                "max_plane_error_m": plane_error, "min_axis_to_child_dot": aim, "bend_deg": bends,
                "native_bend_deg": data["native_bend_deg"], "max_bend_error_deg": bend_error,
                "terminal_evidence": data["terminal_evidence"]}
            passed &= plane_error <= 1e-6 and aim >= 1-1e-8 and bend_error <= .01
    report["passed"] = bool(passed)
    return report


def transfer_limb_rotations(clip, source_slots, target, target_slots, sw, tw):
    """Aim both segments from measured motion, preserving the source bend plane and calibrated roll."""
    source = clip.skeleton
    sp, tp = sw[:, :3, 3], tw[:, :3, 3]
    sb, tb = body_basis(source, source_slots, sp), body_basis(target, target_slots, tp)
    world_change = tb @ sb.T
    source_frames = limb_frames(source, source_slots, sp, sb)
    target_frames = limb_frames(target, target_slots, tp, tb)
    frame_mask = clip.valid_mask
    rotations = {}
    fixed_offsets = set()
    for chain in CHAINS.values():
        if not all(slot in source_frames and slot in target_frames for slot in chain):
            continue
        ids = [source.index[source_slots[slot]] for slot in chain]
        observed = np.ones(len(clip.time), dtype=bool) if frame_mask is None else frame_mask[:, ids].all(axis=1)
        for k, (slot, source_index) in enumerate(zip(chain, ids)):
            target_index = target.index[target_slots[slot]]
            source_to_frame = sw[source_index, :3, :3].T @ source_frames[slot]
            frame_to_target = target_frames[slot].T @ tw[target_index, :3, :3]
            pose = world_change @ np.array([q_to_matrix(q) for q in clip.rotations[:, source_index]]) @ source_to_frame
            if k < 2:
                segment = (clip.positions[:, ids[k+1]] - clip.positions[:, source_index]) @ world_change.T
                for frame in np.flatnonzero(observed & (np.linalg.norm(segment, axis=1) > 1e-8)):
                    pose[frame] = q_to_matrix(q_from_to(pose[frame, :, 0], segment[frame])) @ pose[frame]
            rotations[slot] = (np.array([q_from_matrix(m) for m in pose @ frame_to_target]), observed)
            if k:
                fixed_offsets.add(target_slots[slot])
    return world_change, rotations, fixed_offsets
