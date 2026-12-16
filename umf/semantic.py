"""Resolve explicit, named and structural humanoid joint correspondences."""
import re
from collections import defaultdict

import numpy as np

from .core import load_cst_template
from .cranial import cranial_landmarks, facial_role
from .mapping import auto_map, norm, side_of
from .normalize import map_fingers


BODY = {"Hips", "Head", "Spine1"} | {
    f"{slot}_{side}" for side in "LR" for slot in ("UpperArm", "LowerArm", "Hand", "Thigh", "Calf", "Foot")
}


def profile_mapping(profile, *, allow_partial=False):
    reasons = (profile.mapping_stats or {}).get("reasons", {}) if allow_partial else {}
    return {node: slot for node, slot in profile.mapping.items()
            if reasons.get(node) not in {"central_head_branch", "geometry"}}


def _vrm_slot(tag):
    central = {"hips": "Hips", "spine": "Spine1", "chest": "Spine2",
               "upperChest": "Spine3", "neck": "Neck", "head": "Head", "jaw": "Jaw"}
    if tag in central:
        return central[tag]
    limb = re.fullmatch(r"(left|right)(Shoulder|UpperArm|LowerArm|Hand|UpperLeg|LowerLeg|Foot|Toes|Eye)", tag)
    if limb:
        side, part = limb.groups()
        part = {"Shoulder": "Clavicle", "UpperLeg": "Thigh", "LowerLeg": "Calf", "Toes": "Toe"}.get(part, part)
        return f"{part}_{side[0].upper()}"
    digit = re.fullmatch(r"(left|right)(Thumb|Index|Middle|Ring|Little)(Metacarpal|Proximal|Intermediate|Distal)", tag)
    if digit:
        side, finger, segment = digit.groups()
        indices = {"Metacarpal": 1, "Proximal": 2, "Distal": 3} if finger == "Thumb" else {
            "Proximal": 1, "Intermediate": 2, "Distal": 3}
        if segment in indices:
            return f"{('Pinky' if finger == 'Little' else finger)}{indices[segment]}_{side[0].upper()}"
    return None


def resolve(skeleton, tags=None, overrides=None, *, allow_partial=False):
    """Return source-to-CST mapping, with ambiguous required slots flagged."""
    template = load_cst_template("full")
    mapping, _ = auto_map(skeleton)
    mapping.update(map_fingers(skeleton))
    for names, slot in (({"jaw", "facial_c_jaw"}, "Jaw"),
                        ({"left_eye", "l_eye", "eye_l", "facial_l_eye"}, "Eye_L"),
                        ({"right_eye", "r_eye", "eye_r", "facial_r_eye"}, "Eye_R")):
        matches = [n for n in skeleton.names if norm(n) in names]
        if len(matches) == 1:
            mapping[matches[0]] = slot
    preferred_hips = next((n for n in skeleton.names if norm(n) in ("hips", "pelvis", "hip")), None)
    if preferred_hips is not None:
        mapping = {bone: tag for bone, tag in mapping.items() if tag != "Hips"}
        mapping[preferred_hips] = "Hips"
    reasons = {n: "name" for n in mapping}
    manual = overrides or {}
    if len(set(manual.values())) != len(manual):
        raise ValueError("Duplicate CST slots in mapping overrides")
    for table, reason in (({n: _vrm_slot(tag) for tag, n in (tags or {}).items()}, "vrm"),
                          (manual, "confirmed")):
        for bone, slot in table.items():
            if slot is None and reason == "vrm":
                continue
            if bone not in skeleton.index or slot not in template.index:
                raise ValueError(f"Invalid {reason} mapping: {bone!r} -> {slot!r}")
            mapping = {n: s for n, s in mapping.items() if s != slot}
            mapping[bone] = slot
            reasons[bone] = reason

    candidates = {}
    by_slot = defaultdict(list)
    for node, slot in mapping.items():
        by_slot[slot].append(node)
    for slot, nodes in by_slot.items():
        if len(nodes) > 1:
            candidates[slot] = [{"node": n, "reason": "duplicate_candidate"} for n in nodes]
            for n in nodes:
                del mapping[n]
    reverse = {slot: n for n, slot in mapping.items()}
    _, pos = skeleton.fk()
    if len(pos):
        lo, hi = pos.min(axis=0), pos.max(axis=0)
        stature = hi[1] - lo[1]
        center = (hi[0] + lo[0]) / 2
        if stature > 1e-5 and "Hips" not in reverse:
            pelvis = []
            for i, n in enumerate(skeleton.names):
                relative_height = (pos[i, 1] - lo[1]) / stature
                if n in mapping or not 0.35 < relative_height < 0.75 or abs(pos[i, 0] - center) > stature * .12:
                    continue
                origins = [pos[skeleton.index[c]] - pos[i] for c in skeleton.children(n)]
                lower = [o for o in origins if o[1] < -stature * .015]
                if any(o[1] > stature * .015 for o in origins) and any(o[0] < 0 for o in lower) and any(o[0] > 0 for o in lower):
                    pelvis.append(n)
            candidates["Hips"] = [{"node": n} for n in pelvis]
            if len(pelvis) == 1:
                reverse["Hips"] = pelvis[0]
                mapping[pelvis[0]] = "Hips"
                reasons[pelvis[0]] = "pelvis_branch"
        if not allow_partial and stature > 1e-5 and "Hips" in reverse and "Head" not in reverse:
            upper = [n for n in skeleton.names if n not in mapping and reverse["Hips"] in skeleton.chain(n)[:-1]
                     and pos[skeleton.index[n], 1] > lo[1] + stature * .85
                     and abs(pos[skeleton.index[n], 0] - center) < stature * .045
                     and not skeleton.children(n) and "end_site" not in norm(n)
                     and not any(facial_role(a) for a in skeleton.chain(n))]
            candidates["Head"] = [{"node": n} for n in upper]
            if len(upper) == 1:
                reverse["Head"] = upper[0]
                mapping[upper[0]] = "Head"
                reasons[upper[0]] = "central_head_branch"
    if not allow_partial and "Hips" in reverse and "Head" in reverse:
        hips, head = (pos[skeleton.index[reverse[slot]]] for slot in ("Hips", "Head"))
        height = float(head[1] - hips[1])
        if height > 1e-5:
            _, ref = template.fk()
            ref_hip = ref[template.index["Hips"]]
            ref_height = ref[template.index["Head"], 1] - ref_hip[1]
            for slot in sorted(BODY - reverse.keys()):
                expected = hips + (ref[template.index[slot]] - ref_hip) / ref_height * height
                side = slot[-1] if slot.endswith(("_L", "_R")) else None
                available = [n for n in skeleton.names if n not in mapping and "end_site" not in norm(n)
                             and not any(word in norm(n) for word in ("twist", "helper", "control", "nub"))
                             and (side is None or side_of(n) == side or
                                  (side_of(n) is None and (pos[skeleton.index[n], 0] > hips[0]) == (side == "L")))]
                hint = sorted((float(np.linalg.norm(pos[skeleton.index[n]] - expected) / height), n)
                              for n in available)[:3]
                candidates[slot] = [{"node": n, "distance": d} for d, n in hint]
                if hint and hint[0][0] < 0.16 and (len(hint) == 1 or hint[1][0] - hint[0][0] > 0.07):
                    bone = hint[0][1]
                    mapping[bone] = slot
                    reverse[slot] = bone
                    reasons[bone] = "geometry"

    for slot in ("Eye_L","Eye_R","Jaw"):
        node=reverse.get(slot)
        if node and "Head" in reverse and reverse["Head"] not in skeleton.chain(node)[:-1]:
            if node in manual:
                raise ValueError(f"{node!r} is outside the mapped head branch")
            del mapping[node], reverse[slot]
    cranial = cranial_landmarks(skeleton,reverse,pos,
                                confirmed_crown=next((n for n,s in manual.items() if s=="HeadEnd"),None))
    old_tip = reverse.get("HeadEnd")
    if old_tip and old_tip != cranial["crown"]:
        if old_tip in manual:
            raise ValueError(f"HeadEnd {old_tip!r} lacks a verified axial head landmark")
        del mapping[old_tip]
    tip = cranial["crown"]
    if tip and tip not in mapping:
        mapping[tip] = "HeadEnd"
        reasons[tip] = "axial_head_terminal"
    conflicts = []
    for side in "LR":
        for chain in (("UpperArm", "LowerArm", "Hand"), ("Thigh", "Calf", "Foot")):
            slots = [f"{n}_{side}" for n in chain]
            for a, b in zip(slots, slots[1:]):
                if a in reverse and b in reverse and reverse[a] not in skeleton.chain(reverse[b])[:-1]:
                    conflicts.append([a, b])
    if "motion_root" not in reverse and "Hips" in reverse:
        chain = skeleton.chain(reverse["Hips"])
        if len(chain) > 1 and chain[0] not in mapping:
            mapping[chain[0]] = "motion_root"
            reasons[chain[0]] = "hip_ancestor"
    required = {"Hips"} if allow_partial else BODY
    report = {"mapped": len(mapping), "reasons": {n: reasons[n] for n in mapping},
              "missing_required": sorted(required - set(mapping.values())),
              "missing_optional": sorted((BODY - required) - set(mapping.values())),
              "candidates": candidates, "cranial_landmarks": cranial, "hierarchy_conflicts": conflicts}
    return mapping, report
