"""Identify cranial landmarks in the native reference pose, independent of take or world up."""
import re

import numpy as np

from .mapping import norm, side_of


def facial_role(name):
    parts = norm(name).split("_")
    if any(p in {"eye", "eyeball", "leye", "reye"} for p in parts):
        return "face" if any(p in {"lid", "brow", "lash"} for p in parts) else "eye"
    if any(p.startswith(("jaw", "mouth", "lip", "teeth", "tooth", "tongue", "chin")) for p in parts):
        return "mouth"
    if any(p.startswith(("eyelid", "brow", "eyebrow", "eyelash", "cheek", "nose", "nostril", "ear", "temple", "facial", "face", "forehead", "scalp", "hair")) for p in parts):
        return "face"
    return None


def cranial_landmarks(skeleton, slots, positions=None, *, confirmed_crown=None):
    head = slots.get("Head")
    result = {"method":"head_relative_axial_terminal@1", "head": head, "crown": None, "status": "unobserved", "candidates": {}}
    if head not in skeleton.index:
        return result
    p = skeleton.fk()[1] if positions is None else positions
    center = p[skeleton.index[head]]
    children = {}
    for joint in skeleton.joints:
        children.setdefault(joint.parent, []).append(joint.name)
    ancestry = skeleton.chain(head)[:-1]
    ref = [slots.get("Neck"), *reversed(ancestry)]
    neck = next((n for n in ref if n in ancestry and np.linalg.norm(center-p[skeleton.index[n]])>1e-8), None)
    up = center-p[skeleton.index[neck]] if neck else np.zeros(3)
    up /= max(np.linalg.norm(up),1e-12)
    across = np.zeros(3)
    for part in ("Eye","UpperArm","Thigh"):
        l,r = (slots.get(part+"_"+s) for s in "LR")
        if l in skeleton.index and r in skeleton.index:
            vec = p[skeleton.index[l]]-p[skeleton.index[r]]
            across = vec-up*np.dot(vec,up)
            if np.linalg.norm(across)>1e-8:
                break
    has_frame = neck is not None and np.linalg.norm(across)>1e-8
    across /= max(np.linalg.norm(across),1e-12)
    basis = np.column_stack((across,up,np.cross(across,up)))
    result["axis_parent"] = neck
    stack = [(n,None) for n in children.get(head,[])]
    rows = result["candidates"]
    while stack:
        n,inherited = stack.pop()
        slot = next((s for s in ("Eye_L","Eye_R","Jaw") if slots.get(s)==n),None)
        face = facial_role(n) or ("eye" if slot in ("Eye_L","Eye_R") else "mouth" if slot=="Jaw" else inherited)
        stack.extend((c,face) for c in children.get(n,[]))
        if not face and n in children and n != slots.get("HeadEnd"):
            continue
        offset = p[skeleton.index[n]]-center
        local = offset @ basis
        length = np.linalg.norm(offset)
        label = norm(n)
        named_crown = re.search(r"(?:head_?(?:top(?:_end)?|end|nub|tip)|skull_?(?:top|end))$",label)
        # A rotated Biped neck can place its named HeadNub off the shoulder midline.
        lateral_limit = .40 if named_crown else .23
        aligned = has_frame and length>1e-8 and local[1]>.72*length and abs(local[0])<lateral_limit*length
        reason = face or "insufficient_geometry"
        if not face and has_frame and n not in children and length>1e-8:
            # An anonymous off-centre pair can look axial in a side view.
            mirror = local*[-1.,1.,1.]
            paired = abs(local[0])>.035*length and any(
                np.linalg.norm((p[skeleton.index[c]]-center)@basis-mirror)<min(.15*length,abs(local[0]))
                for c in children[skeleton.by_name[n].parent] if c!=n)
            terminal = named_crown or re.search(r"(?:^|_)(?:nub|end_?site|end|tip)$",label)
            if paired:
                reason = "paired_off_axis"
            elif aligned and not side_of(n):
                reason = "axial_terminal" if terminal or n==slots.get("HeadEnd") else "unconfirmed_axial_point"
        rows[n] = {"role":reason, "parent":skeleton.by_name[n].parent,
                   "offset_head_frame_m":local.tolist() if has_frame else None}
    eyes = [slots.get("Eye_"+s) for s in "LR"]
    if all(n in rows and rows[n]["role"]=="eye" for n in eyes):
        vectors = p[[skeleton.index[n] for n in eyes]]-center
        width = np.linalg.norm(vectors[0]-vectors[1])
        distances = np.linalg.norm(vectors,axis=1)
        result["eye_pair"] = {"nodes":eyes, "distinct_positions":bool(width>1e-8),
                              "spacing_over_mean_head_eye_distance":float(width/distances.mean()) if distances.mean()>1e-8 else None,
                              "left_right_radius_difference_over_spacing":float(abs(distances[0]-distances[1])/width) if width>1e-8 else None}
    eligible = [n for n,row in rows.items() if row["role"]=="axial_terminal"]
    if len(eligible)==1:
        result.update(crown=eligible[0],status="observed")
    elif confirmed_crown in eligible:
        result.update(crown=confirmed_crown,status="confirmed")
    elif eligible:
        result["status"]="ambiguous"
    return result
