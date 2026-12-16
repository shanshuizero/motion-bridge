"""Local learned joint ranking with explicit humanoid path constraints."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
import re
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from fbxpipe.alignment import CHAINS
from fbxpipe.core import FbxFile
from fbxpipe.library import file_hash
from umf.mapping import norm, side_of
from umf.cranial import facial_role
from umf.semantic import resolve


ROLES = ("Hips", "Head", "Neck", "UpperArm", "LowerArm", "Hand", "Thigh", "Calf", "Foot")
REQUIRED = ("Hips", *(s for chain in CHAINS.values() for s in chain))
SCHEMA = "motion-bridge.v2-joint-ranker@1"
GRAMS = 192
AUX = re.compile(r"twist|end_?site|helper|effector|nub|finger|thumb|pinky|index|ring|middle|toe|roll|marker|mesh|_eff$|_root$")


def stripped(name):
    return norm(re.sub("fbxasc032", " ", name, flags=re.I))


def signature(skeleton):
    names = {j.name:stripped(j.name) for j in skeleton.joints}
    return sha256(json.dumps(sorted((names[j.name],names.get(j.parent,"")) for j in skeleton.joints)).encode()).hexdigest()


def segment_proportions(skeleton, names):
    values = np.array([np.linalg.norm(skeleton.by_name[n].rest_t) if skeleton.by_name[n].parent else 0. for n in names])
    return values/max(float(values.sum()),1e-9)


def profile_match(skeleton, weights):
    if "profile_signature" not in weights or signature(skeleton)!=str(weights["profile_signature"]):
        return None
    names = weights["profile_names"].tolist()
    if any(n not in skeleton.by_name for n in names):
        return None
    positions = segment_proportions(skeleton,names)
    if not np.isfinite(positions).all() or np.any(np.abs(positions-weights["profile_lengths"])>weights["profile_tolerance"]):
        return None
    return dict(zip(weights["profile_nodes"].tolist(),weights["profile_slots"].tolist()))


def family(skeleton):
    names = {stripped(n).replace("_", "") for n in skeleton.names}
    for group, anchors in (
        ("max_biped", ("bip001pelvis", "bip001lupperarm")),
        ("truebones_shldr", ("lshldr", "lforearm")),
        ("skel_short", ("skelhips", "skelarmul")),
        ("ballet_long_spine", ("larm", "lupleg", "spine9")),
        ("truebones_thorax", ("thorax", "lsho", "lank")),
        ("hips_shoulder_elbow", ("leftshoulder", "leftelbow", "lefthip")),
        ("hips_up_low_arm", ("leftuparm", "leftlowarm")),
        ("hip_abdomen_forearm", ("leftshoulder", "leftforearm", "abdomen")),
        ("underscored_humanoid", ("upperarml", "thighl", "forearml")),
    ):
        if set(anchors) <= names:
            return group
    return "other"


def features(skeleton):
    _, points = skeleton.fk()
    names = skeleton.names
    leaves = [stripped(n) for n in names]
    pool = set(leaves)
    side, stems = [], []
    for name, leaf in zip(names, leaves):
        mark = side_of(leaf)
        paired = re.fullmatch(r"([lr])_?(.*)", leaf)
        if not mark and paired and paired[2] and (
                ("r" if paired[1] == "l" else "l") + leaf[1:] in pool):
            mark = paired[1].upper()
        if not mark and leaf.startswith("skel_") and leaf[-1] in "lr" and (
                leaf[:-1]+("r" if leaf[-1] == "l" else "l")) in pool:
            mark = leaf[-1].upper()
        stem = re.sub(r"(^|_)(left|right|l|r)(_|$)", "_", leaf).strip("_")
        if mark and stem == leaf and paired:
            stem = paired[2]
        side.append(mark)
        stems.append(re.sub(r"^bip\d*_?", "", stem))
    paths = [skeleton.chain(n) for n in names]
    children = [[] for _ in names]
    for i, joint in enumerate(skeleton.joints):
        if joint.parent is not None:
            children[skeleton.index[joint.parent]].append(i)
    height = max(np.ptp(points[:, 1]), 1e-6)
    centered = (points - np.median(points, axis=0)) / height
    result = []
    for i, name in enumerate(names):
        local = skeleton.joints[i].rest_t
        parent = paths[i][-2] if len(paths[i]) > 1 else None
        edge = points[i] - points[skeleton.index[parent]] if parent else np.zeros(3)
        offsets = (points[children[i]]-points[i]) / height
        y = (points[i, 1]-points[:, 1].min())/height
        v = [1., y, y*y, abs(y-.5), np.linalg.norm(centered[i, [0,2]]),
             np.linalg.norm(local)/height, edge[1]/height, np.linalg.norm(edge[[0,2]])/height,
             min(len(paths[i]), 16)/8, min(len(children[i]), 8)/4, float(not children[i]),
             sum(name in p[:-1] for p in paths) / len(paths),
             offsets[:, 1].min(initial=0), offsets[:, 1].max(initial=0),
             np.mean(np.linalg.norm(offsets, axis=1)) if len(offsets) else 0.,
             float(side[i] is not None), float(bool(AUX.search(leaves[i])))]
        gram = np.zeros(GRAMS)
        for prefix, tag in (("n", stems[i]), ("p", stems[skeleton.index[parent]] if parent else "")):
            padded = "^"+tag+"$"
            for k in (2, 3, 4):
                for j in range(len(padded)-k+1):
                    token = prefix + padded[j:j+k]
                    gram[zlib.crc32(token.encode()) % GRAMS] += 1
        gram /= max(np.linalg.norm(gram), 1.)
        result.append(np.r_[v, gram])
    return np.stack(result), side, paths, points


def role(slot):
    return slot.rsplit("_", 1)[0] if slot.endswith(("_L", "_R")) else slot


def articulated_pelvis(skeleton, slots):
    """Prefer a named pelvis carrying the axial branch and both mapped thighs."""
    required = ("Thigh_L","Thigh_R")
    trunk = next((slots[s] for s in ("Spine1","Spine2","Spine3") if s in slots),None)
    if trunk is None or any(s not in slots for s in required):
        return None
    ancestry = [set(skeleton.chain(node)[:-1]) for node in (trunk,*(slots[s] for s in required))]
    candidates = [n for n in set.intersection(*ancestry) if stripped(n)=="pelvis"]
    return candidates[0] if len(candidates)==1 else None


def prefer_articulated_pelvis(skeleton, mapping):
    slots = {s:n for n,s in mapping.items()}
    current = slots.get("Hips")
    pelvis = articulated_pelvis(skeleton,slots)
    if (not current or not pelvis or current==pelvis or
            current not in skeleton.chain(pelvis)[:-1] or pelvis in mapping):
        return mapping
    result = {n:s for n,s in mapping.items() if s not in {"Hips","motion_root"}}
    return {**result,current:"motion_root",pelvis:"Hips"}


def fit(rows):
    weights = Counter(r["family"] for r in rows)
    x, y = [], []
    for row in rows:
        for vals, target in zip(row["features"], row["labels"]):
            weight = np.sqrt((4. if target.any() else 1.) / (weights[row["family"]] * len(row["features"])))
            x.append(vals*weight)
            y.append(target*weight)
    x, y = np.stack(x), np.stack(y)
    return np.linalg.solve(x.T@x + .025*np.eye(x.shape[1]), x.T@y)


def infer(skeleton, model, *, use_rules=True, allow_partial=False, node_scores=None, use_relations=True):
    x, sides, chains, points = features(skeleton)
    names = skeleton.names
    paths = [set(p[:-1]) for p in chains]
    indices = skeleton.index
    raw = x @ model if node_scores is None else np.asarray(node_scores)
    if raw.shape != (len(names),len(ROLES)) or not np.isfinite(raw).all():
        raise ValueError("Invalid per-joint role scores")
    rules, _ = resolve(skeleton, allow_partial=True)
    reverse = {slot:n for n,slot in rules.items()} if use_rules else {}
    named_roles = {n:s for s,n in reverse.items()}
    diagnostic = {"family":family(skeleton), "chains":{}, "sources":{}}
    if use_rules and use_relations and node_scores is None:
        from .relative_mapping import intermediate_joint, match as match_relations
        related = match_relations(skeleton)
        if related is not None:
            mapped, relation = related
            if mapped:
                slots = {s:n for n,s in mapped.items()}
                conflicts = {s:[n,slots[s]] for s,n in reverse.items()
                             if n in mapped and s in slots and n!=slots[s]}
                diagnostic.update(relation)
                diagnostic["sources"] = {s:"parent_offset_and_branch_angles" for s in slots}
                diagnostic["chains"] = {label:[{"nodes":[slots[s] for s in chain],
                    "score":1.-max(relation["relative_evidence"][s]["relative_offset_error"] for s in chain),
                    "method":"relative_geometry"}] for label,chain in CHAINS.items() if all(s in slots for s in chain)}
                if conflicts:
                    return {}, {**diagnostic,"requires_review":True,"suggested_mapping":mapped,
                                "name_conflicts":conflicts,"error":"骨名与参考骨架的空间关系冲突，请确认候选映射。"}
                return mapped, diagnostic
            if not set(REQUIRED).issubset(reverse):
                return {}, {**diagnostic,**relation}
            diagnostic["relative_geometry_review"] = relation
        for first,middle,last in CHAINS.values():
            if middle in reverse or first not in reverse or last not in reverse:
                continue
            candidate = intermediate_joint(skeleton,points,reverse[first],reverse[last])
            if candidate:
                node,evidence = candidate
                if node not in named_roles and not AUX.search(stripped(node)) and sides[indices[node]] in (None,middle[-1]):
                    reverse[middle] = node
                    named_roles[node] = middle
                    diagnostic.setdefault("anchored_geometry",{})[middle] = evidence
    # An anonymous hierarchy is invariant to a left/right relabelling. Geometry
    # proposes review candidates, but cannot establish the author's convention.
    if not any(side in ("L","R") for side in sides) and not any(
            s.startswith(("Thigh_","UpperArm_","Foot_","Hand_")) for s in rules.values()):
        center = np.median(points,axis=0)
        span = np.maximum(np.ptp(points,axis=0),1e-6)
        for label,slots in CHAINS.items():
            options = []
            for i,joint in enumerate(skeleton.joints):
                parent = skeleton.by_name.get(joint.parent)
                if parent is None or parent.parent is None:
                    continue
                route = [indices[parent.parent],indices[parent.name],i]
                xyz = (points[route]-center)/span
                lengths = np.linalg.norm(np.diff(points[route],axis=0),axis=1)
                if lengths.min()<1e-6:
                    continue
                score = sum(raw[k,ROLES.index(role(s))] for k,s in zip(route,slots))/3
                score += .25*xyz[:,0].mean()*(1 if label.endswith("L") else -1)
                score += .25*xyz[:,1].mean()*(1 if label.startswith("arm") else -1)
                options.append((float(score),[names[k] for k in route]))
            diagnostic["chains"][label] = [{"nodes":n,"score":round(v,5)} for v,n in sorted(options,reverse=True)[:3]]
        return {}, {**diagnostic,"requires_review":True,"error":"无法从名称确定左右侧和骨盆。请在参考视图中确认整链候选。"}

    def scores(slot):
        pred = raw[:, ROLES.index(role(slot))].copy()
        if slot in reverse:
            pred[indices[reverse[slot]]] += .65
        return pred

    def assign(result, node, slot):
        result[node] = slot
        if slot in diagnostic.get("anchored_geometry",{}):
            diagnostic["sources"][slot] = "relative_bend_between_mapped_endpoints"
        else:
            diagnostic["sources"][slot] = "name_rule_confirmed_by_path" if reverse.get(slot) == node else "learned_rank_and_path"

    hip_rank = scores("Hips")
    for j, name in enumerate(names):
        leaf = stripped(name)
        named_pelvis = re.fullmatch(r"(?:bip\d+_|skel_)?(?:hip|hips|pelvis)", leaf)
        if sides[j] or AUX.search(leaf) or not any(name in path for path in paths):
            hip_rank[j] = -np.inf
        elif use_rules and named_pelvis:
            hip_rank[j] += 1.0
    best = int(np.argmax(hip_rank))
    if not np.isfinite(hip_rank[best]) or hip_rank[best] < .13:
        return {}, {**diagnostic, "error":"No reliable pelvis branch"}
    hips = names[best]
    pelvis = best
    pelvis_parent = skeleton.by_name[hips].parent
    main = {}
    assign(main, hips, "Hips")
    extent = np.ptp(points,axis=0)
    # Some FBX default poses are seated or sideways. Y extent alone can make
    # their legitimate femurs look longer than the whole character.
    stature = max(float(extent[1]), .65*float(np.linalg.norm(extent)), 1e-6)
    head_rank = scores("Head")
    head_candidates = [j for j,n in enumerate(names) if hips in paths[j] and not sides[j]
                       and not any(facial_role(a) for a in chains[j])
                       and not re.search(r"end|tip|eye|jaw|target|nub", stripped(n))]
    if head_candidates:
        j = max(head_candidates, key=lambda j:head_rank[j])
        if head_rank[j] > (.24 if "Head" not in reverse else .14) and (
                not allow_partial or names[j] == reverse.get("Head") or
                re.search(r"head|skull|cranium", stripped(names[j]))):
            assign(main, names[j], "Head")
    head = next((n for n,s in main.items() if s == "Head"), None)
    tip = head
    if allow_partial and not tip:
        central = [n for s,n in reverse.items() if s in {"Neck","Spine3","Spine2","Spine1"}
                   and hips in paths[indices[n]]]
        tip = max(central,key=lambda n:len(chains[indices[n]]),default=None)
    axial_path = chains[indices[tip]] if tip else []
    if tip and hips in axial_path:
        axial_path = axial_path[axial_path.index(hips):len(axial_path)-(1 if head else 0)]
    neck_rank = scores("Neck")
    necks = [n for n in axial_path[1:] if "neck" in stripped(n) and not AUX.search(stripped(n))]
    if necks:
        neck = max(necks, key=lambda n:neck_rank[indices[n]])
        assign(main, neck, "Neck")
    # Find a complete path before committing a label, so twist and terminal nodes
    # cannot substitute for a valid elbow/knee or change its side.
    used = set(main)
    for label, slots in CHAINS.items():
        expected_side = label[-1]
        arm = label.startswith("arm")
        values = [scores(s) for s in slots]
        if use_rules:
            lex = (
                (r"upper_?arm|up_?arm|(?<!fore)\barm\b|shldr|shoulder",
                 r"fore_?arm|lower_?arm|low_?arm|elbow", r"hand|wrist")
                if arm else (r"thigh|up_?leg|upper_?leg|hip", r"calf|shin|knee|low(er)?_?leg", r"foot|ankle"))
            for array, regex in zip(values, lex):
                array += .17*np.array([bool(re.search(regex,stripped(n))) for n in names])
        options = []
        candidates = [i for i,n in enumerate(names) if
                      (hips in paths[i] or not arm and pelvis_parent in paths[i]) and sides[i] in (None,expected_side)
                      and n not in used and not AUX.search(stripped(n))]
        candidate_set = set(candidates)
        for tip in candidates:
            available = [indices[n] for n in chains[tip][:-1] if indices[n] in candidate_set]
            for b, mid in enumerate(available):
                for start in available[:b]:
                    n = names[start]
                    mounted = [bone for bone in axial_path if bone in paths[start]]
                    if not any(sides[j] == expected_side for j in (start,mid,tip)):
                        continue
                    if allow_partial and any(
                            names[j] in named_roles and named_roles[names[j]] != slot
                            or slot in reverse and reverse[slot] != names[j]
                            for slot,j in zip(slots,(start,mid,tip))):
                        continue
                    if allow_partial and use_rules and any(s in reverse for s in slots) and any(
                            slot not in reverse and not re.search(token,stripped(names[j]))
                            for token,slot,j in zip(lex,slots,(start,mid,tip))):
                        continue
                    d1 = float(np.linalg.norm(points[start]-points[mid]))/stature
                    d2 = float(np.linalg.norm(points[mid]-points[tip]))/stature
                    if min(d1,d2) < .035 or max(d1,d2) > .70 or min(d1,d2)/max(d1,d2) < .26:
                        continue
                    gaps = len(chains[tip])-len(chains[start])-2
                    score = sum(v[j] for v,j in zip(values,(start,mid,tip))) - .09*gaps
                    if mounted and arm == (mounted[-1] == hips):
                        score -= .18
                    score -= .15*abs(np.log(d1/d2))
                    score += .04*sum(sides[j] == expected_side for j in (start,mid,tip))
                    options.append((float(score), (start,mid,tip)))
        options.sort(reverse=True)
        diagnostic["chains"][label] = [{"nodes":[names[i] for i in ids], "score":round(s,5)}
                                        for s,ids in options[:3]]
        if not options or options[0][0] < .50 or (len(options)>1 and options[0][0]-options[1][0]<.027):
            errors = diagnostic.setdefault("unresolved_chains", [])
            errors.append(label)
            if allow_partial:
                prefix = chains[pelvis][:-1]
                partial = [(reverse[s],s) for s in slots if s in reverse and
                           (hips in paths[indices[reverse[s]]] or
                            not arm and prefix and prefix[-1] in paths[indices[reverse[s]]]) and
                           reverse[s] not in used]
                if all(a in paths[indices[b]] for (a,_),(b,_) in zip(partial,partial[1:])):
                    for node, slot in partial:
                        assign(main, node, slot)
                        used.add(node)
            continue
        for j, slot in zip(options[0][1], slots):
            assign(main, names[j], slot)
            used.add(names[j])
    if diagnostic.get("unresolved_chains") and not allow_partial:
        return main, {**diagnostic, "error":"Ambiguous required chain"}
    # Optional anatomy uses recognizable names only, guarded by the selected path.
    back = {s:n for n,s in main.items()}
    extremities = ("Hand_L","Hand_R","Foot_L","Foot_R")
    if head and all(s in back for s in extremities) and sum(
            bool(re.fullmatch(r"tail_?\d+",stripped(n))) for n in names) >= 3:
        torso = points[indices[head]]-points[pelvis]
        support = points[[indices[back[s]] for s in extremities],1]
        if abs(torso[1]) < .45*np.linalg.norm(torso) and np.ptp(support) < .15*stature:
            return {}, {**diagnostic,"error":"Horizontal axial chain, tail and four same-height supports indicate a quadruped"}
    optional = {}
    for n,s in rules.items():
        if n in main or s in main.values():
            continue
        if s.startswith("Spine") and n not in axial_path or s == "motion_root" and n not in paths[pelvis]:
            continue
        if s in ("Neck","Head") or s in REQUIRED:
            continue
        if s.startswith("Clavicle_") and ("UpperArm_"+s[-1] not in back
                                           or n not in paths[indices[back["UpperArm_"+s[-1]]]]
                                           or n in axial_path):
            continue
        if s.startswith(("Toe_", "Ball_", "Heel_")) and back.get("Foot_"+s[-1]) not in paths[indices[n]]:
            continue
        if s == "HeadEnd" and (not head or head not in paths[indices[n]]):
            continue
        optional[n] = s
    if head and not any(s.startswith("Spine") for s in optional.values()):
        spine = [n for n in axial_path[1:] if n not in main and
                 re.search(r"spine|thorax|chest|abdomen|back", stripped(n))]
        if spine:
            optional[spine[0]] = "Spine1"
            if len(spine) > 1:
                optional[spine[-1]] = "Spine3"
    for side in "LR":
        limb = back.get(f"UpperArm_{side}")
        foot = back.get(f"Foot_{side}")
        for slot, eligible in (
                (f"Clavicle_{side}", [n for n in (chains[indices[limb]][:-1] if limb else ()) if n not in axial_path
                                      and re.search(r"clav|collar|shoulder|shorotate", stripped(n))]),
                (f"Toe_{side}", [n for n in names if foot in paths[indices[n]]
                                 and re.search(r"toe(?:s)?$",stripped(n))])):
            if slot in optional.values():
                continue
            valid = [n for n in eligible if n not in main and n not in optional
                     and not stripped(n).endswith(("_root","_eff"))]
            if valid:
                optional[valid[-1] if slot.startswith("Clavicle") else valid[0]] = slot
    main.update(optional)
    for n,s in optional.items():
        diagnostic["sources"][s] = "optional_named_path"
    if "motion_root" not in main.values() and chains[pelvis][0] not in main:
        main[chains[pelvis][0]] = "motion_root"
        diagnostic["sources"]["motion_root"] = "pelvis_ancestor"
    corrected = prefer_articulated_pelvis(skeleton,main)
    if corrected is not main:
        diagnostic["sources"]["Hips"] = "named_articulation_ancestor"
        diagnostic["sources"]["motion_root"] = "pelvis_ancestor"
        main = corrected
    return main, diagnostic


def load_examples(library, previous):
    with (previous/"comparison.csv").open(encoding="utf-8-sig",newline="") as stream:
        entries = list(csv.DictReader(stream))
    topology = {}
    for row in sorted(entries, key=lambda r:float(r["seconds"])):
        if row["status"] == "exported":
            topology.setdefault(row["topology"],row)
    result = []
    for row in topology.values():
        source = library / row["file"]
        folder = previous / "reports" / row["id"]
        motion = json.loads(next(folder.glob("*.motion.json")).read_text(encoding="utf-8"))
        if motion["source_sha256"] != file_hash(source):
            raise ValueError(f"Source hash changed: {source}")
        slots = motion["takes"][0]["source_slots"]
        with FbxFile(source) as f:
            skel = f.canonical_rest_skeleton()
        x, _, _, _ = features(skel)
        y = np.zeros((len(x), len(ROLES)))
        for slot,node in slots.items():
            if role(slot) in ROLES:
                y[skel.index[node],ROLES.index(role(slot))] = 1.
        if set(REQUIRED) <= slots.keys():
            result.append({"features":x, "labels":y, "family":family(skel), "file":row["file"],
                           "topology":row["topology"], "skeleton":skel, "slots":slots,
                           "reference_report":str(next(folder.glob("*.motion.json")).resolve())})
    return result


def train(library, previous, out):
    rows = load_examples(library, previous)
    groups = sorted({r["family"] for r in rows})
    out.mkdir(parents=True, exist_ok=True)
    weights = {f"excluded_{group}":fit([r for r in rows if r["family"] != group]) for group in groups}
    weights["all_families"] = fit(rows)
    archive = out/"joint-ranker.partial.npz"
    np.savez_compressed(archive, schema=np.asarray(SCHEMA), roles=np.asarray(ROLES), **weights)
    archive.replace(out/"joint-ranker.npz")
    evaluation = []
    for row in rows:
        skel = row["skeleton"]
        baseline = resolve(skel, allow_partial=True)[0]
        group = row["family"]
        hybrid, trace = infer(skel,weights[f"excluded_{group}"],use_relations=False)
        learned, pure_trace = infer(skel,weights[f"excluded_{group}"],use_rules=False)
        constrained, _ = infer(skel,np.zeros_like(weights[f"excluded_{group}"]),use_relations=False)
        expected = {s:row["slots"][s] for s in REQUIRED}
        def compare(value):
            candidate = {s:n for n,s in value.items()}
            return {"correct":sum(candidate.get(s) == n for s,n in expected.items()),
                    "mapped":sum(s in candidate for s in expected),
                    "errors":{s:{"expected":n,"got":candidate.get(s)} for s,n in expected.items()
                              if candidate.get(s)!=n}}
        evaluation.append({"file":row["file"], "family":group, "topology":row["topology"],
                           "reference_report":row["reference_report"], "reference_slots":expected,
                           "rules":compare(baseline), "constrained_rules":compare(constrained),
                           "hybrid":compare(hybrid), "learned":compare(learned),
                           "status":trace.get("error","mapped"),"model_only_status":pure_trace.get("error","mapped")})
    summary = {"schema":SCHEMA,"dataset":"one historical SDK-verified reference per exact topology, labels are silver",
               "families":groups,"topologies":len(rows),"labels_per_topology":len(REQUIRED),
               "weights_per_model":int(weights["all_families"].size),"held_out":evaluation,
               "totals":{method:{key:sum(r[method][key] for r in evaluation)
                                 for key in ("correct","mapped")}
                         for method in ("rules","constrained_rules","hybrid","learned")}}
    return summary
