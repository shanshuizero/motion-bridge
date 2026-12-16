"""Independent, reproducible evaluation on explicitly reviewed fixtures."""
from pathlib import Path

import numpy as np

from fbxpipe.core import FbxFile
from fbxpipe.solver import CHAINS, SLOTS, angle, matrices
from rig_v2.mapping import REQUIRED, ROLES, SCHEMA, features, fit, infer, role, signature
from rig_v2.transfer import file_hash


def evaluated_cases(data, minimum):
    """Separate labels by independent family and reject duplicate inputs."""
    from .workflow import read_json
    manifest = Path(data["manifest"]).resolve(strict=True)
    content = read_json(manifest)
    rows = content["cases"]
    seen, splits = set(),{}
    for row in rows:
        group, split = row["family"],row["split"]
        if split not in {"train","calibration","blind"} or splits.setdefault(group,split) != split:
            raise ValueError(f"家族必须只出现在一个数据划分：{group}")
        if not row.get("reviewer") or not row.get("label_source"):
            raise ValueError("独立评估要求每个样例具有确认者和标注依据")
        p = (manifest.parent/row["input"]).resolve(strict=True)
        sha = file_hash(p)
        if sha in seen or row["sha256"] != sha:
            raise ValueError(f"输入重复或文件指纹变化：{p}")
        seen.add(sha)
        row["path"] = p
    if not rows or not {"train","calibration","blind"} <= set(splits.values()):
        raise ValueError("评估需要训练、校准和盲测样例")
    return manifest, rows, {"cases":len(rows),"families":len(splits),"sample_target_met":len(rows)>=minimum,
                            "families_by_split":{s:sorted(k for k,v in splits.items() if v==s) for s in set(splits.values())}}


def mapping_evaluation(data, output):
    from .workflow import MODELS, validate_mapping
    manifest, rows, counts = evaluated_cases(data,120)
    topologies, structural_groups = set(),{}
    for row in rows:
        with FbxFile(row["path"], motion_only=True) as file:
            skeleton = file.canonical_rest_skeleton()
        identity = signature(skeleton)
        children = {n:[] for n in skeleton.names}
        for joint in skeleton.joints:
            if joint.parent is not None:
                children[joint.parent].append(joint.name)
        def shape(n):
            return "("+ "".join(sorted(shape(c) for c in children[n])) +")"
        tree = "".join(sorted(shape(j.name) for j in skeleton.joints if j.parent is None))
        if structural_groups.setdefault(tree,row["split"])!=row["split"]:
            raise ValueError("改名或同结构骨架跨越了训练和评估划分")
        if identity in topologies:
            raise ValueError(f"同一拓扑出现多次：{row['input']}")
        topologies.add(identity)
        expected = validate_mapping(skeleton,row["mapping"])
        x,_,_,_ = features(skeleton)
        labels = np.zeros((len(x),len(ROLES)))
        for slot,node in expected.items():
            if role(slot) in ROLES:
                labels[skeleton.index[node],ROLES.index(role(slot))] = 1.
        row.update(skeleton=skeleton, features=x, labels=labels, expected=expected)
    weights = fit([r for r in rows if r["split"]=="train"])
    with np.load(MODELS/"joint-ranker-quality-v2.npz",allow_pickle=False) as baseline:
        old = baseline["all_families"]
    def measure(row, model):
        result, trace = infer(row["skeleton"],model,allow_partial=True,use_relations=False)
        try:
            slots = validate_mapping(row["skeleton"],result)
        except ValueError:
            slots = {}
        scores = [c[0]["score"]-c[1]["score"] for c in trace["chains"].values() if len(c)>1]
        expected = {s:n for s,n in row["expected"].items() if s in (*REQUIRED,"Head","Neck","motion_root")}
        chain_truth = {k:all(slots.get(s)==expected[s] for s in chain) for k,chain in CHAINS.items()
                       if all(s in expected for s in chain)}
        return {"confidence":min(scores,default=0.),"labels":len(expected),
                "mapped":sum(s in slots for s in expected),"correct":sum(slots.get(s)==n for s,n in expected.items()),
                "critical_errors":[s for s,n in expected.items() if s in slots and slots[s]!=n],
                "chain_correct":chain_truth,"chains":{k:min(len(v),3) for k,v in trace["chains"].items()}}
    scored = [{k:r[k] for k in ("input","family","split","label_source","reviewer")} |
              {"baseline":measure(r,old),"candidate":measure(r,weights)} for r in rows if r["split"]!="train"]
    def total(method, split, cutoff):
        scope = [r[method] for r in scored if r["split"]==split]
        active = [v for v in scope if v["confidence"]>=cutoff]
        labels,mapped,correct = sum(v["labels"] for v in scope),sum(v["mapped"] for v in active),sum(v["correct"] for v in active)
        return {"labeled_slots":labels,"mapped":mapped,"correct":correct,"precision":correct/mapped if mapped else None,
                "coverage":mapped/labels if labels else None,"review_rate":(labels-mapped)/labels if labels else None,
                "complete_topologies":sum(v["correct"]==v["labels"] for v in active),
                "correct_chains":sum(sum(v["chain_correct"].values()) for v in active),
                "labeled_chains":sum(len(v["chain_correct"]) for v in scope)}
    cuts, metrics = {},{}
    for method in ("baseline","candidate"):
        options = sorted({r[method]["confidence"] for r in scored if r["split"]=="calibration"})
        valid = [c for c in options if (total(method,"calibration",c)["precision"] or 0.) >= .99]
        threshold = min(valid) if valid else float("inf")
        cuts[method] = threshold
        metrics[method] = {s:total(method,s,threshold) for s in ("calibration","blind")}
    summary = metrics["candidate"]["blind"]
    # Resample complete held-out families to expose correlated topology errors.
    families = counts["families_by_split"]["blind"]
    blocks = [[r["candidate"] for r in scored if r["split"]=="blind" and r["family"]==g
               and r["candidate"]["confidence"]>=cuts["candidate"]] for g in families]
    counts_by_family = np.array([[sum(r[k] for r in b) for k in ("correct","mapped")] for b in blocks])
    if summary["mapped"]:
        samples = counts_by_family[np.random.default_rng(42).integers(len(blocks),size=(2000,len(blocks)))].sum(axis=1)
        summary["family_bootstrap_precision_95"] = np.quantile(samples[samples[:,1]>0,0]/samples[samples[:,1]>0,1],[.025,.975]).tolist()
    counts["independent_structures"]=len(structural_groups)
    adopted = counts["sample_target_met"] and len(structural_groups)>=120 and counts["families"]>=12 and (summary["precision"] or 0)>=.99 and (
        (summary["coverage"] or 0)>(metrics["baseline"]["blind"]["coverage"] or 0))
    np.savez_compressed(output/"joint-ranker.npz",all_families=weights,roles=np.asarray(ROLES),schema=SCHEMA,
                        threshold=cuts["candidate"],manifest_sha256=file_hash(manifest))
    return {"stage":"mapping","candidate_ready":adopted,"counts":counts,"metrics":metrics,"cases":scored,
            "thresholds":{k:v if np.isfinite(v) else None for k,v in cuts.items()}}


def contact_features(solver):
    clock = solver["timestamps"]
    ankles = solver["fk_positions_m"][:,[SLOTS.index(s) for s in ("Foot_L","Foot_R")]]
    speed = np.linalg.norm(np.gradient(ankles,clock,axis=0),axis=-1)
    floor = np.min(ankles[...,1],axis=0)
    basis = matrices(solver["foot_orientation_xyzw"])
    legs = [list(CHAINS).index(f"leg_{s}") for s in "LR"]
    knee = solver["limb_plane_normal"][:,legs]
    pelvis = np.linalg.norm(np.gradient(solver["root_displacement_m"],clock,axis=0),axis=-1)
    return np.stack((ankles[...,1]-floor,speed,basis[:,:,1,2],knee[:,:,0],knee[:,:,1],knee[:,:,2],
                     np.broadcast_to(pelvis[:,None],speed.shape)),axis=-1)


def match_event_times(actual, predicted, tolerance_s=.1):
    """Maximum ordered matches within tolerance, then minimum total timing error."""
    from bisect import bisect_left, bisect_right
    # Each prefix stores its best (count, negative error, backpointer).
    tree = [(0, 0., -1)] * (len(predicted) + 1)
    history = []

    def best(prefix):
        result = (0, 0., -1)
        while prefix:
            result = max(result, tree[prefix])
            prefix -= prefix & -prefix
        return result

    for observed in actual:
        pending = []
        for j in range(bisect_left(predicted, observed-tolerance_s),
                       bisect_right(predicted, observed+tolerance_s)):
            count, score, previous = best(j)
            error = abs(observed-predicted[j])
            history.append((error, previous))
            pending.append((j+1, (count+1, score-error, len(history)-1)))
        for pos, value in pending:
            while pos < len(tree):
                tree[pos] = max(tree[pos], value)
                pos += pos & -pos
    errors = []
    cursor = best(len(predicted))[2]
    while cursor >= 0:
        error, cursor = history[cursor]
        errors.append(float(error))
    return errors[::-1]


def contact_metrics(rows, key):
    names = ("air","heel","flat","forefoot")
    confusion = np.zeros((4,4),int)
    timing = []
    actual_total = predicted_total = 0
    for row in rows:
        truth, prediction, times = row["phase"],row[key],row["clock"]
        for leg in range(2):
            gt, pred = truth[:,leg],prediction[:,leg]
            use = gt >= 0
            np.add.at(confusion,(gt[use],pred[use]),1)
            boundaries = np.flatnonzero(np.diff(np.r_[False, use, False]))
            for start, stop in boundaries.reshape(-1, 2):
                segment = times[start:stop]
                for direction in (1, -1):
                    actual, estimate = [
                        segment[1:][np.diff((v[start:stop] > 0).astype(int)) == direction]
                        for v in (gt, pred)
                    ]
                    actual_total += len(actual)
                    predicted_total += len(estimate)
                    timing.extend(match_event_times(actual, estimate))
    hits = confusion.diagonal()
    total = confusion.sum(axis=0)+confusion.sum(axis=1)
    return {"phases":names,"confusion":confusion.tolist(),
            "macro_f1":float(np.mean(2*hits[total>0]/total[total>0])) if total.any() else None,
            "contact_events":actual_total,"matched_events":len(timing),"event_match_tolerance_ms":100,
            "missed_event_candidates":actual_total-len(timing),"extra_events":predicted_total-len(timing),
            "event_recall":len(timing)/actual_total if actual_total else None,
            "event_precision":len(timing)/predicted_total if predicted_total else None,
            "transition_median_ms":float(np.median(timing)*1000) if timing else None}


def orientation_metrics(manifest, rows):
    intervals = {}
    for row in rows:
        if not row.get("orientation"):
            continue
        clock = row["clock"]
        with np.load(manifest.parent/row["orientation"],allow_pickle=False) as tracks:
            if not np.array_equal(tracks["time"],clock):
                raise ValueError("姿态标注须对应相同的源时间戳")
            for name in ("pole","sole","palm"):
                if name+"_truth" not in tracks:
                    continue
                truth,observation,candidate = [tracks[f"{name}_{suffix}"] for suffix in ("truth","raw","filtered")]
                valid = tracks[name+"_valid"].astype(bool)
                valid &= np.isfinite(truth).all(axis=-1)&np.isfinite(observation).all(axis=-1)&np.isfinite(candidate).all(axis=-1)
                valid &= np.minimum.reduce([np.linalg.norm(v,axis=-1) for v in (truth,observation,candidate)])>1e-8
                near = tracks.get(name+"_near_extension",np.zeros_like(valid)).astype(bool)
                paired = valid[1:]&valid[:-1]
                values = intervals.setdefault(name,{"raw":[],"filtered":[],"pairs":0,"near":0,
                                                    "near_valid":0,"raw_extra":0,"filtered_extra":0})
                values["pairs"] += int(paired.sum())
                values["near"] += int(near.sum())
                values["near_valid"] += int((near&valid).sum())
                true_turn = angle(truth[1:],truth[:-1])
                for key,vector in (("raw",observation),("filtered",candidate)):
                    values[key].extend(angle(truth[valid],vector[valid]).tolist())
                    turn = angle(vector[1:],vector[:-1])
                    values[key+"_extra"] += int(((turn>60.)&(true_turn<30.)&paired).sum())
    return {k:{"common_samples":len(v["raw"]),"common_pairs":v["pairs"],
               "near_extension_coverage":v["near_valid"]/v["near"] if v["near"] else None,
               **{mode:{"p95_deg":float(np.percentile(v[mode],95)) if v[mode] else None,
                        "additional_jumps_per_10000_pairs":1e4*v[mode+"_extra"]/v["pairs"] if v["pairs"] else None}
                  for mode in ("raw","filtered")}} for k,v in intervals.items()}


def evidence_evaluation(data, output):
    from .workflow import read_json
    manifest,rows,counts = evaluated_cases(data,240)
    for row in rows:
        with np.load(row["path"],allow_pickle=False) as solver:
            clock = solver["timestamps"]
            row.update(clock=clock,x=contact_features(solver),baseline=2*solver["foot_inferred_plant"].astype(int))
        labels = read_json(manifest.parent/row["labels"])
        phase = np.asarray(labels["phase"],int)
        if phase.shape != row["baseline"].shape or not np.isin(phase,[-1,0,1,2,3]).all():
            raise ValueError(f"接触标注与原始采样时钟不匹配：{row['input']}")
        row["phase"] = phase
    training = [r for r in rows if r["split"]=="train"]
    x = np.concatenate([r["x"][r["phase"]>=0] for r in training])
    y = np.concatenate([r["phase"][r["phase"]>=0] for r in training])
    if set(y) != {0,1,2,3}:
        raise ValueError("训练划分必须覆盖四种已知接触相位")
    mean,scale = x.mean(axis=0),np.maximum(x.std(axis=0),1e-6)
    design = np.c_[np.ones(len(x)),np.clip((x-mean)/scale,-8,8)]
    labels = np.eye(4)[y]
    weights = np.zeros((design.shape[1],4))
    for _ in range(200):
        logits = design @ weights
        p = np.exp(logits-logits.max(axis=-1,keepdims=True))
        weights -= .1*(design.T@(p/p.sum(axis=-1,keepdims=True)-labels)/len(y)+.001*weights)
    for row in rows:
        x = np.clip((row["x"]-mean)/scale,-8,8)
        raw = x@weights[1:] + weights[0]
        row["candidate"] = raw.argmax(axis=-1)
        # Suppress isolated sub-40ms disagreement while preserving genuine transitions.
        prev,next_ = row["candidate"][:-2],row["candidate"][2:]
        center = row["candidate"][1:-1]
        flicker = (prev==next_)&(prev!=center)&(np.diff(row["clock"])[1:,None]<.04)
        center[flicker] = prev[flicker]
    blind = [r for r in rows if r["split"]=="blind"]
    metrics = {key:contact_metrics(blind,key) for key in ("candidate","baseline")}
    candidate = metrics["candidate"]
    np.savez_compressed(output/"contact-model.npz",schema="motion-bridge.contact@1",weights=weights,mean=mean,scale=scale,
                        manifest_sha256=file_hash(manifest))
    adopted = counts["sample_target_met"] and candidate["macro_f1"] is not None and (
        candidate["macro_f1"]>(metrics["baseline"]["macro_f1"] or 0)) and (
        candidate["transition_median_ms"] is not None and candidate["transition_median_ms"]<=33)
    return {"stage":"evidence","counts":counts,"candidate_ready":adopted,"metrics":metrics,
            "independent_orientation":orientation_metrics(manifest,blind)}


def pose_evaluation(data, output):
    """Measure the frozen contact windows and independent SDK/DCC readback."""
    from .workflow import read_json
    manifest = Path(data["manifest"]).resolve(strict=True)
    cases = []
    for case in read_json(manifest)["cases"]:
        quality = read_json(manifest.parent/case["quality"])
        with np.load(manifest.parent/case["points"],allow_pickle=False) as packet:
            points,clock = packet["positions_m"],packet["times"]
            before_lock = packet["before_lock_m"] if "before_lock_m" in packet else None
        if points.ndim!=3 or points.shape[0]!=len(clock) or points.shape[-1]!=3 or np.any(np.diff(clock)<=0):
            raise ValueError("目标三维轨迹和时间轴不匹配")
        windows = []
        for w in case["windows"]:
            first,last,j = w["first"],w["last"],w["point"]
            if not (0<=first<last-1 and last<=len(clock) and 0<=j<points.shape[1]):
                raise ValueError("接触窗口需要至少两个源样本")
            def slip(p):
                displacement = np.diff(p[first:last,j][:,[0,2]],axis=0)
                speed = np.linalg.norm(displacement,axis=1)/np.diff(clock[first:last])
                return float(np.sqrt(np.mean(speed**2)))
            windows.append({**w,"rms_mps":slip(points),"before_lock_rms_mps":slip(before_lock) if before_lock is not None else None})
        worst = max((w["rms_mps"] for w in windows if w["phase"]=="stable"),default=None)
        cases.append({"name":case["name"],"windows":windows,"stable_contact_pass":None if worst is None else worst<=.05,
                      "writeback":quality.get("fbx_readback",quality.get("fit"))})
    return {"stage":"target","cases":cases}


def evaluate(data, output, progress):
    from .workflow import write_json
    work = {"mapping":mapping_evaluation,"evidence":evidence_evaluation,"target":pose_evaluation}[data["stage"]]
    progress(.15,"运行独立评估")
    result = work(data,output)
    write_json(output/"evaluation.json",result)
    return result
