"""Freeze the approved FBX cohort and prepare independent animator review assignments."""
import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from fbxpipe.core import FbxFile, ticks_per_second
from product.workflow import fingerprint, validate_mapping
from rig_v2.mapping import family, infer, profile_match, signature
from rig_v2.native_cleanup import source_rig
from rig_v2.transfer import file_hash

ROOT = Path(__file__).resolve().parents[2]
SELECTION_DIGEST = "aee94a114f75343e5190bf89cd4e6a585105a46ec8d2c7e894c964f1f114413f"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    os.replace(temp, path)


def digest(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def graph_id(skeleton):
    children = defaultdict(list)
    for joint in skeleton.joints:
        children[joint.parent].append(joint.name)

    def tree(name):
        return "(" + "".join(sorted(tree(n) for n in children[name])) + ")"

    return digest("".join(sorted(tree(n) for n in children[None])))


def selections():
    library = ROOT / "new_animation_lib"
    with (library / "to_lib/动作清单.csv").open(encoding="utf-8-sig", newline="") as stream:
        archive = list(csv.DictReader(stream))
    quality = json.loads((ROOT / "retarget_anims/motion-quality-baseline.json").read_bytes())["clips"]
    indices = json.loads(Path(__file__).with_name("native-repair-cohort.json").read_bytes())
    selected = []
    for category, items in indices.items():
        for idx in items:
            if idx > 0:
                row = archive[idx - 1]
                path, expected, trajectory = (row[k] for k in ("来源相对路径", "SHA256", "主关节轨迹指纹"))
            else:
                path, expected, trajectory = quality[-idx - 1]["source"], None, None
            selected.append((category, idx, path, expected, trajectory))
    if digest("\n".join(sorted(x[2] for x in selected)) + "\n") != SELECTION_DIGEST:
        raise ValueError("The approved source paths have changed")
    return selected


def assign_groups(rows, identities):
    """Keep all known links together. Unknown performer/recording IDs require review."""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    links = {}
    for i, row in enumerate(rows):
        identity = identities.get(row["source"], {})
        stem = Path(row["source"]).stem.casefold()
        stem = re.sub(r"[_ -](?:mirrored?|mirror|loop|no_loop|retarget|resampled)$", "", stem)
        for field, value in (("name", stem), ("trajectory", row["trajectory"]),
                             ("actor", identity.get("actor")), ("recording", identity.get("recording"))):
            if value:
                key = (field, value)
                parent[root(i)] = root(links.setdefault(key, i))
        row["identity"] = identity
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row)
    counts = defaultdict(Counter)
    total = Counter(row["category"] for row in rows)
    portions = {"train": .6, "calibration": .2, "blind": .2}
    for group in sorted(groups.values(), key=lambda g: (-len(g), digest(min(r["source"] for r in g)))):
        members = Counter(r["category"] for r in group)
        split = max(portions, key=lambda s: sum(n*(total[k]*portions[s]-counts[s][k])
                                              for k, n in members.items()))
        counts[split].update(members)
        group_id = digest("\n".join(sorted(r["sha256"] for r in group)))
        for row in group:
            row.update(group=group_id, split=split)
    return {s: dict(c) for s, c in counts.items()}


def scan(output, identities):
    selected = selections()
    rows = []
    reviewed = json.loads(identities.read_bytes()) if identities else {}
    model = ROOT / "retarget_anims/joint-ranker-quality-v2.npz"
    with np.load(model, allow_pickle=False) as weights:
        for category, index, path, expected, trajectory in selected:
            file = ROOT / "new_animation_lib" / path
            sha = file_hash(file)
            if expected and expected.lower() != sha:
                raise ValueError(f"Source content changed: {path}")
            with FbxFile(file, motion_only=True) as scene:
                take = scene.take()
                ticks = scene.sample_ticks(take)
                sk = scene.canonical_rest_skeleton()
                mapping = profile_match(sk, weights)
                trace = {"method": "reviewed_topology"}
                if mapping is None:
                    mapping, trace = infer(sk, weights["all_families"], allow_partial=True)
                try:
                    validate_mapping(sk, mapping)
                    issue = None
                except ValueError as exc:
                    issue = str(exc)
                try:
                    source_rig(scene)
                    legacy = True
                except ValueError:
                    legacy = False
                row = dict(category=category, index=index, source=path, sha256=sha, trajectory=trajectory,
                           family=family(sk), topology=signature(sk), parent_tree=graph_id(sk),
                           fingerprint=fingerprint(sk), take=take.GetName(), takes=scene.stack_names(),
                           fps=str(scene.fps_fraction), ticks=ticks, ticks_per_second=ticks_per_second(),
                           meters_per_unit=scene.meters_per_unit, frames=len(ticks), mapping_issue=issue,
                           legacy_biped_mapping=legacy, mapping=mapping, mapping_evidence=trace,
                           observed_forefoot_nodes=[side for side in "LR" if "Ball_"+side in mapping.values()])
                rows.append(row)
    if len({r["sha256"] for r in rows}) != 240:
        raise ValueError("Expected 240 unique source FBX files")
    split_counts = assign_groups(rows, reviewed)
    tasks = []
    for category in sorted({r["category"] for r in rows}):
        group = sorted((r for r in rows if r["category"] == category), key=lambda r: digest(r["source"]))
        for i, row in enumerate(group):
            for reviewer in ("A", "B") if i < 6 else ("A",):
                task = dict(source=row["source"], sha256=row["sha256"], take=row["take"],
                            category=category, frames=row["frames"], assignment=reviewer,
                            skeleton_fingerprint=row["fingerprint"])
                tasks.append(task)
                dest = output / "annotations" / reviewer / (row["sha256"] + ".json")
                if not dest.exists():
                    write_json(dest, dict(**task, status="pending", reviewer=None, recording=None, actor=None,
                                          skeleton=dict(confirmed_mapping=None, axes={}, auxiliary=[]),
                                          metadata={k: [] for k in ("age","gender","played_age","body_state",
                                                                     "emotion","style","action")},
                                          surfaces=[], intervals=[], reference_fix=None))
    write_json(output / "manifest.json", dict(schema="native-repair-cohort@1", selection_digest=SELECTION_DIGEST,
               library=str(ROOT / "new_animation_lib"), ranker_sha256=file_hash(model), cases=rows))
    write_json(output / "review-queue.json", tasks)
    write_json(output / "inventory.json", dict(files=len(rows), frames=sum(r["frames"] for r in rows),
               named_topologies=len({r["topology"] for r in rows}), trees=len({r["parent_tree"] for r in rows}),
               unique_content=len({r["sha256"] for r in rows}), split_counts=split_counts,
               legacy_mapping_pass=sum(r["legacy_biped_mapping"] for r in rows),
               mapping_validation_pass=sum(r["mapping_issue"] is None for r in rows),
               missing_bilateral_forefoot=sum(len(r["observed_forefoot_nodes"]) != 2 for r in rows),
               identity_pending=sum(not r["identity"].get("recording") for r in rows),
               review_assignments=len(tasks), double_review=len(tasks)-len(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identities", type=Path, help="Reviewed recording and actor IDs keyed by source path")
    args = parser.parse_args()
    scan(args.output, args.identities)

