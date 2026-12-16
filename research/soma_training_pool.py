"""Assemble reviewed SOMA training cases with their original capture/generation provenance."""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np

from fbxpipe.core import FbxFile
from product.workflow import validate_mapping
from research.native_labels import expand
from research.native_repair_corpus import write_json
from rig_v2.native_evidence import measure, temporal_features
from rig_v2.transfer import file_hash


def build(selection,folder):
    rows=json.loads(selection.read_bytes())["cases"]
    cases=[]
    actors=set()
    counts=Counter()
    recordings=set()
    sources=set()
    for task in rows:
        card_path=(selection.parent/task["reference"]).resolve(strict=True)
        card=json.loads(card_path.read_bytes())
        pool=card["pool"]
        if pool not in ("real_soma","generated_soma"):
            raise ValueError("Unsupported SOMA data pool")
        recording=card["recording"]
        if (pool,recording) in recordings or card["source_sha256"] in sources:
            raise ValueError("Mirror/retarget duplicate of a selected recording")
        recordings.add((pool,recording))
        sources.add(card["source_sha256"])
        if (card["readback"]["canonical_position_max_m"]>.001 or card["readback"]["max_rotation_deg"]>1 or
                card["readback"]["max_direction_deg"]>1):
            raise ValueError("SOMA reference missed the FK readback threshold")
        source=card_path.with_name("reference.fbx")
        sha=file_hash(source)
        if sha!=card["reference_sha256"]:
            raise ValueError("Converted reference changed")
        label=json.loads((selection.parent/task["annotation"]).read_bytes())
        if label.get("recording")!=recording:
            raise ValueError("Recording identity differs from the reviewed source")
        observed=set(card["measured_joints"])
        with FbxFile(source,motion_only=True) as file:
            stack=file.take(label["take"])
            sk=file.canonical_rest_skeleton()
            mapping=label["skeleton"]["confirmed_mapping"]
            validate_mapping(sk,mapping)
            mapping={n:s for n,s in mapping.items() if n in observed}
            packet=measure(file,stack,sk,mapping)
            # Digit completions can be present as static nodes in the source hierarchy.
            # Mask all orientation components that rely on an unobserved child.
            for col,side in enumerate("LR"):
                for j,name in enumerate(("Foot_"+side,"Hand_"+side)):
                    root=next((n for n,s in mapping.items() if s==name),None)
                    descendants=[n for n in sk.names if root and root in sk.chain(n)[:-1]]
                    authored=[n for n in descendants if n in card["joint_order"]]
                    if not authored or any(n not in observed for n in authored):
                        packet["axis_valid"][col,j]=False
            expected=dict(source=label["source"],sha256=sha,take=stack.GetName(),frames=len(packet["ticks"]))
            truth=expand(label,expected)
            if truth is None:
                raise ValueError("SOMA reference requires reviewed labels")
            folder.mkdir(parents=True,exist_ok=True)
            destination=folder/(sha+".npz")
            np.savez_compressed(destination,features=temporal_features(packet),labels=truth,
                                timestamps=packet["timestamps"],feature_version="native-evidence@2")
        if pool=="real_soma" and label.get("actor"):
            actors.add(label["actor"])
        counts[(pool,task["stratum"])]+=1
        cases.append(dict(pool=pool,recording=recording,actor=label.get("actor"),reviewer=label["reviewer"],
                          reference=str(card_path),split="train",features=destination.name,
                          features_sha256=file_hash(destination),stratum=task["stratum"]))
    write_json(folder/"external.json",dict(cases=cases,unique_real_actors=len(actors),
               counts=[dict(pool=p,stratum=s,recordings=n) for (p,s),n in sorted(counts.items())]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    build(args.selection,args.output)

