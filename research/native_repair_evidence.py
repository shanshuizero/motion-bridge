"""Export per-frame source evidence for the frozen local repair dataset."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import tempfile
import numpy as np

from fbxpipe.core import FbxFile
from product.workflow import validate_mapping
from research.native_repair_corpus import write_json
from rig_v2.native_evidence import measure, temporal_features
from rig_v2.native_cleanup import mapped_source_rig
from rig_v2.transfer import file_hash


def one_case(args):
    library, output, row = args
    path = library / row["source"]
    report = dict(source=row["source"], sha256=row["sha256"])
    try:
        if file_hash(path) != row["sha256"]:
            raise ValueError("Source hash changed")
        with FbxFile(path, motion_only=True) as scene:
            sk = scene.canonical_rest_skeleton()
            validate_mapping(sk, row["mapping"])
            stack = scene.take(row["take"])
            packet = measure(scene, stack, sk, row["mapping"])
            if list(packet["ticks"]) != row["ticks"]:
                raise ValueError("Sample clock changed")
            try:
                mapped_source_rig(scene, sk, row["mapping"])
                report["contact_rig_issue"] = None
            except ValueError as error:
                report["contact_rig_issue"] = str(error)
            features = temporal_features(packet)
            if not np.isfinite(features).all():
                raise ValueError("Nonfinite training features")
            dest = output / (row["sha256"]+".npz")
            with tempfile.NamedTemporaryFile(dir=output, suffix=".npz", delete=False) as stream:
                temporary = Path(stream.name)
            try:
                np.savez_compressed(temporary, **packet, features=features, source_sha256=row["sha256"],
                                    take=row["take"], feature_version="native-evidence@2")
                temporary.replace(dest)
            finally:
                temporary.unlink(missing_ok=True)
            report.update(frames=len(features), fields=features.shape[-1], leg_length_m=packet["leg_length_m"],
                          axes=packet["axis_sources"].tolist())
    except (ValueError, RuntimeError, OSError) as error:
        report["error"] = str(error)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    folder = args.manifest.parent / "evidence"
    folder.mkdir(exist_ok=True)
    jobs = [(Path(manifest["library"]),folder,r) for r in manifest["cases"]]
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(one_case, jobs))
    write_json(args.manifest.parent/"evidence-report.json",records)
    print("Verified",sum("error" not in r for r in records),"of",len(records),flush=True)
    return int(any("error" in r for r in records))


if __name__ == "__main__":
    raise SystemExit(main())

