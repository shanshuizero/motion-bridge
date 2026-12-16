"""Build the default rig, ingest real clips and verify each solver's skinned FBX."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fbxpipe.advanced import retarget_mesh
from fbxpipe.alignment import CHAINS, canonical_axes
from fbxpipe.core import FbxFile, t_from_fbx_matrix, ticks_per_second, time_from_ticks
from fbxpipe.library import build_standard, ingest, verify_solver_archive, write_json
from fbxpipe.pipeline import MODULES, STANDARD_BIND_FBX
from fbxpipe.solver import MODES, Rig, angle, unit
from umf.profile import CharacterProfile


CASES = ("workbench/filtering_animation/walk.fbx", "running/run_stop.fbx",
         "jumping/flip.fbx", "character_sits/drunk_ws3.fbx")


def verify_axes(folder, matrices, slots):
    report = {}
    spec = json.loads((folder / "solver_rig.json").read_text(encoding="utf-8"))
    for chain, labels in CHAINS.items():
        reference = canonical_axes(chain)
        for slot, child in zip(labels, labels[1:]):
            a, b = (matrices[slots[label]] for label in (slot, child))
            direction = float(angle(b[:3, 3]-a[:3, 3], reference[:, 0]))
            axes = a[:3, :3] @ np.asarray(spec["joints"][slot]["anatomical_axes"])
            axis_error = float(np.max(np.abs(axes-reference)))
            if direction > .01 or axis_error > 1e-5:
                raise RuntimeError(f"T-pose axis validation failed for {folder}/{slot}: {direction}, {axis_error}")
            report[slot] = {"direction_deg": direction, "max_axis_error": axis_error}
    return report


def compare(controls, positions, rig):
    stats, arrays = {}, {}
    for k, chain in enumerate(CHAINS):
        source = controls["limb_points_m"][:, k]
        target = positions[:, k*3:k*3+3] @ rig.basis
        src, dst = unit(np.diff(source, axis=1)), unit(np.diff(target, axis=1))
        src_n, dst_n = np.cross(src[:, 0], src[:, 1]), np.cross(dst[:, 0], dst[:, 1])
        eligible = controls["limb_pole_observed"][:, k].astype(bool)
        represented = np.linalg.norm(dst_n, axis=-1) > 1e-6
        pole = angle(src_n, dst_n)
        direction = angle(src, dst).max(axis=1)
        flexion = np.abs(angle(src[:, 0], src[:, 1]) - angle(dst[:, 0], dst[:, 1]))
        src_step = angle(src[:-1], src[1:]).max(axis=1)
        dst_step = angle(dst[:-1], dst[1:]).max(axis=1)
        adjacent = eligible & represented
        stats[chain] = {"pole_frames": int(eligible.sum()), "missing_poles": int((eligible & ~represented).sum()),
                        "inverted_poles": int((adjacent & (pole > 90)).sum()),
                        "max_pole_deg": float(pole[adjacent].max(initial=0)), "max_segment_deg": float(direction.max()),
                        "max_flexion_error_deg": float(flexion.max()),
                        "moving_frames_source": int((src_step > .01).sum()),
                        "moving_frames_output": int((dst_step > .01).sum()),
                        "max_extra_segment_step_deg": float(np.maximum(dst_step-src_step, 0).max(initial=0))}
        arrays.update({f"{chain}_source_points_m": source, f"{chain}_output_points_m": target,
                       f"{chain}_pole_deg": np.where(adjacent, pole, np.nan), f"{chain}_segment_deg": direction,
                       f"{chain}_flexion_error_deg": flexion})
    return stats, arrays


def validate(library, output, only=None):
    standard = output / "standard"
    if not standard.is_dir():
        build_standard(STANDARD_BIND_FBX, MODULES, standard)
    profile = CharacterProfile.load(standard / "profile.json")
    target = standard / "native_bind.fbx"
    with FbxFile(target) as fb:
        rig = Rig(fb.canonical_rest_skeleton(), profile.mapping)
    results, maya = [], []
    for rel in CASES:
        raw = (library / rel).resolve()
        if only and raw.stem != only:
            continue
        folder = output / raw.stem
        intake = ingest(raw, standard, folder / "intake")
        if len(intake) != 1 or not intake[0]["verified"]:
            raise RuntimeError(f"Unverified input {raw}: {intake}")
        take = intake[0]["take"]
        source = Path(intake[0]["umf"])
        controls, replay = verify_solver_archive(source)
        if not replay["verified"]:
            raise RuntimeError(f"Archived replay failed for {source}")
        write_json(folder / "replay_from_archive.json", replay)
        print(f"Source replay passed for {raw.stem}, {take}, {len(controls['timestamps'])} samples", flush=True)
        with np.load(source / "aligned_tpose.npz", allow_pickle=False) as aligned:
            matrices = dict(zip(aligned["joint_names"], aligned["world_matrices"]))
        source_profile = CharacterProfile.load(source / "profile.json")
        slots = {slot: node for node, slot in source_profile.mapping.items()}
        write_json(folder / "tpose_axes.json", verify_axes(source, matrices, slots))
        for mode in MODES:
            path = (folder / (mode + ".fbx")).resolve()
            report = retarget_mesh(raw, target, source / "profile.json", path,
                                   standard_path=standard, take_name=take, solver_mode=mode)
            measured = json.loads(Path(report["trajectory_report"]).read_text(encoding="utf8"))["takes"][0]["fit"]
            if mode != "fk":
                for chain, data in measured["chains"].items():
                    assert data.get("fit_passed"), (mode, chain, data)
                    if chain.startswith("arm"):
                        assert max(data["max_arm_anatomical_fit_deg"]) <= 1., (mode, chain, data)
            slots = [slot for chain in CHAINS.values() for slot in chain]
            with FbxFile(path) as fb:
                stack = fb.take(take)
                fb.set_stack(stack)
                ticks = fb.sample_ticks(stack)
                nodes = [fb.bone_by_name[rig.slots[s]].node for s in slots]
                times = list(map(time_from_ticks, ticks))
                positions = np.array([[t_from_fbx_matrix(n.EvaluateGlobalTransform(t)) for n in nodes] for t in times])
                positions = positions @ fb.axis_to_canonical().T * fb.meters_per_unit
            time = np.asarray(ticks) / ticks_per_second()
            if not np.array_equal(time, controls["timestamps"]):
                raise RuntimeError(f"Timebase changed for {path}")
            stats, arrays = compare(controls, positions, rig)
            if mode != "fk" and any(s["inverted_poles"] or s["missing_poles"] or s["max_segment_deg"] > .1
                    or s["max_pole_deg"] > 1 for s in stats.values()):
                raise RuntimeError(f"Limb fidelity failed for {path}: {stats}")
            report["limbs"] = stats
            write_json(path.with_suffix(".quality.json"), report)
            np.savez_compressed(path.with_suffix(".comparison.npz"), timestamps=time, slots=slots,
                                fbx_readback_world_m=positions, **arrays)
            for chain, measured in stats.items():
                results.append({"clip": raw.stem, "mode": mode, "chain": chain, "frames": len(time), **measured})
            maya.append({"name": f"{raw.stem}/{mode}", "path": str(path), "animated": True,
                         "nodes": [rig.slots[s] for s in slots],
                         "samples": [{"index": int(i), "time_since_start": float(time[i] - time[0]),
                                      "positions_m": positions[i].tolist()}
                                     for i in np.unique(np.linspace(0, len(time)-1, 5, dtype=int))]})
            print(f"Verified {raw.stem}/{mode}: {report['quality'][0]['max_position_m']:.3g} m SDK readback",
                  flush=True)
    suffix = "-" + only if only else ""
    with (output / f"comparison{suffix}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    write_json(output / f"maya_expected{suffix}.json", maya)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", choices=[Path(case).stem for case in CASES])
    args = parser.parse_args()
    validate(args.library.resolve(), args.output.resolve(), args.only)
