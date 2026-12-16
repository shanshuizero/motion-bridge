"""Reingest and calibrate diverse source FBXs into side-by-side review pairs."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from fbxpipe.advanced import retarget_mesh
from fbxpipe.core import FbxFile
from fbxpipe.library import file_hash, ingest, write_json
from fbxpipe.pipeline import DEFAULT_STANDARD_BUNDLE


CASES = (
    "workbench/filtering_animation/walk.fbx", "running/run_stop.fbx", "running/run_start.fbx",
    "running/run_turn_l.fbx", "jumping/flip.fbx", "jumping/back_flip.fbx",
    "28_pick_up_and_lift/ntsc_pickingup1.fbx", "32_dance/ntsc_dancing1.fbx",
    "30_standing_conversation_and_address/ntsc_question_time.fbx", "environment_movements/hopping.fbx",
    "environment_movements/stand_yoyo.fbx", "grapple_and_throw/throw_ball.fbx",
)

LONG_CASES = (
    "grapple_and_throw/throw_ball.fbx",
    "05_seated_dialogue/ntsc_interview_seated_conversation.fbx",
    "27_move_around/ntsc_train_not_holding.fbx",
    "30_standing_conversation_and_address/ntsc_political_address2.fbx",
    "athletic_locomotion/canoeing.fbx",
    "32_dance/ntsc_dancing5.fbx",
    "athletic_locomotion/skiing.fbx",
    "environment_movements/spectator.fbx",
    "running_2/run4_jshh_2.fbx",
    "character_sits/drunk_ws3.fbx",
    "walk_cycles/old_f_wlk2.fbx",
)


def per_frame_csv(path, arrays, prefix):
    with np.load(arrays, allow_pickle=False) as archive, path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("frame", "source_time_s", "pose_rms_before_m", "pose_rms_after_m", "worst_after_landmark",
                         "worst_after_m", "penetration_before_m", "penetration_after_m", "iterations"))
        names, clock, valid, before, after, ground0, ground1, iterations = (
            archive[f"{prefix}_{key}"] for key in ("landmarks", "timestamps_s", "valid", "error_before_m", "error_after_m",
                                                     "ground_penetration_before_m", "ground_penetration_after_m", "iterations"))
        for i, (time, keep, raw, final, p0, p1, steps) in enumerate(zip(clock,valid,before,after,ground0,ground1,iterations)):
            if keep.any():
                worst = np.argmax(np.where(keep, final, -1.))
                writer.writerow((i, time, np.sqrt(np.mean(raw[keep]**2)), np.sqrt(np.mean(final[keep]**2)),
                                 names[worst], final[worst], p0, p1, steps))


def run_case(source, out, standard, guide):
    name = source.stem
    try:
        with TemporaryDirectory(prefix=f".{name}-", dir=out) as temp:
            staging = Path(temp)
            with FbxFile(source) as f:
                biped = any(b.name.startswith("Bip001 ") for b in f.bones)
            capture = ingest(source, standard, staging / "intake", body_only=True, tpose_reference=guide if biped else None)
            if len(capture) != 1 or not capture[0]["verified"]:
                raise ValueError(f"Expected a verified single-take input for the comparison suite: {capture}")
            take = capture[0]["take"]
            pack = Path(capture[0]["umf"])
            target_file = staging / f"{name}.retarget.fbx"
            result = retarget_mesh(source, standard / "native_bind.fbx", pack / "profile.json", target_file,
                                   take_name=take, standard_path=standard, body_only=True,
                                   solver_mode="full_body_ik", calibrate_pose=True)
            fit = result["pose_calibration"][0]
            assets = (out / f"{name}.source.fbx", out / target_file.name, out / "reports" / name)
            if any(asset.exists() for asset in assets):
                raise FileExistsError(f"Review output already exists for {name}")
            source_copy = staging / assets[0].name
            copyfile(source, source_copy)
            if file_hash(source) != file_hash(source_copy):
                raise RuntimeError("Copied source differs from the original FBX")
            reports = staging / "reports"
            reports.mkdir()
            for key in ("trajectory_report", "trajectory_curves", "pose_report", "pose_curves"):
                data = Path(result[key])
                data.rename(reports / data.name)
                result[key] = str(assets[2] / data.name)
            per_frame_csv(reports / "frames.csv", reports / Path(result["pose_curves"]).name, fit["array_prefix"])
            result["output"] = str(assets[1])
            write_json(reports / "quality.json", result)
            capture[0]["umf"] = str(assets[2] / "intake" / pack.name)
            write_json(staging / "intake" / "intake.json", {"source": str(source), "takes": capture})
            (staging / "intake").rename(reports / "intake")
            reports.rename(assets[2])
            source_copy.rename(assets[0])
            target_file.rename(assets[1])
        row = {"clip": name, "source": str(source), "source_fbx": assets[0].name, "target_fbx": assets[1].name,
               "report": str(assets[2].relative_to(out) / "quality.json"), "take": take,
               "seconds": capture[0]["source_span_s"][1]-capture[0]["source_span_s"][0],
               "frames": capture[0]["frames"], "fps": result["fps"], "landmarks": len(fit["landmarks"]),
               "calibrated_frames": fit["calibrated_frames"], "pose_before_m": fit["before_rms_m"],
               "pose_after_m": fit["after_rms_m"], "windows": len(fit["contact_windows"]),
               "source_reference_mode": fit["source_reference_mode"],
               "first_pose_direction_mean_deg": float(np.mean([value["first_frame"] for value in
                   fit["raw_link_directions_deg"].values() if value["first_frame"] is not None])),
               **{f"before_{k}": v for k,v in fit["contact_before"].items()},
               **{f"after_{k}": v for k,v in fit["contact_after"].items()},
               "max_attachment_error_m": result["attachment_quality"][0]["max_non_root_offset_error_m"]}
        print(f"{name}: {row['frames']} frames, pose RMS {row['pose_before_m']:.4f} -> {row['pose_after_m']:.4f} m", flush=True)
        return row
    except (ValueError, KeyError, TypeError, IndexError, RuntimeError, ArithmeticError, OSError) as error:
        print(f"{name}: {type(error).__name__}: {error}", flush=True)
        return {"clip": name, "source": str(source), "error": f"{type(error).__name__}: {error}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--standard", type=Path, default=DEFAULT_STANDARD_BUNDLE)
    parser.add_argument("--guide", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--suite", choices=("regression", "long"), default="regression")
    args = parser.parse_args()
    out, standard, guide = args.output.resolve(), args.standard.resolve(), args.guide.resolve()
    (out / "reports").mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        cases = LONG_CASES if args.suite == "long" else CASES
        tasks = [executor.submit(run_case, args.library.resolve()/case, out, standard, guide) for case in cases]
        results = [task.result() for task in tasks]
    success = [row for row in results if "error" not in row]
    write_json(out / "comparison.json", {"completed": len(success), "requested": len(results), "cases": results})
    if success:
        with (out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(success[0]))
            writer.writeheader()
            writer.writerows(success)
    return int(len(success) != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
