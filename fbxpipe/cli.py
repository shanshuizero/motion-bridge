"""fbxpipe.cli - pure FBX SDK pipeline commands.

Run from motion-bridge with GDesktop310:
  D:\\GAT\\Python\\GDesktop310\\.venv\\Scripts\\python.exe -m fbxpipe.cli cst-info ...
  ... profile ...
  ... retarget ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fbxpipe.advanced import MESH_TARGET, retarget_mesh
from fbxpipe.library import analyze_umf, build_standard, ingest, verify_solver_archive
from fbxpipe.solver import MODES
from fbxpipe.pipeline import (DEFAULT_STANDARD_BUNDLE, MODULES, STANDARD_BIND_FBX, build_cst_world, build_profile_from_fbx,
                              cst_info_from_fbx, inspect_retargeted_fbx, retarget_fbx)


def cmd_cst_info(args) -> int:
    info = cst_info_from_fbx(args.target, args.out, tier=args.tier)
    print(f"[cst-info] {args.out}")
    print(f"  cst_joints={info['cst_joint_count']} fbx_bones={info['bone_count_fbx']} "
          f"symmetry_max={info['symmetry_max_non_lateral_m']}")
    return 0


def cmd_profile(args) -> int:
    prof, path, sidecar = build_profile_from_fbx(args.fbx, args.name, height=args.height,
                                                 out_path=args.out)
    print(f"[profile] {path}")
    print(f"  joints={len(prof.source_skeleton.joints)} mapped={len(prof.mapping)} "
          f"synth={sidecar['synthesized']} fingers={len(sidecar['finger_mapping'])}")
    print(f"  normalization={json.dumps(sidecar['normalization'], ensure_ascii=False)}")
    return 0


def cmd_retarget(args) -> int:
    summary = retarget_fbx(args.source, args.target or STANDARD_BIND_FBX, args.profile,
                           args.out, out_json=args.summary, take_name=args.take, solver_mode=args.solver)
    print(f"[retarget] {args.out}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_retarget_mesh(args) -> int:
    standard = args.standard
    if standard is None and args.mesh_target is None and (DEFAULT_STANDARD_BUNDLE / "native_bind.fbx").is_file():
        standard = DEFAULT_STANDARD_BUNDLE
    working_bind = Path(standard) / "native_bind.fbx" if standard else MESH_TARGET
    target = args.mesh_target or (working_bind if working_bind.is_file() else MESH_TARGET)
    res = retarget_mesh(args.source, target, args.profile, args.out,
                        all_takes=not args.first_take,
                        ground=args.ground_lock, extend=args.extend, take_name=args.take,
                        keep_target_takes=args.keep_target_takes, standard_path=standard, solver_mode=args.solver,
                        body_only=args.body_only, calibrate_pose=args.calibrate_pose,
                        motion_direct=args.motion_direct, target_profile_path=args.target_profile)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.summary:
        Path(args.summary).write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    return 0


def cmd_preview(args) -> int:
    from fbxpipe.preview import make_preview
    r = make_preview(args.source, args.out, args.profile, args.modules, args.png)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    return 0


def cmd_inspect(args) -> int:
    if args.umf:
        from fbxpipe.solver import load_controls
        from umf.io import UMFDocument
        folder = Path(args.umf)
        doc = UMFDocument.load(folder)
        result = doc.info()
        if (folder / "solver.npz").exists():
            controls = load_controls(folder)
            result["solver_arrays"] = {key: list(a.shape) for key, a in controls.items()}
            result["solver_validation"] = json.loads((folder / "solver_validation.json").read_text(encoding="utf-8"))
            for label in ("tpose_comparison", "strict_pose_quality", "trajectory", "target_fit"):
                report = folder / f"{label}.json"
                if report.is_file():
                    result[label] = json.loads(report.read_text(encoding="utf-8"))
    else:
        result = inspect_retargeted_fbx(args.fbx)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_build_standard(args) -> int:
    print(json.dumps(build_standard(args.target, args.modules, args.out), ensure_ascii=False, indent=2))
    return 0


def cmd_ingest(args) -> int:
    overrides = json.loads(Path(args.mapping).read_text(encoding="utf-8-sig")) if args.mapping else None
    result = ingest(args.input, args.standard, args.out, take=args.take, skeleton=args.skeleton,
                    overrides=overrides, reference_frame=args.reference_frame, source_profile=args.profile,
                    unit_scale=args.unit_scale, z_up=args.z_up, tpose_reference=args.tpose_reference,
                    body_only=args.body_only)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(any(not take["verified"] for take in result))


def cmd_analyze(args) -> int:
    print(json.dumps(analyze_umf(args.umf, args.out), ensure_ascii=False, indent=2))
    return 0


def cmd_verify_solver(args) -> int:
    _, report = verify_solver_archive(args.umf)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["verified"] else 1


def cmd_apply(args) -> int:
    from fbxpipe.edit import apply_job
    print(json.dumps(apply_job(args.job), ensure_ascii=False, indent=2))
    return 0


def cmd_batch(args) -> int:
    batch_path = Path(args.jobs).resolve()
    jobs = json.loads(batch_path.read_text(encoding="utf-8-sig"))
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Batch must contain a nonempty list of tasks")
    def relative(value):
        return str(batch_path.parent / value)
    from fbxpipe.edit import apply_job
    from fbxpipe.library import write_json
    results = []
    for index, entry in enumerate(jobs):
        operation = entry.get("operation") if isinstance(entry, dict) else None
        try:
            if operation == "apply":
                result = apply_job(relative(entry["job"]))
            elif operation == "ingest":
                standard = relative(entry["standard"]) if entry.get("standard") else DEFAULT_STANDARD_BUNDLE
                result = ingest(relative(entry["input"]), standard, relative(entry["out"]),
                                take=entry.get("take"), skeleton=entry.get("skeleton"),
                                overrides=entry.get("mapping"), reference_frame=entry.get("reference_frame"),
                                source_profile=relative(entry["profile"]) if entry.get("profile") else None,
                                unit_scale=entry.get("unit_scale", 1.0), z_up=entry.get("z_up", False),
                                tpose_reference=relative(entry["tpose_reference"]) if entry.get("tpose_reference") else None,
                                body_only=entry.get("body_only", False))
            else:
                raise ValueError(f"Unknown batch operation {operation!r}")
            ok = operation != "ingest" or all(take["verified"] for take in result)
            results.append({"index": index, "operation": operation, "ok": ok, "result": result})
        except (ValueError, KeyError, TypeError, RuntimeError, OSError, AssertionError, IndexError) as exc:
            results.append({"index": index, "operation": operation, "ok": False, "task": entry, "error": str(exc)})
    report = {"jobs": str(batch_path), "results": results}
    if args.summary:
        write_json(args.summary, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(any(not item["ok"] for item in results))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fbxpipe", description="Pure FBX SDK pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("cst-info", help="extract CST info from MetaHuman T-pose FBX")
    c.add_argument("--target", default=str(STANDARD_BIND_FBX))
    c.add_argument("--tier", default="full", choices=["core", "std", "full"])
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_cst_info)

    pr = sub.add_parser("profile", help="normalized profile from arbitrary biped FBX")
    pr.add_argument("--fbx", required=True)
    pr.add_argument("--name", required=True)
    pr.add_argument("--height", type=float, default=1.7)
    pr.add_argument("--out", default=None)
    pr.set_defaults(func=cmd_profile)

    r = sub.add_parser("retarget", help="retarget animation FBX to MetaHuman standard FBX")
    r.add_argument("--source", required=True)
    r.add_argument("--target", default=None)
    r.add_argument("--profile", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--summary", default=None)
    r.add_argument("--take", help="exact source take name")
    r.add_argument("--solver", choices=MODES, default="limb_ik")
    r.set_defaults(func=cmd_retarget)

    rm = sub.add_parser("retarget-mesh",
                        help="retarget and merge animation into the original mesh MetaHuman FBX")
    rm.add_argument("--source", required=True)
    rm.add_argument("--mesh-target", help="target FBX, defaults to the standard bundle's native bind or the male 170 original")
    rm.add_argument("--profile", help="optional source mapping Profile with --motion-direct")
    rm.add_argument("--target-profile", help="confirmed mapping Profile for the target FBX")
    rm.add_argument("--standard", help="use the canonical T-pose bundle built by build-standard")
    rm.add_argument("--out", required=True)
    rm.add_argument("--summary", default=None)
    rm.add_argument("--first-take", action="store_true", help="only current animation stack")
    rm.add_argument("--take", help="exact source take name")
    rm.add_argument("--keep-target-takes", action="store_true", help="preserve existing target takes")
    rm.add_argument("--no-ground-lock", dest="ground_lock", action="store_false")
    rm.add_argument("--ground-lock", dest="ground_lock", action="store_true")
    rm.set_defaults(ground_lock=False)
    rm.add_argument("--solver", choices=MODES, default="limb_ik")
    rm.add_argument("--body-only", action="store_true", help="solve body motion and preserve finger, toe and forefoot channels")
    rm.add_argument("--calibrate-pose", action="store_true", help="fit source landmarks and contacts after body-only full-body IK")
    rm.add_argument("--motion-direct", action="store_true", help="solve body motion directly on the target bind, with full pose calibration")
    rm.add_argument("--extend", default="full", choices=["core", "std", "full"])
    rm.set_defaults(func=cmd_retarget_mesh)

    pv = sub.add_parser("preview", help="source vs retargeted preview PNG (PIL, no DCC)")
    pv.add_argument("--source", required=True)
    pv.add_argument("--out", required=True, help="retargeted FBX")
    pv.add_argument("--profile", required=True)
    pv.add_argument("--modules", default=str(MODULES))
    pv.add_argument("--png", required=True)
    pv.set_defaults(func=cmd_preview)

    i = sub.add_parser("inspect", help="inspect a retargeted FBX")
    inputs = i.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--fbx")
    inputs.add_argument("--umf")
    i.set_defaults(func=cmd_inspect)

    standard = sub.add_parser("build-standard", help="create a MetaHuman reference bundle")
    standard.add_argument("--target", default=str(STANDARD_BIND_FBX), help="native FBX, using the authored rest on the default base rig")
    standard.add_argument("--modules", default=str(MODULES))
    standard.add_argument("--out", required=True)
    standard.set_defaults(func=cmd_build_standard)

    intake = sub.add_parser("ingest", help="convert FBX, GLB/glTF or BVH takes to MetaHuman UMF")
    intake.add_argument("--input", required=True)
    intake.add_argument("--standard", default=str(DEFAULT_STANDARD_BUNDLE))
    intake.add_argument("--out", required=True)
    intake.add_argument("--take")
    intake.add_argument("--skeleton")
    intake.add_argument("--mapping", help="JSON map from source node names to CST slots")
    intake.add_argument("--profile", help="reuse a confirmed source Profile")
    intake.add_argument("--reference-frame", type=int, help="FBX sample index to record as the reference pose")
    intake.add_argument("--tpose-reference", help="reference FBX for the strict source T-pose")
    intake.add_argument("--body-only", action="store_true", help="project only torso, head, shoulders and main limb channels")
    intake.add_argument("--unit-scale", type=float, default=1.0, help="BVH units to meters")
    intake.add_argument("--z-up", action="store_true", help="BVH in Z-up coordinates")
    intake.set_defaults(func=cmd_ingest)

    analysis = sub.add_parser("analyze", help="write a local UMF style report")
    analysis.add_argument("--umf", required=True)
    analysis.add_argument("--out")
    analysis.set_defaults(func=cmd_analyze)

    verify = sub.add_parser("verify-solver", help="replay the three solvers against the native NPZ observations")
    verify.add_argument("--umf", required=True)
    verify.set_defaults(func=cmd_verify_solver)

    apply = sub.add_parser("apply", help="apply a UMF edit to a new take in a target FBX copy")
    apply.add_argument("--job", required=True)
    apply.set_defaults(func=cmd_apply)

    batch = sub.add_parser("batch", help="run independent ingest and apply tasks from JSON")
    batch.add_argument("--jobs", required=True)
    batch.add_argument("--summary")
    batch.set_defaults(func=cmd_batch)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
