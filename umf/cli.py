"""umf.cli - command line entry: CST / Profile / UMF / BVH / normalization."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .bvh import bvh_to_source, write_bvh
from .core import IDENTITY_Q, load_cst_template, q_axis_angle
from .io import UMFDocument, build_umf
from .mapping import auto_map
from .profile import CharacterProfile, ProfileStore, build_profile

BASE = Path(__file__).resolve().parents[1]
DATA_ROOT = BASE.parent / "umf-data"
PROFILES = DATA_ROOT / "profiles"
SAMPLES = DATA_ROOT / "samples"
SOURCE_ROOT = DATA_ROOT / "source"


def synth_walk(skel, frames: int = 90, fps: float = 30.0) -> dict:
    names = skel.names
    idx = skel.index
    J = len(skel.joints)
    cycle = 2.0 * math.pi * 3.0
    lr = np.tile(IDENTITY_Q, (frames, J, 1))
    rt = np.zeros((frames, 3))
    rr = np.tile(IDENTITY_Q, (frames, 1))
    for t in range(frames):
        ph = cycle * t / max(1, frames - 1)

        def setq(name, axis, deg):
            if name in idx:
                lr[t, idx[name]] = q_axis_angle(axis, math.radians(deg))

        rt[t] = [0.0, 0.0, 0.0]
        rr[t] = q_axis_angle("Y", 0.0)
        setq("Hips", "X", 2.0 * math.sin(ph))
        setq("Spine1", "X", 1.5 * math.sin(ph + 0.3))
        setq("Spine2", "Y", 3.0 * math.sin(ph))
        setq("Spine3", "Y", -3.0 * math.sin(ph))
        for side in ("L", "R"):
            off = 0.0 if side == "L" else math.pi
            sw = math.sin(ph + off)
            # stance: leg straight (contact), swing: thigh forward + knee bend
            setq(f"Thigh_{side}", "X", 24.0 * max(0.0, sw))
            setq(f"Calf_{side}", "X", 28.0 * max(0.0, -sw))
            setq(f"Foot_{side}", "X", -10.0 * max(0.0, sw))
            setq(f"UpperArm_{side}", "X", -20.0 * sw)
            setq(f"LowerArm_{side}", "X", 10.0 + 8.0 * max(0.0, sw))
    return {"local_rotation": lr, "root_translation": rt, "root_rotation": rr}


def cmd_cst(args) -> int:
    skel = load_cst_template("full", include_markers=True)
    print(f"CST {skel.template_id} joints={len(skel.joints)}")
    for i, j in enumerate(skel.joints):
        print(f"{i:3d} {j.name:16s} parent={str(j.parent):14s} tier={j.tier:5s} role={j.role}")
    return 0


def cmd_profile_build(args) -> int:
    if args.source_dir:
        from .source import load_source_dir
        src, motion, meta = load_source_dir(Path(args.source_dir))
        source_info = {"format": meta.get("format", "source_dir"),
                       "file": meta.get("source"), "joint_count": len(src.joints)}
    elif args.bvh:
        data = bvh_to_source(Path(args.bvh), unit_scale=args.unit_scale)
        src = data["source"]
        source_info = {"format": "bvh", "file": str(args.bvh),
                       "joint_count": len(src.joints)}
    else:
        print("need --bvh or --source-dir")
        return 2
    mapping, stats = auto_map(src)
    name = args.name or Path(args.bvh or args.source_dir).stem
    prof = build_profile(src, mapping, name=name, gender=args.gender,
                         height_m=args.height, source_info=source_info,
                         notes=["auto mapping: review mapping before production"])
    PROFILES.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else PROFILES / f"{prof.profile_id}.json"
    prof.save(out)
    print(f"[profile] saved {out}")
    print(f"  id={prof.profile_id} source_joints={len(src.joints)} mapped={len(mapping)}")
    print(f"  morphology: height={prof.morphology['height_m']}m gender={prof.morphology['gender']} "
          f"body_type={prof.morphology['body_type']} fingers={prof.morphology['has_fingers']} "
          f"toes={prof.morphology['has_toes']}")
    print(f"  limbs: {json.dumps(prof.morphology['limb_lengths_m'], ensure_ascii=False)}")
    if stats.get("unmapped_source"):
        print(f"  unmapped source joints: {stats['unmapped_source'][:12]}"
              f"{' ...' if len(stats['unmapped_source']) > 12 else ''}")
    return 0


def cmd_profile_list(args) -> int:
    store = ProfileStore(Path(args.dir) if args.dir else PROFILES)
    profs = store.list()
    if not profs:
        print("(no profiles)")
        return 0
    print(f"{'profile_id':48s} {'name':24s} {'gender':8s} {'height':7s} {'joints':6s} {'mapped':6s}")
    for p in profs:
        print(f"{p.profile_id:48s} {p.name:24s} {p.gender:8s} "
              f"{(p.morphology.get('height_m') or 0):7.2f} {len(p.cst_skeleton.joints):6d} {len(p.mapping):6d}")
    return 0


def cmd_profile_show(args) -> int:
    p = CharacterProfile.load(Path(args.path))
    print(json.dumps({
        "profile_id": p.profile_id, "name": p.name, "version": p.version,
        "template_id": p.template_id, "gender": p.gender, "fingerprint": p.fingerprint,
        "source": p.source, "morphology": p.morphology,
        "mapping_count": len(p.mapping), "mapping_stats": p.mapping_stats,
        "notes": p.notes,
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_profile_normalize(args) -> int:
    from .normalize import export_fbx_source, normalize_biped_profile
    source_dir = args.source_dir
    if args.fbx:
        outdir = SOURCE_ROOT / Path(args.fbx).stem
        print(f"[normalize] export FBX -> {outdir}")
        export_fbx_source(args.fbx, outdir, blender=args.blender, mayapy=args.mayapy,
                          fps=args.fps)
        source_dir = str(outdir)
    if not source_dir:
        print("need --source-dir or --fbx")
        return 2
    overrides = None
    if args.mapping_json:
        overrides = json.loads(Path(args.mapping_json).read_text(encoding="utf-8"))
    prof, path, sidecar = normalize_biped_profile(
        source_dir, name=args.name or Path(source_dir).name, height=args.height,
        gender=args.gender, mapping_overrides=overrides,
        out_path=Path(args.out) if args.out else None)
    print(f"[normalize] profile={path}")
    print(f"  mapping={len(prof.mapping)} synthesized={sidecar['synthesized']} "
          f"fingers={len(sidecar['finger_mapping'])}")
    print(f"  normalization={json.dumps(sidecar['normalization'], ensure_ascii=False)}")
    print(f"  normalized_source_dir={sidecar.get('normalized_source_dir')}")
    print(f"  morphology={json.dumps({k: prof.morphology.get(k) for k in ('height_m', 'body_type', 'has_fingers', 'has_toes')}, ensure_ascii=False)}")
    return 0


def cmd_convert(args) -> int:
    profile = CharacterProfile.load(Path(args.profile))
    if args.source_dir:
        from .source import load_source_dir
        src, motion_in, meta = load_source_dir(Path(args.source_dir))
        fps = float(meta.get("fps") or 30.0)
        source_meta = {"format": meta.get("format", "source_dir"), "file": meta.get("source")}
    elif args.bvh:
        data = bvh_to_source(Path(args.bvh), unit_scale=args.unit_scale)
        motion_in = {"local_rotation": data["local_rotation"],
                     "root_translation": data["root_translation"],
                     "root_rotation": data["root_rotation"]}
        fps = float(data["fps"])
        source_meta = {"format": "bvh", "file": str(args.bvh)}
    else:
        print("need --bvh or --source-dir")
        return 2
    cst_local = profile.apply_animation(motion_in["local_rotation"])
    motion = {"local_rotation": cst_local,
              "root_translation": motion_in["root_translation"],
              "root_rotation": motion_in["root_rotation"]}
    doc = build_umf(profile, motion, fps=fps, source_meta=source_meta)
    out = Path(args.out)
    doc.save(out)
    info = doc.info()
    print(f"[convert] saved {out}")
    print(f"  frames={info['frames']} fps={info['fps']} joints={info['joints']} "
          f"windows={info['contact_windows']}")
    print(f"  style={json.dumps(info['style'], ensure_ascii=False)}")
    return 0


def cmd_info(args) -> int:
    doc = UMFDocument.load(Path(args.umf))
    print(json.dumps(doc.info(), ensure_ascii=False, indent=2))
    return 0


def cmd_validate(args) -> int:
    doc = UMFDocument.load(Path(args.umf))
    errors = doc.validate()
    if errors:
        print("[validate] FAILED")
        for e in errors:
            print("  -", e)
        return 1
    print("[validate] OK")
    return 0


def cmd_export_bvh(args) -> int:
    doc = UMFDocument.load(Path(args.umf))
    skel = doc.skeleton()
    fps = doc.manifest["timebase"]["fps"]
    write_bvh(Path(args.out), skel, doc.local_rotation, doc.root_translation,
              doc.root_rotation, fps=fps)
    print(f"[export-bvh] {args.out}")
    return 0


def cmd_demo(args) -> int:
    sel = load_cst_template("core", include_markers=True)
    mapping = {j.name: j.name for j in sel.joints}
    prof = build_profile(sel, mapping, name="cst_reference_170",
                         gender="male", height_m=1.7,
                         source_info={"format": "cst_template"})
    PROFILES.mkdir(parents=True, exist_ok=True)
    prof.save(PROFILES / f"{prof.profile_id}.json")
    motion = synth_walk(prof.cst_skeleton, frames=90, fps=30.0)
    doc = build_umf(prof, motion, fps=30.0, source_meta={"format": "synthetic"})
    out = Path(args.out)
    doc.save(out)
    print(f"[demo] profile={prof.profile_id} umf={out}")
    print(f"  frames=90 windows={len(doc.manifest['contacts']['windows'])}")
    print(f"  style={json.dumps(doc.manifest['style']['params'], ensure_ascii=False)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="umf", description="UMF / CST / Profile tools")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("cst", help="show CST template")
    c.set_defaults(func=cmd_cst)

    sp = sub.add_parser("profile", help="Profile build/manage")
    spsub = sp.add_subparsers(dest="action", required=True)

    b = spsub.add_parser("build", help="build profile from BVH/source dir")
    b.add_argument("--bvh", default=None)
    b.add_argument("--source-dir", default=None)
    b.add_argument("--name", default=None)
    b.add_argument("--gender", default="neutral")
    b.add_argument("--height", type=float, default=None)
    b.add_argument("--unit-scale", type=float, default=1.0)
    b.add_argument("--out", default=None)
    b.set_defaults(func=cmd_profile_build)

    lst = spsub.add_parser("list", help="list profiles")
    lst.add_argument("--dir", default=None)
    lst.set_defaults(func=cmd_profile_list)

    sh = spsub.add_parser("show", help="show profile")
    sh.add_argument("--path", required=True)
    sh.set_defaults(func=cmd_profile_show)

    nn = spsub.add_parser("normalize", help="normalize arbitrary biped skeleton -> Profile")
    nn.add_argument("--source-dir", default=None)
    nn.add_argument("--fbx", default=None, help="export source dir from FBX (ASCII via Maya)")
    nn.add_argument("--name", default=None)
    nn.add_argument("--height", type=float, default=1.7)
    nn.add_argument("--gender", default="neutral")
    nn.add_argument("--mapping-json", default=None, help="manual mapping overrides {source: CST}")
    nn.add_argument("--out", default=None)
    nn.add_argument("--blender", default=None)
    nn.add_argument("--mayapy", default=None)
    nn.add_argument("--fps", type=float, default=30.0)
    nn.set_defaults(func=cmd_profile_normalize)

    cv = sub.add_parser("convert", help="BVH/source dir -> UMF (using profile)")
    cv.add_argument("--bvh", default=None)
    cv.add_argument("--source-dir", default=None)
    cv.add_argument("--profile", required=True)
    cv.add_argument("--unit-scale", type=float, default=1.0)
    cv.add_argument("--out", required=True)
    cv.set_defaults(func=cmd_convert)

    i = sub.add_parser("info", help="show UMF summary")
    i.add_argument("--umf", required=True)
    i.set_defaults(func=cmd_info)

    v = sub.add_parser("validate", help="validate UMF")
    v.add_argument("--umf", required=True)
    v.set_defaults(func=cmd_validate)

    e = sub.add_parser("export-bvh", help="UMF -> BVH")
    e.add_argument("--umf", required=True)
    e.add_argument("--out", required=True)
    e.set_defaults(func=cmd_export_bvh)

    d = sub.add_parser("demo", help="build reference profile + synthetic walk UMF")
    d.add_argument("--out", default=str(SAMPLES / "demo_walk.umf"))
    d.set_defaults(func=cmd_demo)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
