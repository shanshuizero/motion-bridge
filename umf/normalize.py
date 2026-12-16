"""umf.normalize - normalize an arbitrary biped skeleton and build a CharacterProfile.

Features:
  - unit/scale normalization: scale by height (default 1.7 m), ground the feet;
  - keep the source bind pose (do NOT force a T-pose);
  - CST mapping: auto_map + manual overrides;
  - synthesize missing joints: Spine2, HeadEnd, Heel, Ball;
  - partial finger mapping to CST std names;
  - output CharacterProfile + sidecar JSON with normalization details.

API:
  normalize_skeleton(skel, target_height=1.7) -> (Skeleton, info)
  normalize_biped_profile(source_dir, name, height=1.7, mapping_overrides=None,
                          gender="neutral", profile_dir=None, out_path=None)
  export_fbx_source(fbx_path, out_dir, blender=None, mayapy=None, fps=30.0)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .core import (IDENTITY_Q, Joint, Skeleton, derive_tpose, q_conj,
                   q_from_matrix, q_mul, q_norm, q_slerp, q_to_matrix)
from .mapping import auto_map, norm
from .profile import CharacterProfile, build_profile
from .source import load_source_dir

BASE = Path(__file__).resolve().parents[1]
DATA_ROOT = BASE.parent / "umf-data"
PROFILES = DATA_ROOT / "profiles"
SOURCE_ROOT = DATA_ROOT / "source"
TOOLS = BASE / "examples" / "tools"


# ---------------------------------------------------------------------------
# Skeleton normalization
# ---------------------------------------------------------------------------
def _fk_world(skel: Skeleton):
    worlds, pos = skel.fk()
    qs = {n: q_from_matrix(worlds[skel.index[n]][:3, :3]) for n in skel.names}
    return pos, qs


def _rebuild_from_world(skel: Skeleton, pos: np.ndarray,
                        qs: Dict[str, np.ndarray]) -> Skeleton:
    joints = []
    for j in skel.joints:
        p = j.parent
        if p is None:
            rt = np.asarray(pos[skel.index[j.name]], dtype=float)
            rq = np.asarray(qs[j.name], dtype=float)
        else:
            prq = np.asarray(qs[p], dtype=float)
            d = np.asarray(pos[skel.index[j.name]], dtype=float) - \
                np.asarray(pos[skel.index[p]], dtype=float)
            rt = q_to_matrix(q_conj(prq)) @ d
            rq = q_norm(q_mul(q_conj(prq), qs[j.name]))
        joints.append(Joint(name=j.name, parent=p, semantic=j.semantic,
                            side=j.side, role=j.role, skinning=j.skinning,
                            tier=j.tier, rest_t=rt, rest_q=rq))
    return Skeleton(joints, skel.template_id, skel.world)


def _height_ground(skel: Skeleton, pos: np.ndarray) -> Tuple[float, float, str]:
    top_names = [n for n in ("HeadEnd", "Head", "Neck") if n in skel.index]
    top = max(float(pos[skel.index[n]][1]) for n in top_names) if top_names else \
        float(pos[:, 1].max())
    foot_names = [n for n in skel.names
                  if any(k in n.lower() for k in ("foot_", "ball_", "toe_", "heel_"))]
    bottom = min((float(pos[skel.index[n]][1]) for n in foot_names),
                 default=float(pos[:, 1].min()))
    return top - bottom, bottom, (top_names[0] if top_names else "bbox")


def normalize_skeleton(skel: Skeleton, target_height: float = 1.7
                       ) -> Tuple[Skeleton, dict]:
    """Scale to target height and put feet on y=0; keep source bind rotations."""
    pos, qs = _fk_world(skel)
    hips = "Hips" if "Hips" in skel.index else None
    head = next((n for n in ("HeadEnd", "Head", "Neck") if n in skel.index), None)
    up_axis = "Y"
    if hips and head:
        v = np.asarray(pos[skel.index[head]]) - np.asarray(pos[skel.index[hips]])
        comp = [abs(v[0]), abs(v[1]), abs(v[2])]
        up_axis = "XYZ"[comp.index(max(comp))]
    height, bottom, top_name = _height_ground(skel, pos)
    scale = float(target_height) / max(height, 1e-6)
    newpos = np.array(pos, dtype=float)
    newpos[:, 0] *= scale
    newpos[:, 2] *= scale
    newpos[:, 1] = (newpos[:, 1] - bottom) * scale
    newskel = _rebuild_from_world(skel, newpos, qs)
    info = {
        "source_height_m": round(float(height), 4),
        "target_height_m": round(float(target_height), 4),
        "scale": round(float(scale), 5),
        "ground_shift_m": round(float(bottom), 5),
        "up_axis": up_axis,
        "height_reference": top_name,
    }
    return newskel, info


# ---------------------------------------------------------------------------
# Finger mapping
# ---------------------------------------------------------------------------
CST_FINGER = {"thumb": "Thumb", "index": "Index", "middle": "Middle",
              "ring": "Ring", "pinky": "Pinky"}


def map_fingers(source: Skeleton) -> Dict[str, str]:
    """Map existing finger chains to CST std names; partial chains are allowed."""
    out: Dict[str, str] = {}
    for n in source.names:
        ln = norm(n)
        low = n.lower()
        if re.search(r"(^|[ _.\-])l($|[ _.\-\d])|left", low):
            side = "L"
        elif re.search(r"(^|[ _.\-])r($|[ _.\-\d])|right", low):
            side = "R"
        else:
            continue
        biped = re.fullmatch(r"bip\d+_[lr]_finger([0-4])([12])?", ln)
        if biped:
            digit, segment = biped.groups()
            base = ("Thumb", "Index", "Middle", "Ring", "Pinky")[int(digit)]
            out[n] = f"{base}{1 + int(segment or 0)}_{side}"
            continue
        m = re.search(r"(thumb|index|middle|ring|pinky)", ln)
        if m:
            base = CST_FINGER[m.group(1)]
            km = re.search(r"(?:^|_)(\d+)(?:_|$)", ln) or re.search(r"(\d+)$", ln)
            seg = int(km.group(1)) if km else 1
            if 1 <= seg <= 3:
                out[n] = f"{base}{seg}_{side}"
            continue
        # e.g. bone_Left_Finger01/02, 11/12, 21/22 -> Index/Middle/Ring chains
        fm = re.search(r"finger(\d)(\d)", ln)
        if fm:
            grp, seg = int(fm.group(1)), int(fm.group(2))
            if grp < 4 and 1 <= seg <= 3:
                base = ("Index", "Middle", "Ring", "Pinky")[grp]
                out[n] = f"{base}{seg}_{side}"
    return out


# ---------------------------------------------------------------------------
# CST synthesis
# ---------------------------------------------------------------------------
def _synthesize_cst(profile: CharacterProfile, source: Skeleton) -> List[str]:
    cst = profile.cst_skeleton
    if cst is None:
        return []
    pos, qs = _fk_world(cst)
    idx = cst.index
    syn: List[str] = []
    srcpos, _ = _fk_world(source)
    mapped = set(profile.mapping.values())

    if "Spine2" in idx and "Spine2" not in mapped:
        p1, p3 = "Spine1", "Spine3"
        if p1 in idx and p3 in idx:
            pos[idx["Spine2"]] = (np.asarray(pos[idx[p1]]) + np.asarray(pos[idx[p3]])) * 0.5
            qs["Spine2"] = q_norm(q_slerp(np.asarray(qs[p1]), np.asarray(qs[p3]), 0.5))
            syn.append("Spine2")

    if "HeadEnd" in idx and "HeadEnd" not in mapped:
        head = "Head"
        if head in idx:
            top = float(srcpos[source.index["Head"]][1]) if "Head" in source.index else \
                float(pos[idx[head]][1])
            pos[idx["HeadEnd"]] = np.array([pos[idx[head]][0], top + 0.02, pos[idx[head]][2]])
            qs["HeadEnd"] = IDENTITY_Q.copy()
            syn.append("HeadEnd")

    for S in ("L", "R"):
        key = f"Heel_{S}"
        if key in idx and key not in mapped:
            foot, ball = f"Foot_{S}", f"Ball_{S}"
            if foot in idx and ball in idx:
                f = np.asarray(pos[idx[foot]])
                b = np.asarray(pos[idx[ball]])
                fwd = b - f
                fwd[1] = 0
                n = np.linalg.norm(fwd)
                if n > 1e-9:
                    fwd /= n
                pos[idx[key]] = np.array([f[0] - fwd[0] * 0.07, 0.0, f[2] - fwd[2] * 0.07])
                qs[key] = IDENTITY_Q.copy()
                syn.append(key)

    for S in ("L", "R"):
        key = f"Ball_{S}"
        if key in idx and key not in mapped:
            foot, toe = f"Foot_{S}", f"Toe_{S}"
            if foot in idx and toe in idx:
                f = np.asarray(pos[idx[foot]])
                t = np.asarray(pos[idx[toe]])
                pos[idx[key]] = f + (t - f) * 0.72
                qs[key] = qs.get(foot, IDENTITY_Q.copy())
                syn.append(key)

    newcst = _rebuild_from_world(cst, pos, qs)
    profile.cst_skeleton = newcst
    tp = derive_tpose(newcst)
    profile.tpose = {n: [round(float(x), 7) for x in q] for n, q in tp.items()}
    return syn


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------
def normalize_biped_profile(source_dir: str | Path, name: str, height: float = 1.7,
                            mapping_overrides: Optional[Dict[str, str]] = None,
                            gender: str = "neutral",
                            profile_dir: Optional[Path] = None,
                            out_path: Optional[Path] = None
                            ) -> Tuple[CharacterProfile, Path, dict]:
    src, motion, meta = load_source_dir(Path(source_dir))
    norm_src, norm_info = normalize_skeleton(src, target_height=height)
    mapping, stats = auto_map(norm_src)
    if mapping_overrides:
        for s, c in mapping_overrides.items():
            if s in norm_src.index:
                mapping[s] = c
    fingers = map_fingers(norm_src)
    prof = build_profile(norm_src, mapping, name=name, gender=gender,
                         height_m=height,
                         source_info={"format": meta.get("format", "source_dir"),
                                      "file": meta.get("source", str(source_dir)),
                                      "normalized": True},
                         notes=[f"normalized scale={norm_info['scale']}",
                                f"ground_shift={norm_info['ground_shift_m']}",
                                f"fingers_mapped={len(fingers)}"])
    syn = _synthesize_cst(prof, norm_src)
    prof.mapping_stats = {**stats, "finger_mapped": fingers, "synthesized": syn,
                          "normalization": norm_info}
    prof.morphology["source_height_m"] = norm_info["source_height_m"]
    prof.morphology["normalized_scale"] = norm_info["scale"]
    prof.morphology["has_fingers"] = len(fingers) > 0
    if out_path is None:
        pd = Path(profile_dir) if profile_dir else PROFILES
        pd.mkdir(parents=True, exist_ok=True)
        out_path = pd / f"{prof.profile_id}.json"
    prof.save(Path(out_path))
    # 归一化 source dir：便于后续 convert 直接使用（根位移同步缩放）
    norm_dir = SOURCE_ROOT / (Path(source_dir).name + "_normalized")
    _write_normalized_source(norm_src, motion, meta, norm_dir, norm_info["scale"])
    sidecar = {"profile": str(out_path), "name": name,
               "normalization": norm_info, "mapping": prof.mapping,
               "finger_mapping": fingers, "synthesized": syn,
               "warnings": [], "source_dir": str(source_dir),
               "normalized_source_dir": str(norm_dir)}
    Path(str(out_path).replace(".json", ".normalize.json")).write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
    return prof, Path(out_path), sidecar


def _write_normalized_source(skel: Skeleton, motion: dict, meta: dict,
                             out_dir: Path, scale: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "skeleton.json").write_text(
        json.dumps(skel.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    root_t = np.asarray(motion["root_translation"], dtype=np.float64) * float(scale)
    np.savez_compressed(
        out_dir / "motion.npz",
        local_rotation=np.asarray(motion["local_rotation"], dtype=np.float32),
        root_translation=root_t.astype(np.float32),
        root_rotation=np.asarray(motion["root_rotation"], dtype=np.float32),
    )
    m = dict(meta)
    m["normalized_from"] = meta.get("source", "")
    m["scale"] = float(scale)
    (out_dir / "meta.json").write_text(
        json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# FBX -> source dir (Blender bridge; ASCII FBX via Maya)
# ---------------------------------------------------------------------------
def _find_blender() -> str:
    for p in (os.environ.get("BLENDER_EXE"),
              r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"):
        if p and Path(p).exists():
            return p
    raise FileNotFoundError("Blender not found; set BLENDER_EXE or --blender")


def _find_mayapy() -> Optional[str]:
    for ver in ("2024", "2025", "2026", "2027"):
        p = Path(rf"C:\Program Files\Autodesk\Maya{ver}\bin\mayapy.exe")
        if p.exists():
            return str(p)
    return None


def _is_ascii_fbx(path: Path) -> bool:
    head = path.read_bytes()[:64].decode("latin-1", errors="ignore")
    return head.lstrip().startswith("; FBX")


def export_fbx_source(fbx_path: str | Path, out_dir: str | Path,
                      blender: Optional[str] = None,
                      mayapy: Optional[str] = None,
                      fps: float = 30.0) -> Path:
    fbx = Path(fbx_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    input_fbx = fbx
    if _is_ascii_fbx(fbx):
        mayapy = mayapy or _find_mayapy()
        if not mayapy:
            raise RuntimeError("ASCII FBX requires Maya mayapy for binary conversion")
        tmp_bin = out / (fbx.stem + "_binary.fbx")
        script = TOOLS / "maya_export_yinyang2.py"
        cmd = [mayapy, str(script), "--", str(fbx), str(tmp_bin)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Maya conversion failed:\n{proc.stdout}\n{proc.stderr}")
        input_fbx = tmp_bin
    blender = blender or _find_blender()
    patch = DATA_ROOT / "metahuman" / "patch_fbx_light.py"
    exporter = TOOLS / "blender_export_source.py"
    cmd = [blender, "-b", "--factory-startup", "--python", str(patch),
           "--python", str(exporter), "--", str(input_fbx), str(out), str(fps)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Blender export failed:\n{proc.stdout}\n{proc.stderr}")
    return out
