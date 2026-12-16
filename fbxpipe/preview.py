"""fbxpipe.preview - DCC-free retarget comparison preview (PIL)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fbxpipe.core import FbxFile
from umf.core import IDENTITY_Q, load_cst_template
from umf.profile import CharacterProfile


def _source_cst_positions(source_fbx: Path, profile: CharacterProfile):
    sf = FbxFile(str(source_fbx))
    raw = sf.skeleton()
    local, root_t, root_r, frames = sf.sample_local_rotations(raw)
    scale = float(profile.mapping_stats.get("normalization", {}).get("scale", 1.0))
    cst = profile.apply_animation(local)
    _, pos = profile.cst_skeleton.fk_sequence(cst, root_t * scale, root_r)
    sf.close()
    return pos, frames


def _target_core_positions(out_fbx: Path, modules: Path, frames: List[int]):
    f = FbxFile(str(out_fbx))
    data, all_frames = f.sample_world(frames)
    slots = json.loads(Path(modules).read_text(encoding="utf-8"))["cst_slots"]
    tpl = load_cst_template("core", include_markers=True)
    out = {}
    for j in tpl.joints:
        name = slots.get(j.name) or ("root" if j.name == "motion_root" else None)
        if name and name in data:
            out[j.name] = data[name]["p"]
    f.close()
    return out, all_frames


def make_preview(source_fbx: Path, out_fbx: Path, profile_path: Path,
                 modules: Path, out_png: Path):
    out_png = Path(out_png)
    prof = CharacterProfile.load(Path(profile_path))
    src_pos, frames = _source_cst_positions(Path(source_fbx), prof)
    tgt_pos, all_frames = _target_core_positions(Path(out_fbx), Path(modules), frames)
    n = min(len(frames), src_pos.shape[0], len(next(iter(tgt_pos.values()))))
    idx = [0, n // 3, 2 * n // 3, n - 1]
    tpl = load_cst_template("core", include_markers=True)
    edges = [(j.name, j.parent) for j in tpl.joints if j.parent]
    # direction error over shared segments
    segs = [("UpperArm_L", "LowerArm_L"), ("LowerArm_L", "Hand_L"),
            ("UpperArm_R", "LowerArm_R"), ("LowerArm_R", "Hand_R"),
            ("Thigh_L", "Calf_L"), ("Calf_L", "Foot_L"),
            ("Thigh_R", "Calf_R"), ("Calf_R", "Foot_R"),
            ("Spine1", "Spine2"), ("Spine2", "Spine3"), ("Spine3", "Neck")]
    errs = []
    for f in range(n):
        for a, b in segs:
            if a in tgt_pos and b in tgt_pos:
                v1 = src_pos[f, prof.cst_skeleton.index[b]] - src_pos[f, prof.cst_skeleton.index[a]]
                v2 = tgt_pos[b][f] - tgt_pos[a][f]
                c = float(np.dot(v1 / (np.linalg.norm(v1) + 1e-12),
                                 v2 / (np.linalg.norm(v2) + 1e-12)))
                errs.append(math.degrees(math.acos(max(-1.0, min(1.0, c)))))
    W, H = 1600, 980
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 22)
        small = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 15)
    except Exception:
        font = small = ImageFont.load_default()
    d.text((30, 15), "FBX SDK retarget: source vs MetaHuman standard CST (no Blender/Maya)",
           font=font, fill=(20, 20, 20))
    d.text((30, 44), f"blue=source, orange=target; direction mean={np.mean(errs):.3f} deg, "
                    f"p95={np.percentile(errs, 95):.3f} deg", font=small, fill=(80, 80, 80))
    margin, top, gap = 30, 95, 18
    pw = (W - margin * 2 - gap * 3) // 4
    ph = 760
    for ci, f in enumerate(idx):
        x0 = margin + ci * (pw + gap)
        d.rectangle([x0, top, x0 + pw, top + ph], outline=(210, 210, 210), width=2)
        d.text((x0 + 10, top + 8), f"frame {frames[f]}", font=small, fill=(50, 50, 50))
        heights = []
        for pos in (src_pos, tgt_pos):
            p = pos[f] if isinstance(pos, np.ndarray) else np.array([pos[n][f] for n in pos])
            heights.append(float(p[:, 1].max() - p[:, 1].min()))
        ref = max(1e-6, max(heights))
        s = (ph - 105) / ref
        # separate horizontal scale so wide poses stay inside the panel
        xs = []
        p0 = src_pos[f]; xs.extend([float(p0[:, 0].min()), float(p0[:, 0].max())])
        p0 = np.array([tgt_pos[n][f] for n in tgt_pos]); xs.extend([float(p0[:, 0].min()), float(p0[:, 0].max())])
        sx = (pw - 70) / max(0.8, max(xs) - min(xs))
        base = top + ph - 30
        # source
        p = src_pos[f]
        y0 = float(p[:, 1].min())
        hx = float(p[prof.cst_skeleton.index["Hips"]][0])
        pts = {n: (x0 + pw / 2 + (p[prof.cst_skeleton.index[n]][0] - hx) * sx,
                   base - (p[prof.cst_skeleton.index[n]][1] - y0) * s)
               for n in prof.cst_skeleton.names}
        for a, b in edges:
            if a in pts and b in pts:
                d.line([pts[a], pts[b]], fill=(40, 120, 230), width=3)
        # target
        p = np.array([tgt_pos[n][f] for n in tgt_pos])
        names = list(tgt_pos.keys())
        y0 = float(p[:, 1].min())
        hx = float(tgt_pos["Hips"][f][0]) if "Hips" in tgt_pos else 0.0
        tp = {n: (x0 + pw / 2 + (tgt_pos[n][f][0] - hx) * sx,
                  base - (tgt_pos[n][f][1] - y0) * s) for n in names}
        for a, b in edges:
            if a in tp and b in tp:
                d.line([tp[a], tp[b]], fill=(230, 110, 30), width=3)
    d.text((margin, H - 25), "target = MetaHuman full skeleton (CST core animated); generated via FBX SDK",
           font=small, fill=(80, 80, 80))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return {"frames": int(n), "direction_error_deg": {
        "mean": round(float(np.mean(errs)), 3),
        "p95": round(float(np.percentile(errs, 95)), 3),
        "max": round(float(np.max(errs)), 3)}}

