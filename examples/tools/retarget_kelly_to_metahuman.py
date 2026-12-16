"""retarget_kelly_to_metahuman.py — kelly_rig animation -> MetaHuman strict T-pose (CST 30).

Pipeline:
  kelly source dir -> profile.apply_animation -> CST 30 local rotations
  -> world-rotation delta retarget to MetaHuman strict T CST 30
  -> UMF + skeleton comparison preview + direction error metrics.

Usage:
  python retarget_kelly_to_metahuman.py --profile <profile.json> --source-dir <src> \
      --strict <strict_tpose.json> --modules <modules.json> \
      --out-umf <out.umf> --out-png <preview.png> --out-json <summary.json>
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from umf.core import (IDENTITY_Q, Joint, Skeleton, load_cst_template,
                      measure_morphology, q_conj, q_from_matrix, q_mul,
                      q_norm, q_to_matrix)
from umf.io import build_umf
from umf.profile import CharacterProfile
from umf.source import load_source_dir


def build_target_cst(strict_path: Path, modules_path: Path, tier="core"):
    strict = json.loads(strict_path.read_text(encoding="utf-8"))
    sb = {b["name"]: b for b in strict["bones"]}
    rec = json.loads(modules_path.read_text(encoding="utf-8"))
    slots = rec["cst_slots"]
    tpl = load_cst_template(tier, include_markers=True)
    wpos, wq = {}, {}
    for j in tpl.joints:
        src = slots.get(j.name)
        if src and src in sb:
            wpos[j.name] = np.array(sb[src]["world"], dtype=float)
            wq[j.name] = np.asarray(sb[src]["q"], dtype=float)
        else:
            wpos[j.name] = np.zeros(3)
            wq[j.name] = IDENTITY_Q.copy()
    wpos["motion_root"] = np.zeros(3)
    wq["motion_root"] = IDENTITY_Q.copy()
    head = wpos.get("Head")
    skull = sb.get("FACIAL_C_Skull")
    if "HeadEnd" in wpos:
        top = float(np.asarray(skull["world"], dtype=float)[1]) if skull else float(head[1] + 0.18)
        wpos["HeadEnd"] = np.array([head[0], top, head[2]])
        wq["HeadEnd"] = IDENTITY_Q.copy()
    for s, S in (("l", "L"), ("r", "R")):
        foot = sb.get(f"foot_{s}")
        ball = sb.get(f"ball_{s}")
        if foot and ball and f"Heel_{S}" in wpos:
            f = np.asarray(foot["world"], dtype=float)
            b = np.asarray(ball["world"], dtype=float)
            fwd = b - f
            fwd[1] = 0
            n = np.linalg.norm(fwd)
            if n > 1e-9:
                fwd /= n
            wpos[f"Heel_{S}"] = np.array([f[0] - fwd[0] * 0.07, 0.0, f[2] - fwd[2] * 0.07])
            wq[f"Heel_{S}"] = IDENTITY_Q.copy()
    joints = []
    for j in tpl.joints:
        p = j.parent
        if p is None:
            rt, rq = wpos[j.name], wq[j.name]
        else:
            prq = wq[p]
            rt = q_to_matrix(q_conj(prq)) @ (wpos[j.name] - wpos[p])
            rq = q_norm(q_mul(q_conj(prq), wq[j.name]))
        joints.append(Joint(name=j.name, parent=p, rest_t=rt, rest_q=rq))
    return Skeleton(joints, "CST-1.0", tpl.world)


def aim_retarget(src_skel, src_local, tgt_skel):
    """Aim retarget：逐骨把子关节方向 aim 到源动画的对应方向（保留目标骨长）。"""
    from umf.core import q_from_to
    ws, ps = src_skel.fk_sequence(src_local)
    T = src_local.shape[0]
    # target 子骨（取第一个 child）
    tgt_child = {}
    for j in tgt_skel.joints:
        kids = [k for k in tgt_skel.joints if k.parent == j.name]
        if kids:
            tgt_child[j.name] = kids[0].name
    out = np.tile(IDENTITY_Q, (T, len(tgt_skel.joints), 1))
    for t in range(T):
        parent_world = {}
        for i in tgt_skel._order:
            j = tgt_skel.joints[i]
            n = j.name
            pa = parent_world.get(j.parent, IDENTITY_Q.copy()) if j.parent else IDENTITY_Q.copy()
            base = q_mul(pa, np.asarray(j.rest_q, dtype=float))
            child = tgt_child.get(n)
            local = IDENTITY_Q.copy()
            joint_world = base
            if child is not None and child in src_skel.index and child in ps.shape[1:] if False else False:
                pass
            if child is not None and child in src_skel.index:
                off = np.asarray(tgt_skel.by_name[child].rest_t, dtype=float)
                cur = q_to_matrix(base) @ off
                src_a = ps[t, src_skel.index[n]]
                src_b = ps[t, src_skel.index[child]]
                des = np.asarray(src_b) - np.asarray(src_a)
                if np.linalg.norm(cur) > 1e-9 and np.linalg.norm(des) > 1e-9:
                    swing = q_from_to(cur, des)
                    joint_world = q_mul(swing, base)
                    local = q_mul(q_conj(np.asarray(j.rest_q, dtype=float)),
                                  q_mul(q_conj(pa), joint_world))
            out[t, i] = local
            parent_world[n] = joint_world
    return out


def render_preview(src_skel, src_pos, tgt_skel, tgt_pos, edges, frames, out_png):
    W, H = 1600, 980
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 22)
        small = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 16)
    except Exception:
        font = small = ImageFont.load_default()
    d.text((30, 18), "kelly_rig -> MetaHuman strict T-pose (CST 30, aim retarget)",
           font=font, fill=(20, 20, 20))
    d.text((30, 48), "blue: source kelly pose; orange: MetaHuman target pose; both normalized to ground",
           font=small, fill=(90, 90, 90))
    margin, top, gap = 30, 100, 20
    panel_w = (W - margin * 2 - gap * 3) // 4
    panel_h = 760
    colors = {"src": (40, 120, 230), "tgt": (230, 110, 30)}

    for ci, f in enumerate(frames):
        x0 = margin + ci * (panel_w + gap)
        d.rectangle([x0, top, x0 + panel_w, top + panel_h], outline=(210, 210, 210), width=2)
        d.text((x0 + 12, top + 8), f"frame {f}", font=small, fill=(60, 60, 60))
        poses = [(src_skel, src_pos[f], colors["src"]),
                 (tgt_skel, tgt_pos[f], colors["tgt"])]
        # common scale based on the tallest normalized figure
        heights = []
        for skel, p, _ in poses:
            y0 = float(p[:, 1].min())
            heights.append(float(p[:, 1].max()) - y0)
        ref_h = max(1e-6, max(heights))
        s = (panel_h - 110) / ref_h
        baseline = top + panel_h - 35
        for skel, p, color in poses:
            y0 = float(p[:, 1].min())
            hips_x = float(p[skel.index["Hips"]][0])
            pts = {}
            for n in skel.names:
                v = p[skel.index[n]]
                pts[n] = (x0 + panel_w / 2 + (float(v[0]) - hips_x) * s,
                          baseline - (float(v[1]) - y0) * s)
            for a, b in edges:
                if a in pts and b in pts:
                    d.line([pts[a], pts[b]], fill=color, width=3)
            for n, pt in pts.items():
                r = 3 if n in ("HeadEnd", "HandEnd_L", "HandEnd_R", "Toe_L", "Toe_R",
                               "Heel_L", "Heel_R", "motion_root") else 5
                d.ellipse([pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r], fill=color)
    d.text((margin, H - 34),
           "target: CST_metahuman_strict_Tpose (arms horizontal, legs vertical, feet on ground)",
           font=small, fill=(90, 90, 90))
    img.save(out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--strict", required=True)
    ap.add_argument("--modules", required=True)
    ap.add_argument("--out-umf", required=True)
    ap.add_argument("--out-png", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    profile = CharacterProfile.load(Path(args.profile))
    src, motion, meta = load_source_dir(Path(args.source_dir))
    src_cst = profile.cst_skeleton
    cst_local = profile.apply_animation(motion["local_rotation"])

    tgt = build_target_cst(Path(args.strict), Path(args.modules), "core")
    tgt_local = aim_retarget(src_cst, cst_local, tgt)

    ws, ps = src_cst.fk()
    wt, pt = tgt.fk()
    src_hips = float(ps[src_cst.index["Hips"]][1])
    tgt_hips = float(pt[tgt.index["Hips"]][1])
    scale = tgt_hips / src_hips if src_hips > 1e-6 else 1.0
    root_t = np.asarray(motion["root_translation"], dtype=float) * scale
    root_r = np.tile(IDENTITY_Q, (len(root_t), 1))

    morph = measure_morphology(tgt)

    class P:
        cst_skeleton = tgt
        morphology = morph
        profile_id = "retarget.kelly_to_metahuman_strictT"
        fingerprint = "retarget-kelly-mh-strictT"

    doc = build_umf(P, {"local_rotation": tgt_local,
                        "root_translation": root_t,
                        "root_rotation": root_r},
                    fps=float(meta.get("fps", 30.0)),
                    source_meta={"format": "retarget", "from": "kelly_rig.FBX",
                                 "target": "MetaHuman_strict_Tpose"})
    doc.save(Path(args.out_umf))
    print("UMF_SAVED", args.out_umf, "validate", doc.validate())

    segs = [("UpperArm_L", "LowerArm_L"), ("LowerArm_L", "Hand_L"),
            ("UpperArm_R", "LowerArm_R"), ("LowerArm_R", "Hand_R"),
            ("Thigh_L", "Calf_L"), ("Calf_L", "Foot_L"),
            ("Thigh_R", "Calf_R"), ("Calf_R", "Foot_R"),
            ("Spine1", "Spine2"), ("Spine2", "Spine3"), ("Spine3", "Neck")]

    def dirs(local, skel, rt, rr):
        _, p = skel.fk_sequence(local, rt, rr)
        out = {}
        for a, b in segs:
            ia, ib = skel.index.get(a), skel.index.get(b)
            if ia is None or ib is None:
                continue
            v = p[:, ib] - p[:, ia]
            out[(a, b)] = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
        return out

    sd = dirs(cst_local, src_cst, np.asarray(motion["root_translation"]), motion["root_rotation"])
    td = dirs(tgt_local, tgt, root_t, root_r)
    frame_max = []
    for t in range(min(len(cst_local), len(tgt_local))):
        vals = [math.degrees(math.acos(float(np.clip(np.dot(sd[k][t], td[k][t]), -1, 1))))
                for k in sd if k in td]
        frame_max.append(max(vals) if vals else 0.0)
    summary = {
        "frames": int(len(cst_local)),
        "root_translation_scale": round(float(scale), 5),
        "direction_error_deg": {
            "mean": round(float(np.mean(frame_max)), 3),
            "max": round(float(np.max(frame_max)), 3),
            "p95": round(float(np.percentile(frame_max, 95)), 3),
        },
        "profile": args.profile,
        "target_skeleton_height": round(float(pt[tgt.index["HeadEnd"]][1]), 4),
        "umf": args.out_umf,
    }
    Path(args.out_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False))

    _, psrc = src_cst.fk_sequence(cst_local, np.asarray(motion["root_translation"]),
                                  motion["root_rotation"])
    _, ptgt = tgt.fk_sequence(tgt_local, root_t, root_r)
    frames = [0, len(cst_local) // 3, 2 * len(cst_local) // 3, len(cst_local) - 1]
    tpl = load_cst_template("core", include_markers=True)
    edges = [(j.name, j.parent) for j in tpl.joints if j.parent and j.parent != "motion_root"]
    render_preview(src_cst, psrc, tgt, ptgt, edges, frames, args.out_png)
    print("PREVIEW", args.out_png)


if __name__ == "__main__":
    main()
