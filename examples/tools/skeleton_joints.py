"""skeleton_joints.py — 从 Skeleton - Realistic 骨骼网格解算关节位置。

用法：
  blender -b human_base_meshes_bundle.blend -P skeleton_joints.py -- <out.json>

输出（已换算到归一化身体空间）：
  - 身体高度归一化为 1.70 m，脚底 Z=0，X/Y 居中；
  - 头部顶端目标 1.695 m（留 5mm 头皮余量），据此求骨架缩放因子；
  - 输出 Rigify metarig 需要的关节：hips/spine1-3/neck_base/neck_mid/head_base/head_top、
    shoulder/elbow/wrist/hand_tail、hip/knee/ankle/ball/toe_tip/heel。
"""
import bpy
import json
import sys

import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = argv[0] if argv else "skeleton_joints.json"

BODY_HEIGHT = 1.70
HEAD_TOP_TARGET = 1.695  # 头皮 5mm 余量
COLL = "Skeleton - Realistic"
PREFIX = "GEO-skeletion."


def obj(name):
    o = bpy.data.objects.get(PREFIX + name)
    if o is None:
        raise RuntimeError(f"找不到骨骼网格: {PREFIX + name}")
    return o


def world_pts(o):
    mw = o.matrix_world
    return np.array([list(mw @ v.co) for v in o.data.vertices], dtype=np.float64)


def bbox_pts(o):
    mw = o.matrix_world
    return np.array([list(mw @ Vector(c)) for c in o.bound_box], dtype=np.float64)


def main():
    coll = bpy.data.collections.get(COLL)
    if coll is None:
        raise RuntimeError(f"找不到集合: {COLL}")

    # 1) 骨架整体包围盒 -> 归一化变换
    mins = np.array([1e18] * 3)
    maxs = np.array([-1e18] * 3)
    for o in coll.objects:
        p = bbox_pts(o)
        mins = np.minimum(mins, p.min(0))
        maxs = np.maximum(maxs, p.max(0))
    height = maxs[2] - mins[2]
    s = HEAD_TOP_TARGET / height
    cx = (mins[0] + maxs[0]) / 2.0
    cy = (mins[1] + maxs[1]) / 2.0
    z0 = mins[2]

    def T(p):
        p = np.asarray(p, dtype=np.float64)
        return np.array([(p[0] - cx) * s, (p[1] - cy) * s, (p[2] - z0) * s])

    def center(name):
        p = bbox_pts(obj(name))
        return T((p.min(0) + p.max(0)) / 2.0)

    def ends(name):
        """PCA 主轴端点 + 中心。返回 (e0, e1, c, axis)，均为归一化空间。"""
        pts = world_pts(obj(name))
        c = pts.mean(0)
        cov = np.cov((pts - c).T)
        vals, vecs = np.linalg.eigh(cov)
        axis = vecs[:, int(np.argmax(vals))]
        proj = (pts - c) @ axis
        e0 = pts[int(np.argmin(proj))]
        e1 = pts[int(np.argmax(proj))]
        return T(e0), T(e1), T(c), axis

    def extreme(name, axis_idx, take_max):
        pts = world_pts(obj(name))
        idx = int(np.argmax(pts[:, axis_idx]) if take_max else np.argmin(pts[:, axis_idx]))
        return T(pts[idx])

    def dist(a, b):
        return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))

    J = {}

    # 2) 下肢：股骨/胫骨/距骨/跖骨/趾骨
    for side, tag in (("L", "left"), ("R", "right")):
        fe0, fe1, fc, _ = ends(f"leg_femur.{side}")
        # 近端 = 更高的一端（髋），远端 = 更低（膝）
        hip, knee_f = (fe0, fe1) if fe0[2] > fe1[2] else (fe1, fe0)
        te0, te1, tc, _ = ends(f"leg_tibula.{side}")
        tib_prox, tib_dist = (te0, te1) if dist(te0, knee_f) < dist(te1, knee_f) else (te1, te0)
        knee = (np.asarray(knee_f) + np.asarray(tib_prox)) / 2.0
        ankle = center(f"foot_talus.{side}")
        ball = extreme(f"metatarsal.2.{side}", 1, take_max=False)   # 最小 Y = 前掌
        toe_tip = extreme(f"distal.1.{side}", 1, take_max=False)    # 最小 Y = 大脚趾尖
        heel = extreme(f"foot_calcaneus.{side}", 1, take_max=True)  # 最大 Y = 脚跟
        heel = np.array([heel[0], heel[1], 0.0])
        J[f"hip.{side}"] = hip
        J[f"knee.{side}"] = knee
        J[f"ankle.{side}"] = ankle
        J[f"ball.{side}"] = ball
        J[f"toe_tip.{side}"] = toe_tip
        J[f"heel.{side}"] = heel

    J["hips"] = (np.asarray(J["hip.L"]) + np.asarray(J["hip.R"])) / 2.0

    # 3) 脊柱链（按椎骨中心高度选点）
    J["spine1"] = center("spine_lumbar_l4")
    J["spine2"] = center("spine_lumbar_l1")
    J["spine3"] = center("spine_thoracic_8")
    J["neck_base"] = center("spine_thoracic_t1")

    # 4) 颈部与头部：按 metarig 比例切分 neck_base -> head_top
    skull_top = np.array([0.0, 0.0, 0.0])
    sp = world_pts(obj("skull"))
    skull_top = T(sp[int(np.argmax(sp[:, 2]))])
    span = np.asarray(skull_top) - np.asarray(J["neck_base"])
    J["neck_mid"] = np.asarray(J["neck_base"]) + span * 0.1925
    J["head_base"] = np.asarray(J["neck_base"]) + span * 0.382
    J["head_top"] = skull_top

    # 5) 上肢
    for side in ("L", "R"):
        cl0, cl1, cc, _ = ends(f"clavicle.{side}")
        # 内侧 = 更靠近中线（x 更接近 0）的一端
        med, lat = (cl0, cl1) if abs(cl0[0]) < abs(cl1[0]) else (cl1, cl0)
        he0, he1, hc, _ = ends(f"arm_humerus.{side}")
        sh, elbow = (he0, he1) if dist(he0, lat) < dist(he1, lat) else (he1, he0)
        re0, re1, rc, _ = ends(f"arm_radius.{side}")
        r_prox, wrist = (re0, re1) if dist(re0, elbow) < dist(re1, elbow) else (re1, re0)
        hand_tail = center(f"hand_center.{side}")
        J[f"shoulder_head.{side}"] = med
        J[f"shoulder.{side}"] = sh
        J[f"elbow.{side}"] = elbow
        J[f"wrist.{side}"] = wrist
        J[f"hand_tail.{side}"] = hand_tail

    # 6) 轻微微调：膝盖略前(-Y)、肘略后(+Y)，避免 IK 完全伸直
    for side in ("L", "R"):
        J[f"knee.{side}"] = np.asarray(J[f"knee.{side}"]) + np.array([0.0, -0.010, 0.0])
        J[f"elbow.{side}"] = np.asarray(J[f"elbow.{side}"]) + np.array([0.0, 0.010, 0.0])

    out = {
        "unit": "m",
        "note": "coords in normalized body space: height 1.70, feet z=0, x/y centered, faces -Y",
        "skeleton_scale": round(float(s), 6),
        "skeleton_raw_bbox": {"min": mins.round(4).tolist(), "max": maxs.round(4).tolist()},
        "body_height_target": BODY_HEIGHT,
        "head_top_target": HEAD_TOP_TARGET,
        "joints": {k: [round(float(v), 5) for v in np.asarray(val)] for k, val in J.items()},
        "derived": {
            "hip_height": round(float(J["hips"][2]), 4),
            "hip_height_ratio": round(float(J["hips"][2] / BODY_HEIGHT), 4),
            "knee_height_ratio": round(float(J["knee.L"][2] / BODY_HEIGHT), 4),
            "ankle_height_ratio": round(float(J["ankle.L"][2] / BODY_HEIGHT), 4),
            "thigh_len": round(dist(J["hip.L"], J["knee.L"]), 4),
            "shin_len": round(dist(J["knee.L"], J["ankle.L"]), 4),
            "upperarm_len": round(dist(J["shoulder.L"], J["elbow.L"]), 4),
            "forearm_len": round(dist(J["elbow.L"], J["wrist.L"]), 4),
        },
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("JOINTS_JSON " + json.dumps(out["derived"], ensure_ascii=False))
    print("JOINTS_SAVED " + OUT)


if __name__ == "__main__":
    main()
