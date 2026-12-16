"""tests/test_umf.py — UMF/Profile 核心回归测试（不依赖 pytest）。

运行：
    cd motion-bridge && python tests/test_umf.py
"""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from umf.bvh import bvh_to_source, write_bvh  # noqa: E402
from umf.cli import synth_walk  # noqa: E402
from umf.core import (IDENTITY_Q, load_cst_template, measure_morphology,  # noqa: E402
                      q_from_euler_channels, q_from_matrix, q_to_matrix, q_norm)
from umf.io import UMFDocument, build_umf  # noqa: E402
from umf.mapping import auto_map  # noqa: E402
from umf.profile import ProfileStore, build_profile  # noqa: E402

DATA = ROOT.parent / "umf-data" / "tests"
DATA.mkdir(parents=True, exist_ok=True)
PASS, FAIL = 0, []


def check(name, cond, detail=""):
    global PASS
    if cond:
        PASS += 1
        print(f"  PASS {name}" + (f"  [{detail}]" if detail else ""))
    else:
        FAIL.append(name)
        print(f"  FAIL {name}  {detail}")


def angle_deg(a, b):
    return 2.0 * math.degrees(math.acos(min(1.0, abs(float(np.dot(a, b))))))


def test_cst():
    skel = load_cst_template("core", include_markers=True)
    check("CST joint count = 30", len(skel.joints) == 30, str(len(skel.joints)))
    names = skel.names
    check("CST 名字唯一", len(set(names)) == len(names))
    sem = {(j.semantic, j.side) for j in skel.joints if j.role == "deform"}
    check("CST 语义键唯一", len(sem) == len([j for j in skel.joints if j.role == "deform"]))
    check("CST 有左右手足", all(k in skel.index for k in ("Foot_L", "Hand_R", "Toe_L")))
    return skel


def test_quat():
    rng = np.random.default_rng(7)
    worst_m = worst_e = 0.0
    for _ in range(500):
        q = q_norm(rng.normal(size=4))
        q2 = q_from_matrix(q_to_matrix(q))
        worst_m = max(worst_m, angle_deg(q, q2))
    check("quat<->matrix 往返", worst_m < 1e-4, f"{worst_m:.2e} deg")
    from umf.bvh import q_to_euler_zxy
    for _ in range(500):
        q = q_norm(rng.normal(size=4))
        rz, rx, ry = q_to_euler_zxy(q)
        q2 = q_from_euler_channels(["Z", "X", "Y"], [rz, rx, ry])
        worst_e = max(worst_e, angle_deg(q, q2))
    check("quat<->ZXY euler 往返", worst_e < 1e-4, f"{worst_e:.2e} deg")


def test_profile(skel):
    mapping = {j.name: j.name for j in skel.joints}
    prof = build_profile(skel, mapping, name="cst_ref", gender="male", height_m=1.7)
    mob = prof.morphology
    check("profile height", abs(mob["height_m"] - 1.7) < 1e-6)
    check("profile 性别", mob["gender"] == "male")
    check("profile 有脚趾", mob["has_toes"] is True)
    check("profile 无手指(core)", mob["has_fingers"] is False)
    limbs = mob["limb_lengths_m"]
    check("大腿长度 0.42", abs(limbs["thigh"] - 0.42) < 1e-3, str(limbs["thigh"]))
    check("小腿长度 0.40", abs(limbs["shin"] - 0.40) < 1e-3, str(limbs["shin"]))
    check("上臂 0.28 / 前臂 0.26",
          abs(limbs["upper_arm"] - 0.28) < 1e-3 and abs(limbs["forearm"] - 0.26) < 1e-3)
    check("T-pose 有数据", len(prof.tpose) == len(skel.joints))
    # T-pose 检查：手与肩同高、横向展开
    tp = prof.tpose_local()
    worlds, pos = prof.cst_skeleton.fk(tp)
    sh = pos[prof.cst_skeleton.index["UpperArm_L"]]
    hand = pos[prof.cst_skeleton.index["Hand_L"]]
    check("T-pose 手臂水平", abs(hand[1] - sh[1]) < 0.03, f"dy={abs(hand[1]-sh[1]):.3f}")
    check("T-pose 手臂展开", abs(hand[0] - sh[0]) > 0.5, f"dx={abs(hand[0]-sh[0]):.3f}")
    return prof


def test_umf(prof):
    motion = synth_walk(prof.cst_skeleton, frames=90, fps=30.0)
    doc = build_umf(prof, motion, fps=30.0, source_meta={"format": "synthetic"})
    check("UMF 帧数", doc.local_rotation.shape[0] == 90)
    check("UMF 关节数", doc.local_rotation.shape[1] == 30)
    check("UMF 校验无错误", doc.validate() == [], str(doc.validate()))
    check("风格参数存在", all(k in doc.manifest["style"]["params"] for k in
                              ("energy", "tempo", "lean", "stance", "bounce", "arm_swing")))
    check("逐帧风格数据", len(doc.style_per_frame.get("angular_speed", [])) == 90)
    check("接触窗口 > 0", len(doc.manifest["contacts"]["windows"]) > 0,
          str(len(doc.manifest["contacts"]["windows"])))
    out = DATA / "demo.umf"
    doc.save(out)
    loaded = UMFDocument.load(out)
    check("UMF 保存/加载数组一致",
          np.allclose(loaded.local_rotation, doc.local_rotation, atol=1e-5)
          and np.allclose(loaded.root_translation, doc.root_translation, atol=1e-5))
    check("UMF 加载后校验", loaded.validate() == [])
    return doc


def test_bvh_roundtrip(doc):
    bvh = DATA / "demo.bvh"
    skel = doc.skeleton()
    write_bvh(bvh, skel, doc.local_rotation, doc.root_translation, doc.root_rotation,
              fps=doc.manifest["timebase"]["fps"])
    data = bvh_to_source(bvh)
    check("BVH 帧数", data["local_rotation"].shape[0] == doc.local_rotation.shape[0])
    check("BVH 关节数", data["local_rotation"].shape[1] == len(skel.joints))
    src_index = data["source"].index
    worst = 0.0
    for i, name in enumerate(skel.names):
        si = src_index[name]
        for t in range(doc.local_rotation.shape[0]):
            worst = max(worst, angle_deg(doc.local_rotation[t, i], data["local_rotation"][t, si]))
    check("BVH 往返旋转误差 <0.1°", worst < 0.1, f"{worst:.4f}°")
    root_err = float(np.abs(data["root_translation"] - doc.root_translation).max())
    check("BVH 往返 root 误差 <1e-4 m", root_err < 1e-4, f"{root_err:.2e}")


def test_store_and_match(prof):
    root = DATA / "profiles"
    store = ProfileStore(root)
    store.save(prof)
    profs = store.list()
    check("profile store 保存/列表", len(profs) >= 1)
    src = prof.source_skeleton
    best, score = store.find_best(src)
    check("profile store 按源骨架匹配", best is not None and score > 0.9, f"score={score}")


def test_fbx_source_if_present():
    src_dir = ROOT.parent / "umf-data" / "source" / "fbx_ref_anim"
    if not (src_dir / "skeleton.json").exists():
        print("  SKIP FBX 源目录（未生成）")
        return
    from umf.source import load_source_dir
    skel, motion, meta = load_source_dir(src_dir)
    mapping, _ = auto_map(skel)
    check("FBX 源映射覆盖 >=20", len(mapping) >= 20, str(len(mapping)))
    prof = build_profile(skel, mapping, name="fbx_check", gender="male", height_m=1.7,
                         source_info={"format": "blend", "file": str(src_dir)})
    check("FBX profile 身高", abs(prof.morphology["height_m"] - 1.7) < 0.01)
    cst = prof.cst_skeleton
    w, pos = cst.fk()
    hips = pos[cst.index["Hips"]]
    check("FBX CST Hips 高度 0.85~0.95", 0.85 < hips[1] < 0.95, f"{hips[1]:.3f}")
    cst_local = prof.apply_animation(motion["local_rotation"])
    doc = build_umf(prof, {"local_rotation": cst_local,
                           "root_translation": motion["root_translation"],
                           "root_rotation": motion["root_rotation"]},
                    fps=float(meta.get("fps", 30)))
    check("FBX -> UMF 校验", doc.validate() == [])


def main():
    print("== CST ==")
    skel = test_cst()
    print("== quat ==")
    test_quat()
    print("== profile ==")
    prof = test_profile(skel)
    print("== UMF ==")
    doc = test_umf(prof)
    print("== BVH ==")
    test_bvh_roundtrip(doc)
    print("== store ==")
    test_store_and_match(prof)
    print("== FBX ==")
    test_fbx_source_if_present()
    print(f"\nRESULT: {PASS} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", ", ".join(FAIL))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
