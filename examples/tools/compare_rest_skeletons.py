"""compare_rest_skeletons.py — 比对两端（Blender / Maya）的 rest 骨架。

用法：
    python compare_rest_skeletons.py --a blender_skel.json --b maya_skel.json --out rest_diff.md
    python compare_rest_skeletons.py --a ... --b ... --map mapping.json --tol 0.02

输入是 discover_blender_rig.py / discover_maya_rig.py 输出的 JSON（含世界坐标）。
输出 Markdown 差异表 + 控制台摘要；最大误差超过 --tol（米）时退出码为 1。

注意：名称匹配是启发式（去前缀/命名空间 + CST 关键词 + 左右后缀），
      建议先用 --dump-unmatched 看漏配，再手工补 --map。
"""
import argparse
import json
import re
import sys

# CST 关键词 -> 语义（顺序有意义：先匹配更具体的）
CST_RULES = [
    ("toe", "toe_end"),
    ("ball", "toe_base"),
    ("heel", "heel"),
    ("foot", "foot"),
    ("ankle", "foot"),
    ("calf", "lower_leg"),
    ("shin", "lower_leg"),
    ("knee", "lower_leg"),
    ("thigh", "upper_leg"),
    ("upleg", "upper_leg"),
    ("hip", "upper_leg"),
    ("pelvis", "hips"),
    ("spine", "spine"),
    ("neck", "neck"),
    ("head", "head"),
    ("clavicle", "clavicle"),
    ("shoulder", "clavicle"),
    ("upperarm", "upper_arm"),
    ("forearm", "lower_arm"),
    ("lowerarm", "lower_arm"),
    ("elbow", "lower_arm"),
    ("hand", "hand"),
    ("wrist", "hand"),
]

PREFIXES = ("def-", "def_", "org-", "org_", "mch-", "mch_", "bip01", "bip001", "mixamorig", "cc_base_", "char")
SIDE_RE = re.compile(r"(?:^|[._\- ])(left|right|lt|rt|l|r)(?:$|[._\- ]|0|1|2|3)")


def norm(name):
    s = name.split("|")[-1].split(":")[-1].strip().lower()
    for p in PREFIXES:
        if s.startswith(p):
            s = s[len(p):]
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def split_side(name):
    s = norm(name)
    m = SIDE_RE.search(" " + s + " ")
    side = None
    if m:
        side = "left" if m.group(1) in ("left", "lt", "l") else "right"
    return s, side


def cst_key(name):
    s, side = split_side(name)
    compact = s.replace(" ", "")
    for kw, sem in CST_RULES:
        if kw in compact:
            if sem in ("hips", "spine", "neck", "head", "heel"):
                return (sem, "center")
            return (sem, side or "center")
    return None


def load_blender(path):
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for arm in d.get("armatures", []):
        for b in arm["bones"]:
            if not b.get("use_deform", False):
                continue
            key = cst_key(b["name"])
            if key:
                out.setdefault(key, []).append((b["name"], b.get("world_head") or b.get("head")))
    return out


def load_maya(path):
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for n in d.get("nodes", []):
        if not n.get("is_joint"):
            continue
        key = cst_key(n.get("short_name") or n["name"])
        if key:
            pos = n.get("world_translation") or n.get("world_matrix", [[None]] * 4)[3][:3]
            out.setdefault(key, []).append((n.get("short_name") or n["name"], pos))
    return out


def pick(cands):
    """同名多候选时，取列表第一个（通常是最靠上的主链），并在输出中标注歧义。"""
    if not cands:
        return None, 0
    name, pos = cands[0]
    return (name, pos), len(cands) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="Blender discovery json")
    ap.add_argument("--b", required=True, help="Maya discovery json")
    ap.add_argument("--out", default="rest_diff.md")
    ap.add_argument("--tol", type=float, default=0.02, help="容差（米），默认 2cm")
    ap.add_argument("--map", default=None, help="手工映射 {cst: {a: name, b: name}}")
    ap.add_argument("--dump-unmatched", action="store_true")
    args = ap.parse_args()

    A = load_blender(args.a)
    B = load_maya(args.b)
    manual = json.load(open(args.map, encoding="utf-8")) if args.map else {}

    rows, missing, max_err = [], [], 0.0
    for key in sorted(set(A) | set(B)):
        name_a, amb_a = pick(A.get(key))
        name_b, amb_b = pick(B.get(key))
        if manual.get(str(key)):
            m = manual[str(key)]
            name_a = next(((n, p) for n, p in A.get(key, []) if n == m.get("a")), name_a)
            name_b = next(((n, p) for n, p in B.get(key, []) if n == m.get("b")), name_b)
        if not name_a or not name_b:
            missing.append((key, "A" if not name_a else "B"))
            continue
        pa, pb = name_a[1], name_b[1]
        if not pa or not pb:
            missing.append((key, "坐标缺失"))
            continue
        d = sum((pa[i] - pb[i]) ** 2 for i in range(3)) ** 0.5
        max_err = max(max_err, d)
        rows.append((key, name_a[0], name_b[0], d, amb_a, amb_b))

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("# Rest Skeleton 差异报告\n\n")
        f.write(f"- A（Blender）: `{args.a}`\n- B（Maya）: `{args.b}`\n- 容差: {args.tol*100:.1f} cm\n\n")
        f.write(f"## 汇总\n\n- 匹配关节: {len(rows)}\n- 仅单端存在: {len(missing)}\n"
                f"- **最大误差: {max_err*100:.2f} cm** → {'PASS' if max_err <= args.tol else 'FAIL'}\n\n")
        f.write("| CST 语义 | A 端骨名 | B 端骨名 | 误差 (cm) | 歧义 |\n|---|---|---|---:|---|\n")
        for key, na, nb, d, aa, ab in sorted(rows, key=lambda r: -r[3]):
            amb = []
            if aa:
                amb.append(f"A:{aa}")
            if ab:
                amb.append(f"B:{ab}")
            f.write(f"| {key[0]} / {key[1]} | `{na}` | `{nb}` | {d*100:.2f} | {','.join(amb) or '-'} |\n")
        if missing:
            f.write("\n## 未匹配\n\n")
            for key, which in missing:
                f.write(f"- {key[0]} / {key[1]}（缺 {which}）\n")

    print(f"[compare_rest_skeletons] matched={len(rows)} missing={len(missing)} "
          f"max_err={max_err*100:.2f} cm -> {'PASS' if max_err <= args.tol else 'FAIL'}")
    if args.dump_unmatched:
        print("A keys:", sorted(A))
        print("B keys:", sorted(B))
    return 0 if max_err <= args.tol else 1


if __name__ == "__main__":
    sys.exit(main())
