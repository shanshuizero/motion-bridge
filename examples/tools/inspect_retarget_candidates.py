"""inspect_retarget_candidates.py 鈥?妫€鏌ュ閮ㄥ姩鐢?FBX 鐨勯鏋?濮挎€?鍔ㄧ敾锛圱-pose 閫傞厤涓?retarget 鍙鎬э級銆?
鐢ㄦ硶锛堝厛鍔犺浇 patch_fbx_light.py锛夛細
  blender -b --factory-startup --python patch_fbx_light.py \
      --python inspect_retarget_candidates.py -- <in.fbx> <out.json>
"""
import json
import math
import re
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
fbx, out_json = argv[0], argv[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=fbx)
scene = bpy.context.scene
arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
print("IMPORT", len(bpy.data.objects), "objects", len(arms), "armatures", len(meshes), "meshes")
print("SCENE_FRAME", scene.frame_current, scene.frame_start, scene.frame_end)

SIDE_PATTERNS = {
    "l": re.compile(r"(?:^| )(l|left)(?: |$)", re.I),
    "r": re.compile(r"(?:^| )(r|right)(?: |$)", re.I),
}


def norm_name(n: str) -> str:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", n)
    s = re.sub(r"[_.\-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def side_of(n: str):
    s = norm_name(n)
    for side, pat in SIDE_PATTERNS.items():
        if pat.search(s):
            return side
    return None


def classify(n: str) -> str:
    ln = norm_name(n)
    if re.search(r"(pelvis|hips)", ln):
        return "pelvis"
    if re.search(r"(spine|torso|chest|abdomen|waist)", ln):
        return "spine"
    if "neck" in ln:
        return "neck"
    if re.search(r"\bhead\b|head_|_head", ln):
        return "head"
    if re.search(r"(clavicle|collarbone|shoulder)", ln):
        return "clavicle"
    if re.search(r"(fore arm|forearm|lower arm|elbow|radius|ulna)", ln):
        return "lowerarm"
    if re.search(r"(upper arm|upperarm|humerus|(^| )arm( |$))", ln):
        return "upperarm"
    if re.search(r"(hand|wrist)", ln):
        return "hand"
    if re.search(r"(thigh|up leg|upleg|upper leg|femur)", ln):
        return "thigh"
    if re.search(r"(calf|shin|lower leg|tibia|(^| )leg( |$))", ln):
        return "calf"
    if re.search(r"(foot|ankle)", ln):
        return "foot"
    if re.search(r"(toe|ball)", ln):
        return "toe"
    if re.search(r"(thumb|index|middle|ring|pinky|finger)", ln):
        return "finger"
    if re.search(r"(twist|corrective|helper)", ln):
        return "helper"
    if re.search(r"(pelvis|hips)", ln):
        return "pelvis"
    return "other"


report = {"file": fbx, "objects": len(bpy.data.objects),
          "armature_count": len(arms), "mesh_count": len(meshes),
          "scene_frame": [scene.frame_current, scene.frame_start, scene.frame_end],
          "armatures": [], "meshes": []}

for m in meshes[:6]:
    pts = [m.matrix_world @ v.co for v in m.data.vertices] if m.data.vertices else []
    mn = [round(min(p[i] for p in pts), 4) for i in range(3)] if pts else None
    mx = [round(max(p[i] for p in pts), 4) for i in range(3)] if pts else None
    report["meshes"].append({"name": m.name, "verts": len(m.data.vertices),
                             "bbox_min": mn, "bbox_max": mx})

for arm in arms:
    bones = arm.data.bones
    names = [b.name for b in bones]
    world = {b.name: arm.matrix_world @ b.head_local for b in bones}
    info = {"name": arm.name, "bone_count": len(bones),
            "scale": [round(float(v), 5) for v in arm.matrix_world.to_scale()],
            "roots": [b.name for b in bones if b.parent is None],
            "actions": [], "categories": {}, "category_samples": {},
            "key_bones": {}, "angles": {}, "symmetry": {}}

    if arm.animation_data and arm.animation_data.action:
        act = arm.animation_data.action
        info["actions"].append({"name": act.name, "frame_range": list(act.frame_range)})
    for a in bpy.data.actions:
        if a.name not in [x["name"] for x in info["actions"]]:
            info["actions"].append({"name": a.name, "frame_range": list(a.frame_range)})

    cats = {}
    for n in names:
        cats.setdefault(classify(n), []).append(n)
    info["categories"] = {k: len(v) for k, v in sorted(cats.items())}
    info["category_samples"] = {k: v[:10] for k, v in sorted(cats.items())}

    def first(kind, side=None):
        for n in names:
            if classify(n) != kind:
                continue
            if side is not None and side_of(n) != side:
                continue
            return n
        return None

    pel = first("pelvis") or (info["roots"][0] if info["roots"] else None)
    hd = first("head")
    up = None
    if pel and hd:
        v = world[hd] - world[pel]
        comps = [abs(v.x), abs(v.y), abs(v.z)]
        axis = comps.index(max(comps))
        up = Vector((0, 0, 0))
        up[axis] = 1.0 if v[axis] >= 0 else -1.0
        info["up_axis_guess"] = "XYZ"[axis]

    if up is not None:
        def below_horizontal(a, b):
            v = world[b] - world[a]
            h = (v - up * v.dot(up)).length
            return round(math.degrees(math.atan2(-v.dot(up), h)), 2)

        def bend(a, b, c):
            v1 = world[b] - world[a]
            v2 = world[c] - world[b]
            if v1.length < 1e-9 or v2.length < 1e-9:
                return None
            return round(180.0 - math.degrees(math.acos(max(-1, min(1, v1.normalized().dot(v2.normalized()))))), 2)

        for s in ("l", "r"):
            ua, la, h = first("upperarm", s), first("lowerarm", s), first("hand", s)
            th, ca, ft = first("thigh", s), first("calf", s), first("foot", s)
            info["key_bones"].update({f"upperarm_{s}": ua, f"lowerarm_{s}": la, f"hand_{s}": h,
                                      f"thigh_{s}": th, f"calf_{s}": ca, f"foot_{s}": ft})
            if ua and la:
                info["angles"][f"shoulder_down_{s}"] = below_horizontal(ua, la)
            if ua and la and h:
                info["angles"][f"elbow_bend_{s}"] = bend(ua, la, h)
            if th and ca:
                info["angles"][f"thigh_down_{s}"] = below_horizontal(th, ca)
            if th and ca and ft:
                info["angles"][f"knee_bend_{s}"] = bend(th, ca, ft)
        if pel and hd:
            v = world[hd] - world[pel]
            info["angles"]["spine_total_vs_up"] = round(math.degrees(math.acos(
                max(-1, min(1, abs(v.normalized().dot(up)))))), 2)

    # 对称性
    pairs = []
    for n in names:
        s = side_of(n)
        if not s:
            continue
        other = "r" if s == "l" else "l"
        cand = None
        # 鍙鐞嗙畝鍗曞悗缂€褰㈠紡
        for suffix_l, suffix_r in (("_l", "_r"), (".l", ".r"), ("_L", "_R"), (".L", ".R")):
            if n.endswith(suffix_l):
                cand = n[:-len(suffix_l)] + suffix_r
                break
            if n.endswith(suffix_r):
                cand = n[:-len(suffix_r)] + suffix_l
                break
        if cand and cand in world:
            pairs.append((n, cand, world[n], world[cand]))
    if pairs:
        diffs = []
        for _, _, a, b in pairs:
            diffs.append([abs(a[i] - b[i]) for i in range(3)])
        avg = [sum(d[i] for d in diffs) / len(diffs) for i in range(3)]
        lat = avg.index(max(avg))
        non_lat = [i for i in range(3) if i != lat]
        max_non = max(abs(p[2][i] - p[3][i]) for p in pairs for i in non_lat)
        mid = sum((p[2][lat] + p[3][lat]) / 2 for p in pairs) / len(pairs)
        info["symmetry"] = {
            "pair_count": len(pairs),
            "lateral_axis": "XYZ"[lat],
            "plane_offset": round(float(mid), 5),
            "max_non_lateral_diff": round(float(max_non), 5),
            "samples": [{"l": p[0], "r": p[1],
                         "lpos": [round(float(v), 4) for v in p[2]],
                         "rpos": [round(float(v), 4) for v in p[3]]} for p in pairs[:8]],
        }

    report["armatures"].append(info)
    print("ARM", arm.name, "bones", len(bones), "scale", info["scale"], "cats", info["categories"])
    print("ACTIONS", info["actions"][:6])
    print("ANGLES", json.dumps(info["angles"], ensure_ascii=False))
    print("SYM", json.dumps(info.get("symmetry", {}), ensure_ascii=False)[:300])
    print("UP", info.get("up_axis_guess"), "ROOTS", info["roots"])

json.dump(report, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("WROTE", out_json)

