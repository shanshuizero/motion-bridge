"""analyze_metahuman_skeleton.py — 导入 MetaHuman base joints FBX 并做骨架/姿态分析。

用法：
  blender -b --factory-startup -P analyze_metahuman_skeleton.py -- <in.fbx> <out.json>
"""
import json
import math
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
print("OBJECTS", len(bpy.data.objects), "ARMATURES", len(arms), "MESHES", len(meshes))
print("SCENE_UNITS", scene.unit_settings.system, scene.unit_settings.scale_length)

report = {"file": fbx, "objects": len(bpy.data.objects),
          "armatures": [], "meshes": []}

for m in meshes[:20]:
    pts = [m.matrix_world @ v.co for v in m.data.vertices] if m.data.vertices else []
    if pts:
        mn = [round(min(p[i] for p in pts), 4) for i in range(3)]
        mx = [round(max(p[i] for p in pts), 4) for i in range(3)]
    else:
        mn = mx = None
    report["meshes"].append({"name": m.name, "verts": len(m.data.vertices),
                             "bbox_min": mn, "bbox_max": mx,
                             "parent": m.parent.name if m.parent else None})

for arm in arms:
    arm_info = {
        "name": arm.name,
        "matrix_world": [[round(float(v), 4) for v in row] for row in arm.matrix_world],
        "scale": [round(float(v), 5) for v in arm.matrix_world.to_scale()],
        "bone_count": len(arm.data.bones),
        "bones": [],
    }
    bones = arm.data.bones
    world_head = {}
    world_tail = {}
    for b in bones:
        h = arm.matrix_world @ b.head_local
        t = arm.matrix_world @ b.tail_local
        world_head[b.name] = h
        world_tail[b.name] = t
    # 骨骼 roll：用 matrix_local 的 Y 轴（骨长方向）与局部 X/Z 表达
    for b in bones:
        m = b.matrix_local
        y = (b.tail_local - b.head_local).normalized() if (b.tail_local - b.head_local).length > 1e-9 else Vector((0, 1, 0))
        x = m.col[0].xyz
        z = m.col[2].xyz
        arm_info["bones"].append({
            "name": b.name,
            "parent": b.parent.name if b.parent else None,
            "connected": bool(b.use_connect),
            "deform": bool(b.use_deform),
            "head": [round(float(v), 5) for v in world_head[b.name]],
            "tail": [round(float(v), 5) for v in world_tail[b.name]],
            "length": round(float((world_tail[b.name] - world_head[b.name]).length), 6),
            "local_y": [round(float(v), 4) for v in y],
            "local_x": [round(float(v), 4) for v in x],
            "local_z": [round(float(v), 4) for v in z],
        })
    report["armatures"].append(arm_info)

    # 姿态/角度分析（bind 姿态）
    def p(n):
        return world_head[p.name] if False else None

    def head(n):
        return world_head[n]

    def vec(a, b):
        return world_head[b] - world_head[a]

    def angle_between(v1, v2):
        if v1.length < 1e-9 or v2.length < 1e-9:
            return None
        c = max(-1.0, min(1.0, v1.normalized().dot(v2.normalized())))
        return round(math.degrees(math.acos(c)), 2)

    names = set(b.name for b in bones)
    analysis = {"angles": {}, "segments": {}, "counts": {}}

    def find(*keys):
        for k in keys:
            if k in names:
                return k
        return None

    def measure_chain(label, a, b, c):
        if a in names and b in names and c in names:
            analysis["angles"][label] = angle_between(vec(a, b), vec(b, c))

    # 通用：按 UE/MetaHuman 常见命名
    ua = find("upperarm_l", "upper_arm_l", "upperarm.l", "LeftArm")
    la = find("lowerarm_l", "lower_arm_l", "lowerarm.l", "LeftForeArm")
    hd = find("hand_l", "hand.l", "LeftHand")
    th = find("thigh_l", "thigh.l", "LeftUpLeg", "upperleg_l")
    ca = find("calf_l", "calf.l", "LeftLeg", "lowerleg_l")
    ft = find("foot_l", "foot.l", "LeftFoot")
    pel = find("pelvis", "hips")
    sp1 = find("spine_01", "spine1", "spine")
    sp_end = find("spine_05", "spine_04", "spine_03", "spine3", "spine_04_l")
    nk = find("neck_01", "neck")
    hdn = find("head")
    cl = find("clavicle_l", "clavicle.l", "LeftShoulder")

    for label, a, b, c in [
        ("elbow_L", ua, la, hd),
        ("knee_L", th, ca, ft),
    ]:
        measure_chain(label, a, b, c)

    if ua and la:
        v = vec(ua, la)
        analysis["angles"]["upperarm_vs_horizontal_L"] = round(math.degrees(math.asin(max(-1, min(1, v.z / v.length)))), 2) if v.length else None
        analysis["angles"]["upperarm_vs_vertical_L"] = round(math.degrees(math.acos(max(-1, min(1, abs(v.z) / v.length)))), 2) if v.length else None
    if cl and ua:
        v = vec(cl, ua)
        analysis["angles"]["clavicle_vs_horizontal_L"] = round(math.degrees(math.asin(max(-1, min(1, v.z / v.length)))), 2) if v.length else None
    if pel and sp1:
        v = vec(pel, sp1)
        analysis["angles"]["pelvis_to_spine1_vs_vertical"] = round(math.degrees(math.acos(max(-1, min(1, abs(v.z) / v.length)))), 2) if v.length else None
    if sp1 and sp_end:
        v = vec(sp1, sp_end)
        analysis["angles"]["spine_total_vs_vertical"] = round(math.degrees(math.acos(max(-1, min(1, abs(v.z) / v.length)))), 2) if v.length else None
    if nk and hdn:
        v = vec(nk, hdn)
        analysis["angles"]["neck_to_head_vs_vertical"] = round(math.degrees(math.acos(max(-1, min(1, abs(v.z) / v.length)))), 2) if v.length else None
    if ft and find("ball_l", "ball.l", "LeftToeBase"):
        toe = find("ball_l", "ball.l", "LeftToeBase")
        v = vec(ft, toe)
        analysis["angles"]["foot_vs_horizontal_L"] = round(math.degrees(math.asin(max(-1, min(1, v.z / v.length)))), 2) if v.length else None

    # 段长（关键）
    for label, a, b in [
        ("upperarm_L", ua, la), ("lowerarm_L", la, hd),
        ("thigh_L", th, ca), ("calf_L", ca, ft),
        ("clavicle_L", cl, ua),
    ]:
        if a and b and a in names and b in names:
            analysis["segments"][label] = round(float((world_head[b] - world_head[a]).length), 5)

    # 计数
    analysis["counts"]["spine_bones"] = sum(1 for n in names if n.startswith("spine"))
    analysis["counts"]["neck_bones"] = sum(1 for n in names if n.startswith("neck"))
    analysis["counts"]["twist_bones"] = sum(1 for n in names if "twist" in n.lower())
    analysis["counts"]["finger_bones"] = sum(1 for n in names if any(k in n.lower() for k in (
        "thumb", "index", "middle", "ring", "pinky", "finger")))
    analysis["counts"]["toe_bones"] = sum(1 for n in names if "toe" in n.lower() or "ball" in n.lower())
    analysis["counts"]["ik_bones"] = sum(1 for n in names if " ik" in n.lower() or n.lower().startswith("ik_"))
    analysis["counts"]["root_like"] = [n for n in names if n.lower() in ("root", "pelvis", "hips")]

    # 对称检查：同名 _l/_r 的 head 是否关于某平面镜像
    pairs = []
    for n in names:
        if n.endswith("_l"):
            r = n[:-2] + "_r"
            if r in names:
                hl, hr = world_head[n], world_head[r]
                pairs.append({
                    "l": n, "r": r,
                    "sum_xyz": [round(float(hl[i] + hr[i]), 4) for i in range(3)],
                    "mirror_plane_x": round(float((hl.x + hr.x) / 2), 4),
                    "dy": round(float(hl.y - hr.y), 4),
                    "dz": round(float(hl.z - hr.z), 4),
                })
    analysis["symmetry_pairs"] = pairs[:20]
    analysis["symmetry_pair_count"] = len(pairs)

    # 坐标系特征
    if pel:
        analysis["pelvis_world"] = [round(float(v), 4) for v in head(pel)]
    analysis["height_estimate"] = round(float(max(h.z for h in world_head.values())), 4)
    analysis["width_estimate"] = round(float(max(h.x for h in world_head.values()) - min(h.x for h in world_head.values())), 4)
    arm_info["analysis"] = analysis

with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(report, fh, ensure_ascii=False, indent=2)

# 控制台摘要
for a in report["armatures"]:
    print("ARM", a["name"], "bones", a["bone_count"], "scale", a["scale"])
    print("ANG", json.dumps(a["analysis"]["angles"], ensure_ascii=False))
    print("SEG", json.dumps(a["analysis"]["segments"], ensure_ascii=False))
    print("CNT", json.dumps(a["analysis"]["counts"], ensure_ascii=False))
    print("SYM", a["analysis"]["symmetry_pair_count"], "height", a["analysis"]["height_estimate"], "width", a["analysis"]["width_estimate"])
    print("PELVIS", a["analysis"].get("pelvis_world"))
print("WROTE", out_json)
