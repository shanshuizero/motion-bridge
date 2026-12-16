"""align_metarig_to_joints.py — 把 Rigify Human metarig 吸附到骨骼网格解算出的关节。

用法：
  blender -b work/reference_body_male_170.blend -P align_metarig_to_joints.py -- \
      work/skeleton_joints.json work/reference_rigify_metarig.blend work/reference_rigify_rigged.blend

行为：
  1. 打开归一化身体文件；
  2. 启用 Rigify，添加 Human metarig；
  3. 删除与本项目无关的骨骼（面部、手指、胸部辅助骨）；
  4. 按 JSON 关节设置 head/tail（脊柱 4 段 + 颈/头 3 段 + 四肢 + 脚掌/脚趾/脚跟）；
  5. 保存 metarig 文件；
  6. 生成 Rigify rig（失败则报告并保留 metarig）；
  7. 网格 + rig 自动权重，保存 rigged 文件；
  8. 输出误差与长度报告。
"""
import bpy
import json
import math
import sys

from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
joints_path = argv[0] if len(argv) > 0 else "skeleton_joints.json"
out_metarig = argv[1] if len(argv) > 1 else "reference_rigify_metarig.blend"
out_rigged = argv[2] if len(argv) > 2 else "reference_rigify_rigged.blend"

BODY_NAME = "BodyMale_170"
DROP_PREFIXES = (
    "face", "nose", "lip", "ear", "brow", "lid", "forehead", "temple", "jaw", "chin",
    "cheek", "eye", "teeth", "tongue", "breast", "palm", "f_", "thumb",
)

with open(joints_path, encoding="utf-8") as f:
    DATA = json.load(f)
J = {k: Vector(v) for k, v in DATA["joints"].items()}


def dist(a, b):
    return (Vector(a) - Vector(b)).length


def main():
    bpy.ops.preferences.addon_enable(module="rigify")
    bpy.context.scene.cursor.location = (0.0, 0.0, 0.0)

    body = bpy.data.objects.get(BODY_NAME)
    if body is None:
        raise RuntimeError(f"找不到身体对象: {BODY_NAME}")

    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.armature_human_metarig_add()
    meta = bpy.context.object
    meta.name = "metarig"
    meta.data.name = "metarig_data"
    meta.show_in_front = True
    meta.data.display_type = "OCTAHEDRAL"

    bpy.ops.object.mode_set(mode="EDIT")
    ebs = meta.data.edit_bones
    # 记录 metarig 原始连接标志（Rigify 依赖它切分 spine / super_head 链，不能按"位置重合"重算）
    orig_connect = {b.name: b.use_connect for b in ebs}

    # --- 1) 删除无关骨骼（先删深度大的，避免留下孤儿） ---
    drop = set()
    changed = True
    while changed:
        changed = False
        for b in ebs:
            if b.name in drop:
                continue
            if b.name.startswith(DROP_PREFIXES) or (b.parent and b.parent.name in drop):
                drop.add(b.name)
                changed = True
    remaining = set(drop)
    while remaining:
        leaves = [n for n in remaining
                  if ebs.get(n) and not any(c.name in remaining for c in ebs[n].children)]
        if not leaves:  # 兜底：成环/异常时直接清空
            leaves = list(remaining)
        for name in leaves:
            eb = ebs.get(name)
            if eb:
                ebs.remove(eb)
            remaining.discard(name)

    # --- 2) 依次设置关节（先关连接，避免父级 tail 移动子级 head） ---
    for b in ebs:
        b.use_connect = False

    def set_bt(name, head, tail):
        eb = ebs.get(name)
        if eb is None:
            raise RuntimeError(f"metarig 缺少骨骼: {name}")
        eb.head = Vector(head)
        eb.tail = Vector(tail)

    # 脊柱（basic_spine 4 段）
    set_bt("spine", J["hips"], J["spine1"])
    set_bt("spine.001", J["spine1"], J["spine2"])
    set_bt("spine.002", J["spine2"], J["spine3"])
    set_bt("spine.003", J["spine3"], J["neck_base"])
    # 颈 + 头（super_head：spine.004 为颈骨，005/006 为头段）
    set_bt("spine.004", J["neck_base"], J["neck_mid"])
    set_bt("spine.005", J["neck_mid"], J["head_base"])
    set_bt("spine.006", J["head_base"], J["head_top"])

    for side in ("L", "R"):
        sgn = 1.0 if side == "L" else -1.0
        set_bt(f"shoulder.{side}", J[f"shoulder_head.{side}"], J[f"shoulder.{side}"])
        set_bt(f"upper_arm.{side}", J[f"shoulder.{side}"], J[f"elbow.{side}"])
        set_bt(f"forearm.{side}", J[f"elbow.{side}"], J[f"wrist.{side}"])
        set_bt(f"hand.{side}", J[f"wrist.{side}"], J[f"hand_tail.{side}"])
        set_bt(f"thigh.{side}", J[f"hip.{side}"], J[f"knee.{side}"])
        set_bt(f"shin.{side}", J[f"knee.{side}"], J[f"ankle.{side}"])
        set_bt(f"foot.{side}", J[f"ankle.{side}"], J[f"ball.{side}"])
        set_bt(f"toe.{side}", J[f"ball.{side}"], J[f"toe_tip.{side}"])
        heel = J[f"heel.{side}"]
        set_bt(f"heel.02.{side}", heel, heel + Vector((0.08 * sgn, 0.0, 0.0)))
        # 骨盆变形辅助骨：从髋中心指向髋关节
        hips_to_hip = J[f"hip.{side}"] - J["hips"]
        set_bt(f"pelvis.{side}", J["hips"] + Vector((0.0, 0.0, 0.03)), J["hips"] + hips_to_hip * 0.9)

    # 恢复 metarig 原有的连接关系（仅当位置确实重合时），不自行推断
    for b in ebs:
        if orig_connect.get(b.name, False) and b.parent and (b.head - b.parent.tail).length < 1e-5:
            b.use_connect = True

    bpy.ops.object.mode_set(mode="OBJECT")

    # --- 3) 保存 metarig 文件 ---
    bpy.ops.wm.save_as_mainfile(filepath=out_metarig)

    # --- 4) 校验：读回骨骼 head/tail 与关节值比较 ---
    err = 0.0
    checks = {
        "spine": ("hips", "spine1"), "spine.003": ("spine3", "neck_base"),
        "spine.004": ("neck_base", "neck_mid"), "spine.006": ("head_base", "head_top"),
        "upper_arm.L": ("shoulder.L", "elbow.L"), "thigh.L": ("hip.L", "knee.L"),
        "foot.L": ("ankle.L", "ball.L"), "toe.L": ("ball.L", "toe_tip.L"),
    }
    for bone, (hk, tk) in checks.items():
        b = meta.data.bones.get(bone)
        if b:
            err = max(err, dist(b.head_local, J[hk]), dist(b.tail_local, J[tk]))

    report = {
        "metarig": out_metarig,
        "bones_total": len(meta.data.bones),
        "dropped": len(drop),
        "max_joint_error_m": round(err, 6),
        "joints": DATA["joints"],
        "derived": DATA["derived"],
        "skeleton_scale": DATA["skeleton_scale"],
        "rig_generated": False,
        "rigged": False,
    }

    # --- 5) 生成 Rigify rig（Blender 5.x 算子为 pose.rigify_generate） ---
    bpy.ops.object.select_all(action="DESELECT")
    meta.select_set(True)
    bpy.context.view_layer.objects.active = meta
    rig = None
    try:
        bpy.ops.object.mode_set(mode="POSE")
        bpy.ops.pose.rigify_generate()
        bpy.ops.object.mode_set(mode="OBJECT")
        rig = bpy.data.objects.get("rig")
        report["rig_generated"] = rig is not None
        report["rig_object"] = rig.name if rig else None
        report["rig_bones"] = len(rig.data.bones) if rig else 0
    except Exception as exc:  # noqa: BLE001
        report["rig_error"] = f"{type(exc).__name__}: {exc}"
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:  # noqa: BLE001
            pass
        rig = None

    # --- 6) 自动权重 ---
    if rig is not None:
        try:
            bpy.ops.object.select_all(action="DESELECT")
            body.select_set(True)
            rig.select_set(True)
            bpy.context.view_layer.objects.active = rig
            bpy.ops.object.parent_set(type="ARMATURE_AUTO")
            report["rigged"] = True
            report["body_vertex_groups"] = len(body.vertex_groups)
            report["body_modifiers"] = [m.type for m in body.modifiers]
        except Exception as exc:  # noqa: BLE001
            report["weight_error"] = f"{type(exc).__name__}: {exc}"

    bpy.ops.wm.save_as_mainfile(filepath=out_rigged)
    report["rigged_file"] = out_rigged
    print("ALIGN_REPORT " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
