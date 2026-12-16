"""maya_build_cst_reference.py — 在 Maya 中按 skeleton_joints.json 生成 CST 参考骨架。

用法（Maya Script Editor / mayapy）：
  import sys; sys.path.append(r"...\\motion-bridge\\examples\\tools")
  import maya_build_cst_reference as b
  b.main(r"...\\work\\skeleton_joints.json", unit_scale=100.0)

说明：
  - JSON 坐标是米；Maya 默认单位 cm，默认 unit_scale=100 转换；
  - 生成层级：motion_root → hips → spine1..3 → neck_base → neck_mid → head_base → head_top；
    spine3 → shoulder_head.L/R → shoulder → elbow → wrist → hand_tail；
    hips → hip.L/R → knee → ankle → ball → toe_tip；ankle → heel；
  - 关节名与 CST 语义一致，供 mGear guide 点吸附与 rest 比对使用。
"""
import json

import maya.cmds as cmds

PARENTS = {
    "motion_root": None,
    "hips": "motion_root",
    "spine1": "hips",
    "spine2": "spine1",
    "spine3": "spine2",
    "neck_base": "spine3",
    "neck_mid": "neck_base",
    "head_base": "neck_mid",
    "head_top": "head_base",
}
ORDER = list(PARENTS.keys())
for _s in ("L", "R"):
    PARENTS[f"shoulder_head.{_s}"] = "spine3"
    PARENTS[f"shoulder.{_s}"] = f"shoulder_head.{_s}"
    PARENTS[f"elbow.{_s}"] = f"shoulder.{_s}"
    PARENTS[f"wrist.{_s}"] = f"elbow.{_s}"
    PARENTS[f"hand_tail.{_s}"] = f"wrist.{_s}"
    PARENTS[f"hip.{_s}"] = "hips"
    PARENTS[f"knee.{_s}"] = f"hip.{_s}"
    PARENTS[f"ankle.{_s}"] = f"knee.{_s}"
    PARENTS[f"ball.{_s}"] = f"ankle.{_s}"
    PARENTS[f"toe_tip.{_s}"] = f"ball.{_s}"
    PARENTS[f"heel.{_s}"] = f"ankle.{_s}"
    ORDER += [f"shoulder_head.{_s}", f"shoulder.{_s}", f"elbow.{_s}", f"wrist.{_s}",
              f"hand_tail.{_s}", f"hip.{_s}", f"knee.{_s}", f"ankle.{_s}", f"ball.{_s}",
              f"toe_tip.{_s}", f"heel.{_s}"]


def maya_name(key):
    """Maya 节点名不接受 '.'（2026+ 会转成 '_'），统一转换。"""
    return key.replace(".", "_")


def build(joints_path, unit_scale=100.0, prefix="CST_", group_name="CST_reference_grp"):
    with open(joints_path, encoding="utf-8") as f:
        data = json.load(f)
    J = data["joints"]
    if "motion_root" not in J:
        J["motion_root"] = [0.0, 0.0, 0.0]

    created = []
    for name in ORDER:
        cmds.select(cl=True)  # 避免 joint 自动串成父子链
        j = cmds.joint(name=prefix + maya_name(name), position=(0, 0, 0))
        created.append(j)
    for name in ORDER:
        parent = PARENTS[name]
        if parent:
            cmds.parent(prefix + maya_name(name), prefix + maya_name(parent),
                        relative=True, absolute=False)
    # 世界坐标定位（Blender Z-up 米 -> Maya Y-up 单位）
    for name in ORDER:
        p = J.get(name)
        if p is None:
            continue
        maya_p = (p[0] * unit_scale, p[2] * unit_scale, -p[1] * unit_scale)
        cmds.xform(prefix + maya_name(name), ws=True, t=maya_p)
    # 关节显示尺寸
    for name in ORDER:
        jn = prefix + maya_name(name)
        cmds.setAttr(jn + ".displayLocalAxis", 1)
        try:
            cmds.setAttr(jn + ".radius", 2.0)
        except Exception:
            pass
    if cmds.objExists(group_name):
        cmds.delete(group_name)
    grp = cmds.group(created[0], name=group_name)
    print("[maya_build_cst_reference] created %d joints under %s (prefix=%s)"
          % (len(ORDER), grp, prefix))
    return grp


def main(joints_path, unit_scale=100.0, prefix="CST_"):
    cmds.undoInfo(openChunk=True)
    try:
        return build(joints_path, unit_scale, prefix)
    finally:
        cmds.undoInfo(closeChunk=True)


if __name__ == "__main__":
    import sys
    args = sys.argv[1:] if len(sys.argv) > 1 else []
    if not args:
        print("usage: maya_build_cst_reference.py <skeleton_joints.json> [unit_scale]")
    else:
        main(args[0], float(args[1]) if len(args) > 1 else 100.0)
