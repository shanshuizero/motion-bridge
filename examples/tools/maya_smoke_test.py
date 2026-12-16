"""maya_smoke_test.py — 在 mayapy 里验证：FBX 导入 + CST 参考骨架 + guide 吸附脚本。

用法：
  mayapy maya_smoke_test.py <fbx> <joints.json> <plan_out.json> <tools_dir>

检查项：
  1. FBX 导入后的网格身高/包围盒/单位；
  2. 导入的参考骨架骨数；
  3. maya_build_cst_reference 生成的关节数量与关键坐标；
  4. maya_align_guides 的 dump/plan/apply 在小规模假 guide 上是否工作。
"""
import json
import os
import sys

import maya.standalone
maya.standalone.initialize(name="python")

import maya.cmds as cmds  # noqa: E402

argv = sys.argv[1:]
fbx, joints_json, plan_out, tools_dir = argv[0], argv[1], argv[2], argv[3]
sys.path.append(tools_dir)

report = {}
cmds.file(new=True, force=True)
cmds.currentUnit(linear="cm", angle="deg", time="30fps")

try:
    cmds.loadPlugin("fbxmaya", quiet=True)
    report["fbx_plugin"] = True
except Exception as exc:  # noqa: BLE001
    report["fbx_plugin"] = f"error: {exc}"

cmds.file(fbx, i=True, type="FBX", ignoreVersion=True, ra=True,
          mergeNamespacesOnClash=False, options="fbx", pr=True)

report["unit"] = cmds.currentUnit(q=True, linear=True)
meshes = cmds.ls(type="mesh", long=True)
report["meshes"] = len(meshes)
if meshes:
    parent = cmds.listRelatives(meshes[0], parent=True, fullPath=True)[0]
    bb = cmds.exactWorldBoundingBox(parent)
    report["mesh_bbox_cm"] = [round(v, 2) for v in bb]
    report["mesh_height_cm"] = round(bb[4] - bb[1], 2)  # Y-up: maxY-minY

all_joints = cmds.ls(type="joint", long=True)
report["imported_joints"] = len(all_joints)

# CST 参考骨架
import maya_build_cst_reference as cst  # noqa: E402
grp = cst.main(joints_json, 100.0, prefix="CST_")
cst_joints = cmds.listRelatives(grp, allDescendents=True, type="joint", fullPath=True) or []
report["cst_joint_count"] = len(cst_joints)
for name in ("CST_hips", "CST_head_top", "CST_ankle_L", "CST_toe_tip_L"):
    if cmds.objExists(name):
        report.setdefault("cst_positions_cm", {})[name] = [
            round(v, 2) for v in cmds.xform(name, q=True, ws=True, t=True)
        ]

# 假 guide：模拟 mGear 命名，放在对应关节附近 + 小偏移（模拟手工摆放误差）
import maya_align_guides as al  # noqa: E402
ref = al._ref_positions(joints_json, 100.0, "CST_")
pairs = {
    "leg_L0_ankle": "CST_ankle_L",
    "leg_L0_knee": "CST_knee_L",
    "leg_L0_heel": "CST_heel_L",
    "arm_L0_elbow": "CST_elbow_L",
}
fake = {}
offset = [3.0, 2.0, -1.5]  # cm，模拟未对齐
for gname, target in pairs.items():
    loc = cmds.spaceLocator(name=gname)[0]
    p = ref[target]
    cmds.xform(loc, ws=True, t=(p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]))
    fake[gname] = loc

dumped = al.dump()
plan = al.plan(joints_json, plan_out, prefix="CST_")
report["guide_candidates"] = len(dumped)
report["plan_entries"] = len(plan)
mapped = {p["guide"].split("|")[-1]: p["joint"] for p in plan if p.get("joint")}
report["plan_mapped"] = mapped
moved = al.apply(plan_out)
report["guide_moved"] = moved
after = {}
for gname, loc in fake.items():
    after[gname] = [round(v, 2) for v in cmds.xform(loc, q=True, ws=True, t=True)]
report["fake_guides_after_cm"] = after

print("MAYA_SMOKE " + json.dumps(report, ensure_ascii=False))
