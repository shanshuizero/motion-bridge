# Motion Bridge 米制通用骨架与 IK 平面校验

本版从更新后的 `base_joint_fbx.fbx` 派生。使用源骨架的关节位置、预弯和参考定位点，统一成米制、右手系、+Y 向上、+Z 向前、+X 为角色左侧的 V2 简化骨架。输出为 28 个求解关节、31 个测量标记、23 个刚性人体包裹网格和 4 个独立肘膝校验平面。31 个标记中有 17 个源定位骨保留 Joint 类型，FBX 共 45 个 Skeleton 节点。手部只有整掌及手端观测。 [源 FBX](../base_joint/base_joint_fbx.fbx) · [包裹网格和 IK 平面预览](../base_joint/unified_biped_v2/preview.png)

## 1. 文件

| 文件 | 用途 |
|---|---|
| [unified_biped_reference.fbx](../base_joint/unified_biped_v2/unified_biped_reference.fbx) | 静态参考骨架。骨骼 Rotate 为零、缩放为 1，`mark_head_top` 定位骨的 Y 为 1.700 m。 |
| [unified_biped_reference_maya_cm.fbx](../base_joint/unified_biped_v2/unified_biped_reference_maya_cm.fbx) | 静态参考的 Maya 导入副本，位移和网格坐标已按厘米写入。在米制或厘米制场景中使用 FBX 导入的 Automatic 单位选项，父组和骨骼缩放均为 1，物理高度为 1.700 m。 |
| [unified_biped_ik_check.fbx](../base_joint/unified_biped_v2/unified_biped_ik_check.fbx) | `Limb_IK_Plane_Check` 共 73 帧，30 fps。第 36 帧附近可查看最大弯折。 |
| [rig.json](../base_joint/unified_biped_v2/rig.json) | 关节层级、参考基、来源别名、各链长及 Pole 方向、显示网格和校验平面。 |
| [ik-check-job.json](../base_joint/unified_biped_v2/ik-check-job.json) | 可用现有 `solve --rig` 重放的四肢目标。 |
| [quality.json](../base_joint/unified_biped_v2/quality.json) | 源 FBX 记录、输出 SDK 回读、每帧求解与四条链的平面误差。 |

## 2. 重建与命名

源 FBX 已标记米制且网格数量为 0。SDK 仍读到源关节的 `LclScaling=(0.01,0.01,0.01)`。新骨架从世界点位重建局部偏移，输出节点缩放为 1。左右肢体的局部 +X 均对齐各自子骨方向，使用源肘后侧与膝前侧作为次轴的标定依据。源 `hend_end` 是头部末端骨点，读取约 1.699867 m。输出将其归作头顶定位点 `mark_head_top`，校准 Y 至 1.700 m，调整约 0.133 mm。

FBX 的 `PreRotation` 保存静态局部参考轴，`LclRotation` 保存相对于参考的动画旋转。Maya 2025 将静态轴读入 `jointOrient`。首版构建曾把参考骨轴直接写入 `LclRotation`，也统一用 Null 写出测量点。本版恢复了源定位骨类型与层级。两侧的掌法线和手端骨搭在各自掌中心骨下。项目生成的辅助测量点及 IK 控制器仍使用 Null。顶层 `MotionBridge_UnitRoot` 承接 Maya 导入器的内部单位换算，骨架根和所有关节在 Maya 导入后仍为单位缩放。

| 源命名 | 标准角色 |
|---|---|
| `root` | `motion_root` |
| `pelvi_front`、`chest_front` | `mark_pelvis_forward_ref`、`mark_chest_forward_ref` |
| `arm_back_l/r`、`leg_front_l/r` | `mark_elbow_pole_ref_l/r`、`mark_knee_pole_ref_l/r` |
| `hand_mid_l/r`、`hand_down_l/r`、`hand_end_l/r` | `mark_palm_center_l/r`、`mark_palm_normal_ref_l/r`、`mark_hand_tip_l/r` |
| `toes_end_l/r`、`heel_l/r` | `mark_toe_tip_l/r`、`mark_heel_l/r`。保留 `ball_l/r` 前掌滚动关节。 |

包裹网格按所驱动的身体关节命名并跟随骨骼。手部用单个整手网格，足部各有后足和前足两个网格。静态参考的四个足部网格最低点均通过 Y=0 校验。脚尖、脚跟标记保留源测量，足底另有用于接触的标定参考。包裹网格用于查看体型、姿势和末端落点，实际角色蒙皮须通过带蒙皮的角色绑定输出。

## 3. 四肢 IK 与验收

源 FBX 包含四个名为 `ikHandle1` 至 `ikHandle4` 的 Null。同目录 Maya 场景的右臂 Handle 已补齐。FBX SDK 读取的原生 IK 约束计数为零，源右腿 Handle 与右踝相距约 0.386 m。因此新的四条数学 IK 链从真实的腕踝坐标初始化目标，以头尾间连线和独立上级空间中的 Pole 方向定义校验平面。源定位点仍保留为参考。运行时 IK 使用现有后台两段算法，FBX 动态校验文件保存求解后的骨骼、平面、目标和 Pole 导引的动画曲线。 [两段 IK](rig_v2/solve.py) · [构建命令实现](rig_v2/authored.py) · [Maya 源场景](../base_joint/base_joint_maya.ma)

- **蓝色为左右肘平面，绿色为左右膝平面。** 平面位于独立的 `IK_PLANE_GUIDES` 组。移动测试中四片平面相对首帧变化约 **6.14–15.14°**。
- **73 帧 SDK 回读。** 四条肢体链上肘膝离面最大 **0.000035 mm**，腕踝到目标最大 **0.000066 mm**。所有帧的肘膝都处于 Pole 指定侧，求解和回读保持原局部段长。
- **Maya 2025 导入。** 在厘米和米制场景分别验证静态与动画 FBX。静态 45 个关节的 Rotate 全为零，所有关节缩放为 1，头顶高度为 1.700 m。动态第 36 帧可正常读出肘膝旋转和腕踝目标。
- **FBX 用途。** 静态文件展示参考姿态，动画文件展示预先算出的 IK。实时重新布置目标可通过 `rig.json` 和姿态任务调用后台求解器。

从项目目录复建到新的输出文件夹。

~~~powershell
py -3.10 -m rig_v2.authored --source '../base_joint/base_joint_fbx.fbx' --out '../base_joint/unified_biped_v2_rebuild'
~~~

也可以只重放或调整已给的 IK 校验任务。

~~~powershell
$pack = '../base_joint/unified_biped_v2'
py -3.10 -m rig_v2.cli solve --rig "$pack/rig.json" --job "$pack/ik-check-job.json" --out '../base_joint/unified_biped_ik_replay.fbx'
~~~
