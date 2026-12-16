# MetaHuman 原生严格 T-pose 标准与重定向验证

## 当前标准

Motion Bridge 使用 `D:\cursor_work\transform_animation\metahuman\base_body\base_rig_male_170cm.fbx` 的原生参考姿态作为默认 MetaHuman 标准。FBX 的 78 个骨骼节点、9 个蒙皮网格、70 个 FBX Skin Cluster 及 9 个 Bind Pose 记录均通过 SDK 核对。文件使用厘米和 Maya Y-up。标准构建直接读取原生参考姿态，保留骨骼位置、方向及原始尺寸。文件名标称 170 cm，`head_end` 相对足部地面标记的骨点高度约为 179.91 cm，参考比例为 `1.0`。 [标准质量报告](../umf-data/motion-bridge-male170-authored/standard/quality.json)

| 用途 | 文件 | 内容 |
|---|---|---|
| 原生绑定与展示 | [native_bind.fbx](../umf-data/motion-bridge-male170-authored/standard/native_bind.fbx) | 和输入 FBX 字节一致，含原生严格 T-pose、骨架、网格、蒙皮和原文件的动画栈。带蒙皮重定向以此作为目标。 |
| CST / UMF 参考 | [canonical_tpose.fbx](../umf-data/motion-bridge-male170-authored/standard/canonical_tpose.fbx)、[cst.json](../umf-data/motion-bridge-male170-authored/standard/cst.json)、[reference.umf](../umf-data/motion-bridge-male170-authored/standard/reference.umf/manifest.json) | CST 63 个语义槽位及以米表示的单帧参考姿态。参考 UMF 标记哪些槽位有原生节点。 |
| 原生骨架查看 | [metahuman_aligned_tpose.fbx](../umf-data/motion-bridge-male170-authored/standard/metahuman_aligned_tpose.fbx)、[aligned_tpose.npz](../umf-data/motion-bridge-male170-authored/standard/aligned_tpose.npz) | 78 骨的参考姿态，用于核对原生骨架和数学空间中的变换。 |
| 映射与解算器 | [profile.json](../umf-data/motion-bridge-male170-authored/standard/profile.json)、[rig_rest.json](../umf-data/motion-bridge-male170-authored/standard/rig_rest.json)、[solver_rig.json](../umf-data/motion-bridge-male170-authored/standard/solver_rig.json)、[alignment.json](../umf-data/motion-bridge-male170-authored/standard/alignment.json) | 语义映射、实际蒙皮链接、骨轴、肘膝弯曲平面、链段长度、原生骨架指纹和解算图版本。 |

新骨架使用 `spine_04`、`head_end`、`top_l/r`、`heel_l/r` 分别映射到 CST 的上胸、头端、趾端和脚跟。四肢数学标架与极向量以关节点几何和原生骨轴计算，作为源动画求解和写回之间的转换参数。对外部输入仍生成可核对的源姿态和关节轨迹。此前的生成式严格 T-pose 和测试报告记录历史版本，现行默认标准包位于 `umf-data/motion-bridge-male170-authored/standard`。

## 动画库回归

对 `new_animation_lib` 四段原始 FBX，按原始 take 和时间戳重新入库，并各输出 FK、肢体 IK、全身 IK 三个带蒙皮 FBX。每个 take 的 UMF 包含标准动作 `data.npz`、原始采样 `native.npz`、解算器数据 `solver.npz`、风格记录及关节轨迹。各输出的 `.quality.json` 记录写入和蒙皮对照，`.trajectory.json` 与 `.trajectory.npz` 记录关节轨迹及拟合，`.comparison.npz` 保存 FBX 回读的关节点与四肢平面对照。

| 输入 | 帧数 | 输出 FBX |
|---|---:|---|
| [walk.fbx](../new_animation_lib/workbench/filtering_animation/walk.fbx) | 101 | [FK](../umf-data/motion-bridge-male170-authored/walk/fk.fbx) · [肢体 IK](../umf-data/motion-bridge-male170-authored/walk/limb_ik.fbx) · [全身 IK](../umf-data/motion-bridge-male170-authored/walk/full_body_ik.fbx) |
| [run_stop.fbx](../new_animation_lib/running/run_stop.fbx) | 101 | [FK](../umf-data/motion-bridge-male170-authored/run_stop/fk.fbx) · [肢体 IK](../umf-data/motion-bridge-male170-authored/run_stop/limb_ik.fbx) · [全身 IK](../umf-data/motion-bridge-male170-authored/run_stop/full_body_ik.fbx) |
| [flip.fbx](../new_animation_lib/jumping/flip.fbx) | 101 | [FK](../umf-data/motion-bridge-male170-authored/flip/fk.fbx) · [肢体 IK](../umf-data/motion-bridge-male170-authored/flip/limb_ik.fbx) · [全身 IK](../umf-data/motion-bridge-male170-authored/flip/full_body_ik.fbx) |
| [drunk_ws3.fbx](../new_animation_lib/character_sits/drunk_ws3.fbx) | 536 | [FK](../umf-data/motion-bridge-male170-authored/drunk_ws3/fk.fbx) · [肢体 IK](../umf-data/motion-bridge-male170-authored/drunk_ws3/limb_ik.fbx) · [全身 IK](../umf-data/motion-bridge-male170-authored/drunk_ws3/full_body_ik.fbx) |

- **源动作重建**。各 take 从归档 NPZ 用三套求解器重放，对照独立采样的源骨架变换，通过 1 mm 和 1° 门槛。 [run_stop 的归档重放](../umf-data/motion-bridge-male170-authored/run_stop/replay_from_archive.json)
- **FBX 写回**。12 个输出相对写回前求解结果的最大位置误差为 `0.00493 mm`，最大世界旋转误差为 `0.000031°`。四肢的可靠极向量采样无反转或缺失，四个肢体的运动帧数与源动作采样一致。SDK 核对了蒙皮拓扑、骨骼链接、权重和绑定矩阵。 [四肢对照表](../umf-data/motion-bridge-male170-authored/comparison.csv)
- **Maya MCP**。临时导入原生参考绑定和 12 个输出。每个文件均读到 78 个关节和 9 个 Maya `skinCluster`，每个动作按 5 个时刻抽查四肢的 12 个关节。与 SDK 回读相比，最大位置差异约 `0.000018 mm`，最大世界旋转差异约 `0.0000035°`。验证后清理临时节点并恢复原场景状态。 [Maya 采样报告](../umf-data/motion-bridge-male170-authored/maya_mcp_validation.json)

## 复跑命令

在 `motion-bridge` 目录运行。`build-standard` 和批量验证输出到独立目录，便于保留现有结果。

```powershell
$mbPython = 'D:/GAT/Python/GDesktop310/.venv/Scripts/python.exe'
& $mbPython -m fbxpipe.cli build-standard --out '../umf-data/male170-check/standard'
& $mbPython -m examples.tools.validate_solver_library '../new_animation_lib' '../umf-data/male170-check'
```

`ingest` 和批量摄取默认引用现行标准包。`retarget-mesh` 默认使用标准包里的 `native_bind.fbx`，也支持传入显式目标和标准包。旧标准版本的参考数据仍可按原版本读取，新标准下的分析与重定向使用从原始动作重新摄取的 UMF。
