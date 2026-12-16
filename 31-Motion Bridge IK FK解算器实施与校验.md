# Motion Bridge IK/FK 解算器实施与校验

## 1. 标准角色与骨架坐标

默认输入为 `D:/cursor_work/transform_animation/metahuman/base_body/metahuman_base_joints.fbx`，男性 170。`build-standard` 从同一个 FBX 生成两个空间。`canonical_tpose.fbx` 是 1.700 m、脚底归零的 63 槽 CST 标准。`metahuman_aligned_tpose.fbx` 保存 1185 骨的对齐姿态。`native_bind.fbx` 保存可写入动画的原尺寸带蒙皮副本，原件保持可追溯。该副本清理了 3099 条与 Skin Cluster 不一致的绑定姿态记录，回读冲突为 0，蒙皮链接与变形校验通过。

在标准空间采用米制右手系，`+X` 为角色左侧，`+Y` 向上，`+Z` 向前。上臂、前臂、大腿和小腿的解剖 `+X` 指向下一关节。参考 `+Y` 是极向量方向，手臂指向标准世界 `−Z`，腿指向 `+Z`。局部 `+Z` 由前两轴叉乘得到。标准严格 T-pose 的肘膝伸直，此时以参考轴定义极向量。动作中的肘膝弯曲由源关节位置确定。

默认 MetaHuman 和任意已完成映射的输入共用 `cst-solver-v4` 图、链顺序、字段和计算代码。`solver_rig.json` 保存图指纹、角色指纹、原生骨骼顺序和父链、绑定矩阵、对齐轴、肢体长度、末端基准、参考极向量和屈曲正轴。源、标准与目标各自有独立的角色参数。绑定矩阵与骨轴标定作为参数传入同一求解器。

## 2. 三路解析与回放

| 路径 | 输入记录 | 复现与校验 |
|---|---|---|
| `fk` | 身体基准中的根位移、朝向、骨盆偏移和各槽姿态。另存原生骨架的完整局部旋转、平移和实际父链。 | 源回放由完整局部通道执行 FK。目标根据自身解剖轴构建期望姿态，沿实际父链换算局部旋转。源、目标脊柱链数量不同时依据绑定链弧长插值累计姿态。 |
| `limb_ik` | 四肢各三点、观测极向量、极向量可观测标志、两段轴向扭转、屈曲量和手脚朝向。 | 以运动方向和目标段长构造终点，用两骨解析 IK 与极向量确定中点。随后还原两段骨的轴向扭转与末端朝向。原骨架回放保留辅助骨的 FK 通道，并应用源骨轴校正。 |
| `full_body_ik` | 以上控制，加上四肢目标点与启用掩码、骨盆/胸/头的姿态和位置约束。 | 以解析 IK 预求解，随后用阻尼最小二乘同时处理全身位置约束。固定根节点和局部段长，目标越界或残差超限时拒绝写回。预求解已满足全身约束的帧允许零次迭代。 |

四分之一圈或半圈的腕部轴向变化仍可能来自原素材。报告标记源素材中超过 `720°/s` 的世界旋转变化，便于在原 FBX 和输出间定位。直接传递时保留这些变化。肘膝接近伸直或完全折叠时，弯曲平面的可观测性变差。方向比较只在两段夹角的正弦绝对值至少为 `sin(5°)` 时计算，逐帧 NPZ 保留其余样本与极向量标志。

## 3. 入库文件与编辑入口

| 文件 | 用途 |
|---|---|
| `data.npz`、`manifest.json`、`style.json` | 标准 CST 运动、UMF 时间和来源、风格与接触指标。 |
| `native.npz` | 源格式解码后的世界位置、旋转、骨名、原始秒时钟与可用时的有效位。用作三路回放的独立观测。 |
| `solver.npz`、`solver_rig.json` | 三套逐帧控制、原生回放通道、图及角色参数。根、躯干、头、四肢控制能独立重读。 |
| `solver_validation.json`、`solver_replay.csv` | 按 FK、肢体 IK、全身 IK 保存有效样本数、误差、约束残差、源跳变及每帧误差。 |
| `alignment.json`、`aligned_tpose.npz`、`profile.json` | 源骨架对齐矩阵、标定结果及语义映射。 |

`solver.npz` 使用无 pickle 的 NumPy 数组。`timestamps` 为 F 个 `float64` 秒时刻。`fk_anatomy_xyzw` 和 `fk_positions_m` 按 F × 63 的固定 CST 顺序存放，`fk_native_local_xyzw` 和 `fk_native_offsets_m` 按 F × 源骨骼数存放。`limb_points_m` 为 F × 4 × 3 × 3，索引依次为帧、肢体、近端/中点/末端、XYZ。四肢顺序为左臂、左腿、右臂、右腿。`limb_pole` 与 `limb_roll_xyzw` 记录弯曲方向和每段扭转。`full_body_goals_m` 为 F × 4 × 3，`full_body_torso_positions_m` 为 F × 3 × 3，躯干顺序为骨盆、胸、头。`solver_rig.json` 以完整精度保存原生 rest，重读时校验精确 rest 指纹，避免近伸直肢体因校准舍入放大误差。

在工作区项目目录执行以下 PowerShell。默认 `retarget-mesh` 使用 `limb_ik`。可指定 `fk` 或 `full_body_ik` 进行同一来源的对照。`verify-solver` 只需入库文件，可在没有原动画 FBX 的机器上复算。

```powershell
$py = 'D:/GAT/Python/GDesktop310/.venv/Scripts/python.exe'
$standard = '../umf-data/solver-reproduction/standard'
$source = '../new_animation_lib/workbench/filtering_animation/walk.fbx'
$intake = '../umf-data/solver-reproduction/walk/intake'
& $py -m fbxpipe.cli build-standard --out $standard
& $py -m fbxpipe.cli ingest --input $source --standard $standard --out $intake
$take = "$intake/000-Take_001.umf"
& $py -m fbxpipe.cli verify-solver --umf $take
& $py -m fbxpipe.cli retarget-mesh --source $source --take 'Take 001' --profile "$take/profile.json" `
  --standard $standard --solver limb_ik --out '../umf-data/solver-reproduction/walk/limb_ik.fbx'
```

`apply` 从入库解算记录按时钟选择帧段，支持既有部位编辑、摆臂、前倾、步幅权重和可选足锁。风格确实改变标准姿态时，从修改后的 UMF 重新提取控制。零强度与无风格设置走同一路径。全身新 take 支持 `solver: "full_body_ik"` 与 `ik_goals`，目标以目标角色米制空间提供单个位置或逐帧位置。显式目标在同一帧联合求解。不同体型通过目标 FBX 的绑定尺寸参与解算。局部骨长调整需要提供相应绑定的目标角色资产。

旧 UMF 仍可读取。已有记录包含旧版本解算图时，使用原始动画和新标准重跑 `ingest`，重新生成带新图指纹的记录。旧 UMF 无解算记录时，编辑路径可从标准空间估算控制，其来源标记为 `estimated`。

## 4. 顺序与验收规则

1. **标准骨架。** SDK 回读 CST 高度、脚底、关节父链。按标准轴检查两侧上下臂和大小腿的轴矩阵与骨向。带蒙皮副本逐个核对 Skin Cluster 链接、绑定矩阵和抽样变形。
2. **源解码及映射。** 按真实 take、时间戳、单位和轴系读入。关键链有冲突时输出诊断。每个角色记录与标准相同的图指纹，各自绑定和轴向形成不同角色指纹。
3. **三路原骨架回放。** 使用独立观测检查每帧有效骨骼，位置 ≤ 1 mm 且方向 ≤ 1°。全身约束残差 ≤ 1 mm。回归用错极向量验证 IK 可被此门槛拦截，并移动手腕目标验证全身联合迭代能够收敛。
4. **带蒙皮写回。** 保留目标实际父空间、绑定和 FBX 单位，回读写入前后的节点矩阵及时间跨度。位置 ≤ 1 mm 且方向 ≤ 1°。按源时钟另查四肢骨向、可观测极向量、屈曲差和相邻帧方向变化。IK 路径要求有观测时缺失与反向均为 0，骨向误差 ≤ 0.1°，平面误差 ≤ 1°。
5. **Maya MCP 复核。** 将已通过 SDK 回读的 FBX 导入 Maya 临时命名空间，对比关节世界位置和弯曲平面，核对骨数及 Skin Cluster 数。验证后清理临时命名空间并恢复原场景。解算、写回和入库由 FBX SDK 与 NumPy 完成。

批量复现命令从 `motion-bridge` 执行。

```powershell
& $py -m examples.tools.validate_solver_library ../new_animation_lib ../umf-data/solver-reproduction-all
```

## 5. 动画库实测

SDK 对四个原始 take 分别跑完 FK、肢体 IK、全身 IK。12 份带蒙皮输出均保留原 take 的采样时刻，SDK 写回最大误差 `0.00503 mm / 0.0000304°`，54 个带蒙皮网格的绑定姿态冲突均为 0。从归档独立复算原骨架，最大误差 `0.00427 mm / 0.00000513°`。

| 来源 | 帧数和帧率 | 左臂相邻方向活动样本（源 / 肢体 IK） | 各肢体可观测平面最大误差（两种 IK） | 带蒙皮 FBX |
|---|---:|---:|---:|---|
| 步行 | 101 @ 30 | 80 / 80 | `0.00000235°` | [FK](../umf-data/motion-bridge-ikfk-v4/walk/fk.fbx) · [肢体 IK](../umf-data/motion-bridge-ikfk-v4/walk/limb_ik.fbx) · [全身 IK](../umf-data/motion-bridge-ikfk-v4/walk/full_body_ik.fbx) |
| 跑停 | 101 @ 30 | 61 / 61 | `0.00000295°` | [FK](../umf-data/motion-bridge-ikfk-v4/run_stop/fk.fbx) · [肢体 IK](../umf-data/motion-bridge-ikfk-v4/run_stop/limb_ik.fbx) · [全身 IK](../umf-data/motion-bridge-ikfk-v4/run_stop/full_body_ik.fbx) |
| 翻跳 | 101 @ 30 | 100 / 100 | `0.00000050°` | [FK](../umf-data/motion-bridge-ikfk-v4/flip/fk.fbx) · [肢体 IK](../umf-data/motion-bridge-ikfk-v4/flip/limb_ik.fbx) · [全身 IK](../umf-data/motion-bridge-ikfk-v4/flip/full_body_ik.fbx) |
| 醉步与坐下 | 536 @ 24 | 515 / 515 | `0.00000095°` | [FK](../umf-data/motion-bridge-ikfk-v4/drunk_ws3/fk.fbx) · [肢体 IK](../umf-data/motion-bridge-ikfk-v4/drunk_ws3/limb_ik.fbx) · [全身 IK](../umf-data/motion-bridge-ikfk-v4/drunk_ws3/full_body_ik.fbx) |

两种 IK 的四肢可观测平面缺失和反向计数均为 0。活动样本指相邻样本的上臂或前臂骨向差超过 `0.01°`。步行版左臂的最大额外相邻旋转约 `0.00000084°`，在原动画已采样帧上测得。 [四肢比较 CSV](../umf-data/motion-bridge-ikfk-v4/comparison.csv) · [手脚与长骨旋转比较](../umf-data/motion-bridge-ikfk-v4/orientation_comparison.json) · [标准轴 SDK 回读](../umf-data/motion-bridge-ikfk-v4/standard/solver_axes_validation.json)

也用同一个时钟回读了反馈中给出的旧版 `limb-alignment/walk/retarget_full.fbx`。SDK 在该磁盘副本中读到了 80 个左臂活动区间。旧文件的画面异常仍缺少可复现的导入场景证据。 [旧文件与新版步行逐链对照](../umf-data/motion-bridge-ikfk-v4/walk/previous_output_comparison.json)

Maya MCP 对每组肢体 IK 抽查五帧，共 20 帧。四份文件各导入 1185 骨和 54 个 Maya Skin Cluster。Maya 相对 SDK 的最大关节位置差 `1.55 × 10⁻⁸ m`。临时导入结束后已恢复原场景。 [Maya MCP 报告](../umf-data/motion-bridge-ikfk-v4/maya_mcp_summary.json)

另外从步行 UMF 直接重建了 `[10,42)` 片段。`apply` 只使用入库记录和目标绑定，按目标 24 fps 生成 26 个样本的新 take `Walk_From_Archive`。新 FBX 与派生 UMF 的三路回放通过。 [任务](../umf-data/motion-bridge-ikfk-v4/walk/from_npz.job.json) · [FBX](../umf-data/motion-bridge-ikfk-v4/walk/from_npz.fbx) · [报告](../umf-data/motion-bridge-ikfk-v4/walk/from_npz.quality.json)

## 6. 后续求解器评估

当前全身求解使用 NumPy 阻尼最小二乘，并固定根和绑定段长。要加入关节限位、接触权重、多任务优先级，可用 Pink 比较 QP 约束表达，用 Pinocchio 比较 FK/Jacobian 的速度和数值稳定性。引入候选前应固定版本并在同一批输入上比较约束残差、迭代次数、CPU 耗时与弯曲平面。需要验证地面接触、动量和摩擦时，可将 MuJoCo 作为独立物理对照。 [Pink](https://github.com/pink-kinematics/pink) · [Pinocchio](https://github.com/stack-of-tasks/pinocchio) · [MuJoCo](https://github.com/google-deepmind/mujoco)
