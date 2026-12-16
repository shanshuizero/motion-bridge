# Motion Bridge T-pose 差异、极向量与手臂轨迹校验

## 1. 为什么肘腕位置正确时，手臂仍会拧转

肩、肘、腕三点约束两段骨的方向、弯曲角和弯曲平面。绕骨长轴转动时，三点可以保持原位。旧版 v4 已保护三点位置和弯曲平面，但把源骨架参考姿态中「骨轴相对肘平面的轴向零点」直接带到了 MetaHuman。跑停源左上臂的零点约 `−86.48°`，MetaHuman 左上臂约 `+3.75°`，所以旧输出即使位置拟合正确，左上臂仍会偏离目标解剖轴约 `90.23°`。源跑停右前臂的参考零点约 `+172.91°`，与 MetaHuman 右前臂的 `−24.56°` 相差约 `162.53°`，按最短有向角计。

同一套管线对比三种姿态。

| 姿态 | 对比内容 |
|---|---|
| 源原生参考姿态 | 读取 FBX、GLB 或 BVH 的原生 rest。FBX 可用 `--reference-frame` 显式选参考帧。记录两段骨长、原生弯曲量、实际极向量及源解剖轴偏移。 |
| MetaHuman 原生绑定 | 使用男性 170 `metahuman_base_joints.fbx`。解算读取实际输出资产的绑定参数。原始绑定左右肘各有约 `39.17°` 屈曲，可测出上臂和前臂各自的轴向零点。 |
| 对齐后的严格 T-pose | 统一到 `+X` 为人物左、`+Y` 上、`+Z` 前。双臂横向伸直，双腿沿 `−Y`，各段解剖 `+X` 指向子关节。严格伸直时三点不足以测出极向量。报告记录统一约定的手臂 `−Z`、腿部 `+Z`，实测字段为 `null`。 |

`tpose_comparison.json` 分别保存实际极向量、统一约定、将两条肢体弦旋到同一方向后的极向量夹角，以及两段骨长、对齐后的解剖骨向和原生 FBX 节点轴差。原生节点轴用于保留角色绑定，对齐后的解剖轴用于动作解算。两套角色对齐后，约定极向量的最大差小于 `10⁻¹²°`。这与不同源参考姿态的轴向零点偏移是两个独立量。

| 动作 | 源左/右肘参考屈曲 | 源极向量与目标原生极向量的夹角，弦对齐后 | 轴向零点取证 |
|---|---:|---:|---|
| 步行 | `51.68° / 13.91°` | `3.23° / 18.00°` | 源原生参考平面 |
| 跑停 | `33.52° / 119.40°` | `14.66° / 4.19°` | 源原生参考平面 |
| 翻跳 | `22.92° / 22.92°` | `40.70° / 40.75°` | 源原生参考平面 |
| 醉步坐下 | `1.40° / 1.41°` | 参考姿态接近伸直，无法稳定测量 | 各用 16 / 37 个可观测动作帧估计零点 |

[跑停源严格 T-pose FBX](../umf-data/motion-bridge-trajectory-v5/run_stop/intake/000-Take_001.umf/source_tpose.fbx) · [MetaHuman 全骨骼对齐 T-pose FBX](../umf-data/motion-bridge-trajectory-v5/standard/metahuman_aligned_tpose.fbx) · [63 槽标准 T-pose FBX](../umf-data/motion-bridge-trajectory-v5/standard/canonical_tpose.fbx) · [跑停姿态差异 JSON](../umf-data/motion-bridge-trajectory-v5/run_stop/intake/000-Take_001.umf/tpose_comparison.json)

## 2. 逐帧取证与校正

1. 在角色参考坐标中取肩 `S`、肘 `E`、腕 `W`，求肘相对 `S→W` 弦的垂直分量，得到位置极向量。`S→E` 和 `E→W` 的叉积给出弯曲平面。取单位段方向叉积的模长作为置信度，达到 `sin(5°)` 才将平面标为可观测。对接近伸直或折叠到共线的帧保存置信度和有效位。
2. 分别计算上臂、前臂绕段方向的有向滚转。可测的原生参考平面提供轴向零点。参考平面不可测时，对至少 5 帧可测动作做圆统计，结果足够一致时采用动作零点，否则使用严格 T-pose 的约定。`solver.npz` 同时存原始滚转、零点来源、连续平面和姿态相对零点的动态滚转。
3. 可观测帧使用原始三点形成的平面。近伸直短间隙内，从前后可观测帧沿骨向平行搬运平面并融合，单侧作用窗口为 `0.15 s`。权重随观测置信度下降时才提高。长间隙由源解剖姿态提供连续方向。采用四元数插值处理重采样，重采样后从三点重新计算位置极向量与置信度。
4. 目标轴向由「稳定平面 + 源动态滚转 + 目标轴向零点」构成。两段保持实际 MetaHuman 骨长，肘腕位置仍服从原动作的三点曲线。前臂修正同步传到手腕及选中的手指世界框架，保留手相对前臂的动作。腿部保持按原始位置极向量解算，并报告目标姿态差和轨迹误差。
5. 源原骨架的 FK、肢体 IK 和全身 IK 回放仍使用原生采样与原始极向量校验。目标轴向校正应用于跨角色投射。验证时分别检查原动作保真、目标的轨迹拟合和目标的轴向拟合。

## 3. 轨迹拟合与读回规则

带蒙皮 FBX 写回后，SDK 按该 take 的时间戳重新读取。给定源两段单位方向 `u`、`v` 与目标长度 `L1`、`L2`，相对肩或髋的参考曲线为 `elbow = L1·u`，`wrist = L1·u + L2·v`。这种比较把真实骨长差从轨迹残差中剔除。报告另存源关节位置、速度、根位移与输出原始位置，可以检查整段运动和身体移动。

- **位置和速度**记录中点、末端的 RMS、峰值和相对速度 RMS。IK 样本通过门槛为位置峰值 ≤ `1 mm`、分段骨向 ≤ `0.1°`。
- **极向量**在可观测帧记录弯曲平面夹角。门槛为缺失和反向计数均为 0，最大夹角 ≤ `1°`。
- **轴向**单独比较上臂和前臂回读框架与修正后的目标解剖框架，另报手腕相对前臂的保真误差。即使位置误差为零，旧版错误轴向也会在该项显现。
- **亚帧**用半帧 SDK 局部姿态对照相邻关键帧四元数插值，直接记录残差。输出曲线为 FBX 欧拉通道，实测四组样本的手臂半帧差最高约 `1.90°`。

四组动画各导出 FK、肢体 IK 和全身 IK。两种 IK 的肘腕或膝踝曲线峰值小于 `0.00001 mm`，最大平面偏差 `< 0.000003°`，无可观测平面反向或缺失。上臂、前臂的新轴向拟合残差均小于 `0.00001°`，腕相对前臂旋转误差小于 `0.00002°`。这些是样本时刻的数值回读结果。姿态驱动的肩部软组织变形属于 MetaHuman 控制器的单独验收项。

| 动作 | 曲线图 | 新版肢体 IK FBX |
|---|---|---|
| 步行 | [肘腕 XYZ 与轴向](../umf-data/motion-bridge-trajectory-v5/walk/limb_trajectory.png) | [FBX](../umf-data/motion-bridge-trajectory-v5/walk/limb_ik.fbx) |
| 跑停 | [肘腕 XYZ 与轴向](../umf-data/motion-bridge-trajectory-v5/run_stop/limb_trajectory.png) | [FBX](../umf-data/motion-bridge-trajectory-v5/run_stop/limb_ik.fbx) |
| 翻跳 | [肘腕 XYZ 与轴向](../umf-data/motion-bridge-trajectory-v5/flip/limb_trajectory.png) | [FBX](../umf-data/motion-bridge-trajectory-v5/flip/limb_ik.fbx) |
| 醉步坐下 | [肘腕 XYZ 与轴向](../umf-data/motion-bridge-trajectory-v5/drunk_ws3/limb_trajectory.png) | [FBX](../umf-data/motion-bridge-trajectory-v5/drunk_ws3/limb_ik.fbx) |

[新旧轨迹汇总 CSV](../umf-data/motion-bridge-trajectory-v5/trajectory_comparison.csv) · [跑停完整曲线 NPZ](../umf-data/motion-bridge-trajectory-v5/run_stop/limb_ik.trajectory.npz) · [亚帧旋转报告](../umf-data/motion-bridge-trajectory-v5/subframe_arm_rotation.json)

Maya MCP 对跑停和翻跳各抽查五帧，每份导入 1185 骨和 54 个 Skin Cluster。与 SDK 最大差为 `1.55 × 10⁻⁸ m / 0.00000242°`，临时命名空间已清理并恢复原场景。另从步行入库记录重建 26 个目标样本，独立回读的完整肢体通过轨迹拟合。 [Maya 位置与轴向报告](../umf-data/motion-bridge-trajectory-v5/maya_mcp_summary.json) · [入库数据重建 FBX](../umf-data/motion-bridge-trajectory-v5/walk/archive_fit.fbx) · [派生 UMF 拟合报告](../umf-data/motion-bridge-trajectory-v5/walk/archive_fit.umf/target_fit.json)

## 4. 复跑与入库迁移

从 `motion-bridge` 执行。`--only` 可指定 `walk`、`run_stop`、`flip` 或 `drunk_ws3`。省略时处理四组。后台只使用 Python FBX SDK 和 NumPy 完成解算、写回和回读。绘图脚本使用 Pillow。

```powershell
$py = 'D:/GAT/Python/GDesktop310/.venv/Scripts/python.exe'
$out = '../umf-data/trajectory-reproduction'
& $py -m examples.tools.validate_solver_library ../new_animation_lib $out --only run_stop
& $py -m fbxpipe.cli verify-solver --umf "$out/run_stop/intake/000-Take_001.umf"
```

新图为 `cst-solver-v5`。使用原始动画重建标准与重新摄取旧 v4 解算档案，可为已有动作生成两段零点、可信度和曲线。`ingest` 在每个 take 写入 `source_tpose.fbx`、`tpose_comparison.json`、`trajectory.npz` 和 `trajectory.json`。`retarget` 与 `retarget-mesh` 在 FBX 旁写出 `.trajectory.npz` 和 `.trajectory.json`。从 NPZ 创建完整、无过渡且未指定额外目标的新 take 时，`apply` 会把 `target_fit.npz` 和 `target_fit.json` 写入派生 UMF。普通 UMF 仍可读取。
