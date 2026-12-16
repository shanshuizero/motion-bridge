# Maya 轴向严格 T-pose 与极向量校准

## 坐标和严格姿态

先用 FBX SDK 将源轴系和单位换算到同一个米制右手参考空间。按 Maya Y-up 约定，`+X` 为人物左，`+Y` 为上，`+Z` 为前。参考姿态以骨盆的左右、前后位置定中心，脚底参考点归零。MetaHuman CST 的身高按 `HeadEnd` 至地面归一为 `1.700 m`。逐一保留源骨架的实际节点名与父链。

| 区域 | 几何约束 | 定向约束 |
|---|---|---|
| 躯干、颈、头 | 从骨盆到头或头端的实际父链放在中线 `X=0`。包括中间未映射的脊柱和颈椎节点。 | 本版中线骨沿 `+Y`，保留各段原生长度。 |
| 肩、上臂、前臂、手腕 | 左右肩镜像。每条 `upperarm → lowerarm → hand` 的 `Y` 恒定，整条臂位于平行 XZ 的平面。左右以成对平均骨长重建。 | 左臂解剖 `+X` 朝世界 `+X`，右臂解剖 `+X` 朝世界 `−X`。约定肘极向量为 `−Z`，臂向与极向量在同一个 XZ 平面。 |
| 双手 | 腕和已映射指节位于同一水平面，指节左右镜像。 | 手轴朝肢体外侧，掌法向为 `−Y`。用食指侧和小指侧的跨度检查掌背朝 `+Y`。缺少指节证据时记录为前臂参考推定。 |
| 大腿、小腿、脚、前脚掌 | 每条 `thigh → calf → foot → ball → toe` 的 `X` 恒定。两侧在各自平行于 YZ 的平面，左右腿高和主链对称。 | 大腿和小腿解剖 `+X` 指向 `−Y`，约定膝极向量为 `+Z`。脚踝至前脚掌向前且可向下，横向分量为零。源文件只有 `Toe0` 时，把它作为前脚掌方向的观测点，报告保留 `Toe` 语义。 |

严格伸直使肘、膝三点共线。报告中的极向量是解剖坐标定义，实测弯曲平面应在后续动作中按可信度测量。肩、髋、末端的镜像约束用在参考姿态副本。对称化会平均成对骨长并调整某些局部平移。MetaHuman 原生绑定和蒙皮仍通过自己的原生轴与绑定矩阵求值。

## 交付资产

- `canonical_tpose.fbx` 为 63 槽、1.70 m 的 MetaHuman CST 标准。[标准骨架](../umf-data/motion-bridge-strict-tpose-v6/standard/canonical_tpose.fbx)
- `metahuman_anatomical_tpose.fbx` 为 1185 骨全骨架查看版，主关节使用统一解剖轴。`metahuman_aligned_tpose.fbx` 使用同样的姿态和关节点，保留原生关节轴表达。[解剖轴版](../umf-data/motion-bridge-strict-tpose-v6/standard/metahuman_anatomical_tpose.fbx) · [原生轴版](../umf-data/motion-bridge-strict-tpose-v6/standard/metahuman_aligned_tpose.fbx)
- `native_bind.fbx` 为带蒙皮的 MetaHuman 工作副本。选择 `AlignedTPose` take 预览严格参考姿态。SDK 核对 54 个蒙皮网格、2995 条 FBX Skin Cluster 链接，绑定记录冲突为 0。[带蒙皮标准](../umf-data/motion-bridge-strict-tpose-v6/standard/native_bind.fbx) · [绑定 QA](../umf-data/motion-bridge-strict-tpose-v6/standard/quality.json)
- 每个源 take 输出 `source_tpose.fbx`、`aligned_tpose.npz`、`alignment.json`、`strict_pose_quality.json` 和 `tpose_comparison.json`。NPZ 同时存原生轴矩阵和解剖轴矩阵，JSON 保存原生到解剖轴转换与前脚掌、手掌证据。[跑停源严格姿态](../umf-data/motion-bridge-strict-tpose-v6/run_stop/intake/000-Take_001.umf/source_tpose.fbx) · [原动作](../umf-data/motion-bridge-strict-tpose-v6/run_stop/source_run_stop.fbx) · [源与标准姿态差异](../umf-data/motion-bridge-strict-tpose-v6/run_stop/intake/000-Take_001.umf/tpose_comparison.json)

## 校准验收

SDK 独立回读静态 FBX，要求中轴 X 偏差、肢体出平面误差、已映射左右关节镜像误差均 ≤ `0.001 mm`。检查骨长方向与左右标记，要求肘极向量在 XZ、膝极向量在 YZ、双掌符号朝下、双脚的前脚掌 Z 增量为正。用反转手掌矩阵的回归夹具验证符号检查会失败。步行、跑停、翻跳、醉步坐下重新入库并通过静态约束和原骨架三路回放。

| 指标 | 旧姿态 SDK 回读 | 新姿态 SDK 回读 |
|---|---:|---:|
| MetaHuman 左、右从大腿到脚趾的横向跨度 | `45.40 / 45.77 mm` | `< 0.001 mm` |
| 跑停左右肩的前后差 | `58.67 mm` | `< 0.001 mm` |
| 跑停左右大腿起点高度差 | `9.26 mm` | `< 0.001 mm` |
| 跑停左右脚踝到前脚掌的 Z 增量 | `−43.91 / +44.60 mm` | `+48.67 / +48.67 mm` |

[旧新姿态量化对比](../umf-data/motion-bridge-strict-tpose-v6/previous_pose_comparison.json) · [MetaHuman 共面及有向轴验收](../umf-data/motion-bridge-strict-tpose-v6/standard/strict_pose_quality.json) · [跑停共面及有向轴验收](../umf-data/motion-bridge-strict-tpose-v6/run_stop/intake/000-Take_001.umf/strict_pose_quality.json)

Maya MCP 交互导入了 MetaHuman 全骨架解剖轴版和跑停源 T-pose，分别识别 1185 和 101 根骨骼。检查 58 和 52 个映射关节，世界位置和方向与 SDK 一致，最大差小于 `3 × 10⁻¹³ m / 0.000002°`。检查完成后清理临时命名空间并恢复原场景。步行缺少验证掌面所需的指节，醉步坐下还缺少双脚的前脚掌观测点。对应的严格轴使用统一约定，并由报告标记缺失证据。 [Maya MCP 验证报告](../umf-data/motion-bridge-strict-tpose-v6/maya_strict_pose.json) · [醉步证据报告](../umf-data/motion-bridge-strict-tpose-v6/drunk_ws3/intake/000-Scene.umf/strict_pose_quality.json)

从 `motion-bridge` 目录复跑。

```powershell
$py = 'D:/GAT/Python/GDesktop310/.venv/Scripts/python.exe'
$out = '../umf-data/strict-pose-reproduction'
& $py -m fbxpipe.cli build-standard --out "$out/standard"
& $py -m fbxpipe.cli ingest --input '../new_animation_lib/running/run_stop.fbx' `
  --standard "$out/standard" --out "$out/run_stop/intake"
& $py -m fbxpipe.cli inspect --umf "$out/run_stop/intake/000-Take_001.umf"
```

## 后续运动轨迹阶段

本阶段交付静态参考姿态和校准证据。后续在同一角色空间和同一秒时钟上，比对主要关节的三维位置与一、二、三阶导数，单位分别为 `m`、`m/s`、`m/s²` 和 `m/s³`。源曲线先按目标骨长重建。各阶导数使用同一局部多项式窗口估计，并用有效位排除跨缺帧、片段边界或接触状态突变的无效样本。目标曲线修正需同时约束关节位置、骨长、肘膝极向量和足接触，并对比修正前后的峰值、残差时段以及原动作急停、起跳和落地的时序。
