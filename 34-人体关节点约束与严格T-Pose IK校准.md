# 人体关节点约束与严格 T-pose IK 校准

## Max Biped 参考

FBX SDK 将 `max_biped_joint.fbx` 的原生轴和单位转换到 Maya 参考世界。`+X` 为人物左，`+Y` 为上，`+Z` 为前。该资产的大臂根与骨盆、同侧大腿根几乎同 Z，锁骨、大臂根与颈根几乎同 Y。跑停骨架与参考同属 Bip001 结构，锁骨挂在颈部。MetaHuman 锁骨的原生父节点为胸椎，严格参考仍使用同一套世界坐标人体约束。 [Max Biped 参考 FBX](../umf-data/motion-bridge-trajectory-v5/standard/max_biped_joint.fbx)

参考 Biped 动作样式允许轻微屈肘、屈膝或脚外旋。本版按需求将主四肢延伸到可达上限，并将足部主要链和趾节方向严格归入矢状面。两套骨架使用自身比例，左右成对骨段取平均长度。

## 人体约束和 IK

| 人体结构 | 世界点约束 | 求解 |
|---|---|---|
| 骨盆、躯干、脖子、头 | 脊柱至头使用原生父链，锁定世界 X 中线。 | 从骨盆向上沿 `+Y` 重建每个实际骨段，保留中线各段长度。 |
| 大腿与肩带 | 大腿根的 `Z` 对齐骨盆。大臂根、肘和腕的 `Z` 取同侧大腿根。大臂根、锁骨起点与颈根同 `Y`。 | 锁骨从对称起点向外做单段 IK，肩点位于锁骨的可达终点。左右锁骨以角色自身成对平均长度作半径。 |
| 大臂、肘、手腕 | 保持同 `Y`，肘极向量为 `−Z`，臂与极向量在 XZ 平面。掌心法向为 `−Y`。 | 以肩为起点，腕目标沿左右各自的 `±X` 设在最大臂展。解析双骨 IK 检验两段长度和可达终点。 |
| 大腿、膝盖、脚踝 | 主链保持同 `X`，沿 `−Y` 伸展。膝极向量为 `+Z`，腿和极向量处于同一 YZ 平面。 | 以髋为起点，在最大腿长处设脚踝目标，通过同一双骨 IK 求膝点。 |
| 脚踝、前脚掌、主要脚趾 | 踝、`Ball` 或前脚掌观测点、主要趾链保持同一 `X`。脚踝至前脚掌可在 YZ 面内俯倾。趾节沿 `+Z`。 | 主脚链保留前脚掌可达半径，趾节用单段 IK 沿前方伸展。主趾到末节的中间实际节点参与求解。 |
| 其余脚趾 | 各趾根保留横向间距，每条趾链分别处于自己的平行 YZ 平面。 | 从各趾根沿 `+Z` 重建趾节，检查每段的 X 和 Y 增量。 |

双骨 IK 使用两段长度 `a`、`b` 和根至末端距离 `d`。先把 `d` 限制在 `|a−b|` 至 `a+b`，再用余弦定理求膝或肘的轴向投影和沿极向量的高度。严格伸展令 `d=a+b`，中点高度为零。此时三点共线，极向量取规定方向。原始蒙皮绑定和严格参考通过各关节的轴变换关联。

## 回读校验

SDK 独立回读导出的 FBX，检查世界坐标差、左右镜像、所有可用趾链的方向、极向量符号、实际骨段长度和双骨闭合。位置和长度误差门槛为 `0.001 mm`。另有一个回归用例把左右整条手臂成对前移，保留镜像并保持原臂平面，用于确认世界 Z 锚点的漏检已被覆盖。

| 观测 | v6 | v7 |
|---|---:|---:|
| 跑停大臂根相对同侧大腿根的世界 `ΔZ` | `+66.92 mm` | `< 0.001 mm` |
| 跑停大臂根相对颈根的世界 `ΔY` | `−26.68 mm` | `< 0.001 mm` |
| MetaHuman 大臂根相对同侧大腿根的世界 `ΔZ` | `−51.70 mm` | `< 0.001 mm` |
| MetaHuman 大臂根相对颈根的世界 `ΔY` | `−92.34 mm` | `< 0.001 mm` |

每侧 Biped 验证 15 条趾节边，每侧 MetaHuman 验证 6 条，横向与高度增量都在数值精度内。步行、跑停、翻跳、醉步坐下通过静态验证和独立原骨架回放。醉步骨架缺少前脚掌观测点，报告标为推定朝向。

[世界坐标旧新对照和 Max 参考测量](../umf-data/motion-bridge-strict-ik-v7/landmark_comparison.json) · [MetaHuman SDK 校验](../umf-data/motion-bridge-strict-ik-v7/standard/strict_pose_quality.json) · [跑停 SDK 校验](../umf-data/motion-bridge-strict-ik-v7/run_stop/intake/000-Take_001.umf/strict_pose_quality.json)

当前 Maya 2025 的比较视口保留了青色 MetaHuman 和橙色跑停。Maya 分别识别 1185 和 101 根骨骼，映射关节相对 SDK 的最大世界位置和旋转差小于 `3 × 10⁻¹³ m / 0.000002°`。展示时仅沿世界 X 平移跑停显示组，两套资产以各自原始尺寸显示。 [Maya 视口截图](../umf-data/motion-bridge-strict-ik-v7/maya_compare.png) · [导入与显示记录](../umf-data/motion-bridge-strict-ik-v7/maya_compare_view.json)

## 文件与复跑

- [MetaHuman 全骨架解剖轴版](../umf-data/motion-bridge-strict-ik-v7/standard/metahuman_anatomical_tpose.fbx) · [63 槽标准版](../umf-data/motion-bridge-strict-ik-v7/standard/canonical_tpose.fbx) · [带蒙皮工作版，选择 `AlignedTPose`](../umf-data/motion-bridge-strict-ik-v7/standard/native_bind.fbx)
- [跑停源严格 T-pose](../umf-data/motion-bridge-strict-ik-v7/run_stop/intake/000-Take_001.umf/source_tpose.fbx) · [跑停原动画](../umf-data/motion-bridge-strict-ik-v7/run_stop/source_run_stop.fbx)

从 `motion-bridge` 执行。两种 FBX 的后台构建共用 FBX SDK 与 NumPy，Maya 接收已通过回读的静态结果。

```powershell
$py = 'D:/GAT/Python/GDesktop310/.venv/Scripts/python.exe'
$out = '../umf-data/strict-ik-reproduction'
& $py -m fbxpipe.cli build-standard --out "$out/standard"
& $py -m fbxpipe.cli ingest --input '../new_animation_lib/running/run_stop.fbx' `
  --standard "$out/standard" --out "$out/run_stop/intake"
```
