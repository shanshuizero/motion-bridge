# 严格 T-pose 趾根、手指与头骨校准

## 趾根与足部

坐标使用 FBX SDK 换算后的 Maya Y-up 米制世界坐标。MetaHuman 的 `Ball` 保持在腿、踝的矢状面内。趾根的世界 X 偏移从原始 FBX 读取，按各侧独立恢复到其实际父关节。MetaHuman `middletoe_01_l` 相对 `ball_l` 为 `+19.983 mm`，右侧为约 `−19.98 mm`。跑停左侧 `Toe0` 至 `Toe4` 相对各自脚父骨的五个 X 偏移为 `+30.517`、`+23.065`、`+15.613`、`+8.161`、`+0.709 mm`。

趾根之后的骨段继续沿 `+Z` 保持各自的横向间距。验证分开检查 `Foot → Ball` 的矢状轴线、父关节到趾根的原始 X 偏移、以及各趾节在根后保持自己的 X。翻跳原始姿态的世界 X 投影因为转向压平了五趾间距，使用其可观测解剖横向轴恢复约 `28.30 mm` 的跨度，并记录 `anatomical_transverse` 来源。

## 手与头骨

- **食指、中指、无名指和小指**。保留原生掌面展开时的指根分布。每根手指从掌指关节起独立约束到平行 XY 的屈曲平面，按原生段长重建。输出解剖轴立在当前指节上，局部 `+X` 对准真实下一节。源文件有 `Nub` 或 `EndSite` 时将其纳入末节校验。末节缺少独立末端时沿用上一段方向。
- **拇指**。先将原始方向随掌框架搬运，再拟合其屈曲平面。按该平面、原生段长、相邻骨段的原生弯角和弯曲符号逐节重建。跑停 Biped 用实际三节和 `Finger0Nub`。MetaHuman 用腕点与三根实际拇指骨组成四点平面。观测点不足的步行源记录其实际点数。
- **头骨**。由骨盆沿实际骨架父链竖直排列到头及真实头端。跑停、步行、翻跳均将 `Bip001 HeadNub` 纳入。回读报告逐个检查 `Head`、`HeadNub` 相对各自父骨的世界 `ΔX`、`ΔZ`，同时保留向上段长。

## 校验与交付

对 MetaHuman 和四组源骨架执行 FBX SDK 回读。门槛为趾根 X 偏移、各趾节出平面误差、四指和拇指共面误差、头骨父子 XZ 位移均 ≤ `0.001 mm`。沿骨长方向的轴与实际子关节方向点积至少 `1−10⁻⁸`。拇指屈曲角回读误差 ≤ `0.01°`。同时复核原始输入动画的三路解算回放，并校验带蒙皮工作副本的绑定记录。

[新旧坐标和角度报告](../umf-data/motion-bridge-strict-digits-v8/digits_head_comparison.json) · [MetaHuman 校验](../umf-data/motion-bridge-strict-digits-v8/standard/strict_pose_quality.json) · [跑停校验](../umf-data/motion-bridge-strict-digits-v8/run_stop/intake/000-Take_001.umf/strict_pose_quality.json)

Maya MCP 已将 v8 两套骨架载入当前比较视口。对趾根、指节、头端及原先的主要关节抽查世界位置和旋转，最大差小于 `1.2 × 10⁻¹⁰ m / 0.000002°`。橙色为跑停源，青色为 MetaHuman。 [Maya 导入记录](../umf-data/motion-bridge-strict-digits-v8/maya_compare_view.json) · [当前视口截图](../umf-data/motion-bridge-strict-digits-v8/maya_compare.png)

Maya 的 `Motion Bridge v8 | XZ top and YZ side` 窗口同时显示两个精确正交视口。顶视验证 MetaHuman 左右趾根横向跨度为 `72.334 / 72.419 mm`，跑停为 `29.808 / 27.579 mm`。侧视验证两套骨架的髋、膝、踝前后坐标对齐，跑停 `Head` 和 `HeadNub` 各自到父骨的世界 `ΔX`、`ΔZ` 均为零。 [XZ 顶视](../umf-data/motion-bridge-strict-digits-v8/maya_xz.png) · [YZ 侧视](../umf-data/motion-bridge-strict-digits-v8/maya_yz.png) · [平面校准数值](../umf-data/motion-bridge-strict-digits-v8/xz_yz_calibration.json)

- [MetaHuman 全骨架解剖轴 FBX](../umf-data/motion-bridge-strict-digits-v8/standard/metahuman_anatomical_tpose.fbx) · [带蒙皮工作副本，选择 `AlignedTPose`](../umf-data/motion-bridge-strict-digits-v8/standard/native_bind.fbx)
- [跑停源严格 T-pose](../umf-data/motion-bridge-strict-digits-v8/run_stop/intake/000-Take_001.umf/source_tpose.fbx) · [跑停原动作](../umf-data/motion-bridge-strict-digits-v8/run_stop/source_run_stop.fbx)
