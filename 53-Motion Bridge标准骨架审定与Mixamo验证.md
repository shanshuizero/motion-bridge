# Motion Bridge 0.1.1 · 标准骨架审定与 Mixamo 验证

2026-11-30。工作台沿用 V2 内置标准。此次验证在独立目录运行。技术美术拥有最终骨架的签认权。[标准定义](../base_joint/unified_biped_v2/rig.json) · [完整报告](../umf-data/motion-bridge-standard-review-20261130/index.html)

## 1. 检查或修订统一骨架

内置结构含 28 个实体关节、31 个定位标记和 26 条分析链。下表列出实体关节的父子关系。左右链各有一套，后缀为 `_l` 和 `_r`。编辑器的位置单位为米。世界轴为 Y 向上、+Z 向前、+X 指向角色左侧。

| 部位 | 从父到子的实体关节 |
|---|---|
| 根与躯干 | `motion_root → pelvis → lumbar_lower → lumbar_upper → thorax_lower → chest` |
| 颈与头 | `chest → neck_base → neck_upper → head` |
| 面部 | `jaw`、`eye_l`、`eye_r` 分别接在 `head` 下 |
| 两臂 | `chest → clavicle → upper_arm → forearm → wrist` |
| 两腿 | `pelvis → thigh → shin → ankle → ball` |

1. 打开 **标准骨架审定**。通过结构树选择实体关节。用三维操纵器调整位置或参考轴。右栏支持修改 FBX 名称、父关节和世界坐标。稳定 ID 负责关联语义、链和控件。
2. 切换到定位标记或 IK 平面。核对掌心法向、脚跟、脚尖和肘膝极向量。需要对称时，使用 **镜像改动到对侧**。新增或移除骨点后，同时核对依赖它的链与标记。
3. 点击 **构建预演并校验**。拖动 73 帧预演，检查屈肘、屈膝和躯干。展开 **检查发布差异与 SDK 结果**。可以导出米制 FBX 或厘米制 FBX。
4. 在 DCC 修改导出的参考 FBX 后，将文件填入 **DCC 参考 FBX**。点击 **读取 FBX 差异**。遇到缺失 ID 的骨点，选择其对应节点或标记为新增。逐项接受或舍弃，再次构建预演。
5. 技术美术核对预演指纹，在 **技术美术确认人** 中填写姓名，再点击 **确认此指纹并发布**。需要恢复版本时，使用 **已发布版本与回滚**。一个角色的骨名、缺骨或特殊参考轴应在它自己的映射档案中修订。

## 2. 把动作交给 Mixamo 角色

三个 FBX 共含五个 take。SDK 采样测得最大平移变化为零，最大旋转变化低于 0.000003°。此次以它们作为目标绑定，统一使用动作库的 `run_stop` 驱动。该动作含 101 帧，采样率为 30 fps。[原始动作](../new_animation_lib/running/run_stop.fbx) · [统一骨架动画（厘米）](../umf-data/motion-bridge-standard-review-20261130/running_run_stop/v2/motion.cm.fbx)

| 目标 | 骨骼节点 | 自动匹配的源节点 | 蒙皮网格 | 单 take 动画 |
|---|---:|---:|---:|---|
| Erika Archer | 67 | 57 | 4 | [target.fbx](<../umf-data/motion-bridge-standard-review-20261130/mixamo_Erika Archer/target.fbx>) |
| Exo Gray (1) | 112 | 56 | 8 | [target.fbx](<../umf-data/motion-bridge-standard-review-20261130/mixamo_Exo Gray (1)/target.fbx>) |
| Maria WProp J J Ong | 65 | 55 | 2 | [target.fbx](<../umf-data/motion-bridge-standard-review-20261130/mixamo_Maria WProp J J Ong/target.fbx>) |

1. 在工作台导入动作，检查源映射并生成 V2 动画。打开 **姿势修正 → 重定向到目标 FBX 骨架**。
2. 选择目标角色 FBX，点击 **读取目标映射**。展开 **核对目标槽位**。先检查骨盆、脊柱、肩、腕、膝和踝，再检查前脚掌和趾端。三个角色都以 `mixamorig:Hips` 对应骨盆，以 `LeftToeBase` 对应左前脚掌，以 `LeftToe_End` 对应左趾端。右侧同理。三者均缺少独立脚跟标记。
3. 点击 **确认目标映射并生成动画**。**保存目标 FBX** 导出一个动作。**保存含原有 takes 的副本** 另存角色的原有 takes 和新动作。每个案例目录的 `profile.json` 记录映射，`tpose.json` 记录参考姿态分析，`quality.json` 记录写回误差、支撑区间及实际采用的锚点。自动回归使用候选映射，角色映射仍可由技术美术复核。
4. 在 Maya 2025 的空场景中加载 `fbxmaya`，将线性单位设为厘米。以下是已验证的 MEL 导入入口。在 Script Editor 的 MEL 页签运行，按需替换文件路径。该入口自动选取单 take 文件中的动画。

```mel
loadPlugin -quiet "fbxmaya";
currentUnit -linear "cm";
FBXResetImport;
FBXImport -f "E:/MotionBridgeWorkspace/umf-data/motion-bridge-standard-review-20261130/mixamo_Erika Archer/target.fbx";
```

若场景只显示静态姿势，先核对导入文件名是否为本次输出的 `target.fbx`，再用上述入口导入。测试中，直接调用未指定导入选项的 `cmds.file(..., i=True, type="FBX")` 曾出现静态姿势。[Maya 验证脚本](tests/maya_standard_readback.py)

## 3. 验收结果与剩余工作

| 项目 | 本次测量及适用范围 |
|---|---|
| FBX 写回 | SDK 比较三个目标 FBX 与各自的求解结果。最大关节位置误差为 0.000224 mm，最大旋转误差为 0.000023°。Maya 对每个角色抽查四个时刻、六个关节，并检测代表顶点随动画移动。 |
| 支撑 | 三个目标都承接了 `run_stop` 的三个支撑窗。求解器使用踝点替代缺失的脚跟。已约束踝点的最大水平速度 RMS 为 0.000005 m/s。脚底网格与地面的距离仍需独立检查。 |
| 脚滑 | 35 组固定 Q3 样例另加倒走样例完成双单位写回。`ntsc_walk_to_run` 在四个历史支撑窗上的水平滑移 RMS 从 0.388 升至 0.478 m/s。历史窗尚待人工区分稳定支撑、滚动与离地。 |
| 极向量 | 在 35 组 Q3 中，源与目标共有 92,914 个可比较的肢体相邻帧对。检测到 8 次额外跳变，分布为左腿 1、右腿 2、左臂 5、右臂 0。检测条件为目标转角大于 60° 且源转角小于 30°。`jez_sprint` 左臂的极向量方向误差 P95 为 20.23°。 |
| 发布 | 此轮验证覆盖表中三个 Mixamo 角色。X Bot、Y Bot 待单独验证。120 个独立拓扑和 240 个动作片段的人工标注、独立盲测、最终骨架签认仍待完成。生产映射模型沿用已有版本。 |

[实测指标与指纹](../umf-data/motion-bridge-standard-review-20261130/audit.json) · [Maya 回读](../umf-data/motion-bridge-standard-review-20261130/maya-default-import.json) · [人工标注队列](../umf-data/motion-bridge-standard-review-20261130/annotation-queue.json)
