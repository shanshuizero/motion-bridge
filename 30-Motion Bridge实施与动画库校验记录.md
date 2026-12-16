# Motion Bridge 实施与动画库校验记录

本记录对应 [29-Motion Bridge 开发步骤与校验指南](<29-Motion Bridge开发步骤与校验指南.md>)。已接通双足类人动画的三格式入库、MetaHuman 标准化、局部编辑和目标 FBX 回读。实测使用 `new_animation_lib` 的 8 个 FBX，加上 Kelly、Yinyang、MetaHuman 和生成的回归夹具。真素材通过的项目如下，模型训练和外部采集工具的验证状态见末节。

当前默认标准和蒙皮验收以末节的男性 170 复核为准。前面的表格记录早期批次。

## 实现与验收

| 阶段 | 实现及校验 |
|---|---|
| P0 FBX 核心 | 按 FBX tick 读取和写回，保留 take 起点及帧率，按实际 FBX 父空间求局部通道。回归覆盖 24、30、30000/1001 fps、两个不同 take、负时间和非零起点、非骨父节点、旋转顺序、pivot 和蒙皮顶点。写入前目标 FK 与 SDK 独立回读按 `1 mm / 1°` 门槛比较。 [FBX 回归](tests/test_fbx_pipeline.py) |
| P1 统一入库 | 从 1185 骨 MetaHuman 参考资产构建 63 槽位、1.70 m 的标准包。标准 FBX 位置回读误差 `6.25 × 10⁻⁸ m`。合成 FBX、GLB、BVH 按时间对齐，源空间位置与解析轨迹的误差低于 `0.02 mm`。另覆盖 GLB 稀疏及交错访问器、STEP 和 CUBICSPLINE。旧 UMF 兼容回归通过 34 项。 [标准质量报告](../umf-data/motion-bridge-validation-20261119-122602/verified/standard/quality.json) · [三格式回归](tests/test_motion_library.py) |
| P2 映射和重定向 | 按确认映射、VRM、骨名和几何推断写 Profile，检查四肢链的祖先关系。不同节数的脊柱按 rest 弧长对世界旋转增量重采样，回归覆盖 2 节到 3 节和 5 节。真实 Yinyang 的 276 帧 take 已入库，其中 42 帧转入动画库 Biped，最大局部回读误差 `5.23 × 10⁻⁸ m / 1.38 × 10⁻⁵°`。 [Yinyang 输出报告](../umf-data/motion-bridge-validation-20261119-122602/verified/yinyang_biped.quality.json) |
| P3 局部编辑和风格 | 合成三种格式分别执行 32 帧左臂替换，新增、追加、混合也通过回归。摆臂与前倾的权重 `0 / 0.5 / 1` 在标准空间呈单调变化，权重 0 保留基线。真实 MetaHuman 底片在 24 fps 将源 `[10,42)` 替换到目标 `[120,152)`，保留根轨迹，实际写入左锁骨、上臂、前臂和手腕。最大局部回读误差 `9.51 × 10⁻⁹ m / 2.41 × 10⁻⁶°`。 [实际编辑任务](../umf-data/motion-bridge-validation-20261119-122602/verified/left_arm_mh.job.json) · [输出质量](../umf-data/motion-bridge-validation-20261119-122602/verified/left_arm_mh.quality.json) |
| P4 接触回归 | 已接通可选步幅和两骨脚锁。合成夹具将植足偏移压到 `0.01 mm` 以下，且腾空区间保持离地。`flip` 的一个候选接触窗口偏移由 `49.49 mm` 降至小于 `0.01 mm`，`bouncy` 的一个窗口由 `55.64 mm` 降至 `4.89 mm`。`run_stop` 未检出满足条件的候选脚锁窗口。这些数值是求解空间残差。 [跳跃侧报告](../umf-data/motion-bridge-validation-20261119-122602/verified/flip_contact.quality.json) · [摆动步行报告](../umf-data/motion-bridge-validation-20261119-122602/verified/bouncy_contact.quality.json) |
| P5 批处理 | 同一批次包含 10 条有效 FBX 输入和 1 条不存在的输入。有效任务全部发布，失败项记录路径和错误，命令以状态码 `1` 返回。单独复跑 `run_stop` 并复用 Profile，两份 NPZ 的数组逐项相等，重算风格报告一致。 [批次任务](../umf-data/motion-bridge-validation-20261119-122602/verified/batch.jobs.json) · [批次报告](../umf-data/motion-bridge-validation-20261119-122602/verified/batch.summary.json) |

真实蒙皮结构另做了数值比较。MetaHuman 输出保留 1185 骨、466 个网格节点、54 个蒙皮网格和 2995 个 Skin Cluster 链接。控制点、链接路径、顶点索引和顶点权重无差异，绑定矩阵系数的最大差为 `1.71 × 10⁻¹³`，已采样的原 take 位置一致。代表性顶点变形由独立的双簇夹具比对。Kelly 的 151 帧 `retarget-mesh` 单 take 写回最大世界位置误差 `3.80 × 10⁻⁸ m`、最大骨段方向误差 `2.03 × 10⁻⁵°`。 [真实蒙皮对照](../umf-data/motion-bridge-validation-20261119-122602/mesh_structure.json) · [Kelly 写回报告](../umf-data/motion-bridge-validation-20261119-122602/verified/kelly-metahuman.quality.json)

动画库 `walk` 到 `carrying_right_hand` 也独立执行 32 帧左臂替换。输出保留原 `Take 001` 和新 `LeftArmEdit`，两者各 101 帧。局部回读误差为 `4.75 × 10⁻⁹ m / 7.82 × 10⁻⁶°`，质量报告记录了 32 个受限位约束的旋转样本。旧 `retarget` 命令在同一 `walk` 源上通过全骨架输出。 [库内编辑报告](../umf-data/motion-bridge-validation-20261119-122602/verified/carry_left_arm_current.quality.json) · [旧入口回归](../umf-data/motion-bridge-validation-20261119-122602/verified/legacy-walk.quality.json)

## 动画库实测样本

下表帧数为 SDK 回读样本数，包含 take 的首末样本。映射数按唯一 CST 槽位计算。缺失的可选槽位保留有效性信息。

| `new_animation_lib` 相对路径 | 样本 | 帧率 | 映射 |
|---|---:|---:|---:|
| `workbench/filtering_animation/walk.fbx` | 101 | 30 | 25 |
| `walk_passes/bouncy.fbx` | 135 | 30.0003004 | 47 |
| `character_sits/drunk_ws3.fbx` | 536 | 24 | 18 |
| `17_carry_bags_and_weights/ntsc_walk_neutral_carrying_right_hand.fbx` | 101 | 30 | 53 |
| `jumping/flip.fbx` | 101 | 30 | 53 |
| `running/run_stop.fbx` | 101 | 30 | 52 |
| `32_dance/ntsc_dancing1.fbx` | 101 | 30 | 25 |
| `walk_and_trip/mt6612.fbx` | 101 | 30 | 53 |

## 运行与排查

以下 PowerShell 从 `motion-bridge` 目录执行。需要 Python 3.10、FBX SDK 2020.3.9 和 NumPy。本次使用 Python 3.10.20、NumPy 1.26.4、`pygltflib` 1.16.5。GLB/glTF 摄取依赖 `requirements-gltf.txt`。

```powershell
$motionPython = 'D:\GAT\Python\GDesktop310\.venv\Scripts\python.exe'
$motionRun = Join-Path $env:TEMP ('motion-bridge-' + [guid]::NewGuid().ToString('N'))
$standard = Join-Path $motionRun 'standard'
$walk = Join-Path $motionRun 'walk'
$walkSource = (Resolve-Path '..\new_animation_lib\workbench\filtering_animation\walk.fbx').Path
$carry = (Resolve-Path '..\new_animation_lib\17_carry_bags_and_weights\ntsc_walk_neutral_carrying_right_hand.fbx').Path

& $motionPython -m pip install -r requirements-gltf.txt
& $motionPython -m fbxpipe.cli build-standard --out $standard
& $motionPython -m fbxpipe.cli ingest --input $walkSource --standard $standard --out $walk
& $motionPython -m fbxpipe.cli analyze --umf (Join-Path $walk '000-Take_001.umf')

$job = @{
    source = @{umf = 'walk/000-Take_001.umf'; range = @(10, 42)}
    target = @{fbx = $carry; take = 'Take 001'; range = @(52, 84)}
    operation = 'replace'
    mask = 'left_arm'
    transition_frames = 4
    root_policy = 'preserve_target'
    style = @{arm_swing_scale = 1.3; strength = 0.6}
    output_take = 'LeftArmEdit'
    output = 'carry_left_arm.fbx'
}
$jobPath = Join-Path $motionRun 'carry-left-arm.job.json'
$job | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $jobPath -Encoding utf8
& $motionPython -m fbxpipe.cli apply --job $jobPath
& $motionPython -m fbxpipe.cli inspect --fbx (Join-Path $motionRun 'carry_left_arm.fbx')
Get-Content -LiteralPath (Join-Path $motionRun 'carry_left_arm.quality.json')
```

`ingest` 每个 take 保存 `data.npz` 标准动作、`native.npz` 原体型采样和 `manifest.json`。原体型数据以米制规范轴保存世界位置、`xyzw` 旋转、源时间戳和关节顺序，源 FBX 文件继续用于 DCC 通道与蒙皮复现。`profile.json` 保存源骨架参考姿态和映射，`mapping.json` 保存匹配原因、歧义和脊柱分配。用 `--profile` 复用已核对的映射，骨架指纹改变时需重新审核。

- `style.json` 中摆臂使用相对前后摆幅除以臂长，前倾使用度。指标带有效帧比例和缺失原因。`analyze` 用 UMF 动作重算报告。`quality.json` 中 `style_edit` 分别记录源片段原值、加权后与回读输出。
- `apply` 的源和目标帧段以各自 take 的 `[start,end)` 解释。时长冲突时可以选等时长区间，或用 `time_policy: "fit"` 明确进行时长适配。回放任务路径相对于任务 JSON。输出已存在时更换文件名。`foot_lock: true` 需要允许写入一条完整的髋腿、膝和踝链。
- 排查顺序是 `intake.json` 的原 take 和时间、`mapping.json` 的缺失项与候选、`style.json` 的有效帧、`quality.json` 的写入范围与回读误差。FBX 核心和三格式回归可以用 `& $motionPython tests/test_fbx_pipeline.py` 和 `& $motionPython tests/test_motion_library.py` 重跑，旧 UMF 测试的临时目录用法见 [29-开发步骤与校验指南](<29-Motion Bridge开发步骤与校验指南.md>)。

## 本次验收边界

- 动画库采用抽样。三格式等价性由合成夹具验证，当前真实库样本是 FBX。真实带蒙皮主用例使用 24 fps 的 FBX。自动映射以规则为主，当前 FBX 入口会诊断并拒绝同名骨；匿名、镜像与多角色绑定仍需分组验收。既有底片在新 take 中以目标采样时刻烘焙，子帧曲线保真未作系统验收。
- 本地 CPU 风格标定、骨架候选排序和 STyMo 仍处于待训练阶段。当前素材索引可追溯文件来源，缺少已审核的中性/风格成对标注、骨架映射真值和独立留出集。脚锁报告主要记录求解空间的植足偏移，真实急停、穿透、实际落脚时刻与眼/颌/手指末节的独立质量门槛仍待补齐。
- 当前 FlowHMR、FlowHMR-Windows、RGB MoCap 的真实导出及原生 NPZ 样例未纳入本轮本地验收。发布仍需补这些上游样例及真实资产的 DCC 视觉复核。

## 男性 170 绑定复核

固定源文件为 `D:/cursor_work/transform_animation/metahuman/base_body/metahuman_base_joints.fbx`，来自同目录 UE 5.7.4 的 `base_body` 导出。SDK 回读原件得到 1185 骨、466 个网格节点、54 个蒙皮网格、2995 个 Skin Cluster、54 个绑定姿态和 `Take 001`。原件为厘米制，工作流保留原有单位和蒙皮数据。以绑定矩阵复算原始身体与头部 LOD0 的参考顶点，最大复现误差分别为 `3.26 × 10⁻⁷ cm` 和 `2.25 × 10⁻⁸ cm`。 [原生变形复算](../umf-data/motion-bridge-validation-20261119-122602/male170-bind-audit/sdk_deform_comparison.json)

| 检查项 | 结果 |
|---|---|
| 原始文件的绑定记录 | Skin Cluster 的链接矩阵在共享关节上相互一致。54 个 `FbxPose` 共发现 3099 条记录与 Cluster 或原生祖先参考矩阵冲突，最大平移偏差 1.612 m。旧写回继承了这些记录。 |
| 修复及发布门槛 | 对男性 170 绑定的工作件与动画输出按 Cluster 绑定矩阵校正 `FbxPose`，无 Cluster 的祖先使用原生参考矩阵。FBX 回读确认冲突为 0，拓扑、控制点、链接、索引和权重逐项一致，Cluster 矩阵系数最大变化 `8.53 × 10⁻¹⁴`。原始 D 盘 FBX 的 SHA-256 保持一致。 |
| 原路径输出 | `verified/left_arm_mh.fbx` 已发布修复版。三个原有 take 的时间一致，逐 take 抽样比较 1185 骨的世界矩阵，最大差为 0。旧版仍可用于对照。 |
| 独立 DCC 复核 | 用 Blender 5.0.1 对同一 `LeftArmEdit` 第 135 帧渲染 LOD0。旧输出出现明显拉裂，只校正绑定记录后同帧拉裂消失。预览脚本在当前进程用占位灯绕过 Blender 内置 FBX 灯光导入异常，网格、骨架、动画继续走同一个 FBX 导入器。 |
| 当前标准包 | `build-standard` 直接读取男性 170 源 FBX，用原生骨长和轴向在 SDK/NumPy 中派生 T-pose。`canonical_tpose.fbx` 为 1.70 m 的 63 槽标准骨架，`native_bind.fbx` 为厘米制带蒙皮工作件。`rig_rest.json` 重新输出 1185 骨的实际参考姿态和派生 T-pose。新标准骨架回读最大位置误差 `9.16 × 10⁻¹⁶ m`，旧 UMF 继续使用其自身记录的骨架，按新标准使用时重新入库。 |

[标准包报告](../umf-data/motion-bridge-validation-20261119-122602/male170-bind-audit/standard_male170/quality.json) · [原路径修复报告](../umf-data/motion-bridge-validation-20261119-122602/male170-bind-audit/binding_repair.json) · [修复前同帧](../umf-data/motion-bridge-validation-20261119-122602/male170-bind-audit/old-LeftArmEdit_Layer-135.png) · [修复后同帧](../umf-data/motion-bridge-validation-20261119-122602/male170-bind-audit/bind-only-LeftArmEdit_Layer-135.png)

从新标准包重新摄取 `new_animation_lib/character_sits/drunk_ws3.fbx`，得到与新标准指纹对应的 536 帧 UMF。用 `native_bind.fbx` 生成 160 帧底片，再从 `[10,42)` 替换到 `[120,152)`，选择左锁骨、上臂、前臂和手腕，保留底片根轨迹。重跑结果的绑定冲突为 0，SDK 回读最大局部误差 `9.51 × 10⁻⁹ m / 2.41 × 10⁻⁶°`。Blender 已复查重跑文件的相同问题帧。旧入口 `retarget-mesh` 也从 D 盘原件重跑 Kelly 的 151 帧，自动校正 3099 条绑定记录。带冲突的合成夹具、三格式回归和 34 项旧 UMF 校验均通过。 [重跑 FBX](../umf-data/motion-bridge-validation-20261119-122602/male170-bind-audit/retest/left_arm_mh.fbx) · [重跑报告](../umf-data/motion-bridge-validation-20261119-122602/male170-bind-audit/retest/left_arm_mh.quality.json) · [重跑预览](../umf-data/motion-bridge-validation-20261119-122602/male170-bind-audit/fixed-LeftArmEdit_Layer-135.png) · [Kelly 回归](../umf-data/motion-bridge-validation-20261119-122602/male170-bind-audit/kelly-male170.quality.json)

## 统一 T-pose 骨轴与肘膝平面复核

当前标准为 `MetaHuman-CST-2`，从男性 170 原始绑定提取。在米制右手系中，世界 `+X` 指向角色左侧，`+Y` 向上，`+Z` 向前。上臂、前臂、大腿、小腿的局部 `+X` 指向下一关节。T-pose 左右臂分别沿世界 `+X` 和 `−X`，双腿沿 `−Y`。局部 `+Y` 用作平面定向参考，手臂取世界 `−Z`、腿取 `+Z`，局部 `+Z` 由叉积确定。直肢 T-pose 的实际弯曲平面退化，参考方向用于定义零姿态骨轴。 [标准轴回读](../umf-data/motion-bridge-validation-20261119-122602/limb-alignment/standard_alignment_report.json)

原来的求解把源骨架 bind 到动作的世界旋转增量应用到目标 bind。不同 A-pose、肘膝初始弯曲和关节轴会让四元数正确回读时仍带有错误的肢体方向。现在先按肩髋左右关系建立角色朝向，再以标准 T-pose 定义各自的解剖参考轴。目标求解使用源动作逐帧测得的两段骨向重建弯曲平面，用校准后的源局部轴传递扭转，并保持目标原有段长。`ingest` 保存每个输入的 `alignment.json` 和完整源骨架对齐矩阵 `aligned_tpose.npz`。`retarget`、`retarget-mesh` 和 `apply` 使用同一求解路径。旧 UMF 可读，要恢复旧求解丢失的弯曲平面，需要从原始动画重新摄取。 [新标准包](../umf-data/motion-bridge-validation-20261119-122602/limb-alignment/standard_v2/quality.json) · [MetaHuman 全骨架对齐](../umf-data/motion-bridge-validation-20261119-122602/limb-alignment/standard_v2/metahuman_aligned_tpose.fbx) · [带蒙皮对齐姿态](../umf-data/motion-bridge-validation-20261119-122602/limb-alignment/metahuman_aligned_tpose_skinned.fbx)

| 原始动作 | 新版 FBX 全帧 | 同时间点旧版反向数 | 同时间点新版反向数 |
|---|---:|---:|---:|
| [步行](../umf-data/motion-bridge-validation-20261119-122602/limb-alignment/walk/retarget_full.fbx) | 101 @ 30 fps | 77 | 0 |
| [跑停](../umf-data/motion-bridge-validation-20261119-122602/limb-alignment/run_stop/retarget_full.fbx) | 101 @ 30 fps | 203 | 0 |
| [翻跳](../umf-data/motion-bridge-validation-20261119-122602/limb-alignment/flip/retarget_full.fbx) | 101 @ 30 fps | 106 | 0 |
| [醉步与坐下](../umf-data/motion-bridge-validation-20261119-122602/limb-alignment/drunk_ws3/retarget_full.fbx) | 536 @ 24 fps | 434 | 0 |

比较把源动作骨向转换到同一个角色朝向后评估。两段骨向的叉积模长等于正弦值。模长低于 `sin(5°)` 时跳过弯曲平面的判定，法向误差超过 90° 记为反向。旧版数据为旧求解器写回前的 FK，使用旧工作流的 24 fps 时钟。新版在相同时间点由 FBX SDK 求值，另对原始时间戳全帧回读。四组输出保留原始 take、时间戳和帧率。原始关键帧的新版平面最大误差 `1.74 × 10⁻⁵°`。同时间点的亚帧比较中，跑停最大误差约 `14.19°`，该项包含源位置和目标 FBX 欧拉曲线插值的差异。比较批次关闭 `ground_lock`。每组保存原生与标准 UMF、旧求解 NPZ、新 FBX 回读 NPZ、SDK 报告及逐肢体汇总。 [分肢体 CSV](../umf-data/motion-bridge-validation-20261119-122602/limb-alignment/comparison.csv) · [完整 JSON](../umf-data/motion-bridge-validation-20261119-122602/limb-alignment/comparison.json)

Python FBX SDK 与 NumPy 完成所有摄取、T-pose 对齐、求解及写回。通过 Maya MCP 在运行中的 Maya 2025 中导入两份静态参考和四组带蒙皮 FBX，核对四肢关节。静态参考通过，四组动作抽查共 21 帧，每组均识别 1185 骨和 54 个 Skin Cluster。Maya 相对 SDK 的最大关节位置差 `2.25 × 10⁻⁸ m`，最大平面差 `2.83 × 10⁻⁶°`。导入使用临时命名空间，复核后恢复原场景时间、选区和命名空间。 [Maya MCP 验证](../umf-data/motion-bridge-validation-20261119-122602/limb-alignment/maya_mcp_validation.json)
