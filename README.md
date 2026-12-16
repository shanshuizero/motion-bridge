# Motion Bridge（动桥）

## 后台发行版 1.0.0 · Windows x64

从 [后台使用指南](backend/README.txt) 查看安装、批处理、视频、Python 调用与本地服务说明。开发者请看[仓库导航与构建说明](docs/backend.md)。本机发行文件位于 `dist/1.0.0/`，构建过程不需要启动桌面工作台。

```powershell
.\mb.cmd doctor --video
.\mb.cmd --help
```

以上命令在解压或安装后的目录执行。版本号仅对应后台发行包。下文的方案版本、V2 标准骨架版本和桌面版本分别维护。

## 跨 DCC 动作统一化、重定向与风格参数化

> **定位**：跨 DCC 的**人体动作资产标准化、体形适配与控制器回写系统**。
> 一句话：**把任何骨架上的任何动作，变成一种与骨架、体型、DCC 无关的标准形态；再以"可继续编辑的动画层"落到任何 DCC 的任何绑定上，并允许用"风格 / 体型"参数二次调节。**
> 版本 **v1.1**：已吸收外部方案评审意见（双视图、Profile 拆分、DCC 内求值摄取、四参数组），变更见 [10-方案评审与吸收](10-方案评审与吸收.md)。第一版仅覆盖**双足类人**（写实/卡通/不同比例）；四足、翅膀、尾巴需另设语义模板。

本仓库是一份**完整的项目方案 + 研究逻辑 + 论文指导**，针对以下 5 条需求：

1. 异构骨架动作文件 → 统一骨架 + 统一格式（含展示用 FBX）；
2. 读取并 retarget 到指定骨架，保节奏、保姿势，兼容骨架 / 体型 / 骨长差异；
3. 应用到 Maya / 3ds Max Biped / Blender 的绑定控制器，单独动画层、可继续调、每 DCC / 每绑定可配映射；
4. 分析动作风格 → 生成风格参数 → retarget 时按权重调整；
5. 体型 / 四肢 / 躯干长度权重调整，实现跨体型动作复用。

---

## Windows 产品工作台

Motion Bridge 工作台与 V2 重定向命令使用带四肢旋转平面 IK、指骨和趾骨的标准人体 T-pose。身高 1.70 m。后台标准文件为 [base_human_skeleton_tpose.fbx](../base_joint/base_human_skeleton/base_human_skeleton_tpose.fbx)。Maya 厘米场景使用 [base_human_skeleton_tpose_maya_cm.fbx](../base_joint/base_human_skeleton/base_human_skeleton_tpose_maya_cm.fbx)。两份 FBX 共用[同一骨架定义](../base_joint/base_human_skeleton/rig.json)。标准审定、版本回滚和 Mixamo 样例见[使用指南](<53-Motion Bridge标准骨架审定与Mixamo验证.md>)。

桌面版采用 Tauri 2、React / TypeScript / Three.js 和独立 Python / FBX SDK 引擎。工作台支持骨架映射、V2 姿势修正、双单位 FBX 和 DCC 控制器计划。安装、连接器使用、独立评估和分阶段验收记录见 [49-Motion Bridge产品版实施与校验记录](<49-Motion Bridge产品版实施与校验记录.md>)。

本机求解器的 Mapping、V2 重定向、关节链与夹角、三维轨迹和逐帧回读见 [50-Motion Bridge本机求解器与关节链分析](<50-Motion Bridge本机求解器与关节链分析.html>)。

工作台、命令行、DCC 连接器的功能清单、实现原理与部署要求见 [51-Motion Bridge功能与运行环境说明](<51-Motion Bridge功能与运行环境说明.html>)。

## Biped 源骨架接触修复

### Windows 后台批量修复

在 `motion-bridge` 目录使用已配置 FBX SDK 和 NumPy 的 Python 3.10。先执行下面的预检。移除最后的 `--dry-run` 即开始修复。

```powershell
py -3.10 -X utf8 -m product.native_repair `
  "E:\work\BBK\fit_anim\Anim_02" `
  --skin-reference "E:\work\BBK\fit_anim\M_CMN_Base.fbx" `
  --stable-biped `
  --output "E:\work\BBK\fit_anim\fix_05_anim_02" --dry-run
```

预检只统计文件、检查参数和计算当前预算。实际修复才会逐个载入 FBX。目录模式递归扫描，排除输出子树和指定参考蒙皮。显式传入一个或多个文件时，加 `--batch` 或资源参数可启用同一批处理。省略这些选项会沿用单文件任务目录。稳定双足模式要求参考蒙皮匹配，地面为 Y=0，自动识别单 take 的支撑窗。它沿用原骨架和原时钟。

| 选项 | 默认值 | 作用 |
|---|---:|---|
| `--workers` 或 `--batch-size` | 8 | 同时运行的 FBX 数量上限。每个文件独占一个低优先级进程 |
| `--cpu-percent` | 60 | Windows 求解进程组 CPU 硬上限。整机 CPU 达到该百分比时暂停派发 |
| `--memory-percent` | 75 | 按整机物理内存使用量控制派发。同一比例乘物理内存总量设为 Windows 求解进程组的提交内存上限 |
| `--worker-memory-mb` | 768 | 为每个任务保留的额外内存余量，单位 MiB。大型绑定可提高到 1536 |
| `--timeout` | 1800 | 单文件超时秒数。超时只终止该文件的求解进程 |
| `--wait-timeout` | 300 | 没有任务运行且资源持续不足时最多等待的秒数。到期保留未处理清单 |

调度器约每秒采样一次。总并发受进程数、逻辑处理器预算和内存预算共同限制。新任务还需满足当前 CPU 余量和扣除运行中任务预留量后的内存余量。达到整机阈值时，已有任务可继续完成。其他应用和已启动进程仍可能使整机使用率短时超过阈值。可在命令末尾追加 `--workers 4 --cpu-percent 40 --memory-percent 65`，为 Maya 等应用留出更多资源。

批处理在当前终端运行。需关闭终端时，先用 Ctrl+C 中断，再用原命令续跑。要在独立后台窗口运行，可在 PowerShell 使用以下命令。请勿向同一个输出目录同时启动两个批次。

```powershell
$arguments = '-3.10 -X utf8 -m product.native_repair "E:\work\BBK\fit_anim\Anim_02" --skin-reference "E:\work\BBK\fit_anim\M_CMN_Base.fbx" --stable-biped --output "E:\work\BBK\fit_anim\fix_05_anim_02"'
$started = Get-Date
$batch = Start-Process -FilePath py.exe -ArgumentList $arguments -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -PassThru
# 等待本次运行的日志创建。Ctrl+C 仅退出日志查看。
do {
  Start-Sleep -Seconds 1
  $log = Get-ChildItem 'E:\work\BBK\fit_anim\fix_05_anim_02\logs\*.log' -ErrorAction SilentlyContinue |
    Where-Object { $_.CreationTime -ge $started } | Sort-Object CreationTime -Descending | Select-Object -First 1
} until ($log -or $batch.HasExited)
if (-not $log) { throw '没有生成日志，请在前台执行预检并检查输出权限。' }
Get-Content -LiteralPath $log.FullName -Encoding UTF8 -Tail 20 -Wait
```

- 根目录平铺 `原名_fit.fbx`。遇到同名源文件时加路径摘要。待复核候选也保留此后缀，使用前请查清单。无候选时输出路径留空。
- `logs/repair-*.log` 按运行追加独立日志，包含资源快照、暂停与恢复、源指纹、进程号、耗时、状态、异常堆栈。正常结束的 Windows 子进程还报告 CPU 秒数和峰值工作集。
- `qa/原名_fit/quality.json` 保存时钟、诊断、修复与回读数据。每个任务独立提交。重跑时检查源、求解代码、配置、参考资产和输出指纹。单独调整并发或资源上限不会重算。损坏输入可修复后再运行。工具拒绝覆盖陌生或经过手改的输出。
- 批次结束后查看 `summary.json`、`清单.csv`、`待复核.csv` 和 `失败.csv`。未处理项列入总清单。再次运行前关闭 Excel 中的这些表。退出码 0 表示全部通过，1 表示有待复核，2 表示失败或未完成，130 表示用户中断。

#### 校验超限时的 FBX 输出

稳定双足模式按初步修复、骨盆高度补偿和单脚换重三个阶段保留结果。求解器在保护腾空段和低位承重后重测膝部三阶导数。它比较每个原始支撑窗的滑移速度，再复查骨长和极向量。初选超限时会尝试调整幅度、过渡时长或两腿分工。后续校验失败时，工具撤销出问题的阶段，输出可用版本，并将条目标为待复核。首轮未通过时，工具回读原片副本并明确标记为源动画。通用模式的修复候选写回校验失败时也会保留原片参考件。

打开 `清单.csv` 查看全部输入。使用 `处理结果` 区分修复通过、部分修复、保留原样和发生回退。使用 `输出版本` 确认最终写入的是源动画、初步修复、骨盆高度补偿还是单脚换重。查看 `校验提示.csv` 了解超限值和回退原因。标有“初选”的数值属于被拒绝的方案。单条 `quality.json` 中的 `candidates[0].quality.windows` 与 `knee_jerk_mps3` 记录可测的最终指标。支撑窗按源 take 的零基采样帧编号，首尾均包含。

输入损坏、输出目录不可写、磁盘空间不足或子进程超时仍按失败处理。请检查 `失败.csv`。升级求解器会改变批处理指纹。若需保留旧版结果，请选择新的输出目录。

#### 全身动作评估与换重方案选择

启用 `--stable-biped` 后，程序在原采样帧分析源动画和输出。目录模式另写 `全身评估.csv`，包括源与输出的风险段、关节、首末帧和重点帧。帧号从 0 开始，结束帧包含在内。滑移值是整窗 RMS，滑移重点帧是窗内水平速度最大的区间起点。单条报告位于 `quality.json → candidates[0].quality.plausibility`。低样本量的统计项和缺少可靠支撑面的物理项可以没有结果。请区分未观测和通过。

单脚换重阶段比较三次与五次过渡和六种骨盆与双腿分工。程序对通过运动限制的方案比较原姿势保真、全身 IK 可达性、质心短时模拟、重心过渡和轨迹折返。详细评分见 `single_support.plan.alternatives`。上身仍保留源局部动画。质心模拟采用简化质量分配和足底支撑区域，不能给出真实的关节力矩或地面反力。阈值和权重属于工程初值。详细原理见[运动合理性评估与校验](全身运动评估与过渡校验.html)。

### 其他修复入口

通用双足源骨架的工作台入口、离线模型、标注流程和训练复现命令见[源骨架修复与本地训练](54-源骨架修复与本地训练.md)。本轮 SDK 回读、校准集重合检查及复核原因见[实测报告](../umf-data/native-repair-training-v2/audit.html)。

在项目目录内使用已配置 Autodesk FBX SDK 的 Python 执行以下命令。输入可以是一个目录或多个 FBX。目录模式读取该层的 FBX。每个单 take、单层动作按源时钟处理，检查通过后以原文件名写入输出目录。

```powershell
python -m rig_v2.native_cleanup "E:/work/BBK/anim" --output "E:/work/BBK/anim/new_anim" --reference "E:/work/BBK/RIG_M_CMN_Base_01_UMA.fbx" --report "E:/work/BBK/anim/cleanup.json"
```

求解器通过 Biped COM 调整全身高度。双腿按源屈膝幅度、固定骨长和足底滚动接触回算。BBK 绑定 FBX 提供鞋底、裤腿尺寸及肘膝铰链轴。省略绑定时使用源骨架估算足底。报告记录支撑窗、滑动速度、膝部轨迹三阶导数、回读误差及失败原因。批次中任何一个文件失败时命令返回非零状态。


## 早期 MetaHuman 专用管线

从 2026-11-20 起，`fbxpipe` 默认使用 `D:\cursor_work\transform_animation\metahuman\base_body\base_rig_male_170cm.fbx`。标准包采用 FBX 自带的严格 T-pose、原生比例和骨轴。`native_bind.fbx` 是用于带蒙皮 Retarget 的原文件副本。新标准的 CST、Profile、解算器记录和四组动画回归见 [36-原生严格 T-pose 标准与重定向验证](<36-MetaHuman原生严格T-Pose标准与重定向验证.md>)。

## 文档地图

| 文件 | 内容 | 主要读者 |
|---|---|---|
| [01-项目方案总纲](01-项目方案总纲.md) | 需求解构、5 个核心设计抉择、系统架构、模块、技术栈、边界、交付物 | 所有人（先读这篇） |
| [02-UMF规范与骨架模板](02-UMF规范与骨架模板.md) | **统一动作格式 UMF**、CST 骨架模板、语义映射表、映射 profile、转换坑、验收标准 | 数据/格式负责人、工程师 |
| [03-算法设计](03-算法设计.md) | 归一化、四种传递模式、链重采样、体型适配、接触脚锁、IK、QC 指标、伪代码 | 图形算法 |
| [04-DCC集成与动画层](04-DCC集成与动画层.md) | 适配器接口、层语义映射、Maya/Max/Blender 落地、映射向导、回归五件套 | DCC 工具开发 |
| [05-风格与体型参数化](05-风格与体型参数化.md) | **SPS-12 风格滑杆**、**MPS-8 体型参数**、分析器、施加器、接触保护 | 算法 + 产品 + 技术美术 |
| [06-研究逻辑与实验计划](06-研究逻辑与实验计划.md) | RQ1–RQ5、可证伪假设、E1–E21 实验、基准 L1–L5、统计规范 | 研究/算法负责人 |
| [07-论文规划与投稿指导](07-论文规划与投稿指导.md) | 4 篇论文拆分、选题叙事、贡献写法、审稿预判、图表模板、投稿节奏 | 要发论文的人 |
| [08-工程路线图与风险](08-工程路线图与风险.md) | P0–P4 里程碑、WBS、团队、KPI、风险矩阵、**合规策略** | 项目负责人 |
| [09-论文与资料清单](09-论文与资料清单.md) | 论文/标准/数据集/开源实现/官方文档清单（带链接与许可） | 所有人 |
| [10-方案评审与吸收](10-方案评审与吸收.md) | v1.1 评审结论、30 条逐项判定、四处争议处理、变更清单、六项冻结决策 | 项目负责人、架构 |
| [11-决策记录](11-决策记录.md) | **ADR**：D1–D6 已冻结决策（模板/母格式/双视图/双 Profile/xyzw/确定性）+ 待定项 | 所有人（改设计前必读） |
| [12-参考资产与下载清单](12-参考资产与下载清单.md) | 1.70m 参考人体 / 反转脚测试绑定的**下载来源、许可、FBX 转换步骤** | 资产、TA、P0 |
| [13-双DCC绑定实操教程](13-双DCC绑定实操教程.md) | 用同一个 base mesh 在 **Blender(Rigify) + Maya(mGear)** 建绑定并"对接"的完整步骤、坑与验收 | 绑定、TA、P0 |
| [14-UMF实现说明](14-UMF实现说明.md) | **纯 Python 实现**：CST/Profile/UMF/风格参数/BVH-FBX 接入/CLI/实测数据 | 工程、算法、P0 |
| [15-CST骨架结构清单](15-CST骨架结构清单.md) | 当前标准骨架的完整层级/30 节点明细/手指/脚部/默认角色比例 | 所有人 |
| [16-Blender改Maya快捷键与视图操作](16-Blender改Maya快捷键与视图操作.md) | Maya 用户迁移：Industry Compatible 预设、F/A、W/E/R、最大化、右键菜单、导航偏好 | 所有人 |
| [17-Blender5.1面向Maya用户操作手册（HTML）](../umf-data/docs/blender-maya-guide/index.html) | 带截图的静态 HTML：视图/变换/材质/相机/关键帧/曲线/骨骼/蒙皮/权重/速查表 | 所有人 |
| [18-MetaHuman骨架转CST与初始Pose分析](18-MetaHuman骨架转CST与初始Pose分析.md) | MetaHuman base joints 多维度拆解、CST 63 映射、A-pose vs T-pose 决策 | 算法、P0 |
| [19-CST模块化骨架与MetaHuman全量记录](19-CST模块化骨架与MetaHuman全量记录.md) | 模块化 CST（core/fingers/face/helpers）、1185 骨骼全量 A/T 双姿态记录、扩展规范 | 算法、P0 |
| [20-Tpose适配与外部动画骨架retarget评估](20-Tpose适配与外部动画骨架retarget评估.md) | MetaHuman T-pose 对称性/标准性、kelly/yinyang 骨架解析与 retarget 可行性、严格 T-pose 与 kelly→MetaHuman 样例 | 算法、P0 |
| [21-骨架归一化Profile工具](21-骨架归一化Profile工具.md) | 任意双足骨架：单位/接地、bind、Spine2/Heel/Ball 合成、手指部分映射的 Python 工具 | 工具、P0 |
| [22-纯FBXSDK管线总览](22-纯FBXSDK管线总览.md) | 不依赖 Blender/Maya，GDesktop310 + FBX SDK 的 CST/Profile/Retarget 管线总览 | 工具、P0 |
| [23-FBXSDK-CST信息提取](23-FBXSDK-CST信息提取.md) | 从 MetaHuman T-pose FBX 提取 CST 63 关节、映射、合成与对称性 | 算法、P0 |
| [24-FBXSDK-任意骨架归一化Profile](24-FBXSDK-任意骨架归一化Profile.md) | 任意 FBX -> 单位/接地/映射/合成/手指的 Profile | 算法、P0 |
| [25-FBXSDK-Retarget与FBX写回](25-FBXSDK-Retarget与FBX写回.md) | 动画 FBX -> MetaHuman 全骨架 retarget FBX 的步骤与实测 | 算法、P0 |
| [26-纯FBXSDK开发步骤计划](26-纯FBXSDK开发步骤计划.md) | 阶段、任务、验收标准、风险与排期 | 计划、P0 |
| [27-Motion Bridge 项目说明书](<27-Motion Bridge项目说明书.md>) | MetaHuman 标准骨架、三格式入库、UMF/NPZ、自动映射、片段编辑与本地模型 | 所有人 |
| [28-Motion Bridge 全流程开发计划](<28-Motion Bridge全流程开发计划.md>) | P0–P5 工作包、工期、首版门槛及端到端验收 | 项目负责人、工程、测试 |
| [29-Motion Bridge 开发步骤与校验指南](<29-Motion Bridge开发步骤与校验指南.md>) | 基线命令、逐步实施、回归夹具、通过标准及证据清单 | 工程、测试、技术美术 |
| [30-Motion Bridge 实施与动画库校验记录](<30-Motion Bridge实施与动画库校验记录.md>) | 当前 CLI、`new_animation_lib` 实测、带蒙皮编辑和复跑命令 | 工程、测试、技术美术 |
| [31-Motion Bridge IK/FK 解算器实施与校验](<31-Motion Bridge IK FK解算器实施与校验.md>) | 男性 170 标准、三套解算器、NPZ 归档和四组动画回读 | 工程、测试、技术美术 |
| [32-Motion Bridge T-pose 差异与手臂轨迹校验](<32-Motion Bridge T-Pose差异与上臂轨迹校验.md>) | 原生与严格 T-pose 对照、肘平面置信度、两段手臂轴向校正与读回曲线 | 工程、测试、技术美术 |
| [33-Maya 轴向严格 T-pose 与极向量校准](<33-Maya轴向严格T-Pose与极向量校准.md>) | MetaHuman 与源骨架的左右镜像、手掌脚掌符号、共面和 SDK 回读 | 工程、测试、技术美术 |
| [34-人体关节点约束与严格 T-pose IK 校准](<34-人体关节点约束与严格T-Pose IK校准.md>) | Max Biped 参考、肩髋世界坐标、全伸展 IK 和完整趾链校验 | 工程、测试、技术美术 |
| [35-严格 T-pose 趾根、手指与头骨校准](<35-严格T-Pose趾根手指与头骨校准.md>) | 趾根 X 偏移、手指屈曲平面、骨轴指向与头端父子位置 | 工程、测试、技术美术 |
| [36-MetaHuman 原生严格 T-pose 标准与重定向验证](<36-MetaHuman原生严格T-Pose标准与重定向验证.md>) | 现行绑定、标准资产记录及 SDK / Maya MCP 回归 | 工程、测试、技术美术 |
| [37-Motion Bridge 全身姿势校准](<37-Motion Bridge全身姿势校准.md>) | 逐帧人体关键点拟合、接触与运动学检查、FBX 成对校验 | 工程、测试、技术美术 |
| [38-Motion Bridge 直接运动解算与验证](<38-Motion Bridge直接运动解算与验证.md>) | 无源 T-pose 中转的直接解算、腿平面与地面脚部角、时序分析、论文与验证数据 | 工程、测试、技术美术 |
| [38-Throw Ball 首帧修复与长动画验证](<38-Throw Ball首帧修复与长动画验证.md>) | 参考姿态诊断、实测骨段方向回归、长片段批量复跑 | 工程、测试、技术美术 |
| [39-Motion Bridge 重定向技术审计与优化路线](<39-Motion Bridge重定向技术审计与优化路线.md>) | MetaHuman 与 Blaze 实装对比、骨长和体型、手脚校准、风格化及 2025–2026 研究对照 | 工程、研究、技术美术 |
| [40-Motion Bridge 统一骨架与体型工作台设计](<40-Motion Bridge统一骨架与体型工作台设计.md>) | 统一运动任务、体型代理、真实目标接触求解和 [离线三维工作台](examples/shape-workbench/index.html) | 工程、技术美术 |
| [41-Motion Bridge 链式统一骨架 V2 方案](<41-Motion Bridge链式统一骨架V2方案.md>) | 独立参考骨架、解剖链、FK/肢体 IK/全身 IK 原型、目标绑定与本地模型路线 | 工程、研究、技术美术 |
| [42-Motion Bridge V2 动作库验证与 Blaze 准备](<42-Motion Bridge V2动作库验证与Blaze准备.md>) | 本地骨架映射模型、真实长片重定向、V2 轨迹和动作对比、Blaze 离线控制轨道 | 工程、技术美术 |
| [43-Motion Bridge V2 全身关节链角度与重定向权重模型](<43-Motion Bridge V2全身关节链角度与重定向权重模型.md>) | 膝足复测、全身关节链与曲线、动画原则、证据和相位权重 | 动画、工程、技术美术 |
| [44-Motion Bridge V2 动画师生存手册与骨骼链曲线校验](<44-Motion Bridge V2动画师生存手册与骨骼链曲线校验.md>) | 手册页码、V2 解剖点和平面、轨迹与角度导数、双样例 FBX SDK 回读 | 动画、工程、技术美术 |
| [45-Motion Bridge 通用人体骨架命名与跨模型规格](<45-Motion Bridge通用人体骨架命名与跨模型规格.md>) | V2 骨架树、H-Anim 与 VRM、HumanML3D 22 点、SMPL 与 SOMA、视频与文本模型适配 | 动画、工程、研究 |
| [46-Motion Bridge 简化基础骨架与 IK 定位点审计](<46-Motion Bridge简化基础骨架与IK定位点审计.md>) | 基础 FBX 命名、参考姿态、掌足方向、Maya IK 连接与后台四肢解算验证 | 动画、工程、技术美术 |
| [47-Motion Bridge 米制通用骨架与 IK 平面校验](<47-Motion Bridge米制通用骨架与IK平面校验.md>) | 无分指统一骨架、全身包裹网格、四肢动画平面、SDK 回读与复建 | 动画、工程、技术美术 |
| [examples/](examples/) | RigProfile 示例 + Blender/Maya 工具脚本 | 工具开发、P0 |
| [research/](research/) | 6 份原始调研（每份含更详细的 API、公式、引用与 `[未核实]` 标注） | 需要溯源时 |
| [schema/](schema/) | `umf.schema.json`、`canonical-skeleton.template.json`、`dcc-mapping-profile.schema.json` | 工程师（可直接落地） |

---

## 10 分钟速读路径

1. **01 文档 §2（五个核心抉择）** —— 理解为什么"局部旋转 + 语义骨架 + 映射外置"是唯一可行路线；
2. **02 文档 §2.2–2.5** —— 看 UMF 三层数据模型与 CST 骨架；
3. **03 文档 §3.3–3.5** —— 四种传递模式与接触脚锁（retarget 质量的分水岭）；
4. **04 文档 §4.2 + §4.7** —— 层语义映射与映射向导（产品体验的核心）；
5. **05 文档 §5.2 + §5.5** —— 12 个风格滑杆 + 8 个体型参数；
6. **06 文档 §6.1 + §6.3** —— 研究逻辑链与最硬的实验；
7. **08 文档 §8.5–8.6** —— 风险与许可（决定能不能商业化）。

---

## 关键结论摘要（10 条）

1. **表示层是地基**：必须"语义关节 + 局部旋转 + 独立体型/风格通道"，否则需求 2/5 无法同时满足。存储用四元数，训练用 6D。
2. **统一骨架做双层**：语义层参考 **VRM 1.0（唯一有正式 spec 的公开人形标准）**，求解层可选 **SOMA（Apache-2.0）**；任何"按索引对齐"都会失败。
3. **Retarget 不是抄旋转**：正确流程是 `FK 初值 → aim 修正 → 两骨解析 IK → 全身 DLS → 接触重投影`。
4. **脚滑第一大来源是缩放模型**：root 位移必须与骨长同比例缩放；只缩骨长不缩 root 必滑。
5. **接触必须显式建模**：窗口化 foot locking + 惯性化过渡，只锁踝/脚掌不锁脚跟；绝不靠拉低骨盆消穿透。
6. **学习型 retarget 只做辅助**：不建模接触，且 2026 年有工作证明稀疏异质数据下跨骨架映射不可辨识。
7. **层是产品壁垒**：Maya `animLayer`（注意：**不存在 `MFnAnimLayer`**）、Max Biped Layers / LayerController、Blender NLA —— 三套机制必须被抽象成同一接口 + profile。
8. **风格要可解释 + 可校准**：12 个滑杆（LMA + 动画原则）× 体型归一化空间；必须验证"单调性"与"跨体型保持"。
9. **评测必须分层**：缩放骨架（唯一精确 GT）→ round-trip → 参考 IK 的末端 GT → 物理伪影 → 用户研究；只报 MPJPE 会被两类方法同时刷分。
10. **许可是硬约束**：SMPL 系非商用 + 禁止再分发 + 禁止训练商用模型；商用底座换 SOMA/ANNY；Blender 插件必须 GPL；不把 FBX SDK 带进 Blender。
11. **双视图是必要条件**：`native`（源比例，唯一权威，回写 DCC）与 `reference`（1.70m 参考人体，派生缓存，供训练/检索/风格分析）；**风格在 reference 上估计、在 native 上施加**，否则腿长会被误判成风格。
12. **Profile 必须拆开**：SkeletonProfile（角色语义/骨长/局部轴）× RigProfile（DCC 控制器/通道/IK-FK/层策略），维护量从 O(n×m) 降到 O(n+m)，换 DCC 只写后者。
13. **摄取必须包含"DCC 内求值"**：控制器、约束、表达式、IK 的最终结果无法由文件解析器还原；回写层要写**增量**（否则 Additive 层叠加错误），写完必须回读最终骨架验证。
14. **模板不是"越多越好"**：脚部 `Ball` 必须是骨骼（脚掌滚动/接触相位需要），`Toe/Heel` 只作标记点；手指 30 关节作为可选 `std` 层（数据稀缺、默认不启用）；**反转脚是 rig 控制机制，只进 RigProfile，不进动作数据**（UMF 永远是 `Foot→Ball→Toe` 正向链）。

---

## 现在最该做的三件事

1. **落地已冻结的六项决策**（[11-决策记录](11-决策记录.md)，D1–D6 已确认）：把 CST 1.1 + UMF 1.1 写进 `schema/`（已完成），并交付 **1.70m 参考人体 FBX**（含坐标、局部轴、蒙皮）与 `foot_control` 示例 RigProfile；
2. **跑通一条端到端**：`FBX/BVH → native 资产 → 三种不同体形 → Maya/Biped/Blender 控制器层`（含反转脚绑定），尽早暴露 DCC API 的坑；
3. **搭 MB-Bench 的 L1 层（缩放骨架 CI 单测）**，之后任何算法改动都先过它。

---

## 免责声明

- 本文档为**技术调研与方案建议**，不构成法律意见；所有许可条款以官方页面为准，产品化前须法务复核（见 08 文档 §8.6）。
- Star 数、活跃度、定价、许可为调研时（2026-11）快照，可能变化。
- 2025–2026 的预印本/厂商口径条目在 09 文档中以 ⚠️ 标注，正式引用前请复核链接。
