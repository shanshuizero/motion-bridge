# 01 · 统一动作表示层（Canonical Representation）技术调研

> 调研日期：2026-11-12 ｜ 目标：为 motion-bridge 的「统一骨架 + 统一动作格式 + Retarget + DCC 动画层写入」确定表示层选型
> 评价优先级：**可商用许可 > 有正式 spec > 生态覆盖 > 数据可得性** ｜ 标注 `[未核实]` 的条目未找到一手来源

## 0. 摘要（先给结论）

1. **不存在唯一正确的"统一骨架"**。真正可行的是双层结构：**语义层**（humanoid 语义命名 + 关节父子关系，跨 DCC 稳定）与**求解层**（可蒙皮、可解 IK 的高密度骨架）。语义层建议以 **VRM 1.0 Humanoid（55 骨、15 根必需，有正式 spec）** 为命名与父子关系基准；求解层建议用 **SOMA（77 关节，Apache-2.0，可商用）**，二者用一张显式映射表连接。
2. **动作张量应以"局部 6D rotation + 世界根轨迹 + root-relative 关节位置 + 4 通道 foot contact"为主**。纯全局位置无法表达旋转且与身高耦合，纯局部旋转丢失世界位移；6D 连续表示对神经网络和插值都更友好（Zhou et al., CVPR 2019）。
3. **retarget 可复现的前提是无损保存"骨架 + rest/bind pose + 单位/轴向 + fps"**。FBX/BVH/AMASS 都不保证这些；这些字段必须进 UMF 头信息与 sidecar，而不是隐式约定。

---

## 1. 人体参数化模型与骨架定义

### 1.1 参数化模型对比

| 模型 | 顶点数 | 关节数 | 表达方式（shape / pose） | 许可与可得性 | 对本项目可用点 |
|---|---|---|---|---|---|
| **SMPL** (Loper et al., SIGGRAPH 2015) | 6,890 | 24 | 10 维 β（MPI 另发 300 维完整 shape space）；23×9=207 个 pose blend shape；LBS | **非商业研究许可**（MPI）；模型需申请 | 事实上的"公共坐标语言"，几乎所有动作数据集都用它 |
| **SMPL-H** (SMPL + MANO) | 6,890 | 52（22 体 + 30 手） | 156 维 pose（52×3 axis-angle），含手指；β 同 SMPL | 非商业 | AMASS 的原生格式，做数据集接入必须支持 |
| **SMPL-X** (Pavlakos et al., CVPR 2019) | 10,475 | 55（22 体 + 30 手 + jaw + 2 eyes） | θ∈R¹⁶⁵、β∈R¹⁰、表情 ψ∈R¹⁰；LBS | 非商业 | 表情/手指最全的公开参数化模型，适合做"表达能力上限" |
| **STAR** (Osman et al., ECCV 2020) | 与 SMPL 同拓扑（≈6,890） | 24 | 稀疏逐关节 pose correctives（93 个，SMPL 为 207），内部用四元数，对外仍暴露 SMPL pose 参数 | 非商业（MPI） | 可替换 SMPL 得到更准的形变；接口兼容 |
| **GHUM / GHUML** (Xu et al., CVPR 2020) | GHUM 10,168 / GHUML 3,190 `[未核实: 顶点数取自作者 slides]` | 63 段骨骼 | **非线性** shape（VAE latent）+ 神经 PSD 姿态修正；与 LBS/游戏管线不兼容 | Google 内部，模型与训练代码均未公开发布 `[未核实: 是否有研究申请渠道]` | 说明"参数化模型的骨架 ≠ DCC 骨架"的典型反例，不建议作为底座 |
| **ANNY** (Brégier et al., ECCV 2026) | MakeHuman/MPFB2 hm08 网格（≈1.3 万 `[未核实]`，随拓扑适配而变） | 随拓扑（提供 SOMA / SMPL-X 适配版本） | **scan-free**、基于 MakeHuman 人体测量学；可解释 phenotype（年龄/身高/体重等）；可换拓扑 | **代码 Apache-2.0；MPFB2 网格数据 CC0；SOMA 拓扑 Apache-2.0；SMPL-X 拓扑仅非商业** | 目前**许可最干净**的全年龄参数化人体模型；适合商用与合成数据 |
| **SOMA / SOMA-X** (NVIDIA, 2026) | mid-LOD ≈18,095 | **77**（含双手；另有 hand layer） | 身份 128 维（SOMA-shape）；canonical 拓扑 + canonical rig；LBS；支持 SMPL / SMPL-X / MHR / ANNY 后端互转 | **Apache-2.0**（SMPL/SMPL-X 模型文件另需各自许可） | **最强"统一表示层"候选**：它本身就在做"多模型 → 统一 mesh/rig + 统一姿态接口" |

补充：Meta 的 **MHR**（Momentum Human Rig）已作为 SOMA 的 identity backend 之一被支持，说明"统一 body layer + 多身份后端"已成为 2025–2026 的主流方向。

**选型含义**：参数化模型的关节是"蒙皮/驱动中心"，不是动画师可编辑的控制器；`SMPL 24 / SMPL-X 55 / SOMA 77 / UE5 89` 之间没有天然对应，必须显式建映射。SMPL 系许可限制是**生产化最大的硬约束**，SOMA 与 ANNY 的 Apache/CC0 组合是目前唯一可闭环商用的公开栈。

### 1.2 骨架语义 vs 蒙皮骨架

- 参数化模型的"关节"通常是 24–77 个，直接对应骨骼旋转；DCC 骨架则包含 `root/COM`、IK 链、twist/roll 骨、corrective 辅助骨、面部/手指、道具骨等，可达 68–342 根。
- 因此 UMF 不应直接存"某模型的 pose 向量"，而应存**带语义标签的局部旋转序列**，再由 per-target 映射表投影到具体骨架。

---

## 2. 业界骨架约定对比

| 体系 | 关节数 | 命名规范 | 根 / 髋定义 | 手指 | T/A-pose | 标准化 |
|---|---|---|---|---|---|---|
| **Mixamo** (Adobe) | **65** | `mixamorig:` 前缀 + CamelCase（`Hips`, `Spine`, `LeftArm`, `LeftForeArm`） | `Hips` 即根；root motion 写在 Hips 上 | 有，5 指×3 节 | T-pose | 无公开 spec，事实标准；产物为 FBX |
| **VRM 1.0 Humanoid** | **55**（15 必需 + 40 可选） | 固定小写名：`hips, spine, chest, upperChest, neck, head, leftUpperArm, leftLowerArm, leftHand, leftUpperLeg, …` | `hips` 为根，另有非 humanoid 的 `root` 节点可承载位移 | 可选，5 指×3 节（30 根） | 规范要求 T-pose 绑定姿态 | **有正式 spec**（glTF 扩展 VRMC_vrm） |
| **UE4 Mannequin** | **68** | `pelvis, spine_01..03, neck_01, head, clavicle_l, upperarm_l, lowerarm_l, hand_l, thigh_l, calf_l, foot_l, ball_l`，手指 `index_01_l`… | `root`（位移）+ `pelvis`（髋）分离 | 有 | A-pose | 无独立 spec，随引擎分发 |
| **UE5 Mannequin** | **89**（含 `ik_*` 辅助骨） | 与 UE4 同风格，`spine_01..05`、`upperarm_l`… | `root` + `pelvis` | 有 | A-pose | 同上；官方文档只描述资产，无跨引擎标准 |
| **Unity Humanoid** | **≥15 必需**（含手指可到 ≈55–60） | 无命名要求，靠 Avatar 映射（.ht 模板）；映射槽位名 `Hips/Spine/LeftUpperArm/…` | `Hips` 为根，可另设 Root Motion 节点 | 可选（每手 15） | 要求 T-pose 建 Avatar | 有官方文档，无文件级 spec |
| **3ds Max Biped** | 基础 ≈24（4 段脊柱、1 段颈，可扩至 25 段颈）；手指可选 +30 | `Bip01`、`Bip01 Pelvis`、`Bip01 Spine`、`Bip01 L Thigh`… | `Bip01`（root/COM）与 `Bip01 Pelvis` **分离** | 可选，默认无 | 默认 T-pose | 专有，MAXScript/MotionBuilder 模板可查 |
| **Maya HumanIK** | **15 必需节点** + 手指/脚趾/眼/颌 | 任意命名，靠 Definition 面板映射；槽位 `Hips, Spine, LeftUpLeg, LeftArm…` | `Hips` | 可选（每手 15 + 脚趾） | HIK 要求 T-pose 定义 | Autodesk 文档；MotionBuilder 共用同一 HIK 定义 |
| **MotionBuilder** | 同 HIK（15 必需） | 同 HIK Actor/Character | `Hips` + Reference | 可选 | T-pose | 同 HIK |
| **Blender Rigify** | Basic Human ≈20+；Human metarig 含手指 | `DEF-`/`MCH-`/`ORG-` 前缀 + `.L/.R` 后缀 | `hips`（`spine` 链根） | Basic Human **无**手指/面部 | T-pose | GPL，有官方手册，无跨工具 spec |
| **CMU / Biovision BVH** | CMU ASF **31**（含手指/拇指各 1 根） | `Hips, LHipJoint, LFemur, LTibia, LFoot, LToe, LowerBack, UpperBack, Thorax, LowerNeck, UpperNeck, Head, LClavicle, LHumerus, LRadius, LWrist, LHand, LFingers, LThumb…` | `Hips` | 只有 `LFingers/LThumb` 两种末端，无真正手指 | 通常 T-pose（ASF 基姿态） | 无 spec；Biovision BVH 为事实标准 |
| **SOMA** (NVIDIA) | **77** | canonical rig 语义命名（SOMA 自带 joint 列表） | 独立 root + hips | 有（hand layer 另接 MANO） | canonical rest pose | **有文档/代码**，Apache-2.0 |

> 官方/一手链接：VRM 1.0 [humanoid spec](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_vrm-1.0/humanoid.md) ｜ Unity [Humanoid Avatar 文档](https://docs.unity3d.com/Manual/ConfiguringtheAvatar.html) ｜ Blender [Rigify 手册](https://docs.blender.org/manual/en/latest/addons/rigging/rigify/basics.html) ｜ Maya HIK [定义骨架](https://download.autodesk.com/us/maya/Maya_2014_GettingStarted_chs/files/GUID-5CA619C2-2F7F-4A39-A452-FC3427608C53.htm) ｜ 3ds Max Biped [MAXScript 创建参数](https://help.autodesk.com/view/3DSMAX/2018/JPN/?guid=__files_GUID_625F2EBE_C586_406F_9E21_DD3F8FCE9F61_htm) ｜ CMU ASF/BVH [层次与通道](http://graphics.cs.cmu.edu/nsp/course/15464-s21/www/assignments/miniProject1Slides.pdf) ｜ SOMA [SOMA-X 技术报告](https://arxiv.org/abs/2603.16858) ｜ Mixamo [65 骨清单](https://huggingface.co/datasets/tanish434/Mixamo-Animations-Characters) ｜ UE 计数 [厂商对照表](https://manual.reallusion.com/CC_and_IC_Auto_Setup_Plugin/ENU/CC_and_iC_Auto_Setup/1.4/02_for_Unreal/Skeleton-between-CC-and-UE-Characters.htm)

**观察**

- **只有 VRM 1.0 同时具备"正式 spec + humanoid 语义 + 55 骨 + 15 必需"**，是最适合做语义命名基准的公开标准；它的缺陷是只覆盖人形、不含 twist/IK/表情语义。
- **根的定义有三大流派**：`Hips 即根`（Mixamo/VRM/CMU）、`root 与 pelvis 分离`（UE/Biped）、`任意挂 Root Motion 节点`（Unity）。跨 DCC 时"根位移写在哪根骨上"是最高频的错误来源。
- **T-pose/A-pose 不统一**：Mixamo/VRM/Rigify/Biped 为 T-pose，UE4/UE5 为 A-pose。retarget 前必须先把源绑定姿势归一化到统一 rest pose，并保存 rest 关节朝向（否则肘/膝 twist 会差 90°）。
- **关节数从 15 到 342**，任何"按索引对齐"的方案都会失败，必须用**语义 ID + 父子关系 + 骨长**三者联合映射。

---

## 3. 动作文件 / 交换格式

| 格式 | 表达内容 | 坐标系 / 单位 | 适用场景 | 转换难点 |
|---|---|---|---|---|
| **BVH** | 层次结构（OFFSET + 每关节欧拉通道）+ 每帧 MOTION 数值 | 无单位定义（OFFSET 任意，常见 inch/cm）；rot 为关节局部欧拉角 | 动捕导出、学术数据（CMU） | 无 scale、无 rest 旋转偏移；欧拉顺序因文件而异；`Frame Time` 是秒 |
| **FBX** | 节点层级 + TRS 动画曲线（pre/post rotation、joint orient）、蒙皮、材质 | 文件内记录 `UpAxis`/`UnitScaleFactor`（默认 Y-up、cm） | DCC 互通事实标准 | **格式未公开文档化**；pre/post rotation 与 joint orient 的烘焙易错；不表达约束/IK |
| **glTF / GLB** | 节点 TRS 动画（translation/rotation/scale/morph weights）+ skin（joints + inverseBindMatrices） | **右手、Y-up、米、秒** | 运行时/Web/引擎发布 | 只有四元数；节点名可空/可重名；无 humanoid 语义；无约束 |
| **USD Skel / SkelAnimation** | `UsdSkelSkeleton.joints`（token 数组）、bind/rest transforms；`UsdSkelAnimation` 以 joint-local TRS 存动画 | stage 元数据 `upAxis`（默认 Y）、`metersPerUnit`、`timeCodesPerSecond` | 影视/游戏管线的场景交换 | joint-local TRS 与 DCC 世界矩阵互转；动画不是 DCC 意义的分层动画；无 humanoid 语义 |
| **C3D** | 3D marker 点 + 模拟通道（力台/EMG）+ 参数区 | 惯例 mm；右手 XYZ；up-axis 由实验室约定 | 生物力学、光学动捕原始数据 | 只有 marker，无骨骼/旋转；需 marker→bone 反解 |
| **TRC** | OpenSim marker 轨迹（`PathFileType 4`），每帧多 marker 的 XYZ | mm 或 m（头信息声明）；无旋转 | OpenSim 生态、步态分析 | 同 C3D，且常有缺失 marker |
| **AMASS npz** | SMPL-H 参数：`trans`、`root_orient`(3)、`pose_body`(63)、`pose_hand`(90)、`betas`、`dmpls`、`mocap_framerate` | 米；SMPL 坐标系 | 最大的公开动作参数化数据集（40h/344 人/11,265 段） | 52 关节 vs 目标骨架；无接触标签；无手指语义分级；受 SMPL 许可约束 |
| **HumanML3D 263 维** | 每帧 263 = 根 4（旋转速度 + XZ 位移 + 高度）+ ric 63（21 关节 root-relative 位置×3）+ rot 126（21 关节 6D）+ local_vel 66（22 关节速度×3）+ foot contact 4 | 30 fps；SMPL 22 关节；根为 2D 朝向 + 高度 | 文本/动作生成模型的通用特征 | **有损**：无手/脸/形状/绝对尺度/全局朝向；不可直接回放成任意骨架 |
| **VMD** | MMD 骨骼关键帧（位置 + 四元数）、morph、相机；Shift-JIS 名 | **左手系**、30 fps、小端、无单位 | MMD/二次元生态 | 左右手系翻转；日文骨名；无层级信息（依赖 MMD 内置骨架） |

**3.1 坐标系与单位速查（跨 DCC 最大坑）**

| 环境 | up-axis | 单位 | 手性 |
|---|---|---|---|
| Maya | Y | cm | 右手 |
| 3ds Max | Z | 通用单位（常用 inch） | 右手 |
| Blender | Z | m | 右手 |
| MotionBuilder | Y | cm | 右手 |
| Unity | Y | m | **左手** |
| Unreal | Z | cm | **左手** |
| glTF | Y | m | 右手 |
| USD | `upAxis` 元数据（默认 Y） | `metersPerUnit` 元数据 | 右手 |
| FBX | `UpAxis` 元数据（默认 Y） | cm | 右手 |

结论：**内部统一用「右手 / Y-up / 米」**（与 glTF、USD 默认一致），只在 DCC 边界做一次性 basis 变换；左手系（Unity/UE）必须在导入导出时翻转 Z 轴并注意动画曲线符号。

---

## 4. 面向 ML 与数据治理的编码方式

### 4.1 编码选择

| 编码 | 定义 | 优点 | 缺点 | 本项目建议 |
|---|---|---|---|---|
| 局部旋转（axis-angle / quat） | 每关节相对父的旋转 | 紧凑、可分层、与 FK 一致 | 欧拉有万向锁；quat 双覆盖；插值需 slerp | 存储用 **6D**，内部计算用 quat |
| 全局位置 | 每关节世界坐标 | 直接可视化、易做 IK/误差度量 | 与身高/朝向耦合；丢失旋转；不能直接驱动旋转骨骼 | 只用于**派生评估**（骨长、脚滑） |
| 6D rotation (Zhou et al. 2019) | 旋转矩阵前两列，6 维 | **连续**、无奇异、NN 友好、可线性插值 | 需 Gram-Schmidt 正交化；非最小表示 | **UMF 主旋转表示** |
| root-relative | 减去根位置/朝向 | 平移不变、跨角色复用 | 丢失世界轨迹 | 位置通道用 root-relative + 单独存世界根 |
| contact / foot label | 每帧 heel/toe 左右共 4 个二值 | 约束脚部、修脚滑、生成模型条件 | 依赖阈值/标注质量 | **必存 4 通道 + 来源标记** |
| 时间重采样 | 统一到目标 fps | 拼接/训练方便 | 插值引入误差；根速度需重算 | 统一 **30 fps**（对齐 AMASS/HumanML3D），原始 fps 入 sidecar |
| 单位/up-axis 归一化 | 统一米、Y-up、右手 | 消除隐式约定 | 需知道源约定 | **张量化之前完成**，并记录变换矩阵 |

### 4.2 建议的「统一动作张量（UMF）」字段

| 块 | 字段 | 形状 | 说明 |
|---|---|---|---|
| header | `fps`, `n_frames`, `up_axis`, `handedness`, `meters_per_unit`, `source_fps`, `coord_convention` | 标量 | 缺失即视为非法 |
| skeleton | `joint_names[J]`, `parent[J]`, `rest_offset[J,3]`, `rest_rot6d[J,6]`, `bone_length[J]` | J | 语义 ID 同时给 VRM/UE/SOMA 映射 |
| root | `root_trans[N,3]`（米，世界）, `root_rot6d[N,6]`, `root_vel[N,3]`, `in_place` | N | 世界根 + 是否原地循环 |
| pose | `local_rot6d[N,J,6]` | N×J | 按 parent 顺序做 FK |
| joints | `pos_root_relative[N,J,3]`（可选） | N×J | FK 派生缓存，便于检索/生成模型 |
| contact | `contact[N,4]`（heel_L/toe_L/heel_R/toe_R） | N | 来源：标注 / 阈值 / 物理 |
| identity | `shape_model`, `betas[K]`, `gender`, `height_m` | K | **不烘焙进动作** |
| quality | `confidence[N]`, `contact_source`, `smoothness` | N | 数据治理用 |
| extras | 手指/表情/道具通道 + `present_mask` | — | 有则存，无则显式缺省 |

### 4.3 必须进 sidecar 的信息（不进张量但不可丢）

- 原始文件路径 + **内容哈希**、源格式/版本、导出工具与版本；
- 原始骨架（joint 名、父子、rest 局部变换、骨长）与**单位/轴向变换矩阵**；
- **bind pose / rest pose** 与关节朝向约定（决定肘/膝 twist）；
- fps 与重采样日志（源 fps、target fps、插值方式）；
- **retarget 映射表**（源语义 ID → 目标骨名）与手工修正记录；
- 根运动模式（world / in-place / root motion bone）、循环标记；
- marker 命名与 C3D/TRC 通道映射、力台事件（如有）；
- 许可与出处（SMPL 系非商业、数据集原始许可）；
- 每帧置信度、接触标签来源、脚滑修复记录；
- DCC 侧约束/IK/动画层元数据（FBX/USD 都表达不了）。

---

## 5. 技术地图与关键论文 / 标准

### 5.1 技术地图

| 层 | 候选方案 | 建议选型 | 理由 |
|---|---|---|---|
| 语义骨架 | VRM 1.0 / SOMA 77 / UE5 89 / SMPL-X 55 / HumanIK 15 | **VRM 1.0 语义（55 骨）+ SOMA 77 求解** | 唯一有 spec 的人形语义；SOMA 可商用且能接多后端 |
| 身份 / 形状 | SOMA / ANNY / SMPL-X / MHR | **SOMA + ANNY（商用）**，SMPL-X 仅非商业路径 | Apache/CC0；SMPL 系许可限制 |
| 动作张量 | 6D local / global pos / 263 特征 | **6D local + world root + contacts** | 连续、可逆、可微、可插值 |
| 采集接入 | BVH / FBX / C3D / TRC / AMASS | 逐格式 adapter → UMF | 覆盖动捕、DCC、参数化数据 |
| 管线交换 | USD Skel / glTF / FBX | **USD（管线）+ glTF（运行时）+ FBX（DCC 输入输出）** | 各有不可替代的生态位 |
| DCC 写层 | Maya Anim Layer / 3ds Max Biped Layers / MotionBuilder Layers / Blender NLA | 目标 DCC 原生层 + 保留关键帧 | 保证可编辑性 |
| 脚部/接触 | contact label + foot IK + 脚滑修正 | 先修接触再写层 | 视觉质量关键 |
| 验证 | 骨长保持、旋转误差、脚滑距离、循环接缝 | 建立指标基线 | 缺标准，需自建 |

### 5.2 关键论文 / 标准表

| 名称 | 作者 / 机构 | venue / 年份 | 链接 | 对本项目可用点 |
|---|---|---|---|---|
| SMPL: A Skinned Multi-Person Linear Model | Loper, Mahmood, Romero, Pons-Moll, Black | ACM TOG 2015 | https://smpl.is.tue.mpg.de/ | 参数化人体事实标准；β/pose blend shape 概念起点 |
| SMPL-X: Expressive Body Capture | Pavlakos et al. | CVPR 2019 | https://arxiv.org/abs/1904.11111 | 55 关节 + 表情/手指；高表达上限 |
| STAR: Sparse Trained Articulated Human Body Regressor | Osman, Bolkart, Black | ECCV 2020 | https://arxiv.org/abs/2008.08535 | 稀疏 pose correctives，接口兼容 SMPL |
| GHUM & GHUML | Xu et al. (Google) | CVPR 2020 | https://openaccess.thecvf.com/content_CVPR_2020/html/Xu_GHUM__GHUML_Generative_3D_Human_Shape_and_Articulated_Pose_CVPR_2020_paper.html | 说明非线性 PSD 与游戏管线不兼容 |
| ANNY: Human Mesh Modeling for Anny Body | Brégier et al. (NAVER) | ECCV 2026 | https://arxiv.org/abs/2511.03589 | scan-free、可商用许可的 body model |
| SOMA: Unifying Parametric Human Body Models | NVIDIA | 2026 | https://arxiv.org/abs/2603.16858 | **统一拓扑/rig 的直接参考实现**；77 关节 canonical rig |
| AMASS: Archive of Motion Capture as Surface Shapes | Mahmood et al. | ICCV 2019 | https://amass.is.tue.mpg.de/ | 40h SMPL-H 参数化数据；动作分布基线 |
| HumanML3D / Generating Diverse and Natural 3D Human Motions from Text | Guo et al. | CVPR 2022 | https://arxiv.org/abs/2202.13583 | 263 维特征与 foot contact 的事实标准 |
| On the Continuity of Rotation Representations in Neural Networks | Zhou et al. | CVPR 2019 | https://arxiv.org/abs/1812.06298 | 6D rotation 的原始依据 |
| VRM 1.0 Humanoid spec | VRM Consortium | 1.0（持续维护） | https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_vrm-1.0/humanoid.md | 55 骨语义 + 15 必需 + 固定父子关系 |
| glTF 2.0 spec | Khronos | 2.0 | https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html | 右手/Y-up/米/秒；运行时格式基准 |
| UsdSkel schema | Pixar / OpenUSD | 持续维护 | https://openusd.org/dev/api/_usd_skel__intro.html | joints/bind/rest/SkelAnimation 的管线级表达 |
| C3D User Guide | C3D.org | 持续维护 | https://www.c3d.org/HTML/C3D%20User%20Guide-toc.htm | marker + 模拟通道标准 |
| BVH（Biovision）格式描述 | Biovision / 行业事实标准 | 1990s | https://publications.scss.tcd.ie/theses/diss/2011/TCD-SCSS-DISSERTATION-2011-059.pdf | 层次 + 欧拉通道；解析器实现参考 |
| VMD specification | MMD 社区 | — | https://github.com/dskjal/OpenMMD/blob/main/docs/specification/vmd-specification.md | 左手系/30fps/Shift-JIS 的坑 |
| SMPL Made Simple FAQ（300 维 shape space、许可问答） | MPI | — | https://files.is.tue.mpg.de/black/talks/SMPL-made-simple-FAQs.pdf | 许可边界与 shape space 事实 |

---

## 6. 结论：可直接落地的建议（12 条）

1. **语义骨架用 VRM 1.0 Humanoid 的 55 个骨名 + 固定父子关系做基准**，再扩一张到 SOMA 77 / UE5 89 / SMPL-X 55 的映射表；不要发明新命名。
2. **规范骨架分两层**：`semantic rig`（55–77，稳定语义）与 `solver rig`（目标 DCC 控制器/IK/辅助骨）；retarget 只发生在 solver rig，语义层做锚。
3. **UMF 以 6D local rotation 为主表示**，quat 只做内部运算；禁止存欧拉角作为主存储。
4. **根通道同时存世界轨迹与朝向**，并用 `in_place` 标志区分原地循环与位移动作，避免"Maya 能播、UE 漂移"。
5. **必存 rest/bind pose + 骨长 + 关节朝向**，这是 retarget 可复现的最低要求；缺一项就必须从源文件回读。
6. **contact 用 4 通道（heel/toe × L/R）二值 + 来源枚举**，用于脚滑修复、生成模型条件、质量评分。
7. **时间轴统一 30 fps**（对齐 AMASS/HumanML3D），源 fps 与插值方式写 sidecar；高帧率数据降采样而非直接丢帧。
8. **单位统一米、Y-up、右手系**；只在 DCC 边界做一次 basis 变换，Unity/UE 的左手系翻转必须在 adapter 层显式处理并记录。
9. **身份/形状参数（β、gender、height）不烘焙进动作**，存 sidecar；同一动作可复用到不同角色。
10. **许可白名单**：优先 SOMA（Apache-2.0）、ANNY（Apache/CC0）；SMPL/SMPL-X/STAR 仅用于非商业研究路径，商用需单独授权。
11. **管线交换用 USD Skel 做中间层、glTF 做运行时发布、FBX 仅做 DCC 输入输出**；不要把 FBX 当唯一真相。
12. **保留原始文件 + 哈希 + 转换日志**，并给 UMF 设计 `present_mask`（手指/表情/道具是否有数据），避免 55 vs 89 关节补齐时"填 0 变成畸形"。

---

## 7. 空缺与机会点

- **没有跨 DCC 的"动画层/约束语义"交换格式**：FBX 不表达约束与层，USD 也不是 DCC 动画层。谁能定义"层 + 关键帧 + 约束"的 JSON/OpenUSD schema，谁就掌握写回环节。
- **T/A-pose 与 bind pose 归一化无标准**：retarget 的"骨长、关节朝向、肘/膝 pole"约定全靠工具私有实现，跨工具误差不可控。
- **参数化模型 ↔ DCC 骨架的双向映射无开放标准**：SOMA 是第一个系统性方案，但仍是单厂商。
- **许可碎片化**：SMPL 系非商业 vs 商用需求，导致数据/模型不能自由组合；ANNY/SOMA 的 Apache/CC0 组合是当前唯一较干净的路径。
- **脚滑/接触质量无公认指标**：foot contact 检测阈值、脚滑距离定义各家不同，影响跨数据集比较。
- **人类动作事件语义缺失**：步态相位、支撑相、动作分割没有统一标注格式，263 维特征也不含。
- **"动作质量/置信度"元数据无标准**：动捕数据、生成数据、重定向数据无法在数据湖里统一治理。
- **手指/面部通道的缺省表示无约定**：55 骨模型遇到 89 骨目标时，缺失通道应存 `null` 还是 `identity` 没有规范。

---

### 参考与核实状态

- 以上链接均为调研时实际访问/搜索结果确认的一手或官方页面；`GHUM 模型可得性`、`ANNY 精确顶点数`、`UE 骨架计数` 等厂商口径条目已在文中标注 `[未核实]` 或注明来源为厂商文档（Reallusion / Autodesk / Adobe 生态文档），不应当作跨引擎正式规范引用。
- 关键数字（SMPL 6,890/24、SMPL-X 10,475/55、SOMA 77、VRM 15 必需/55 总、UE5 89、HumanML3D 263、6D rotation）均可在上表链接中复核。
