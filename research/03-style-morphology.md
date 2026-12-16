# 03 · 动作风格分析与体型/形态适配调研

> 项目：跨 DCC 动作统一化 + Retarget 系统 · 子课题 (a) 风格参数化 (b) 体型/比例参数化
> 日期：2026-11-12 · 链接均实际访问核实；凭记忆的内容标 `[未核实]`。

## 0. 结论速览

1. **风格 = 内容之外可迁移的执行方式统计量**。主流学术做法把 motion 拆成 content code + style code，style 表现为深层特征的时序不变统计量（Aberman 的 AdaIN，mean/variance；AStF 加到 skewness/kurtosis）。表达力强，但**不可解释、不能直接做滑杆**。
2. **可解释路线有成熟理论基础**：LMA Effort（Weight/Space/Time/Flow）在 EMOTE 中已被映射成可合成的运动学参数；动画原则里的 anticipation / follow-through / squash&stretch / exaggeration 都有可量化的滤波或缩放算子。
3. **建议混合方案**：12 个可解释滑杆 + 8–32 维残差 latent（从 100STYLE 学，门控叠加、滑杆为 0 时恒等）。IEEE VR 2025 的 heuristic+data-driven 原型已证明该折中可行（[Zenodo 15089022](https://zenodo.org/records/15089022)）。
4. **体型适配顺序：先 retarget → 再做风格 → 最后接触修复**。旋转拷贝保姿态语义，root 高度 + 接触 IK 保落地，风格残差只作用于非接触关节/时间曲线，最终统一 foot-lock/IK 重投影。角度保持与末端保持不可兼得，按"接触帧保末端、非接触帧保角度、躯干用 root 偏移吸收"分治。
5. **最大空白**：没有公开数据集同时解耦标注"风格 × 体型"；也没有 benchmark 度量"跨体型 retarget 后风格是否保持"。这是最值得写论文的切口（§8）。

## 1. Motion style 的定义与可计算分解

### 1.1 content vs style

- **内容**：动作语义与相位结构（走/跑/跳/转身、接触事件序列、根轨迹拓扑、关键姿态时序）。**风格**：同一内容在不同主体、情绪、角色下的执行方式——幅度、快慢、刚柔、直曲、对称、重心。
- Aberman 的工程定义最干净：content code 由 3D 关节旋转编码，style code 由 3D 或 **2D 视频**关节位置编码，经 **temporally invariant AdaIN** 注入解码器深层特征——即"风格 = 深层运动特征的时不变一阶/二阶统计量"（[arXiv:2005.05751](https://arxiv.org/abs/2005.05751)，SIGGRAPH 2020）。AStF 指出 mean/variance 不足，引入 **skewness/kurtosis** 与高阶多统计注意力（[arXiv:2511.04192](https://arxiv.org/abs/2511.04192)，2025）。
- 推论：**风格可统计、可插值、可与骨架解耦，但统计量不是人话**；要变滑杆，必须另建"可解释特征 → 统计量"的映射。

### 1.2 LMA / Effort → 可计算参数

LMA 的 Effort 四因子天然是连续轴，是滑杆化最好的理论骨架：

| LMA 因子 | 两极 | 可计算代理量（建议） | 施加方式 |
|---|---|---|---|
| Weight 力度 | strong ↔ light | 关节角加速度 RMS、落地垂直冲量 | 旋转残差按关节缩放、落地压缩曲线 |
| Space 空间 | direct ↔ indirect | 手/脚轨迹直线度 = 端点位移 / 弧长；曲率积分 | 末端 IK 目标拉直/弯曲 |
| Time 时间 | sudden ↔ sustained | 速度峰度（peak/mean）、加速度过零率 | 时间重参数化（ease 曲线） |
| Flow 流畅 | free ↔ bound | jerk 均值、停顿帧占比 | 平滑/停顿注入 |
| Shape 形态 | rising/sinking 等 | 躯干 pitch/roll 均值、四肢外展角 | 脊柱链偏移旋转、肩/髋外展 |

- **EMOTE**（Chi, Costa, Zhao, Badler, SIGGRAPH 2000, [DOI 10.1145/344779.352172](https://dl.acm.org/doi/10.1145/344779.352172)）：首个把 Effort/Shape 参数化并**程序化合成**手势的系统，Effort 直接调制关节轨迹与时间曲线。证明"LMA 四轴 → 运动学参数"可落地；但它是 rule-based 合成，不是从 mocap **估计**风格。
- **Zhao & Badler 2005**（Graphical Models 67(1):1–16, [DOI 10.1016/j.gmod.2004.08.002](https://doi.org/10.1016/j.gmod.2004.08.002)）：用网络从 3D mocap/2D 视频**自动估计** LMA Effort，与专业 notator 标注对齐，识别率约 90%。可作"风格分析器"基线（回归 4 轴数值 + 置信度）。
- 注意：LMA 原始定义是观察者主观编码，直接当标签噪声大；建议"**代理运动学量 + LMA 语义命名**"双层结构：底层可复现，表层可命名。

### 1.3 其它风格描述体系

| 体系 | 代表 | 可量化抓手 | 本项目用法 |
|---|---|---|---|
| 情绪 | **Emilya** 数据库（Fourati & Pelachaud, LREC 2014, [ACL L14-1295](https://aclanthology.org/L14-1295/)）：多演员、8 类情绪 × 日常动作全身 mocap | 情绪 → Effort 组合（anger≈strong+direct+sudden） | 8 个情绪预设按钮，底层是 12 滑杆的线性组合 |
| 人格 | 大五人格→运动风格，公开 mocap 对齐数据少 `[未核实]` | 外向→幅度大/快/空间扩张；神经质→jerk 高/停顿多 | 只做"人格→滑杆预设映射表" |
| 动画十二原则 | Lasseter 1987（SIGGRAPH '87，[转载页](https://www.education.siggraph.org/static/HyperGraph/animation/character_animation/principles/prin_trad_anim.htm)）；Thomas & Johnston《The Illusion of Life》 | 见下表 | 滑杆的"用户语言层"，比 LMA 更好卖 |

**动画原则的可计算实现**

| 原则 | 量化指标 | 可复用算法 |
|---|---|---|
| Squash & stretch | 局部缩放/体积变化、COM 垂直振荡 | Kwon & Lee, IEEE TVCG 2012（[computer.org](https://www.computer.org/csdl/journal/tg/2012/03/ttg2012030488/13rRUxC0SW7)）：协方差矩阵空间夸张 + 时间弯曲 |
| Anticipation | 主动作速度峰前 Δt 的反向位移幅度 | Cartoon Animation Filter（Wang, Drucker, Agrawala, Cohen, SIGGRAPH 2006, [DOI](https://dl.acm.org/doi/10.1145/1179352.1142010)）：加速度 LoG 卷积 |
| Follow-through / overlap | 峰值后过冲比、衰减时间常数 | 同上：负加速度回注 + 关节链延迟 |
| Exaggeration | 相对中性姿态的关节角偏差分位数 | 绕枢纽点旋转放大（注意 IK/接触） |
| Slow in/out、arcs、spacing | 速度曲线 gamma 弯曲、轨迹曲率 | 时间重参数化 + 最小加加速度重采样 |

要点：这些是**效果算子**，不是**风格表示**——它们说明"给定滑杆值如何改动作"，不说明"这段动作的滑杆值是多少"；后者见 §3。

## 2. 风格表征与迁移：论文现状

- **统计迁移（AdaIN 系）**：Aberman 2020（未配对、可迁移未见风格、支持视频抽风格）；AStF 2025（高阶统计）。优点：无需配对、风格可插值；缺点：风格隐式，滑杆只能"参考 clip 插值"，且对骨架/关节集敏感。
- **逐部位风格**：Motion Puzzle（Jang, Park, Lee, TOG 2022, [arXiv:2202.05274](https://arxiv.org/abs/2202.05274)）用 **BP-AdaIN + BP-ATN** 按身体部位解耦风格，支持 zero-shot 未见风格与逐部位控制——目前最接近"分部位风格滑杆"的工作。
- **实时风格建模**：100STYLE + Mason/Starke/Komura（PACMCGIT 5(1) 2022, [DOI 10.1145/3522618](https://dl.acm.org/doi/10.1145/3522618)）用 local motion phases 建模内容、feature-wise transformation 调制风格，实时可调；数据 100 风格、400 万+帧。是实时滑杆的直接对照基线，但只覆盖 locomotion、单一骨架。
- **物理/优化式**：Liu, Hertzmann, Popović, SIGGRAPH 2005（[DOI 10.1145/1073204.1073314](https://dl.acm.org/doi/10.1145/1073204.1073314)）：风格 = 物理控制器目标函数对生物力学因素的**权重**，用非线性逆优化从示例反推。这是"风格 = 可解释权重向量"的鼻祖，可给"力度/刚柔"滑杆物理语义（跨体型需重拟合）。
- **生成式**：SMooDi（ECCV 2024, [arXiv:2407.12783](https://arxiv.org/abs/2407.12783)）content text + style motion、style guidance + lightweight adaptor；FlexMoGen（Pacific Graphics 2026, [arXiv:2609.08032](https://arxiv.org/abs/2609.08032)）文本 + 风格参考、无监督变分风格编码、支持时变多风格；MulSMo（[arXiv:2412.09901](https://arxiv.org/abs/2412.09901)）风格支持 motion/text/image、双向控制流缓解 content-style 冲突。缺点：输出 HumanML3D 骨架，**必须再 retarget**，且非连续滑杆。
- **跨骨架迁移**：Skeleton-Aware Networks（Aberman et al., SIGGRAPH 2020, [arXiv:2005.05732](https://arxiv.org/abs/2005.05732)）用 skeletal pooling/unpooling 把不同关节数同胚骨架嵌入共享 latent，无配对 retarget。是"风格网络 + retarget 系统"拼装时的关键接口设计参考。
- **2025–2026 趋势**：统计量从一阶/二阶走向高阶（AStF）；风格从单参考 clip 走向文本/多模态/时变（FlexMoGen、MulSMo）；控制粒度从整段走向身体部位（Motion Puzzle 系）。**纯可解释风格滑杆仍空白**。

**方法对照（输入 / 可控性 / retarget 后可用性 / 成本）**

| 方法 | 输入 | 可控性 | retarget 后可用？ | 成本 |
|---|---|---|---|---|
| Aberman AdaIN 2020 | 内容 + 风格 clip（3D/2D 视频） | 弱（参考风格、可插值） | 部分：需统一骨架后微调，网络绑骨架 | 中（有代码） |
| Motion Puzzle 2022 | 内容 + 各部位风格 clip | 中强（逐部位、zero-shot） | 骨架内；换骨架需重训或先 retarget | 中高 |
| 100STYLE 2022 | 内容相位 + style vector | 中（实时可调） | 仅 locomotion；换骨架需重训 | 中（数据代码公开） |
| AStF 2025 | 内容 + 风格 clip | 弱中 | 需同骨架 | 中 |
| SMooDi / MulSMo / FlexMoGen | 文本/图像/风格 clip | 中（生成式，非连续滑杆） | 生成后必须 retarget | 高（扩散推理慢） |
| Physics-based 2005 | 示例 + 物理模型 | 强（权重可解释） | 依赖角色动力学，跨体型重拟合 | 高 |
| **本项目建议** | mocap → 分析器 | **强（12 滑杆 + 残差）** | **是（先 retarget 再叠加）** | 低—中 |

## 3. 两条风格参数化路线对比与混合方案

| 维度 | 统计/手工特征 | 学到的隐空间 |
|---|---|---|
| 可解释性 | **高**（能量、速度、对称性可直接命名） | 低（latent 维度无语义） |
| 可滑杆 | **天然**（每特征一个 0–1 滑杆） | 需遍历/插值，滑杆 = 潜变量方向 |
| 表现力 | 中（难覆盖"僵尸走"这类僵硬抽动） | **高**（Aberman/AStF 级） |
| 数据需求 | 低（几十 clip 可统计） | 高（100 风格 × 400 万帧级） |
| 与体型解耦 | **易**（归一化到身高/腿长） | 难（latent 混入体型，跨体型漂移） |
| 实时性 | 极好 | 中（AdaIN 可实时，扩散不可） |

**建议三层结构**：

```
状态 s = [ e1..e12 (可解释滑杆, 有界) , z (残差 latent, 8~32D) ]
输出 = Retarget(内容) + G(e)·Δq_style(可解释算子) + H(e)·ResidualNet(z, 相位, 部位)
约束：e=0 且 z=0 时输出恒等；G,H 为 smoothstep 门控 → 滑杆连续、无跳变。
```

- 可解释层负责"可预期、可跨体型稳定"的部分（幅度、快慢、弹跳、前倾…）；残差层负责"说不清但看得出"的僵硬感/抖动纹理/怪异节奏，仅从 100STYLE 类数据学，输入含相位与可解释特征（避免重复编码已知量）。
- 混合已获原型证据：Azizi, Charalambous, Chrysanthou, IEEE VR 2025（[Zenodo 15089022](https://zenodo.org/records/15089022)）把 RBF/phase 特征与 autoencoder 结合，在 XIA/100STYLE/SHS 上验证了"低数据依赖 + 可适应"的折中，可直接引为相关工作。

## 4. 体型 / 形态适配

### 4.1 两套 scaling 体系

| 体系 | 机制 | 对本项目 |
|---|---|---|
| **OpenSim Scale Tool**（Delp et al., IEEE TBME 54(11):1940–1950, 2007, [DOI 10.1109/TBME.2007.901024](https://doi.org/10.1109/TBME.2007.901024)） | 按 marker 距离/手工比例算各段 scale factor，**同步缩放段长、关节位置、肌肉附着点、质量惯性**；用 marker RMS 误差评估（临床常要求 <1–2 cm） | "体型参数 → 段长/关节位置"的严谨映射；"测量缩放 + 误差评估"流程可搬到 DCC |
| **SMPL**（Loper, Mahmood, Romero, Pons-Moll, Black, TOG 34(6):248, 2015, [MPI 页](https://is.mpg.de/ps/research_projects/human-body-models)） | 10 维 shape β（CAESAR PCA）+ pose θ；joint regressor 从顶点回归关节 | 用 β 做体型滑杆隐式表示，可解析出段长比例，适合导入体型归一化 |

**结论**：OpenSim 保"解剖学合理"，SMPL 保"统计/视觉合理"。动画系统应取交集：**用 SMPL β 或直接量取 rig 骨长得到体型参数，按 OpenSim 原则保段长/关节位置/质量一致**；不要只做非均匀骨骼缩放（破坏旋转中心 → IK 抖动）。

### 4.2 跨体型 / shape-aware retargeting（2020–2026）

| 工作 | venue/年 | 核心思路 | 可用点 |
|---|---|---|---|
| Aberman, Skeleton-Aware Networks | SIGGRAPH 2020 | 同胚骨架→共享 latent，无配对 | 不同关节数映射基线 |
| Zhang, Residual Perception | CVPR 2023 | 残差修正语义/几何 | 与风格残差同构（[cvpr2023 幻灯片](https://cvpr2023.thecvf.com/media/cvpr-2023/Slides/22702_Q7M2uUF.pdf)） |
| Zhang, **M-R²ET** | TPAMI 2024, [DOI](https://doi.org/10.1109/TPAMI.2024.3386777) | canonical space 残差 + cross-structure alignment 显式感知 shape | 模块化"骨架对齐 + shape 感知"架构 |
| Rekik, correspondence-free | 3DV 2024, [arXiv:2302.00556](https://arxiv.org/abs/2302.00556) | 无需形状对应，几何变形 + 骨架迁移，在线单帧前向 | 非 SMPL 拓扑/扫描人体路线 |
| Ye, **MeshRet** | NeurIPS 2024, [arXiv:2410.20986](https://arxiv.org/abs/2410.20986) | 稠密几何交互场 + ScanRet 评测集，显式建模接触 | 体型差异导致穿插/接触错位的修复 |
| Yang, **STaR** | ICCV 2025, [页面](https://iccv.thecvf.com/virtual/2025/poster/0717) | 序列到序列，同时约束穿透与时序一致（防抖） | 接触保持 + 防抖损失设计 |
| PALUM | arXiv 2026 预印本, [arXiv:2601.07272](https://arxiv.org/abs/2601.07272) | 逐部位注意力、统一 retarget，讨论不同比例 | 逐部位处理与"分部位施加风格"一致 |

**判断**：shape-aware retargeting 已能处理"不同体型 + 接触/穿插"，但**全部以"保语义/保接触"为目标，没有一篇把"风格"作为独立可控维度保留**。它们求"像原动作"，本项目求"换体型同时按滑杆改风格"——这就是差异化空间。

### 4.3 角度保持 vs 末端位置保持

| 策略 | 保什么 | 优点 | 代价 | 适用 |
|---|---|---|---|---|
| 旋转拷贝 + root 缩放 | 关节角 | 语义稳、最简单、引擎通用 | 四肢长度变化后悬空/穿地、接触全丢 | 非接触帧、上半身、风格基线 |
| 末端 IK 保持 | 接触点世界坐标 | 落地/接触正确 | 改关节角（膝弯/肘角）破坏风格；超可达域需夹取 | 接触帧、道具交互 |
| **分层加权（推荐）** | 接触帧末端 + 非接触帧角度，躯干由 root 吸收 | 兼顾语义、接触与风格残差空间 | 需接触检测 + 可达性夹取 + 平滑 | 全流程 |

- 理论源头：Gleicher, SIGGRAPH 1998（[DOI 10.1145/280814.280820](https://doi.org/10.1145/280814.280820)）用时-空约束 + IK 同时满足末端与姿态相似，并指出两者是软约束需权衡——正是本问题的原始表述。
- 工程经验：**身高差 15% 内**旋转拷贝 + root 高度即可；**超过 30%（成人→儿童、巨人→矮角色）**必须 IK/接触修复。**四肢比例差比整体身高差更致命**：腿身比差 10% 就让步频-步幅关系失真（腿短者必须提高步频或减小步幅）。Unity Humanoid 的"标准人形 + 肌肉空间"、UE5 IK Rig/IK Retargeter 的"retarget pose 对齐 + IK 链"都只能解决比例差异、**没有风格层**（[Unity 文档](https://docs.unity3d.com/7000.0/Documentation/Manual/AvatarCreationandSetup.html)）。
- 面向教学/体育的 Virtual Pose Coach（CVPRW 2025, [OpenAccess](https://openaccess.thecvf.com//content/CVPR2025W/CVSPORTS/html/Chiu_Virtual_Pose_Coach_A_Motion-Retargeting_Approach_for_Pose_Training_CVPRW_2025_paper.html)）也明确指出"肢体长度比例差异"是动作复制误差的主要来源，与本项目结论一致。

## 5. 数据集与标注

| 数据集 | 规模 | 标注/内容 | 许可 | 用途 |
|---|---|---|---|---|
| **100STYLE** | 100 风格、400 万+帧（BVH 1.5 GB + 处理后 14.8 GB） | locomotion；100 个风格标签 | **CC BY 4.0**（[Zenodo 8127870](https://zenodo.org/records/8127870)） | 残差 latent 训练；风格标签→统计量回归 |
| **AIST++** | 1,408 段、10 舞种、9 视角、约 5.2 h；SMPL 参数 | 音乐 + 3D keypoints + 相机 | 需先同意 AIST Dance DB Terms of Use（[官方页](https://google.github.io/aistplusplus_dataset/factsfigures.html)）；第三方镜像标 CC BY 4.0 `[官方页未核实]` | 舞蹈风格/节奏；SMPL 体型 |
| **BABEL** | 约 13,220 clips / 43.5 h `[社区数据待核实]` | AMASS(SMPL-H) + 帧级/序列级英文动作语义 | 学术用途，继承 AMASS 许可（[arXiv:2106.09696](https://arxiv.org/abs/2106.09696)） | 内容/弱标签；语义→风格预设映射 |
| **Emilya** | 多演员 × 8 情绪 × 日常动作（规模见原文） | 情绪风格标注（anger/sad/pride/joy/anxiety…） | 学术用途，向作者申请（[ACL L14-1295](https://aclanthology.org/L14-1295/)） | 情绪预设滑杆依据 |
| **CMU MoCap** | 2,605 trials、6 类 23 子类 | 无风格标注；每 subject 独立标定骨架 | 研究可用、可进商业产品、**不可转售数据**（[官网](http://mocap.cs.cmu.edu/)） | 大体量内容 + 不同骨架/体型测试 |
| AMASS（补充） | 聚合 15 个数据集，SMPL-H `[规模数字未核实]` | 统一 SMPL-H | 学术许可 | 跨体型测试（同动作重定向到不同 β） |

**标注缺口**：① 无"同一动作 × 多风格 × 多体型"三因子数据集（100STYLE 固定演员/骨架，风格与体型不可分离）；② LMA Effort 只有小规模 notator 标注；③ 接触/道具交互的风格化数据几乎为零（style transfer 论文基本只做 locomotion）。

## 6. 关键论文表

| # | 标题 | 作者 | venue/年 | 可用点 |
|---|---|---|---|---|
| 1 | Unpaired Motion Style Transfer from Video to Animation · [arXiv](https://arxiv.org/abs/2005.05751) | Aberman et al. | SIGGRAPH 2020 | content/style 解耦 + AdaIN；视频抽风格 |
| 2 | Skeleton-Aware Networks for Deep Motion Retargeting · [arXiv](https://arxiv.org/abs/2005.05732) | Aberman et al. | SIGGRAPH 2020 | 不同关节数无配对 retarget |
| 3 | Motion Puzzle: Arbitrary Motion Style Transfer by Body Part · [arXiv](https://arxiv.org/abs/2202.05274) | Jang, Park, Lee | TOG 2022 | 逐部位、zero-shot 风格控制 |
| 4 | Real-Time Style Modelling of Human Locomotion… [DOI 10.1145/3522618](https://dl.acm.org/doi/10.1145/3522618) | Mason, Starke, Komura | PACMCGIT 2022 | 实时 style vector + 100STYLE |
| 5 | AStF: Motion Style Transfer via Adaptive Statistics Fusor · [arXiv](https://arxiv.org/abs/2511.04192) | Chen et al. | 2025 | 高阶统计提升保真 |
| 6 | SMooDi: Stylized Motion Diffusion Model · [arXiv](https://arxiv.org/abs/2407.12783) | Zhong et al. | ECCV 2024 | 文本内容 + 风格参考生成 |
| 7 | FlexMoGen: Flexible Motion Generation from Language and Style References · [arXiv](https://arxiv.org/abs/2609.08032) | Lan et al. | PG 2026 | 无监督风格编码、时变多风格 |
| 8 | MulSMo: Multimodal Stylized Motion Generation · [arXiv](https://arxiv.org/abs/2412.09901) | Li et al. | 2024 | text/image/motion 多模态风格 |
| 9 | Learning Physics-Based Motion Style… · [DOI](https://dl.acm.org/doi/10.1145/1073204.1073314) | Liu, Hertzmann, Popović | SIGGRAPH 2005 | 风格 = 物理目标权重（可解释） |
| 10 | The EMOTE model for effort and shape · [DOI](https://dl.acm.org/doi/10.1145/344779.352172) | Chi, Costa, Zhao, Badler | SIGGRAPH 2000 | LMA → 可合成参数 |
| 11 | Acquiring and validating motion qualities… · [DOI](https://doi.org/10.1016/j.gmod.2004.08.002) | Zhao, Badler | Graphical Models 2005 | LMA Effort 自动估计 |
| 12 | The Cartoon Animation Filter · [DOI](https://dl.acm.org/doi/10.1145/1179352.1142010) | Wang et al. | SIGGRAPH 2006 | anticipation/follow-through 算子 |
| 13 | The Squash-and-Stretch Stylization… · [链接](https://www.computer.org/csdl/journal/tg/2012/03/ttg2012030488/13rRUxC0SW7) | Kwon, Lee | IEEE TVCG 2012 | 空间夸张 + 时间弯曲 |
| 14 | OpenSim… · [DOI 10.1109/TBME.2007.901024](https://doi.org/10.1109/TBME.2007.901024) | Delp et al. | IEEE TBME 2007 | 段长/关节/惯性 scaling |
| 15 | SMPL… · [MPI 页](https://is.mpg.de/ps/research_projects/human-body-models) | Loper et al. | TOG 2015 | 10 维 shape β |
| 16 | M-R²ET · [DOI 10.1109/TPAMI.2024.3386777](https://doi.org/10.1109/TPAMI.2024.3386777) | Zhang et al. | TPAMI 2024 | canonical 空间残差 + shape 感知 |
| 17 | MeshRet · [arXiv](https://arxiv.org/abs/2410.20986) | Ye et al. | NeurIPS 2024 | 接触/穿插修复 + ScanRet |
| 18 | STaR · [ICCV 页](https://iccv.thecvf.com/virtual/2025/poster/0717) | Yang et al. | ICCV 2025 | 穿透 + 时序一致约束 |
| 19 | Retargetting Motion to New Characters · [DOI](https://doi.org/10.1145/280814.280820) | Gleicher | SIGGRAPH 1998 | 角度 vs 末端权衡出处 |
| 20 | Emilya… · [ACL](https://aclanthology.org/L14-1295/) | Fourati, Pelachaud | LREC 2014 | 情绪风格 mocap |
| 21 | 混合 heuristic + data-driven 风格 · [Zenodo](https://zenodo.org/records/15089022) | Azizi et al. | IEEE VR 2025 | §3 混合方案原型证据 |
| 22 | PALUM · [arXiv](https://arxiv.org/abs/2601.07272) | 预印本 | 2026 | 逐部位 + 比例差异 |

（Lasseter 1987 动画原则见 §1.3 链接；AIST++ 论文 arXiv:2101.08779，BABEL 论文 arXiv:2106.09696。）

**可复用代码 / 模型 / 工具**

| 资源 | 类型 | 链接 | 备注 |
|---|---|---|---|
| deep-motion-editing | 代码 | [GitHub](https://github.com/DeepMotionEditing/deep-motion-editing) | AdaIN 风格 + SAN retarget 官方实现 |
| 100STYLE | 数据 | [Zenodo 8127870](https://zenodo.org/records/8127870) | BVH + 特征，CC BY 4.0 |
| AStF | 代码 | [GitHub](https://github.com/CHMimilanlan/AStF) | 高阶统计风格迁移 |
| correspondence-free retargeting | 代码 | [INRIA GitLab](https://gitlab.inria.fr/rrekikdi/human-motion-retargeting2023) | 3DV 2024 |
| SMooDi | 项目页 | [neu-vi.github.io/SMooDi](https://neu-vi.github.io/SMooDi/) | ECCV 2024 扩散式风格化 |
| CMU MoCap / Unity Humanoid | 数据 / 引擎基线 | [CMU](http://mocap.cs.cmu.edu/) / [Unity](https://docs.unity3d.com/7000.0/Documentation/Manual/AvatarCreationandSetup.html) | 内容与工业 retarget 基线（无风格层） |

## 7. 可落地参数体系（核心产出）

### 7.1 风格滑杆（12 个）

约定 `q_j(t)` 局部四元数、`ω_j` 角速度、`h` 身高、`c(t)∈{0,1}` 接触标志；滑杆归一化 `[-1,1]`（0 = 保持原风格），分析阶段输出"该 clip 的当前值"。

| # | 滑杆 | LMA/原则 | 定义与计算 | 作用 | 施加通道 |
|---|---|---|---|---|---|
| S1 | Energy 能量 | Weight | `mean_t sqrt(mean_j ‖ω_j‖²) · h_ref/h` | 力度/幅度基线 | 关节旋转残差 ×(1+0.5S1) |
| S2 | Tempo 快慢 | Time | 步频 `N_step/T` 或动作段时长比 | 整体节奏 | 相位缩放 `t'=t/(1+0.3S2)`（接触窗锁） |
| S3 | Snap 干脆 | Time 突变/绵延 | 速度峰度 peak/mean、加速度过零率 | 顿挫 vs 绵 | 段内 ease `u^(1+0.5S3)` |
| S4 | Directness 直接 | Space 直/曲 | 轨迹直线度 `‖Δp‖/arc` | 果断 vs 绕 | 末端 IK 目标向弦线插值 |
| S5 | Flow 流畅 | Flow 自由/受限 | jerk 均值、停顿帧占比 | 连贯 vs 收着 | 平滑强度 + 停顿注入 |
| S6 | Exaggeration 夸张 | 动画原则 | 相对中性姿态关节角偏差 90 分位 | 姿态幅度 | `δq=slerp(id,q,1+k)` |
| S7 | Anticipation 预备 | 动画原则 | 主峰前 Δt 反向位移幅度 | 蓄力感 | 峰前注入反号位移（LoG 负瓣） |
| S8 | Follow-through 跟随 | 动画原则 | 峰后过冲比、衰减常数 | 末端甩动/延迟 | 关节链二阶阻尼延迟 |
| S9 | Bounce 弹跳 | Squash&stretch | COM 垂直振荡幅值/频率 | 上下弹、轻快 | root 高度曲线 + 肢体轴向缩放 |
| S10 | Lean 前倾 | Shape | 躯干平均 pitch/roll | 前倾/后仰、气势 | 脊柱链偏移 + root 补偿 |
| S11 | Stance 步宽 | Shape | 接触时双脚横距/髋宽 | 站姿宽窄 | 髋外展偏移 + root 横移 |
| S12 | Impact 冲击 | Weight | 落地垂直减速度峰值/体重 | 落地重/软 | 接触窗压缩曲线 + 速度尖峰 |

**解耦**：① 先算 12 维原始特征，对参考集做 PCA/白化后再绑滑杆；② 优先级 S2/S12（时间与接触）> S6/S9（幅度）> S10/S11（姿态）> S4/S5 > S1/S3/S7/S8；③ 残差层 `z` 在 `e` 零空间内（训练加正交惩罚），否则滑杆会"失灵"。

### 7.2 体型 / 形态参数（8 个）

从目标 rig 直接量取（有 SMPL 时由 β→关节回归得到）：

| 参数 | 定义 | 计算 | 作用 |
|---|---|---|---|
| p1 Head 头身比 | 头高/身高 | `(head_top-neck)/h` | 卡通/写实比例、视觉重心 |
| p2 Torso 躯干比 | 躯干长/身高 | `(neck-pelvis)/h` | 坐高、弯腰幅度、重心轨迹 |
| p3 Leg 腿身比 | 腿长/身高 | `(hip_center-ankle)/h` | **最关键**：步幅/步频/膝弯 |
| p4 Arm 臂身比 | 臂长/身高 | `(shoulder-wrist)/h` | 摆臂幅度、可达域 |
| p5 Shoulder 肩宽比 | 肩宽/身高 | `‖L_shoulder-R_shoulder‖/h` | 上身气势、手臂内收 |
| p6 Hip 髋宽比 | 髋宽/身高 | `‖L_hip-R_hip‖/h` | 步宽、下肢外展 |
| p7 Foot 足长比 | 足长/身高 | `heel-toe 距离/h` | 接触面、脚 roll；foot-lock |
| p8 Mass 体量代理 | 体积代理 | `h·shoulder·hip`（或 β 范数） | 物理风格（impact/bounce）缩放 |

施加用相对参考角色的比值 `r_i`，`r_i^α`（α≈0.5–1.0，可调；α=0 即忽略体型差异）。

### 7.3 retarget 后如何施加（5 阶段）

```
输入：源 motion M_s(骨架A)、目标 rig B(体型 p_B)、风格状态 s=(e,z)

阶段1 Retarget（旋转层）：rest pose 对齐，逐关节拷贝 q_j；root 平移 ×(h_B/h_A) → M_r
阶段2 体型修正+接触预解算：按 p_B 算段长；源接触帧脚位置为约束做两骨 IK；
   pelvis 高度由"脚可达 + 膝弯先验"求解（不直接缩放 root Y）
阶段3 风格叠加（可解释层）：滑杆 S2/S3 作用于相位（接触窗锁定）；
   滑杆 S1/S6/S7/S8/S10/S11 → 局部旋转残差 δq_j，仅非接触关节；
   滑杆 S9/S12 → 垂直曲线 + 落地压缩 → M_style
阶段4 残差 latent（可选）：[e, 相位 φ, 部位 one-hot] → MLP/1D-Conv → δq_res，
   门控 H(e) 保证 e=0,z=0 时 δ=0
阶段5 接触修复与重投影（必须）：重检接触 → foot-lock（位置+旋转）→ IK 重解 →
   可达性夹取 → 穿透检测 → 时序平滑；失败回退：抬 pelvis / 允许 heel-off / 降风格强度
```

### 7.4 不破坏接触的 5 条规则

1. **接触检测**：脚高 `< 2%h` 且速度 `< ε_v`，连续 ≥3 帧；手部同理（道具交互）。
2. **时间变形不穿越接触窗**：S2/S3 只 warp 摆动相（swing），支撑相（stance）时长固定——这是"风格化不滑步"的关键。
3. **接触帧硬约束**：阶段5 用两骨解析 IK + foot-lock 钉死脚；风格残差在接触帧权重置 0（或只保留不改变末端的旋转）。
4. **可达性夹取**：腿长不足时先降 pelvis，再限膝超伸；仍不可达则 heel-off 并降风格强度。
5. **验收**：穿透 `<1 cm`；接触帧滑动 `<0.5 cm/frame`；滑杆变化时接触窗时长变化 `<5%`。

## 8. 研究空缺与可发论文点

1. **Style–morphology 解耦（最大空白）**：style transfer 假设固定骨架，retargeting 假设保风格不变，交叉处无人做。可提"在体型归一化空间定义风格 + 体型条件化重映射"（腿短 15% → 步频 +8%/步幅 −12% 才保持同一"轻快"感知），并构建"同动作 × K 风格 × N 体型"评测集（100STYLE + CMU 骨架重定向生成）。目标 SIGGRAPH/SCA/Eurographics。
2. **滑杆的单调性与可控性保证**：混合方案已有原型，但无人证明"滑杆↑ → 感知属性单调↑"，也无滑杆交互矩阵研究；可做 2AFC 感知 + 用户研究建立"滑杆语义校准"。
3. **接触/道具交互下的风格迁移**：Motion Puzzle 等只做 free-space locomotion；脚锁/手扶/提物会与风格残差冲突。可提"contact-aware style residual"（接触门控），用 MeshRet/STaR 的接触场做约束。
4. **跨体型风格保持度量**：定义 style preservation under retargeting（内容保持 + 风格统计距离 + 接触质量三合一），填补 benchmark 空白。
5. **物理可解释风格参数**：把 Liu 2005 的目标权重与 100STYLE 统计风格对齐，得到物理意义滑杆（energy expenditure ↔ Bounce/Impact）。
6. **时变/多风格与 DCC 互操作**：FlexMoGen 已证明时变多风格可行，但"风格 automation curve + USD/FBX 导出 + 跨引擎一致性"无人做——正是本项目工程优势所在。

---

## 附录：核实状态

- **已核实**：§6 全部链接与题录；100STYLE 许可（CC BY 4.0）；CMU 许可与 2,605 trials；AIST++ 官方规模（1,408 段 / 10 舞种 / 9 视角 / SMPL 参数）；Aberman/Motion Puzzle/EMOTE/M-R²ET 作者与 venue（Semantic Scholar 交叉核对）。
- **`[未核实]`**：AIST++ 的 CC BY 4.0 仅见于第三方镜像；BABEL 13,220 clips/43.5 h 为社区整理；AMASS 规模数字；人格风格最佳引用。
- **未采用**：ACM 全文 403（仅引 DOI/题录），未引任何无法溯源的工作。
