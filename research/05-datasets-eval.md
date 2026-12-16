# 05 数据集、指标与 Retarget 评测协议（Datasets & Evaluation）

> 调研日期：2026-11-12。范围：跨 DCC 动作统一化 + Retarget + 风格/体型参数化的可信评测。
> 标注 **[未核实]** 的条目表示未能在官方页面找到一手确认；所有可查事实均在文末给出 URL。
> 本文的关键立场：**"retarget 质量"没有天然 GT，必须用"分层代理基准 + 约束型指标 + 用户研究"三角互证**，单靠 MPJPE 会被"位置对、姿态错 / 姿态对、接触错"两类方法同时刷分。

---

## 0. TL;DR

1. **训练数据**用 AMASS（动作多样性、SMPL 系）+ HumanML3D（文本）+ 100STYLE（风格）+ LAFAN1（BVH 生产管线），四者许可均为研究与内部使用友好，**不可直接商用分发**（SMPL/SMPL-X 模型本身是 MPI 非商用许可）。
2. **评测数据**必须自建：①一套"缩放骨架"合成基准（唯一能给出精确旋转 GT 的方案）；②一套 round-trip 基准；③一套端到端轨迹基准（end-effector GT）；④一套真实 BVH/游戏骨架上的感知与物理基准。
3. **必报指标**：MPJRE（匹配关节）、端到端位置误差、root 轨迹误差、skate ratio、穿透/浮空帧率、关节限位违反率、jerk/加速度比值；风格任务另报 style accuracy、content accuracy、style/content FID、α-单调性；最后必须有用户研究。
4. 风格评测的"真实数据上界"要显式给出：风格分类器在真实数据上可达 ~99.7%，风格迁移 SOTA 约 80–93%，早期基线 ~36–55%（见 §2.4 出处），因此 style acc 单独看没有意义，**必须同时报 content 保持指标**。
5. 论文表格里要写清 FID 的**特征空间**（263 维 HumanML3D 特征 vs 67 维 evaluator vs XYZ），不同空间数值不可比——这是当前文献最大的可比性陷阱。

---

## 1. 数据集

### 1.1 主表

| 数据集 | 规模（小时 / 序列 / 受试者） | 骨架 / 参数化模型 | FPS | 接触 / 文本 / 风格标注 | 许可 | 获取 |
|---|---|---|---|---|---|---|
| **AMASS** (ICCV'19) | >40 h；11k+ motions；300+ subjects（15 个子库合并） | SMPL / SMPL-H（含 DMPL 软组织）；npz 参数 | 保留各源库原始帧率（多为 120/60/30）[未核实] | 无接触/文本/风格；由派生数据集补 | MPI 自定义学术许可，需注册 | [amass.is.tue.mpg.de](https://amass.is.tue.mpg.de/) |
| **HumanML3D** (CVPR'22) | 28.59 h；14,616 clips；44,970 条文本 | SMPL 22 joint；263 维运动特征（含 foot-contact 通道） | 20 | 文本 3–4 条/clip；接触为派生通道；无风格 | 代码/脚本公开；数据受 AMASS 政策限制，README 明确不可直接分发 | [github.com/EricGuo5513/HumanML3D](https://github.com/EricGuo5513/HumanML3D) |
| **KIT-ML** (Big Data'16) | ~11.2 h；3,911 motions；6,278–6,353 条文本 | MMM 骨架（44 joint 级）→ HumanML3D 版 21 joint | 原始 100（MMM timestep 0.01）；ML3D 版 20 | 文本；源自 KIT Whole-Body DB 的动作类别 | 开放下载，学术引用 | [motion-annotation.humanoids.kit.edu](https://motion-annotation.humanoids.kit.edu/dataset/) |
| **BABEL** (CVPR'21) | ~43 h（AMASS 子集）；28k+ 序列标签 | SMPL-H（AMASS 参数） | 继承 AMASS | 28k+ 序列标签、63k 帧级标签、250+ 动作类；无接触/风格 | 学术研究（继承 AMASS） | [babel.is.tue.mpg.de](https://babel.is.tue.mpg.de/) |
| **100STYLE** (SCA'22) | >400 万帧（约 18–20 h [未核实]）；100 种风格 | BVH；含特征化标注数据 | 60 [未核实] | 风格标签（100 种）+ 步态/局部相位；无接触 | **CC BY 4.0**（可再分发/商用需署名） | [zenodo.org/records/8127870](https://zenodo.org/records/8127870) |
| **AIST++** (ICCV'21) | 5.2 h；1,408 段；30 名舞者；10 舞种 | SMPL 参数 + 3D 关键点；9 机位 | 60 [未核实] | 音乐；舞种≈风格；无接触 | 研究用途，需申请表；原始 AIST 视频另有条款 | [google.github.io/aistplusplus_dataset](https://google.github.io/aistplusplus_dataset/) |
| **CMU MoCap** | 2,605 trials；6 大类 23 子类 | ASF/AMC 骨架（不同受试者骨架各异） | 120 [未核实] | 无文本/风格/接触 | 研究可免费用；可进商业产品，**不可转售数据** | [mocap.cs.cmu.edu](http://mocap.cs.cmu.edu/) |
| **TotalCapture** (BMVC'17) | 1,892,176 帧；5 受试者（4 男 1 女） | 原始 marker + Vicon GT + IMU；SMPL 拟合版常见于衍生工作 | 60（8 台 HD 相机） | 无文本/风格；多模态同步 | 仅研究，需注册，不可商用/再分发 | [cvssp.org/data/totalcapture](https://cvssp.org/data/totalcapture/) |
| **3DPW** (ECCV'18) | 60 段视频；18 个 3D 人体模型 | SMPL；in-the-wild，相机位姿 | 30 [未核实] | 无接触标签；2D/3D pose | 非商业科研，需注册 | [virtualhumans.mpi-inf.mpg.de/3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/) |
| **EMDB** (ICCV'23) | 58 min / 105k 帧；81 段；10 人 | SMPL + 全局 root/相机轨迹 | 30 [未核实] | 无接触标注（可由速度派生）；无文本 | 研究用途（具体条款 [未核实]） | [ait.ethz.ch/emdb](https://ait.ethz.ch/emdb) |
| **RICH** (CVPR'22) | 22 受试者；142 段多视角视频；90K mesh | SMPL-X（可映射 SMPL） | 30 [未核实] | **稠密 vertex 级 human-scene contact**；无文本/风格 | 研究用，需注册；商用需联系 MPI | [rich.is.tue.mpg.de](https://rich.is.tue.mpg.de/) |
| **DanceDB** (UCY) | 舞蹈 mocap 库；某子集 132 段带情绪标签 [未核实总量] | C3D / FBX actor / character | 因录制批次而异 [未核实] | 舞蹈类型；部分情绪标签；无接触/文本 | 研究访问（需申请）[未核实细则] | [dancedb.eu](https://dancedb.eu/) |
| **Motion-X** (NeurIPS'23) | **144.2 h；81.1K clips；15.6M 帧** | SMPL-X 全身（322 维），30 fps 统一 | 30 | 15.6M 帧级姿态文本 + 81.1K 序列语义标签；无接触 | 非商业，表单申请 | [github.com/IDEA-Research/Motion-X](https://github.com/IDEA-Research/Motion-X) |
| **LAFAN1** (Ubisoft, SIGGRAPH'20) | ~4.6 h；**77 段；5 受试者；496,672 帧** | BVH，22 骨左右游戏骨架 | 30 | 无文本/风格/接触（接触需派生） | **CC BY-NC-ND 4.0** | [github.com/ubisoft/ubisoft-laforge-animation-dataset](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) |
| **Mixamo** (Adobe) | 数千条动画 / 数十角色 [未核实具体数] | FBX，标准 humanoid 骨架，可自动 rig | 30 [未核实] | 无接触；有名称为主的风格/动作语义 | 免费（Adobe ID）；个人/商用免版税；**不可单独再分发资产** | [mixamo.com](https://www.mixamo.com/) |

> 补充：**SMPL / SMPL-H / SMPL-X 模型本身**由 MPI 以非商用科研许可发布，商用需 Meshcapade 等授权。这条会直接决定"能否把基于 SMPL 的训练管线用于商业 DCC 插件"，必须在立项时确认（[smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de/)、[mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/)）。

### 1.2 选用建议（对本项目）

- **训练骨架统一层**：AMASS（SMPL 系，参数化最干净）+ CMU（ASF/AMC 异构骨架，练拓扑/命名对齐）+ LAFAN1（BVH 游戏管线，最接近 DCC 目标）。
- **风格参数化**：100STYLE 是唯一"风格 × 步态"受控、许可宽松（CC BY 4.0）的数据集；AIST++ 补舞蹈风格但许可更紧。
- **文本/语义条件**：HumanML3D（评测事实标准）、BABEL（帧级动作）、Motion-X（全身+表情+手势，但为伪 GT，精度低于 mocap）。
- **接触/物理评测**：RICH 提供唯一稠密接触标注；但它是 SMPL-X 单帧重建，不适合作为长序列 retarget GT，只适合"contact 判别器/先验"的训练与校验。
- **不建议**把 3DPW / EMDB 当作 retarget 的姿势 GT：它们是 in-the-wild 重建结果（EMDB 自评 2.3 cm / 10.6°，3DPW 约 2.6 cm / 12.1°），误差量级已经接近我们要评测的差异。

---

## 2. 指标定义

记预测序列为 $\hat{\mathbf p}_{t,j}\in\mathbb{R}^3$、真值 $\mathbf p_{t,j}$，$t=1..T$、关节 $j=1..J$；旋转 $\hat R_{t,j},R_{t,j}\in SO(3)$。

### 2.1 姿势与轨迹

| 指标 | 定义 | 方向 | 适用/注意 |
|---|---|---|---|
| **MPJPE** | $\frac{1}{TJ}\sum_{t,j}\lVert\hat{\mathbf p}_{t,j}-\mathbf p_{t,j}\rVert_2$ | ↓ | 需先做根对齐；跨骨架不可用（关节数不同） |
| **PA-MPJPE** | 先对每帧做相似变换（Procrustes：旋转+尺度+平移）再算 MPJPE | ↓ | 消除骨架尺度差；**会掩盖体型/比例错误**，只用于"姿态形状"对比 |
| **root-relative MPJPE** | 减去 root 后计算 | ↓ | 与全局轨迹解耦，测"局部动作" |
| **MPJVE** | $\frac{1}{TJ}\sum\lVert\Delta\hat{\mathbf p}-\Delta\mathbf p\rVert_2$ | ↓ | 速度误差，反映节奏 |
| **MPJRE** | 对匹配关节：$\theta_{t,j}=\arccos\!\big(\tfrac{\mathrm{tr}(\hat R_{t,j}^{\top}R_{t,j})-1}{2}\big)$，取均值（度） | ↓ | **跨拓扑 retarget 的核心指标**，必需 joint 语义映射表；对"位置对但扭转错"敏感 |
| **加速度误差** | $\frac{1}{(T-2)J}\sum\lVert \hat{\mathbf a}_t-\mathbf a_t\rVert$，$\mathbf a_t=\mathbf p_{t+1}-2\mathbf p_t+\mathbf p_{t-1}$ | ↓ | 对抖动/节奏丢失敏感；建议同时报"相对源序列的比值" |
| **Root 轨迹误差 RTE** | 起始帧对齐后 $\sqrt{\frac1T\sum_t\lVert\hat{\mathbf r}_t-\mathbf r_t\rVert^2}$（cm）；另报终点漂移与朝向误差（度） | ↓ | 不要只报 RMSE，必须报**终点漂移/路径长度比**，否则缓慢漂移会被平均掉 |
| **平滑度 jerk** | 平均 jerk：$\frac{1}{T-3}\sum_t\lVert \mathbf j_t\rVert^2$，或 LDLJ / SPARC（无量纲、可比不同时长） | ↓（jerk）/ ↑（SPARC、LDLJ） | 建议用 LDLJ/SPARC 做主指标，因其对时长与幅度归一化（Hogan & Sternad 2009；Balasubramanian et al. 2015）。**风格变强时 jerk 本应变化**，必须与源序列比值而非绝对值 |

### 2.2 接触与物理合理性（retarget 最容易被忽略、也最关键的一组）

| 指标 | 定义 | 建议阈值（工程经验值） |
|---|---|---|
| **skate ratio（脚滑率）** | 设接触帧集合 $\mathcal C=\{(t,f): h_{t,f}<5\text{ cm}\}$（或 GT contact 标签），若相邻帧脚水平位移 $\lVert \Delta \mathbf p^{\parallel}_{t,f}\rVert>2.5$ cm 则记为一次 skate；$\text{skate}=\frac{1}{|\mathcal C|}\sum_{\mathcal C}\mathbb 1[\cdot]$ | 真实/高质量重定向文献中约 **2–4%**；>5% 明显可见（阈值 2.5 cm / 5 cm 沿用 GMD 口径，见 ReinDiffuse WACV'25） |
| **mean contact slip** | 接触窗口内每帧水平位移均值（cm/帧）与速度（cm/s） | <0.5 cm/帧（30 fps）为好；更稳的做法是报"接触窗口内累计滑动 / 支撑相时长" |
| **foot penetration** | 逐帧最低关节高度 $h<0$ 的深度：均值、最大值、**穿透帧率** | 穿透帧率 <0.5%，最大 <2 cm；不得出现 30 cm 级浮空（PHC 后处理曾在某些序列出现 ≥30 cm 浮空，见 Retargeting Matters §III-B） |
| **float（浮空）** | 应接触帧中最低点 $h>5$ cm 的比例 | <1% |
| **contact F1** | 把预测的足接触状态（由高度+速度阈值派生）与 GT contact（RICH/速度阈值）比较，容差 ±2 帧，报 P/R/F1 与 IoU | F1 >0.9；**建议同时报每只脚**，避免左右脚互相掩盖 |
| **joint limit violation rate** | $\frac{1}{TJ}\sum\mathbb 1[q_{t,j}<q^-_j-\epsilon \ \lor\ q_{t,j}>q^+_j+\epsilon]$，另报平均超限角度（度） | <0.5%，最好 0；$\epsilon$ 取 0°（严格）与 2°（容差）两档 |
| **self-penetration** | 网格自交面片比例 / 手-躯干、腿-腿最小距离 | 与源序列同量级；这是 Retargeting Matters 明确点名的"会破坏策略训练"的伪影之一 |
| **bone-length consistency** | 输出骨架骨长与目标 rig 规格的最大相对误差 | 必须 ≈0（>1e-3 说明 FK/缩放有 bug），属于 sanity check 而非质量分 |
| **reach deficit（可及性）** | 目标骨架短肢导致末端无法到达源 end-effector 目标的帧比例 | 必须显式报告——这是"跨体型适配"最诚实的失败度量 |

### 2.3 生成/分布类（风格 + 内容）

- **FID（Fréchet Inception Distance 的运动版）**：
  $$\mathrm{FID}=\lVert\mu_r-\mu_g\rVert_2^2+\mathrm{tr}\big(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2}\big)$$
  其中 $\mu,\Sigma$ 是运动特征（HumanML3D 用 263 维特征；部分工作用 67 维 root/rotation-invariant evaluator；也有直接 XYZ）的均值/协方差。**必须声明特征空间**，否则不可比。注意它不是图像 Inception FID。
- **Diversity**：$\mathrm{Div}=\mathbb E_{i\neq j}\big[d(m_i,m_j)\big]$（随机采样样本对的平均距离）。
- **MM-Dist / MModality**：文本-动作嵌入距离均值 / 同一文本多采样的平均距离。
- **R-precision**：给定生成动作，从 1 条正确文本 + 31 条干扰文本中检索，报 Top-1/2/3 准确率；配一个在训练集上训好的 text-motion 匹配器（HumanML3D 官方 `text_mot_match`）。
- **Style accuracy**：在风格标注数据（100STYLE/AIST++ 舞种）上训练风格分类器，在"重定向后输出"上测 Top-1。**必须同时给出**：真实数据上界、随机基线（1/类别数）、以及 **content accuracy**（动作类别不变性）与 **content FID / Geo Dis**（与源动作的测地距离）。
- **风格强度可控性**：扫风格参数 $\alpha\in[0,1]$，报 (i) 风格分类置信度与 $\alpha$ 的 Spearman $\rho$（目标 >0.8）；(ii) 内容误差随 $\alpha$ 的增长率（应缓慢）。这是"风格参数有效性"最直接的可证伪实验，比单点 style acc 更有说服力。

文献量级参考（用来定门槛，不要跨论文硬比）：HumanML3D 协议下 T2M 原论文 FID 1.087 / R@3 73.6% / Div 9.175，GT 上界约 FID 0.002、R@3 ~0.80、Div ~9.5；风格任务中 Aberman et al. 风格准确率约 0.36（CMU）/0.55（另一设定），较新方法 0.93，真实数据上界 0.997；脚滑率真实/较好方法约 2.6–3.2%。

### 2.4 用户研究设计要点（不可省）

1. **任务**：2AFC 偏好 + "看不出差别"选项（Retargeting Matters 的做法：参考动作 5 s，两个重定向结果，随机左右顺序）；另加 7 点李克特三项：姿势相似度、风格强度、自然度。
2. **样本**：15–30 个动作片段 × 每段 3 个方法；被试 ≥15–20 人（含 3–5 名动画师），within-subject，拉丁方平衡顺序。
3. **盲法**：渲染同一角色/同一材质/同一相机，隐藏方法名；不能用"源网格 vs 目标网格"直接对比（体型差异本身会泄题）。
4. **报告**：偏好率 + 95% CI + 二项检验；评分报均值±std 与 **Krippendorff's α / Fleiss' κ**；附注意力检查题与剔除规则。
5. **绝对分**：除相对偏好外，让被试给"能否用于生产（是/否/需修）"，这是 DCC 落地的真实判据。

---

## 3. Retarget 评测的"GT 难题"

**根因**：retarget 是**一对多**映射。同一个源动作在目标骨架上存在无穷多种"合理"解（肘部翻转、脚掌 roll、脊椎分配、root 高度补偿），且"合理"依赖目标 rig 的关节限位、比例、甚至美术风格。因此**不存在唯一的逐帧 GT**；任何声称"用某数据集算 MPJPE"的 retarget 论文，本质上都是在和某个**特定 retargeter 或 IK 解**比较，而不是和真值比较。

### 3.1 五种可行代理方案

| # | 方案 | GT 构造 | 可信度 | 主要偏差 | 适合度量 |
|---|---|---|---|---|---|
| (a) | **同拓扑缩放骨架** | 目标骨架骨长 $l'_b=s_b\,l_b$；令 GT 关节旋转 $\hat R'_{t,j}=R_{t,j}$（纯缩放不改变角度），GT 位置按各骨累计缩放 + root 高度补偿使足底贴地 | **最高**（旋转 GT 精确、可解析构造） | 只覆盖"比例缩放"，不覆盖拓扑/自由度/限位差异；均匀缩放时任何"直接拷贝旋转"的方法都能满分 | MPJRE、骨骼一致性、缩放策略消融；**作为 CI 回归测试极好** |
| (b) | **Round-trip（A→B→A）** | 用待测方法 A→B 再 B→A，与原始 A 比较 | 中 | 误差可相互抵消（一致性偏差被隐藏）；B 上的信息损失不可逆，round-trip 小 ≠ A→B 对；容易被"恒等映射"刷分 | 一致性/无偏性检查、映射可逆性；**必须配 (a) 或 (c)** |
| (c) | **End-effector 轨迹 GT** | 用固定参考 IK（如带限位的 differential IK，或 DCC 内约束烘焙）把源 end-effector 轨迹映射到目标骨架，得到"参考解" | 中高（取决于参考 IK 质量；是工程可复现的"银标准"） | 测的是"是否满足自己的目标函数"，对优化位置的方法天然有利；忽略旋转自然度/风格 | 端到端位置误差、foot contact 保持、跨体型 reach deficit |
| (d) | **物理/接触约束** | 不造 GT，而是用物理仿真或接触一致性做**约束型指标**：足底接触持续、无穿透、COM 在支撑多边形内、可被 tracking controller 跟踪 | 中（不测"像不像"，只测"能不能"） | 依赖仿真器与控制器；代价高；可能惩罚合法的风格化夸张 | skate/penetration/float/关节限位、(可选) RL tracking success rate |
| (e) | **用户研究** | 人以源动作为参照做 2AFC/李克特 | 高（感知层面的唯一真值） | 样本小、主观、不可复现、受呈现顺序/渲染影响；难以定位失败帧 | 整体感知保真、风格强度、生产可用性 |
| (f) | **专家/商业 retargeter 银标准** | 用 Mixamo、Unity Humanoid、MotionBuilder HumanIK 或动画师手工修一版 | 中（是"工业界认可的解"，不是真值） | 偏向该工具的偏好；不可再分发；只能做相对基线 | 与工业基线的差距、失败案例分析 |

### 3.2 推荐的分层组合

- **L1 合成层（必做，CI 每次跑）**：方案 (a)。用 AMASS 抽样 50–100 段，构造 3 组缩放骨架（0.8×、1.0×、1.25×，再加一组非均匀：腿 1.15×/臂 0.9×）。断言 MPJRE < 1e-3 度、骨长误差 < 1e-6。这是唯一能抓 FK/缩放 bug 的"单元测试"。
- **L2 一致性层**：方案 (b) + 单调性检查（缩放倍率连续变化时误差应连续）。
- **L3 任务层（对外报主结果）**：方案 (c)，参考 IK 实现固定、公开超参；另加 (a) 的变体作为"有 GT 的 sanity 子集"。
- **L4 物理层**：方案 (d)，只报"伪影率"类指标（skate/penetration/limit/jerk），这些指标无需 GT 且可跨方法比较。
- **L5 感知层**：方案 (e)，20 人 × 15 段 × 3 方法。
- **报告时必须写清每条结论由哪一层支撑**；不要用 L1 的高分去暗示 L3/L5 也好。

---

## 4. 推荐评测协议

### 4.1 内部 benchmark 构建

**数据划分（防泄漏）**
- 按**受试者 ID + 源数据集**双重划分，而非按 clip 随机划分；AMASS 内部同一受试者会跨序列出现。
- 建议比例 70/10/20；测试集**固定**并冻结 hash，所有对比方法用同一份。
- 留出 2 个"完全没见过的源数据集"做 zero-shot 泛化（例如训练用 CMU+KIT，测试用 Transitions/ACCAD 子集；具体以 AMASS 内实际子库为准）。

**骨架集合（至少 6 个目标 rig）**
1. SMPL 22-joint 标准体型
2. SMPL 极端体型（β 取 ±2：瘦/胖）
3. 身高 1.55 m / 1.95 m 的缩放骨架（GT 可用 (a)）
4. 非均匀比例风格化角色（长腿短躯干，游戏美术常见）
5. SMPL-X 55-joint（含手指/表情，测拓扑扩展）
6. 真实 BVH 游戏骨架（LAFAN1/Mixamo 风格，22–24 骨，带真实关节限位）

**动作类别覆盖（每类 ≥10 段，共 ≥120 段）**
locomotion（走/跑/转身/急停）、jump/land、dance、fight/martial arts、sports（挥拍/踢球）、ground（坐/躺/起身）、gesture（手语/指物）、interaction（接触物体/场景，用 RICH/GRAB 类片段做接触校验）。**接触类必须单独成表**，因为它是 skate/penetration 的主要来源。

**失败案例机制**
- 每个方法强制输出"最差 10 段"（按综合分排序），人工归类到 9 类：脚滑、浮空、穿透、抖动、自穿插、限位违反、root 漂移、风格丢失、比例失真。
- 报告每类**发生率**（而非只有均值），并给 GIF/视频链接。这是审稿人与客户最看重的部分。
- 建立回归集：每次模型改动后跑 L1+L4，指标不得劣化 >5%，否则阻断合入。

### 4.2 论文/报告结构（建议）

1. **主表**：方法 × 指标（MPJRE↓、EE 位置误差 cm↓、RTE cm↓、skate%↓、penetration%↓、limit%↓、jerk 比值↓、style acc↑），每格 mean±std（3 seeds），并**分动作类别**给第二张小表。
2. **消融**：缩放策略（全局/局部/非均匀）、IK 两阶段 vs 单阶段、接触约束开/关、风格强度 α 扫描、体型条件注入方式。
3. **用户研究**：偏好率 + 李克特 + 一致性系数。
4. **失败案例**：表格 + 图；说明失败与体型/动量的关系。
5. **成本**：retarget 吞吐（帧/秒）、峰值显存、是否可实时（DCC 内交互需要 >30 fps/单角色）。
6. **可复现性**：源数据版本、SMPL 模型版本、随机种子、参考 IK 超参、评测脚本 commit。

### 4.3 门槛值（经验值，供内部 KPI 参考）

| 指标 | 优秀 | 可接受 | 不可交付 |
|---|---|---|---|
| MPJRE（匹配关节，缩放骨架 L1） | <1° | <3° | >5° |
| MPJRE（真实异构骨架，对参考 IK） | <8° | <15° | >20° |
| 端到端位置误差（归一化身高 1.7 m） | <2 cm | <4 cm | >6 cm |
| Root 轨迹终点漂移（每 10 s） | <1% 路径长 | <3% | >5% |
| skate ratio | <2% | <4% | >6% |
| 穿透帧率 | <0.1% | <1% | >2% |
| 关节限位违反率 | 0 | <0.5% | >2% |
| jerk 相对源序列比值 | 0.8–1.2 | 0.6–1.5 | >2 或 <0.4（过度平滑） |
| style acc（相对真实上界 ~99%） | >90% | >80% | <70% |
| 内容保持（content acc / Geo Dis 相对基线） | 不劣于 95% | 不劣于 90% | 明显退化 |
| α 单调性（Spearman ρ） | >0.9 | >0.8 | <0.6 |
| 用户偏好（vs 基线 2AFC） | >70% | >60% 且显著 | 无显著差异 |
| 吞吐（单角色，CPU 单线程） | >60 fps | >30 fps | <10 fps |

---

## 5. 与业界 benchmark 的关系 & 可复用代码

| 资源 | 可直接复用 | 注意 |
|---|---|---|
| **HumanML3D 官方协议**（[repo](https://github.com/EricGuo5513/HumanML3D) + [T2M 代码](https://github.com/EricGuo5513/text-to-motion)） | 263 维运动表示、FID / R-Precision / MM-Dist / Diversity / MModality 的 `final_evaluation.py`、`text_mot_match` 评测器 | 这是文本-动作与风格-内容评测的事实标准；但**不提供 retarget 的成对 GT**。复现坑：官方 README 明确提示 `matplotlib==3.3.4` 可避免生成数据的小偏差（对应 issue #21），说明该协议存在版本敏感项，跨论文数值要谨慎比较 |
| **KIT-ML**（HumanML3D 版） | 同一套评测脚本，21 joint / 251 维 | 与 HumanML3D 一起报可提升泛化说服力 |
| **Temos 检索协议** | R@1/2/3、MedR 的 text-motion 双向检索代码 | 适合风格/内容解耦的"内容保持"评测 |
| **AIST++ / Bailando 评测** | 舞蹈的 FID、Diversity、Beat Alignment（音乐-动作） | 仅音乐驱动舞蹈任务相关；脚滑需自行加 |
| **GMR**（[github.com/YanjieZe/GMR](https://github.com/YanjieZe/GMR)） | 工业级 human→humanoid retarget 实现，含非均匀缩放 + 两阶段 IK | 是当前"retarget 质量影响下游"的最完整公开对照（[Retargeting Matters, arXiv:2510.02252](https://arxiv.org/abs/2510.02252)），其指标命名（global/root-relative body-position error + joint angular error + success rate）可直接借用 |
| **PHC / poselib**（[PHC 项目页](https://zhengyiluo.github.io/PHC/)） | `poselib` 的 SMPL→机器人 retarget、FK、AMASS 加载 | PHC 的做法不考虑接触状态，会产生浮空/脚滑（论文已指出），适合当"差基线" |
| **ProtoMotions**（[NVlabs/ProtoMotions](https://github.com/NVlabs/ProtoMotions)） | 多种 retarget + motion tracking 训练评测 | 与 MimicKit、BeyondMimic 组合可做 L4"物理可跟踪性"评测 |
| **MimicKit**（[xbpeng/MimicKit](https://github.com/xbpeng/MimicKit)） | 统一的 motion imitation 训练/评测框架（ASE/AMP 作者维护，ASE 已弃用并指向它） | 适合做"retarget 质量 → 下游策略成功率"的因果实验 |
| **100STYLE 标注数据**（[Zenodo](https://zenodo.org/records/8127870)） | 局部相位/特征/风格标签，可直接训风格分类器 | 许可 CC BY 4.0，是唯一可放心再分发的风格数据 |
| **RICH toolkit**（[github.com/paulchhuang/rich_toolkit](https://github.com/paulchhuang/rich_toolkit)） | 稠密 human-scene contact 标注/加载 | 只适合做 contact 判别器与校验，不宜当长序列 GT |

**关键 gap（也是我们的差异化机会）**：目前**没有公开的 retarget 评测基准**。Retargeting Matters 只用 21 段 LAFAN1 + 单一 Unitree G1 + 1 个闭环指标（tracking success）；SAN（[Skeleton-Aware Networks, SIGGRAPH'20](https://arxiv.org/abs/2005.05732)）自建了一个"不同骨架上的成对动作"合成数据集做定量评测，但未成为公共基准；NKN（[Neural Kinematic Networks, CVPR'18](https://arxiv.org/abs/1804.05653)）明确指出成对数据"极其昂贵"。如果我们把 §3.2 的 L1–L5 做成可复现脚本 + 固定骨架集 + 公开 split，本身就是一个可发表的贡献。

---

## 6. 结论：10 条可执行建议

1. **训练组合**：AMASS（主体）+ HumanML3D（文本/评测）+ 100STYLE（风格）+ LAFAN1（BVH 生产分布）。前三个许可均为研究/内部使用，商用前必须解决 SMPL 系模型与 AMASS 的授权。
2. **必须自建 6 个目标 rig**：SMPL 标准/极端体型、1.55 m、1.95 m、非均匀风格化角色、真实 BVH 游戏骨架。只测一两个体型的结果不可信。
3. **L1 缩放骨架基准是唯一有精确 GT 的评测**，必须做成 CI 单测（MPJRE <1°、骨长误差 <1e-6），任何 FK/缩放改动先过它。
4. **对外主结果用 L3（固定参考 IK 的 end-effector GT）+ L4（无 GT 的物理伪影率）**，并显式声明"我们不是在和真值比"。
5. **必报 5 个物理指标**：skate ratio、穿透帧率、浮空帧率、关节限位违反率、jerk 相对比值。这五个指标不需要 GT、可跨方法比较，是 retarget 论文最缺的一组。
6. **风格参数有效性用"α 扫描 + 单调性"证明**，而不是只报一个 style acc：要求 Spearman ρ>0.8，同时给出 content acc / content FID 随 α 的变化曲线。
7. **跨体型适配必须报 reach deficit 与比例失真**（PA-MPJPE 会掩盖比例错误）：短肢造成的未达目标帧率、以及关节角分布相对源的偏移。
8. **用户研究不可省**：≥15 人、2AFC + "看不出差别"、报告偏好率 CI 与 Krippendorff's α；这是唯一能验证"看起来像同一个动作"的手段。
9. **数值门槛（内部 KPI）**：MPJRE<3°（缩放骨架）/ <8°（真实异构）、EE 误差 <2 cm、skate <2%、穿透 <0.1%、限位违反 0、style acc >90%（相对真实上界 ~99%）。达不到就不发"高保真"结论。
10. **可复现性写进协议**：固定数据 hash、SMPL 版本、参考 IK 超参、评测脚本 commit；报告吞吐（>30 fps/单角色是 DCC 交互底线）。人评之外的一切结论都要能被一条命令复跑。

---

## 7. 参考链接

- AMASS：https://amass.is.tue.mpg.de/ ｜ https://openaccess.thecvf.com/content_ICCV_2019/papers/Mahmood_AMASS_Archive_of_Motion_Capture_As_Surface_Shapes_ICCV_2019_paper.pdf
- HumanML3D：https://github.com/EricGuo5513/HumanML3D ｜ https://openaccess.thecvf.com/content/CVPR2022/papers/Guo_Generating_Diverse_and_Natural_3D_Human_Motions_From_Text_CVPR_2022_paper.pdf
- KIT-ML：https://motion-annotation.humanoids.kit.edu/dataset/
- BABEL：https://babel.is.tue.mpg.de/ ｜ https://arxiv.org/abs/2106.09696
- 100STYLE：https://zenodo.org/records/8127870
- AIST++：https://google.github.io/aistplusplus_dataset/ ｜ https://arxiv.org/abs/2101.08779
- CMU MoCap：http://mocap.cs.cmu.edu/
- TotalCapture：https://cvssp.org/data/totalcapture/
- 3DPW：https://virtualhumans.mpi-inf.mpg.de/3DPW/ ｜ 许可：https://virtualhumans.mpi-inf.mpg.de/3DPW/license.html
- EMDB：https://ait.ethz.ch/emdb ｜ https://arxiv.org/abs/2308.16894
- RICH：https://rich.is.tue.mpg.de/ ｜ https://arxiv.org/abs/2206.09553
- DanceDB：https://dancedb.eu/
- Motion-X：https://github.com/IDEA-Research/Motion-X ｜ https://arxiv.org/abs/2307.00818
- LAFAN1：https://github.com/ubisoft/ubisoft-laforge-animation-dataset
- Mixamo 条款：https://helpx.adobe.com/creative-cloud/faq/mixamo-faq.html
- Retargeting Matters（GMR）：https://arxiv.org/abs/2510.02252 ｜ https://github.com/YanjieZe/GMR
- PHC：https://arxiv.org/abs/2305.06456 ｜ https://zhengyiluo.github.io/PHC/
- ProtoMotions：https://github.com/NVlabs/ProtoMotions ｜ MimicKit：https://github.com/xbpeng/MimicKit
- ASE（poselib retarget 脚本来源）：https://github.com/nv-tlabs/ASE
- SAN：https://arxiv.org/abs/2005.05732 ｜ NKN：https://arxiv.org/abs/1804.05653
- 脚滑/穿透定义（GMD 口径）：ReinDiffuse, WACV'25, https://openaccess.thecvf.com/content/WACV2025/papers/Han_ReinDiffuse_Crafting_Physically_Plausible_Motions_with_Reinforced_Diffusion_Model_WACV_2025_paper.pdf
- 平滑度：Hogan & Sternad 2009, https://www.tandfonline.com/doi/full/10.3200/35-09-004-RC ｜ Balasubramanian et al. 2015, https://doi.org/10.1186/s12984-015-0090-9
- MPJPE 起源：Human3.6M, Ionescu et al., TPAMI 2014, https://dblp.org/rec/journals/pami/IonescuPOS14.html
- 风格迁移指标：Aberman et al., https://cfcs.pku.edu.cn/baoquan/docs/2020-07/20200724093813485776.pdf ｜ MoST, CVPR'24, https://openaccess.thecvf.com/content/CVPR2024/papers/Kim_MoST_Motion_Style_Transformer_Between_Diverse_Action_Contents_CVPR_2024_paper.pdf
- SMPL / SMPL-X 许可：https://smpl.is.tue.mpg.de/ ｜ https://smpl-x.is.tue.mpg.de/
