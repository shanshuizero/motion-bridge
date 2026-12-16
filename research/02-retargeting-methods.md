# 跨骨架 / 跨体型 Motion Retargeting 方法调研

> 2026-11-12 ｜ 服务：motion-bridge（Maya / 3ds Max Biped / Blender 跨 DCC 动作统一化 + Retarget）
> 英文术语保留；引用给可查链接，未直接核实的判断标 `[未核实]`。

## 0. 一页结论

1. 抄局部旋转只让"姿势像"，不解决**比例、接触、root 位移**——跨骨架 retarget 必须叠加 IK 修正 + 接触后处理。
2. 工程可用性最高两条路线：**GMR 式「rest-pose 轴对齐 + 非均匀局部缩放 + 两阶段逐帧 IK + 全局高度后处理」** 与 **foot-locking 式「接触窗口锁 toe + 惯性化切换」**，互补使用。
3. 学习型方法（SAN / SAME / R²ET / 2026 的 UMR、Learnable Flattening）暂不适合做主链路：普遍不建模接触，且 2026 年理论工作证明稀疏异质数据下跨骨架映射**不可辨识**。
4. 人形机器人方向（GMR / OmniRetarget / ExBody2 / PHC / H2O）在比例差、接触硬约束、落脚稳定性上比影视更严格，是**第二知识源**。
5. 最大空缺：跨拓扑 + 保接触 + 节奏保持的联合建模与评测基准。

## 1. 问题形式化

### 1.1 符号与四类语义空间

源骨架 $S$、目标 $T$；rest 局部旋转 $q^{rest}_s(b)$、$q^{rest}_t(b)$，动画局部旋转 $q^{anim}_s(b)$。

| 空间 | 保什么 | 手段 | 失效 |
|---|---|---|---|
| Rotation | 关节姿势 | FK local delta | 比例错、脚离地 |
| Cartesian | 末端世界位置 | IK / 位置约束 | 关节怪异、扭转跳变 |
| Contact | 脚/手与地、物接触 | foot locking、接触约束 | 脚滑、穿透、悬浮 |
| Interaction | 与物体/地形关系 | interaction mesh | 搬箱/爬台穿模 |

### 1.2 rest / bind pose 对齐

每根骨骼先求 rest 时的世界朝向差，作为**常量轴/roll 校正**：

$$M_b=(W^{rest}_s(b))^{-1}W^{rest}_t(b),\quad W^{rest}(b)=\prod_{a\in anc(b)}q^{rest}(a)$$

$M_b$ 吸收：A-pose vs T-pose、骨骼轴向约定（Maya joint orient、Blender Y-along-bone、Biped Z-along-bone）、DCC 上轴差异（Maya Y-up，Max/Blender Z-up）。做成每 bone-pair 一个 offset 四元数，比在各自 DCC 里"手转骨骼"可维护得多。

### 1.3 局部旋转 delta 传递（标准做法）

$$q^{\delta}_b=(q^{rest}_s(b))^{-1}\otimes q^{anim}_s(b),\qquad q^{anim}_t(b)=q^{rest}_t(b)\otimes q^{\delta}_b \tag{1}$$

加入轴向 / roll 校正（把 delta 共轭到目标局部轴系）：

$$q^{\delta\prime}_b=M_b^{-1}\otimes q^{\delta}_b\otimes M_b,\qquad q^{anim}_t(b)=q^{rest}_t(b)\otimes q^{\delta\prime}_b \tag{2}$$

等价的世界空间写法 $W^{anim}_t(b)=W^{anim}_s(b)\otimes M_b$。式(1)(2) 与该写法二选一，**不要重复校正**。注意它只保朝向，骨骼长度与 root 位移完全没处理。

### 1.4 root motion 与比例

$$\mathbf p^{t}_{root}=(h_t/h_s)\,R_{yaw}(\theta)\,\mathbf p^{s}_{root}+\mathbf o \tag{3}$$

$h$ 取身高或髋高（全流程统一）；只保留 yaw（丢源 root 的 roll/pitch）；$\mathbf o$ 为首帧（最好用接触/站立帧）对齐偏移。需要区分上下身时用 GMR 非均匀局部缩放：

$$\mathbf p^{target}_b=\frac{h}{h_{ref}}s_b\,(\mathbf p^{source}_j-\mathbf p^{source}_{root})+\frac{h}{h_{ref}}s_{root}\mathbf p^{source}_{root} \tag{4}$$

$s_b$ 为逐关键 body 比例，$s_{root}$ 为 root 平移缩放。**root 平移不统一缩放必产生脚滑。**

### 1.5 接触约束与 IK

接触集合 $\mathcal C$（帧 × 脚）要求 $\|\mathbf p_{toe}(t)-\mathbf p_{toe}(t_0)\|\le\epsilon$ 且 $p_{toe,y}\ge0$。全身 IK：

$$\min_{\mathbf q}\sum w^R_{ij}\|R_i\ominus R_j(\mathbf q)\|^2+\sum w^p_{ij}\|\mathbf p^{target}_i-\mathbf p_j(\mathbf q)\|^2\ \ \text{s.t. }\mathbf q^-\le\mathbf q\le\mathbf q^+ \tag{5}$$

微分 IK（DLS）：$\Delta\mathbf q=\mathbf J^\top(\mathbf J\mathbf J^\top+\lambda^2\mathbf I)^{-1}(-\mathbf e)$，$\lambda$ 在奇异位形自适应放大。

### 1.6 FK / IK / 混合

| 方案 | 姿势 | 接触 | 稳定 | 适用 |
|---|---|---|---|---|
| 纯 FK delta | 好 | 差 | 好 | 初值、上身/手指、无接触 |
| 纯逐帧 IK | 中 | 中 | 差（抖动/局部极小） | 关键点对齐 |
| FK 初值 + IK 修正 | 好 | 好 | 好 | **推荐主干** |
| FK/IK 逐关节混合 | 可调 | 好 | 好 | 工业 DCC 实际做法 |

Maya HumanIK 的 `IK Blend T/R` + 逐 effector `Reach`/`Pull`/`Stiffness`、3ds Max Biped 的 `biped.setLimbRetargetState` / `setRetargetRefBip`，本质都是"分层 + 逐关节权重"的混合 IK。

## 2. 经典方法：得到什么、缺什么

| 方法 | 做法 | 对本项目 |
|---|---|---|
| **Gleicher 1998** | 把"必须保留的运动特征"（脚 plant、手触物）写成约束，spacetime 求解，并保源信号**频率特征** | 比例 retarget 的经典基线；节奏保持的原始论述 |
| **Lee & Shin 1999** | 逐帧 IK 满足约束 + 分层曲线拟合把位移平滑传播到未约束帧 | 解决"逐帧 IK 抖动"的标准范式 |
| **Choi & Ko 2000** | 在线逐帧 IK 满足末端约束 | 流式场景；接触仍靠约束位置 |
| **Motion Warping 1995** | 对运动参数曲线做平滑形变，少量关键帧约束推整段，**保细节** | 时间/位移 retiming 的鼻祖，但不保证接触 |
| **Spacetime Constraints 1988 / Cohen 1992** | 物理 + 优化 | 正确但慢、难调，工程上已被"分层 + IK"取代 |
| **FABRIK 2011** | 位置空间前后向迭代，无雅可比 | 短链/手指快速解；默认不管限位与 roll |
| **Style-Based IK 2004** | 学姿势先验（Scaled GPLVM），约束下取"最像数据"的解 | 用数据解 IK 病态性（极向量/自穿插）；跨风格差 |
| **Hierarchical IK / per-joint weight** | 末端权重高、中段低、限位紧、躯干松 | 工业共识，HumanIK/Biped/Blender IK 均此形式 |

**共性局限**：都假设"骨骼映射 + 接触点已给定"。映射与接触标注本身要靠人——这正是工程必须自动化、也是 motion-bridge 的护城河所在。

## 3. 学习型方法

| 工作 | 核心 | 需配对数据 | 跨拓扑 | 保接触 |
|---|---|---|---|---|
| Aberman 2019（TOG 38(4)） | 2D character-agnostic latent 再解码 | 否 | 2D 骨链 | 否 |
| **SAN（TOG 39(4) 2020）** | GNN + skeleton pooling，同构骨架 unpaired retarget | 否 | 部分（homeomorphic） | 否 |
| Aberman 2020 style transfer | 内容/风格解耦 | 否 | 否 | 否 |
| Contact-Aware（ICCV 2021） | self-contact / 互穿约束 | 弱监督 | 否 | 部分 |
| **R²ET（CVPR 2023）** | skeleton-aware + shape-aware 残差逐步修正；**监督式** | **是** | 同构族 | 隐式 |
| **SAME（SIGGRAPH Asia 2023）** | joint-shared kernel + 骨架图，任意拓扑 latent | 否 | **是** | 否 |
| Learnable Flattening（arXiv 2609.38578, 2026） | Transformer + 乘性图位置编码，零样本新拓扑；关节误差降 43–47% | 否 | **是** | 否 |
| **UMR（arXiv 2609.02134, 2026）** | 外表点云当统一接口，学稠密对应 + 约束点云匹配，**接触可直传** | 否 | 跨形态 | **是** |

要点：

- SAN/SAME/Flattening 的价值是"骨架无关中间表示"（可作跨 DCC 统一编码层），但训练目标只是关节位置重构，**无接触项**，输出仍需经典后处理；SAN 要求同构，SAME 对"语义完全不同的骨骼"（Biped 4 段腿 vs HumanIK 3 段腿）无实验证据 `[未核实]`。
- R²ET 类监督方法依赖同动作跨骨架的合成配对数据，跨 DCC 没有这种 GT，不适合主链路。
- **重要负面结论**：arXiv 2609.37297（2026）证明标准生成目标下源条件映射**不可辨识**——无配对分布匹配会退化成"按动作生成典型动作"，稀疏配对会退化成条件均值；作者提出 SIF 诊断，发现不少方法在动作级测试好、在 SIF 上贴近"源盲下限"。**工程含义：必须显式给比例/接触/root 约束，别指望端到端网络学到"这个具体动作该怎么变"。**

## 4. 人形机器人方向（强借鉴）

| 系统 | retarget 关键做法 | 比例 | 接触/落脚 | 复用点 |
|---|---|---|---|---|
| **PHC**（arXiv 2305.06456, ICCV 2023） | SMPL(β) 拟合机器人形状 → SMPL 前向出目标关节位置 → 逐帧 IK → 减最低点高度 | SMPL shape 拟合 | **不建模接触**；GMR 实测会出 30cm 级悬浮/脚滑 | 反面基线 |
| **H2O**（arXiv 2403.04436, IROS 2024） | PHC 式流程 + **sim-to-data 过滤**：用特权模仿器 rollout 筛掉做不到的片段（约 1 万→8500） | 同 PHC | 以"能否被物理模仿器跟踪"为判据 | **自动质检** |
| **GMR**（arXiv 2510.02252） | ①key body 映射 ②rest 朝向/位置 offset ③非均匀局部缩放 ④两阶段 IK（先朝向+末端，再全 body 位置）⑤帧间 warm start + 全局最低高度校正 | 身高比 + 逐 body 缩放（自动 ik_config） | 无显式锁脚，靠缩放+优化压脚滑 | **最完整工程配方**，CPU 35–70 FPS |
| **OmniRetarget**（arXiv 2509.26633, ICRA 2026） | interaction mesh 显式建模 agent–地形–物体；最小化人/机器人 mesh 间 Laplacian 形变 + 运动学约束；脚滑/穿透作硬约束；单演示可增广多形态 | mesh 对应隐式处理 | **硬约束，接触保留是卖点** | 接触的正确抽象 |
| **ExBody / ExBody2**（arXiv 2402.16796 / 2412.13196） | 不追逐关节精确：上半身 mimic，下半身跟速度；ExBody2 解耦 keypoint tracking 与 velocity | 有意放松 | RL 平衡/接触奖励兜底 | **"语义级偏差换稳定性"** |
| **ASAP**（arXiv 2502.01143, RSS 2025） | 不改 retarget，用真机 rollout 训 delta action 对齐 sim-real | -- | 下游闭环修 | 说明 retarget 与物理可行性是两层 |
| **HumanPlus**（arXiv 2406.10454, CoRL 2024） | **直接把 SMPL-X 对应关节欧拉角抄到机器人**（19 DoF），无 IK；脚滑交给 RL 的 feet contact/slipping 奖励 | 不处理 | 策略层兜底 | 反例 |
| **UMR**（arXiv 2609.02134） | 点云对应 + 约束优化 + 接触直传 | 跨形态 | 是 | 下一代方向 |

三条硬经验：①缩放不能只缩骨长（GMR 证明其他方法 artifact 的根因在缩放方式）；②接触必须显式建模（PHC 不做→30cm 悬浮；HumanPlus→RL 兜底；OmniRetarget/UMR 做成约束→质量跳档）；③逐帧 IK 要 warm start + 全局高度校正，逐帧贴地会振荡。

开源：GMR [YanjieZe/GMR](https://github.com/YanjieZe/GMR)（MIT，mink+MuJoCo，另有 [Roboparty 自动 ik_config 分支](https://github.com/Roboparty/GMR) 与 [HUST-3W/GMR_autoik](https://github.com/HUST-3W/GMR_autoik)）；OmniRetarget 代码在 [amazon-far/holosoma](https://github.com/amazon-far/holosoma)（Apache-2.0）；[ZhengyiLuo/PHC](https://github.com/ZhengyiLuo/PHC)、[MarkFzp/humanplus](https://github.com/MarkFzp/humanplus)、[edpsw/exbody2](https://github.com/edpsw/exbody2)、[NVlabs/ProtoMotions](https://github.com/NVlabs/ProtoMotions) `[未核实]`、[HybridRobotics/BeyondMimic](https://github.com/HybridRobotics/BeyondMimic) `[未核实]`、[hanyang9/UMR](https://github.com/hanyang9/UMR) `[未核实]`。

## 5. 工程细节专题

**5.1 脚滑/穿透检测**

- 接触标注：**toe 世界速度为主、高度为辅**。经验阈值速度 0.1–0.5 m/s、高度 0.1 m；5 帧中值滤波 @60Hz + 高斯软化。只看高度会误判（走路的脚抬得很低，接触期高度也在动）。见 [Orange Duck](https://theorangeduck.com/page/inverse-kinematics-foot-locking)。
- 学习式接触：UnderPressure（[arXiv 2208.04598](https://arxiv.org/abs/2208.04598)）从动捕预测 contact label + GRF 并去滑步，可替代阈值法 `[venue 未核实]`。
- 回归指标：接触窗口内 toe 世界位移、最小脚高（负=穿透）、脚速 vs 地速差、root 速度尖峰、自穿插对数——建议做成 CI 门禁。

**5.2 修正**

- **Foot locking**：无接触跟源动画；进接触时记录接触点并锁住；用三次惯性化过渡，避免硬切。**只锁 toe，不锁 heel**（绝大多数接触是前掌，锁 heel 会锁死手感）。
- **两骨解析 IK**：toe 目标 → heel 目标 → 余弦定理解 hip/knee → heel look-at → toe-end 地面 clamp。要点：**knee side vector 定旋转平面**（稳定极向量），`maxExtension` 指数饱和软钳制防超伸。
- **离线全局修正**（最终烘焙推荐）：pelvis/toe 当粒子，帧内骨长约束（软）+ 接触帧帧间零位移（硬），迭代投影（Kovar 2002 footskate cleanup 为学术版：无非线性优化、每帧固定计算量、近奇异稳定）。好处是修正**分摊到整段**而非逐帧硬压。
- **不要为消穿透拉低骨盆**：会造成"T-rex 腿"（常弯膝、重心异常）。宁可留轻微滑动。

**5.3 root 缩放**

- $s=h_t/h_s$（身高或髋高，全流程一致），root 位移必须同比例缩放；否则必滑步。
- 上下身比例差大时用逐 body 局部缩放（式 4）。
- 只传 yaw；以接触/站立帧为锚点对齐平移；缩放后复检**步长 × 步频**是否仍在可行域——脚滑常是"位移与步频不匹配"，不是 IK 问题。

**5.4 IK 稳定性**

极向量/twist（两骨用 side vector；球关节 swing-twist 分解 + twist 限幅）；关节限位夹紧、必要时收紧（GMR 提到需调紧限位抑制"非人"姿势）；DLS damping 随误差/最小奇异值自适应；分层权重（末端 > 中段 > 躯干，等权会牺牲自然度）；时序一致性（warm start + 输出四元数低通/惯性化）。

**5.5 时间与节奏**

先统一帧率/时间轴/in-place 约定再 retarget；30→60 上采样后再算速度阈值；retime 用单调 time warping（Witkin & Popović）并**保接触窗口长度**，不要整段均匀缩放（破坏接触相位）；Gleicher 1998 的"保频率特征"落到工程就是"缩放位移后步频/步幅关系不能破坏"；目标帧率更低时接触窗口可能只剩 1–2 帧，应先按源帧率修再降采样。

**5.6 遮挡/抖动**

四元数全程 slerp/squad，禁止欧拉角线性插值；遮挡段用 IK + 骨长约束重建（脚锁地、手锁物）而非外推；平滑用 Savitzky–Golay / 一欧元滤波，避免吃掉落脚冲击；若引入学习模块，SAN 类框架的 motion denoising 是比 retarget 更安全的落点。

## 6. 对比与索引

### 6.1 方法分类

| 类别 | 代表 | 优点 | 缺点 | 建议 |
|---|---|---|---|---|
| FK delta | DCC 原生 retarget | 简单、稳、保姿势 | 不保比例/接触 | 初值 |
| 逐帧 IK | Lee&Shin、PHC、GMR | 位置可控 | 抖动、局部极小、手调权重 | 修正层 |
| 全局约束 | Gleicher、spacetime、OmniRetarget | 全局最优、可硬约束 | 慢、约束设计难 | 离线终修 |
| 约束投影 | Kovar footskate、foot locking | 快、稳、局部 | 需接触标注 | **接触后处理主力** |
| 数据驱动 latent | SAN、SAME、Flattening | 跨骨架、可编辑 | 不保接触、需大数据 | 中间表示探索 |
| 点云/mesh 对应 | UMR、OmniRetarget | 跨形态、可传接触 | 重、需资产 | 长期方向 |

### 6.2 关键论文

| 标题 | 作者 | Venue/年份 | 链接 |
|---|---|---|---|
| Retargetting Motion to New Characters | M. Gleicher | SIGGRAPH 1998 | [DOI](https://dl.acm.org/doi/10.1145/280814.280820) |
| A Hierarchical Approach to Interactive Motion Editing | J. Lee, S. Y. Shin | SIGGRAPH 1999 | [GBIB](http://gbib.siggraph.org/index.php?detail=Lee:1999:AHA) |
| Online Motion Retargetting | K. J. Choi, H. S. Ko | JVCA 11(5) 2000 | [CiNii](https://cir.nii.ac.jp/crid/1572543024928001408?lang=en) |
| Motion Warping | A. Witkin, Z. Popović | SIGGRAPH 1995 | [GBIB](http://gbib.siggraph.org/index.php?detail=Witkin:1995:MW) |
| Spacetime Constraints | A. Witkin, M. Kass | SIGGRAPH 1988 | [DOI](https://dl.acm.org/doi/10.1145/54852.378507) |
| Interactive Spacetime Control | M. F. Cohen | SIGGRAPH 1992 | [DOI](https://dl.acm.org/doi/10.1145/133994.134083) |
| FABRIK | A. Aristidou, J. Lasenby | Graphical Models 73(5) 2011 | [DOI](https://dl.acm.org/doi/10.1016/j.gmod.2011.05.003) |
| Style-Based Inverse Kinematics | K. Grochow et al. | SIGGRAPH 2004 / TOG 23(3) | [DOI](https://dl.acm.org/doi/10.1145/1186562.1015755) |
| Footskate Cleanup for MoCap Editing | L. Kovar, J. Schreiner, M. Gleicher | SCA 2002 | [DOI](https://dl.acm.org/doi/10.1145/545261.545277) |
| UnderPressure | L. Mourot et al. | arXiv 2208.04598 | [arXiv](https://arxiv.org/abs/2208.04598) |
| SAN: Skeleton-Aware Networks | K. Aberman et al. | TOG 39(4) 2020 | [DOI](https://dl.acm.org/doi/10.1145/3386569.3392462) / [arXiv](https://arxiv.org/abs/2005.05732) |
| Learning Character-Agnostic Motion (2D) | K. Aberman et al. | TOG 38(4) 2019 | [DOI](https://dl.acm.org/doi/10.1145/3306346.3322999) |
| Contact-Aware Retargeting of Skinned Motion | R. Villegas et al. | ICCV 2021 | [CVF](https://www.openaccess.thecvf.com/content/ICCV2021/html/Villegas_Contact-Aware_Retargeting_of_Skinned_Motion_ICCV_2021_paper.html) |
| R²ET | J. Zhang et al. | CVPR 2023 | [CVF](https://openaccess.thecvf.com//content/CVPR2023/html/Zhang_Skinned_Motion_Retargeting_With_Residual_Perception_of_Motion_Semantics__CVPR_2023_paper.html) |
| SAME | S. Lee, T. Kang, J. Park, J. Lee, J. Won | SIGGRAPH Asia 2023 | [DOI](https://dl.acm.org/doi/10.1145/3610548.3618206) |
| MoDi | S. Raab et al. | CVPR 2023 | [CVF](https://openaccess.thecvf.com//content/CVPR2023/html/Raab_MoDi_Unconditional_Motion_Synthesis_From_Diverse_Data_CVPR_2023_paper.html) |
| PHC | Z. Luo et al. | ICCV 2023 / arXiv 2305.06456 | [arXiv](https://arxiv.org/abs/2305.06456) |
| Retargeting Matters / GMR | J. P. Araújo, Y. Ze, P. Xu, J. Wu, C. K. Liu | arXiv 2510.02252 | [arXiv](https://arxiv.org/abs/2510.02252) |
| OmniRetarget | L. Yang et al. | arXiv 2509.26633 (ICRA 2026) | [arXiv](https://arxiv.org/abs/2509.26633) |
| ExBody | X. Cheng et al. | RSS 2024 / arXiv 2402.16796 | [arXiv](https://arxiv.org/abs/2402.16796) |
| ExBody2 | M. Ji et al. | arXiv 2412.13196 | [arXiv](https://arxiv.org/abs/2412.13196) |
| HumanPlus | Z. Fu et al. | CoRL 2024 / arXiv 2406.10454 | [arXiv](https://arxiv.org/abs/2406.10454) |
| H2O | T. He et al. | IROS 2024 / arXiv 2403.04436 | [arXiv](https://arxiv.org/abs/2403.04436) |
| ASAP | T. He et al. | RSS 2025 / arXiv 2502.01143 | [arXiv](https://arxiv.org/abs/2502.01143) |
| UMR | H. Cao et al. | arXiv 2609.02134 (2026) | [arXiv](https://arxiv.org/abs/2609.02134) |
| Retargeting via Learnable Flattening | K.-J. Yang et al. | arXiv 2609.38578 (2026) | [arXiv](https://arxiv.org/abs/2609.38578) |
| Why Cross-Skeleton Retargeting Is Non-Identifiable | Z. Li et al. | arXiv 2609.37297 (2026) | [arXiv](https://arxiv.org/abs/2609.37297) |
| DMP: Directable Motion Retargeting | -- | ACM TOG 2026 | [DOI](https://dl.acm.org/doi/10.1145/3829359) |

### 6.3 可复用开源

| 项目 | 内容 | 许可 | 链接 |
|---|---|---|---|
| GMR | 人→机器人 IK retarget，MuJoCo + mink，CPU 实时 | MIT | [YanjieZe/GMR](https://github.com/YanjieZe/GMR) |
| holosoma | OmniRetarget 公开入口：训练+推理+retarget | Apache-2.0 | [amazon-far/holosoma](https://github.com/amazon-far/holosoma) |
| deep-motion-editing | SAN + style transfer 官方库（含 BVH 工具链） | -- | [wcx599/deep-motion-editing](https://github.com/wcx599/deep-motion-editing) |
| SAME | skeleton-agnostic latent 官方实现 | -- | [sunny-Codes/SAME](https://github.com/sunny-Codes/SAME) |
| GenoView-InverseKinematics | 两骨 IK + 惯性化 foot locking + 接触标注 + 离线去滑步完整示例（C） | -- | [orangeduck/GenoView-InverseKinematics](https://github.com/orangeduck/GenoView-InverseKinematics) |
| mink | MuJoCo 微分 IK（限位/阻尼/多任务） | Apache-2.0 | [kevinzakka/mink](https://github.com/kevinzakka/mink) |
| PHC / HumanPlus / ExBody2 / ProtoMotions / BeyondMimic / UMR | 见 §4 | -- | 见 §4 |

## 7. 结论

### 7.1 技术选型建议

1. **FK 初值 + 两骨解析 IK（腿）+ 全身 DLS（躯干/手臂）三段式**；不要全 IK（丢姿势细节），也不要止步 FK（接触必错）。
2. **rest 对齐做成显式常量 $M_b$**：一 bone-pair 一个 offset 四元数，统一吸收 T/A-pose、bone axis/roll、DCC 上轴差异。
3. **缩放分两级**：root 平移按 $h_t/h_s$，关键 body 用逐段比例。只缩骨长不缩 root 位移是脚滑第一大来源。
4. **接触用"窗口 + foot locking"，不做逐帧硬约束**；接触起点锁 toe，出入用惯性化；只锁 toe 不锁 heel。
5. **接触检测以 toe 速度为主、高度为辅**，60Hz 以上采样 + 中值滤波，阈值从 0.1–0.5 m/s 起调并可视化复核。
6. **地面高度用整段统一偏移**（全段最低点抬到地平面），必要时分段；不要逐帧贴地。
7. **IK 稳定性三件套**：knee side vector 定平面、`maxExtension` 指数软钳制、warm start + 输出四元数滤波；限位夹紧、必要时收紧。
8. **严禁为消穿透拉低骨盆**；宁留轻微滑动，不造"常弯膝"。
9. **时间层先统一再 retarget**：帧率/时间轴/in-place 约定；retime 用单调 time warping 且保接触窗口长度；缩放位移后复检步长–步频可行性。
10. **学习型方法只做辅助**（骨架无关中间表示或去噪），不做主链路；依据：arXiv 2609.37297 的非可辨识性 + 无接触项的普遍缺陷。
11. **把 GMR 论文的四类致命 artifact 做成 CI 门禁**：脚部穿透、自穿插、root 速度尖峰、首帧不可跟踪。该文实测：PHC 版数据在 Dance1/Dance2 上策略成功率掉到 **0%**，GMR 版接近 100%——retarget 质量直接决定下游成败。
12. **长期押注接触感知的统一表示**：OmniRetarget 的 interaction mesh 与 UMR 的点云对应都把接触写进优化目标；可先降维成"用 mesh/点云代理算接触点与穿透深度"再反哺约束权重。

### 7.2 研究空缺

- **评测缺失**：现有指标（归一化 joint MSE、MPJPE 类）不测脚滑/接触/节奏，"论文指标好但动画不能用"。
- **接触不可微**：除 OmniRetarget（硬约束）与 UMR（点云直传），学习型基本不建模接触；foot locking 是工程补丁而非模型能力。
- **跨 DCC 绑定约定自动化**：joint orient / roll / A-T pose 的自动轴对齐仍靠手配（GMR 的 ik_config、Maya 的 Match Source），没有稳健自动方法——这是本项目最值得投入、也最容易形成壁垒的方向。
- **节奏-位移-接触耦合**：步频/步幅/位移速度关系几乎总被当后处理，缺显式可优化目标。
- **理论**：跨骨架映射在稀疏异质数据下不可辨识，说明纯数据驱动存在结构性上限，需要引入物理/接触/语义的额外监督信号。

---

*检索时间 2026-11-12；引用以 arXiv / ACM / CVF / Autodesk 官方页面为准，二手来源已标注。本次 `pwsh` 因环境 ACL 异常（sandbox workspace grant failed）不可用，字数未程序化统计；按写作量粗估约 3,000–4,000 词，正文以表格 + 要点为主。*
