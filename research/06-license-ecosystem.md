# 06 · 许可合规与商业工具/竞品生态调研

> 状态：工作稿（v1）｜调研日期：2026-11-12｜调研员：research-license
> 适用项目：跨 DCC（Maya / 3ds Max / Blender）动作统一化 + Retarget 工具（内部版与商业版）
> 标记约定：**[需法务确认]** = 条款存在歧义或需签约定性；**[未核实]** = 未找到官方原文，仅二手信息；所有许可证以官方页面为准，本文不构成法律意见。

---

## 0. 结论摘要（先看这 6 条）

1. **SMPL / SMPL-X / STAR / AMASS / BABEL 全部是"非商用 + 禁止再分发"的 MPI 单用户许可**，且条款明确禁止"把软件用于训练商用算法/神经网络"。这意味着：**我们的产品不能打包任何 SMPL 系模型与 AMASS 数据，也不能把"用它们训出来的商用模型"作为卖点**。
2. **2026-02-18 起，Meshcapade 被 Epic Games 收购**，Meshcapade 团队并入 Epic AI Research（服务 Unreal / MetaHuman）；**SMPL 技术的商业授权由 Max Planck Innovation（MI）直接接管**（`smpl@max-planck-innovation.de`）。这意味着授权通道仍然存在，但**SMPL 生态正在向 Epic/MetaHuman 倾斜**，长期存在"竞品同时是上游许可方"的结构性风险。
3. **免费且可商用的替代品真实存在**：NVIDIA **SOMA / SOMA-X 为 Apache 2.0**（模型卡明示 "ready for commercial use"），是绕开 SMPL 许可的唯一主流高保真路径；但其 `soma-retargeter` 仓库内**自带动作数据走的是 NVIDIA Sample Data Evaluation License，不是 Apache 2.0**。
4. **Blender 是商业化的最大法律约束点**：Blender 官方文档明确要求扩展平台上的 add-on 必须 **GPL-3.0-or-later**；用 `bpy` 的 Python 代码被视为 GPL 衍生作品，"闭源商业 Blender 插件"在合规上站不住。**商业版应把 Blender 定位为"导出/导入桥"而非"闭源插件"**。
5. **FBX SDK 与 GPL 天然冲突**（Autodesk 闭源库 vs GPL 传染性），因此 **Blender 端不要链 FBX SDK**，改用 Blender 自带 FBX I/O（GPL）或 glTF/USD 中转。
6. 竞品格局：**"AI 视频动捕 + 云端重定向"已是红海**（Move.ai / Plask / DeepMotion / RADiCAL / Rokoko Vision），价格压低到 $10–50/月；**"跨 DCC 的统一动画层 + 体型/风格参数化"仍是空白**——MotionBuilder 有动画层但绑定自家 DCC 与 $2,300/年价位，UE/Unity 的 retargeter 不出引擎。**我们的差异化窗口就在这里**。

---

## 1. 模型 / 数据许可表

| 资产 | 许可类型 | 可商用 | 商用途径 | 再分发 | 衍生数据 | 必看条款 |
|---|---|---|---|---|---|---|
| **SMPL** | MPI 科研非商用单用户许可 | ❌ | 经 **MI**：`smpl@max-planck-innovation.de`（原为 Meshcapade） | ❌ 仅允许 1 份存档副本 | ❌ "不得以任何形式向第三方提供修改版" | 禁止商用产品/商用服务/商用产物；**禁止用于训练商用算法或神经网络**；德语区法律管辖 |
| **SMPL-X** | 同上（MPI） | ❌ | `ps-license@tue.mpg.de` / MI | ❌ | ❌ | 含面部与手部；条款结构同 SMPL，含"不得逆向工程" |
| **STAR** | MPI 科研非商用 | ❌ | 同上（STAR 官网留 `smpl@max-planck-innovation.de`） | ❌ | ❌ | 是 SMPL 的 drop-in 替代，**不因"换模型"而绕开许可** |
| **GHUM / GHUML** | 代码在 google-research（Apache-2.0 仓库），**模型权重需填表申请** | **[需法务确认]** | 无公开商用许可通道，需联系 `ghum-inquiry@google.com` | ❌ 未见授权 | **[需法务确认]** | 仓库只发代码，权重走 Google Form；**没有商业许可文本 = 默认不可商用** |
| **SOMA / SOMA-X**（NVIDIA） | **Apache 2.0** | ✅ | 免费 | ✅（保留版权与许可声明） | ✅ | 模型卡注明商用就绪；附加**用途限制**（不得冒充真实个人、不得欺骗生物识别、安全关键系统需自行验证）；训练数据为 NVIDIA 商业采购的 SizeUSA / TripleGangers |
| **AMASS** | MPI 科研非商用 | ❌ | `ps-license@tue.mpg.de` | ❌ | ❌ | 与 SMPL 同构条款；且 AMASS 聚合的上游子集各有许可，**下游许可不得宽于上游** |
| **HumanML3D** | 代码 MIT；**数据继承 AMASS** | 代码 ✅ / 数据 ❌ | 数据需 AMASS 商业授权 | ❌ | ❌ | "MIT"只覆盖代码；**263 维特征是 AMASS 的衍生，不可商用** |
| **KIT Motion-Language / KIT Whole-Body DB** | 学术开放数据集（CC 系） | **[需法务确认]** | 见数据集页面 | **[需法务确认]** | **[需法务确认]** | 官方页面未直给统一许可证文本，**下载前必须截存许可页** |
| **BABEL** | MPI `PS:License 1.0`，衍生自 AMASS | ❌ | 随 AMASS 谈判 | ❌ | ❌ | 只是标签集，但标签附着于 AMASS 序列 → 受 AMASS 约束 |
| **100STYLE** | Zenodo 8127870，**CC BY 4.0**（原始 BVH/特征） | ✅（需署名） | 免费，署名即可 | ✅ | ✅ | **例外**：其中 `Geno.fbx` 蒙皮网格**仅限非商用研究**；两者许可不同，勿混用 |
| **AIST++** | **CC BY 4.0**（Google 数据集页） | ✅（需署名） | 免费 | ✅ | ✅ | **随附音乐来自 AIST 舞蹈库，音乐版权未随 CC BY 释放**，商用配乐需另清权 **[需法务确认]** |
| **CMU MoCap** | 自定义开放条款 | ✅ | 免费 | ✅ | ✅ | 官网原文："this dataset of motions is **free for all uses**"；仍建议保留出处声明 |
| **Mixamo（Adobe）** | Adobe 条款，免版税 | ✅（角色+动画，个人/商业/非营利） | 免费（需 Adobe ID） | **禁止作为独立资产转售/再分发** **[需法务确认]** | ✅ 可修改 | **中国区国家代码账号不可用、Enterprise/Federated ID 不可用**（对我们团队是硬约束）；Adobe 可随时改条款 |
| **UE5 Mannequin / Paragon** | Epic 内容许可（引擎内容/免费示例） | ✅ 仅限 UE 项目内 | UE 项目内免费 | ❌ 不可抽出后作为独立资产包分发 | ✅ 项目内 | Paragon 资产可用于商业游戏，但**不得用其 IP/角色名做营销**，不得二次打包售卖 |
| **Unity 示例资产** | Unity Companion License | ✅ 仅限 Unity 依赖项目 | 免费 | ❌ 脱离 Unity 的使用受限 | ✅ 项目内 | Companion License 与 Asset Store EULA 是两套，**不要混为一谈** |

**要点补充**

- MPI 系许可（SMPL/SMPL-X/STAR/AMASS/BABEL）的唯一共性红线是四条：**单用户、非商用、不再分发、不用于训练商用模型**。任何"用户在我们软件里点一下下载 SMPL 模板"的设计都直接踩线。
- SMPL 是**有专利的**（Meshcapade 官网自述 "patented 3D parametric body model"）。专利风险意味着"自己重写一个字节级不相同的实现"也不必然安全 → **不要自己造 SMPL 兼容模型**。
- 100STYLE / AIST++ / CMU 是当前**唯一可以合法打包进商业产品做"示例动作库"**的三类数据；前两者需署名页，CMU 需出处声明。

---

## 2. 工具 / SDK 许可

| 工具 / SDK | 许可要点 | 对插件/产品分发的影响 | 可商用 | 关键风险 |
|---|---|---|---|---|
| **Autodesk FBX SDK** | 免费 C++ SDK，受 Autodesk EULA 约束；许可文本允许 reproduce/distribute/sublicense **Licensee Product(s)**（即你编译出的产品），但 **SDK 本身不可再分发** | 可随闭源商业插件分发；**但与 GPL 不兼容** | ✅ | Blender 端禁止链接；需在安装流程展示 Autodesk 条款；版本升级需重新核对 |
| **Maya 插件分发** | 走 **Autodesk App Store / ADN Marketplace**，需注册 Publisher 并签 Publisher Agreement；当前无上架费，未来可能收取**最高 30% 佣金** **[需核实时效]** | 商业 Maya 插件可卖；产品须与 Maya 2027 兼容并支持其全部 OS | ✅ | 不得把 Maya 功能"重新包装"成独立产品；插件必须要求用户持有正版 Maya |
| **3ds Max 插件 / MAXScript** | 与 Maya 同走 App Store 渠道；`.ms/.mcr` 脚本是明文源码 | 可分发、可收费 | ✅ | **脚本是否构成 3ds Max 衍生作品无官方明文** [需法务确认]；明文脚本易被盗版，商业版建议核心逻辑下沉到 C++ 插件 |
| **Blender / bpy 插件** | Blender 本体 **GPL**；官方文档：扩展平台 add-on 必须 **GPL-3.0-or-later**，资产需 CC0 | **闭源商业插件不可行**；只能"卖 GPL 代码 + 卖支持/服务/资产" | ✅（以 GPL 方式） | GPL 传染性；一旦分发即须提供源码；用 GPL 兼容方式做付费是 Blender Market / Superhive 的通行模式 |
| **UE 编辑器插件** | 含引擎代码的插件是 UE 的衍生作品，只能在 **UE EULA** 下分发给 Engine Licensee | 可通过 **Fab** 售卖；Fab 分成 **88/12**（创作者 88%） | ✅ | 插件不能脱离 UE 独立授权；不得把引擎代码以非 EULA 方式开源 |
| **Unity 编辑器插件** | 通过 **Unity Asset Store** 分发，适用 Asset Store EULA + 供应商协议；分成 **70/30** | 可商用售卖 | ✅ | 资产不得以源码/独立包再分发；中国区账号自 2026-03-31 起有额外代理政策 |
| **USD (OpenUSD)** | **Apache 2.0**（Pixar / ASWF） | 可自由集成、闭源商用 | ✅ | 需保留 NOTICE；生态工具版本碎片化 |
| **OpenTimelineIO** | **Apache 2.0**（ASWF） | 同上 | ✅ | 生态较小，主要价值在剪辑时间轴映射 |

**Blender GPL 的三条落地规则（必须写进技术方案）**

1. **不分发闭源二进制**：`bpy` 只能从 GPL 的 Blender 进程内被调用，链接即传染 → 我们的 Blender 侧组件必须开源（GPL-3.0-or-later）。
2. **商业价值与代码分离**：可卖的是"服务端算力/云端重定向/企业部署/动作库订阅/技术支持"，不是"Blender 插件二进制"。
3. **不把 FBX SDK 带进 Blender**：这是历史上 Blender 官方明确记录过的冲突点；Blender 端用内置 FBX I/O 或 glTF/USD/OTIO 中转。

---

## 3. 竞品与现有工具对比

| 工具 | 核心能力 | 支持 DCC/引擎 | 非破坏性动画层 | 价格/授权 | 可借鉴点 | 我们的差异化空间 |
|---|---|---|---|---|---|---|
| **MotionBuilder + HumanIK** | 行业标杆重定向 + 全身 IK + Story 时间轴 | 自家（含 Maya 互通） | ✅ **原生动画层 + Story 模式** | 订阅制约 **$2,300/年**（2027，仅租用） | 控制 rig + 角色定义 + 层的产品化范式 | 价格高、绑定 Autodesk、无"风格/体型参数"；我们做**平价 + 跨 DCC** |
| **Rokoko Studio (+Vision AI)** | 硬件/视频动捕、重定向、清理滤波 | Maya/Blender/UE/Unity/MotionBuilder/iClone/Houdini/C4D | ⚠️ 仅清理层，非 DCC 动画层 | 免费 / $10 / $20 / $50 每月 | 实时流 + 免费插件矩阵的获客模型 | 它是"输入端"，我们是"中间层 + 输出端" |
| **Move.ai** | 多机位无标记视频动捕 | API + 主流 DCC 导出 | ❌ | 免费额度 + 按量（Plus ≈ $16.67/月，年付） | 按量计费 + API 化 | 不做动捕，专做**已有动作的规范化与再定向** |
| **Plask** | 单目视频动捕、全身+手 | Web，FBX/GLB/BVH 导出 | ❌ | Free（15s/天）/ $18 / $50 每月 | 低门槛 Web 工作流 | 同上 |
| **DeepMotion Animate 3D** | 视频转 3D 动画 + 实时 SDK | Web/API/FBX-BVH-GLB | ❌ | 免费仅非商用；付费**才有商用授权** | "免费额度只给非商用"的授权分层 | 我们的授权模型可比它更透明 |
| **Cascadeur** | 关键帧 + AI 物理（AutoPhysics）+ 一键重定向 | 独立软件，FBX 互通 | ⚠️ 部分（自身非线性编辑，非跨 DCC 层） | Free（禁商用）/ Indie（营收 <$10 万）/ Pro / Teams / 教育 | **物理修正 + AutoPosing** 是真实差异化功能 | 与我们互补：我们可对接其物理清理结果 |
| **RADiCAL** | 视频动捕，Core（离线）+ Live（实时流） | Blender/Maya/Unity/UE5 插件 | ❌ | Starter 免费 / Professional ≈ $96/年（二手价，[未核实]） | **Live 实时流进 DCC** 的体验 | 实时流 + 统一格式 = 我们的天然入口 |
| **Meshcapade（→Epic）** | SMPL 系 avatar 生成 + 动作 API | Web/API | ❌ | 免费额度 / ~€25+ 起（[未核实]） | 参数化体型（betas）产品化 | **它被 Epic 收编后，中立第三方位置空出来了** |
| **NVIDIA SOMA / SOMA-X** | 统一参数化人体模型，支持 SMPL/SMPL-X/MHR/ANNY 后端 | Python 库 | ❌ | **Apache 2.0，免费商用** | 统一拓扑 + 多后端映射 = 我们的"统一格式"直接参照 | **它只解决"模型统一"，不解决"DCC 动画层"** |
| **NVIDIA SOMA-Retargeter** | BVH → 人形机器人关节（GPU IK） | Python/机器人栈 | ❌ | 代码 Apache-2.0；**内置动作数据为 Sample Data Evaluation License** | GPU 批量 IK + 足部稳定 + DoF 限位 | 目标是机器人不是 DCC；但**"数据与代码许可分离"的写法值得抄** |
| **社区 BVH Retargeter（GitHub 若干）** | 骨骼映射 + 重定向脚本 | Blender/Maya 脚本级 | ❌ | 多为 MIT/未声明 **[未核实]** | 骨骼映射表的众包维护 | 稳定性、UI、跨 DCC 一致性都不足 → 我们的机会 |
| **Mixamo 自带 retarget** | 上传角色自动绑骨 + 套动作 | Web | ❌（烘焙输出） | 免费 | 零门槛"上传即用" | 被中国区账号政策排除，**国内合规替代是刚需** |
| **UE5 IK Rig / IK Retargeter** | 资产化重定向、链设置、支持运行时 | UE 内 | ✅ 资产级（非时间轴层） | 随 UE 授权 | IK Rig 的"链 + 重定向姿势"抽象 | 只在 UE 内；跨 Maya/Max/Blender 做不到 |
| **Unity Humanoid** | Avatar 骨骼映射 + Muscle 空间 | Unity 内 | ⚠️ Clip 级 | 随 Unity 授权 | Muscle 归一化空间 | 只在 Unity 内；且对非人形/道具无效 |

---

## 4. 差异化分析：已被解决 vs. 仍是空白

**已被解决（不要重复造）**

| 问题 | 谁解决了 |
|---|---|
| 单人/多人视频 → 3D 动作 | Move.ai、Plask、DeepMotion、RADiCAL、Rokoko Vision |
| 单引擎内骨骼重定向 | UE5 IK Retargeter、Unity Humanoid、MotionBuilder HumanIK |
| 统一人体参数化模型（拓扑/骨架） | SOMA/SOMA-X（Apache 2.0，免费商用） |
| 参数化体型（shape betas） | SMPL 系、SOMA-shape、Meshcapade |
| 动捕清理/物理修正 | Cascadeur AutoPhysics、Rokoko 清理滤波 |
| 单一软件内的动画层 | MotionBuilder（Story + Animation Layers） |

**仍是空白（我们的机会窗口）**

1. **跨 DCC 的统一动作中间格式**：现有工具都是"导出 FBX 到下一个软件"，没有任何一家定义不含引擎/不含模型许可包袱的**中立动作容器**（glTF 动画 + USD Skel + OTIO 时间轴三者组合是技术上可行、商业上无人做的组合）。
2. **跨 DCC 的非破坏性动画层**：MotionBuilder 的层只在自家；UE/Unity 不出引擎；Rokoko/Plask 都是烘焙输出。**"在 Maya 加一层、在 Max 加一层、在 Blender 读同一层"目前没有产品**。
3. **风格参数化（style transfer）**：100STYLE 证明了风格可分离，但**没有商业工具把"风格"变成可调参数**。
4. **体型/比例自适应重定向**：UE5 有 retarget pose 手工对齐，HumanIK 有 scale compensation，但**"输入目标体型参数 → 自动求重定向解"没有产品化**（UE5 仍要美术手调）。
5. **中立性**：Meshcapade→Epic 之后，"不站队引擎的人体动作中间层"这个位置空出来了。
6. **中国市场合规替代**：Mixamo 对中国区账号不可用、Adobe 条款可单方变更 → **"东南亚/中国可用的动作资产与重定向链路"是被政策制造出来的需求**。

**风险提示**：第 2、3 项若用 SMPL 系的 pose 参数空间做内部表示，会把"非商用"传染进整个数据链。**内部表示必须自研或采用 Apache 2.0 的 SOMA 参数化，绝不使用 SMPL 的 betas/pose 定义**。

---

## 5. 合规建议清单

**A. 绝对不能打包进产品的资产**

| 严禁打包 | 原因 |
|---|---|
| SMPL / SMPL-X / STAR 的 `.npz/.pkl/.blend` 权重与网格 | 再分发禁令 + 专利 |
| GHUM/GHUML 权重 | 无商用许可文本 |
| AMASS / HumanML3D 数据 / BABEL 标签 | 非商用 + 禁止再分发 |
| SMPL 骨架的"逐顶点/逐骨骼映射表" | 可能被视为衍生作品 **[需法务确认]** |
| Mixamo 角色/动画的**独立资产包** | 禁止独立再分发 |
| UE Mannequin / Paragon / Unity 示例资产的抽出包 | 只能在对应引擎项目内使用 |
| Unity Asset Store 购买的第三方插件源码 | Asset Store EULA 禁止再分发 |

**B. 应让用户自备（"BYO" 模式，法律上最干净）**

- 用户自己的 SMPL/SMPL-X 商业授权文件与模型文件（我们只提供**路径选择器**，不提供文件）。
- 用户自己的 Maya / 3ds Max / Blender / UE / Unity 授权。
- 用户自己的 FBX SDK 安装（若用户需要 C++ 端 FBX 支持）。
- 用户自己的动捕原始数据；我们只做格式解析与重定向。

**C. 数据来源与再分发策略**

1. **内部研发**可用 MPI 学术许可（非商用研究），但必须**物理隔离**：独立仓库、独立机器、禁止进入商业构建产物。
2. **可打包示例资产**只用：CMU MoCap（free for all uses）、100STYLE（CC BY 4.0，署名）、AIST++（CC BY 4.0，**配乐另清权**）。
3. **自产数据**：优先与动捕棚签"可转授/可商用"条款，保留授权链文件（这是唯一能形成资产壁垒的路径）。
4. **再分发边界**：我们分发的永远是"动作曲线 + 骨架映射描述"，不含任何第三方网格/权重。
5. **出口中国区**：所有 AI 动捕云端处理需评估《生成式人工智能服务管理暂行办法》与数据出境要求 **[需法务确认]**。

**D. 审计建议**

- 建立 **SBOM（软件物料清单）+ 资产许可台账**，每个资产记录：来源 URL、许可版本、快照日期、是否可商用、到期/终止条件。
- **许可页快照归档**（PDF + 时间戳），因为 Adobe、Epic、Unity 均可单方修改条款。
- CI 中加入"许可白名单"扫描：禁止 `smplx`、`amass`、`humanml3d` 等包进入 release 依赖树。
- 每年一次许可复核；Epic/Meshcapade/MI 三方关系变化期间**每季度复核**。
- 对外发布前做一次"衍生作品判定"评审：任何"从 SMPL 数据算出来的统计量、映射表、先验"都要过审 **[需法务确认]**。

---

## 6. 结论：10 条可执行建议

1. **技术底座换 SOMA（Apache 2.0）而非 SMPL**——这是唯一能在商业版里合法使用参数化人体的路径，且 SOMA 自带 SMPL/SMPL-X 后端映射，兼容性不损失。
2. **立刻停止在产品代码中 import `smplx` / 引用 AMASS**；把现有 SMPL 相关实验迁入 `research-only` 隔离仓库，并加 CI 拦截。
3. **商业授权走 Max Planck Innovation 而非 Meshcapade**（收购后 MI 已直接接管 SMPL 许可），把 `smpl@max-planck-innovation.de` 写进正式询价流程。
4. **Blender 侧只做 GPL-3.0-or-later 开源的"桥"**，商业价值放在服务端重定向引擎、企业部署与动作库订阅；不要在 Blender 插件里放闭源算法。
5. **Blender 端禁止链接 FBX SDK**，统一用 glTF 2.0 动画 + USD Skel 作为跨 DCC 交换格式，OTIO 承载时间轴/镜头层。
6. **打"中立第三方"定位**：明确"不与引擎绑定、不持有模型版权、不锁定用户资产"，正面吃 Meshcapade→Epic 后的中立性空档。
7. **首个 MVP 功能锁定"跨 DCC 非破坏性动作层"**（Maya/Max/Blender 三端共享同一份动作层描述），这是竞品结构性缺失、也最难被平台方顺手做掉。
8. **示例动作库只用 CMU + 100STYLE (+AIST++ 仅动作、不含音乐)**，并随包附 NOTICE 与署名页；这能立刻让产品"开箱有内容"且合法。
9. **对 Mixamo 用户提供"迁移入口"而非"分发"**：引导用户在自己的 Adobe 账号下导出、我们再解析 FBX——规避中国区不可用与再分发风险。
10. **建立许可台账 + 季度复核机制**，重点关注三个变量：Epic 对 Meshcapade 资产的整合方式、MI 对 SMPL 许可条款的调整、Adobe 对 Mixamo 的存续决策。

---

## 7. 官方链接索引

**模型/数据**
- SMPL 许可：https://smpl.is.tue.mpg.de/modellicense.html
- SMPL-X 许可：https://smpl-x.is.tue.mpg.de/modellicense.html
- STAR 许可：https://star.is.tue.mpg.de/license.html
- GHUM/GHUML 仓库与权重申请：https://github.com/google-research/google-research/tree/master/ghum
- NVIDIA SOMA 模型卡（Apache 2.0）：https://nvlabs.github.io/SOMA-X/stable/model_card.html
- NVIDIA SOMA-Retargeter（代码/数据双许可）：https://github.com/NVIDIA/soma-retargeter
- AMASS 许可：https://amass.is.tue.mpg.de/license.html
- BABEL：https://is.mpg.de/ps/code/babel-bodies-action-and-behavior-with-english-labels
- HumanML3D（代码 MIT）：https://github.com/EricGuo5513/HumanML3D
- 100STYLE：https://zenodo.org/records/8127870 ｜重定向版说明：https://github.com/orangeduck/100style-retarget
- AIST++：https://google.github.io/aistplusplus_dataset/
- CMU MoCap（free for all uses）：http://mocap.cs.cmu.edu/
- Mixamo FAQ：https://helpx.adobe.com/creative-cloud/faq/mixamo-faq.html
- KIT Motion-Language：https://motion-annotation.humanoids.kit.edu/dataset/

**工具/SDK/平台**
- FBX SDK：https://aps.autodesk.com/developer/overview/fbx-sdk
- Maya Publisher Guidelines（ADN Marketplace）：https://aps.autodesk.com/marketplace/publisher-center/maya-publisher-guidelines
- Autodesk App Store Publisher FAQ（佣金条款）：https://damassets.autodesk.net/content/dam/autodesk/www/adn/pdf/frequently-asked-questions.pdf
- Blender 扩展许可要求（GPL-3.0-or-later）：https://docs.blender.org/manual/en/4.5/advanced/extensions/licenses.html
- Blender 许可总览：https://www.blender.org/about/license/
- UE EULA：https://www.unrealengine.com/eula ｜Fab 88/12：https://dev.epicgames.com/documentation/fab/fab-documentation
- Unity Asset Store 条款：https://unity.com/legal/as-terms-legacy
- OpenUSD（Apache 2.0）：https://github.com/PixarAnimationStudios/OpenUSD
- OpenTimelineIO（Apache 2.0）：https://github.com/AcademySoftwareFoundation/OpenTimelineIO

**生态事件**
- Meshcapade 被 Epic 收购 + MI 接管 SMPL 许可（2026-02-18）：https://max-planck-innovation.com/max-planck-innovation/news/press-releases/press-release/max-planck-spin-off-draws-epic-games-to-tubingen.html
- Meshcapade × SMPL 商用说明：https://meshcapade.com/smpl/

**竞品**
- MotionBuilder 2027 定价报道：https://www.cgchannel.com/2026/03/autodesk-releases-motionbuilder-2027/
- HumanIK 文档：https://help.autodesk.com/cloudhelp/2024/ENU/Maya-CharacterAnimation/files/GUID-EDBDA3DB-4715-40EF-9ADF-412F78BFF98E.htm
- Rokoko 定价：https://www.rokoko.com/pricing
- Move.ai 定价：https://makeyourmove.ai/pricing
- Plask 定价：https://plask.ai/en-US/pricing
- Cascadeur 方案与商用限制：https://cascadeur.com/plans
- DeepMotion 定价：https://www.deepmotion.com/pricing-animate3d
- RADiCAL（插件与实时流）：https://www.cgchannel.com/2024/08/radical-now-supports-realtime-finger-tracking/
- UE5 IK Rig / Retargeter：https://dev.epicgames.com/documentation/unreal-engine/unreal-engine-ik-rig
- Unity Humanoid Avatar：https://docs.unity3d.com/6000.0/Documentation/Manual/AvatarCreationandSetup.html

---

## 8. 待法务确认清单（按优先级）

| # | 问题 | 影响面 |
|---|---|---|
| 1 | 用 SMPL 骨架做内部表示、但**不打包任何权重**，是否构成"以任何形式向第三方提供"？ | 产品架构根本 |
| 2 | 从 AMASS/SMPL 统计出的"先验/映射表"是否属于衍生作品？ | 算法可复用性 |
| 3 | GHUM 权重的实际可用范围（Google Form 中的条款文本） | 备选模型 |
| 4 | KIT Motion-Language 的确切许可文本 | 示例数据 |
| 5 | AIST++ 随附音乐的商用清权路径 | 舞蹈动作示例 |
| 6 | 3ds Max MAXScript 是否构成衍生作品 | 3ds Max 插件形态 |
| 7 | Autodesk App Store 当前佣金是否仍为 0% | 渠道成本 |
| 8 | 生成式动捕功能在国内的合规备案要求 | 中国区上线 |
