# Motion Bridge 项目说明书

## 1. 项目目标与交付范围

**Motion Bridge 将 MetaHuman 作为双足类人动作的统一中转骨架。** 将 FBX、GLB/glTF、BVH 中的动画读入，自动匹配到 MetaHuman CST，为每个 take 保存标准动作 NPZ、风格分析、接触与来源信息。用户可以从动作库选择片段，按目标帧段和身体部位进行合并、替换或混合，调整风格，再按目标角色的骨长、骨轴和绑定输出 FBX。

已确认两项交付决策：

- **标准骨架为 1.70 m**。以男性 170 `D:/cursor_work/transform_animation/metahuman/base_body/metahuman_base_joints.fbx` 为源，从其原生参考姿态和骨轴推导严格 T-pose，再等比缩放。蒙皮输出使用厘米制绑定工作件，以 Skin Cluster 的绑定矩阵校正冲突的 `FbxPose` 记录。 [男性 170 绑定复核](<30-Motion Bridge实施与动画库校验记录.md#男性-170-绑定复核>)
- **首版先交付编辑闭环**。覆盖三格式摄取、可审查的自动骨架映射、NPZ 与风格分析入库、跨骨架 Retarget、帧段与部位编辑、摆臂和前倾权重。骨架排序模型、学习式风格迁移和接触精修进入下一阶段。

首版面向技术美术、动画师和批处理使用者，交付 Windows 本地 Python CLI。输入为能够取得骨骼动画、并可建立人体语义映射的双足类人资产，输出为标准 UMF、目标骨架 FBX 或保留目标蒙皮的 FBX。控制器层、VMD、GLB 导出及非人形拓扑属于后续适配。核心运行环境采用已验证的 **Python 3.10.20、FBX SDK 2020.3.9、NumPy**，GLB/glTF 解码使用 `pygltflib`。 [现有 SDK 管线](22-纯FBXSDK管线总览.md) · [Khronos glTF 2.0 规范](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)

## 2. 全流程与资产契约

```text
FBX / GLB / BVH
    ↓ 格式解码、骨架选择、take 与时基识别
源骨架 + 源动作 + 可审查的 CharacterProfile
    ↓ 语义映射、参考姿态和轴向转换
MetaHuman 标准 UMF → 风格分析与接触记录 → 动作库
    ↓ 裁剪 / 新增 take / 追加 / 替换 / 混合 / 风格权重
带编辑配方的派生动作
    ↓ 目标 Profile、骨长与末端求解
目标 FBX → SDK 回读 → 质量报告
```

| 资产 | 内容与生命周期 |
|---|---|
| **MetaHuman 标准包** | 由现有严格 T-pose FBX 和全量 A/T 记录生成。交付 `canonical_tpose.fbx`、`cst.json`、`profile.json`、单帧参考 UMF 与验收报告。固定右手系、Y-up、+Z 前、X 指向角色左侧、米、脚底 `Y=0`。身高以标准 `HeadEnd` 到地面的距离计算。CST 固定索引沿用 `core 30 / std 60 / full 63`，1185 骨的全量映射作为角色绑定记录。 |
| **CharacterProfile** | 保存骨架指纹、实际节点 ID/路径、绑定与参考姿态、语义映射、局部轴转换、中间骨分配、角色尺寸和手工覆盖。保存候选、匹配原因及待确认槽位。已确认映射可复用于同一骨架的新动画。 |
| **每 take 的 UMF** | `manifest.json` 保存来源、骨架和版本、时间与接触事件。`data.npz` 保存标准骨架的局部旋转、必要局部平移、根位置与朝向、时间戳、关节有效位及逐帧特征。`style.json` 保存片段和分部位的指标、置信度、缺失原因、分析器版本。原始文件指纹、源 take 与源 Profile 可追溯。 |
| **编辑任务与输出** | `job.json` 记录源和目标 take、源和目标帧段、部位、混合权重、风格参数与根运动策略。派生 UMF 保存父版本及编辑参数。输出目标 FBX 副本与 `quality.json`，记录实际写入范围、时长、误差、通道覆盖和接触质量。 |

沿用现有双视图思路，明确三个数据角色。**源 `native` 记录原始比例与复现所需信息，MetaHuman `reference` 是统一分析与编辑空间，目标原生姿态是 FBX 求值和写回的输入。** 编辑生成有父版本的派生动作。四元数使用 `xyzw`，局部旋转统一为相对 rest 的增量，根变换单独存储，FK 时只应用一次。求解使用双精度，NPZ 动作数组可存 `float32`，时间戳用 `float64`。以增量扩展方式发布 UMF `1.2.0`，兼容读入现有 `1.1.0`。旧资产缺少源起点、平移或有效位时标注未知或推定来源，重新摄取后补齐。 [双视图决策](11-决策记录.md) · [MetaHuman A/T 记录](19-CST模块化骨架与MetaHuman全量记录.md) · [UMF Schema](schema/umf.schema.json)

## 3. 功能模块与实现规则

| 模块 | 实现规则 |
|---|---|
| **多格式读取** | FBX 用 SDK 求值，保留 animation stack/layer、实际父节点、场景单位和旋转参数。BVH 复用现有解析器，按文件 `CHANNELS` 与 `Frame Time` 解码，补齐非根平移，单位和朝向由 Profile 或显式参数确定。GLB/glTF 读取节点、skin、逆绑定矩阵和通道 accessor，支持稀疏数据及 `STEP`、`LINEAR`、`CUBICSPLINE`。GLB 以秒为权威时间，采样默认 30 fps 并保留真实结束时间。多角色资产要求选定骨架。参考帧通过元数据或显式参数标记。 |
| **本地自动骨架映射** | 按「已确认 Profile/人工覆盖 → VRM 显式语义 → 名称候选 + 几何拓扑」取证。先确定髋、头、左右四肢锚点，再沿父子图匹配链，区分变形骨、控制骨和辅助骨。校验左右、唯一性、祖先关系和必要链覆盖。缺少可选槽位时保留有效位，关键链不明确时输出候选和诊断，等待人工确认。下一阶段用确认过的 Profile 训练 CPU 候选排序模型，仍由几何和拓扑约束决定最终映射。 |
| **Retarget 与体型适配** | 源动作经 Profile 转到 MetaHuman CST，再通过目标 Profile 生成目标局部姿态。复用 FK 与 aim，补齐骨轴校准、根轨迹比例、脊柱链重采样和可选末端 IK。转换在米制统一空间进行，写回时转回目标实际单位和父空间。已有蒙皮目标以原场景副本写曲线，保留 bind、pivot、旋转顺序、蒙皮链接及未选 take。 |
| **帧段与部位编辑** | 以 take 内从 `0` 开始的半开区间 `[start,end)` 表示帧段。按各自时基解释源帧和目标帧。默认保源时长，显式 `fit` 才变速。`new_take` 增加独立动作，`append` 接在底片末尾并支持过渡，`replace` 和 `blend` 只作用于目标区间和掩码。`left_arm` 包含左锁骨、上臂、前臂和手腕，手指单独选入。`upper_body` 默认排除根和骨盆。目标区间内按局部四元数混合，未选槽以目标底片为基准。 |
| **风格分析与权重** | 复用现有逐帧角速度、根速度、足部接触与片段统计。首版在标准体型上测左/右摆臂和躯干前倾，按部位、帧段与比例控制。风格作用于手腕轨迹或躯干角度等运动目标，再按目标体型求解。权重 `0` 与同配置基线一致。源分析、编辑权重、输出实测三者分别保存。下一阶段加入步幅、足部接触窗口、横向脚锁、跳跃根轨迹保护和模型迁移。 |

局部替换以**目标局部通道**作为保留标准。改动父骨后，未选子骨的世界位置会继承父系变化。上身替换默认沿用目标根轨迹，新 take 默认转移源根轨迹，片尾追加默认在拼接处对齐根位置和朝向后续接。`blend` 使用 `0–1` 权重，`replace` 在过渡区之外使用全权重，过渡区留在指定目标范围内。

## 4. 对外接口与本地模型

复用 `python -m fbxpipe.cli` 作为统一入口。已有 `cst-info`、`profile`、`retarget`、`retarget-mesh`、`inspect` 和 `preview` 保持兼容。

| 新入口 | 输入 → 输出 |
|---|---|
| `build-standard` | 固定版本的 MetaHuman T-pose、全量骨架记录、参考姿态配置 → 标准骨架包。 |
| `ingest` | FBX、GLB/glTF、BVH，含可选骨架、take、人工映射和参考帧设置 → 每 take 的 UMF、Profile、风格与摄取报告。默认导入选定骨架的全部 take。 |
| `analyze` | UMF 和分析器版本 → 可重算的风格与接触报告。 |
| `apply` | `job.json`，含标准动作、目标 FBX/Profile、编辑与导出选项 → 派生 UMF、FBX 和质量报告。 |
| `batch` | 多个独立 `ingest` 或 `apply` 任务 → 各任务产物与汇总。单任务校验通过后发布产物，失败报告标出文件、take、帧段或骨骼。 |

**本地分析模型与迁移模型分开接入。** 分析先用 NumPy 计算可解释特征，再以 100STYLE 和授权自采片段标定轻量 CPU 模型。风格迁移优先验证 **STyMo**，在独立 Python 环境使用配对的中性和风格 BVH 训练一个摆臂预设。模型输出经 UMF 适配、部位掩码和接触约束后进入目标求解。**Kinematic Frequency Motion** 作为细粒度研究对照，另做 HumanML-263 输入和输出位置到旋转的适配。**SATA** 作为复杂拓扑动作重建对照。模型接入须分别固定代码、权重、训练数据的版本与来源，生产输出以本地回归为准。 [100STYLE](https://zenodo.org/records/8127870) · [STyMo](https://github.com/facebookresearch/STyMo) · [Kinematic Frequency Motion](https://github.com/dongran/kinematic-frequency-motion) · [SATA](https://github.com/zzysteve/SATA)

FlowHMR、FlowHMR-Windows 和 RGB MoCap 首先通过导出的 FBX/BVH 接入，覆盖 A/T 参考帧、多个 take 和接触标注。FlowHMR 原生 NPZ 后续通过版本化适配器读取。MMR 用作片段编辑工作流参考，控制器与 NLA 集成进入 DCC 适配阶段。 [FlowHMR](https://github.com/flowhmr/flowhmr) · [FlowHMR-Windows](https://github.com/xiaoerofficial021-collab/FlowHMR-Windows/blob/main/docs/retarget-export.md) · [RGB MoCap](https://github.com/toyxyz/toyxyz_RGBMocap) · [MikuMikuRig](https://github.com/LaoBro/Miku_Miku_Rig)
