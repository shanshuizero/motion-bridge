# 02 · 统一表示层：UMF 动作格式 + CST 骨架模板 + 映射档案

> **版本说明**：本文件描述 **UMF 1.1**（对外别名 **`MotionAsset v1`**）与 **CST-1.0**（对外别名 **`Humanoid v1`**）。1.1 相对 1.0 的增补（双视图、motion_root、Profile/有效位、xyzw、有理数帧率、目录结构）见 §2.10；变更理由见 [10 文档](10-方案评审与吸收.md)。

> 对应文件：`schema/umf.schema.json`、`schema/canonical-skeleton.template.json`、`schema/dcc-mapping-profile.schema.json`
> 本文回答三个问题：**用什么记录动作？用什么骨架做统一口径？用什么描述"统一骨架 ↔ 某个绑定"的对应关系？**

---

## 2.1 设计原则（先定原则，再定字段）

| # | 原则 | 具体做法 | 反面案例（要避免的） |
|---|---|---|---|
| P1 | **语义优先于命名** | 关节以 `semantic` 枚举寻址（`upper_arm` + `side=left`），原始名字只存 `source_name` | 用 `LeftArm`/`L_UpperArm`/`Bip01 L UpperArm` 直接当主键，跨绑定即失效 |
| P2 | **旋转是权威通道** | 只把 `local_rotation` 当权威数据；世界位置、速度、接触、特征全部可重算 | 同时存"每关节世界位置 + 每关节旋转"，精度冲突时不知道听谁的 |
| P3 | **一个世界约定** | 入库前统一为：右手系、Y-up、+Z 朝前（**X 正向指向角色左侧**）、米、四元数 `xyzw`；源约定记入 `provenance.source_world` | 库里同时存在 Z-up(Blender/Max) 和 Y-up(Maya) 数据 |
| P4 | **自描述 + 可外置** | `umf.json`(manifest) + `data.npz`(数组) + `preview.fbx`(展示) + `qc.json`(质检) | 一个 4GB 的二进制包，外部工具无法解析 |
| P5 | **三级可重算** | L0 原始 → L1 规范 → L2 特征，每级带 hash，任何一级可重放生成下一级 | 训练用一套格式、DCC 用另一套格式，改一处要全链路重跑 |
| P6 | **无损 + 有损分级** | L1 允许有损（丢源骨架），但 L0 永久保留；有损项写入 `provenance` | 转换时直接丢掉原始数据，出错无法回溯 |
| P7 | **绑定无关** | UMF 只描述运动学，不含控制器名；控制器映射外置为 profile | 把 Maya 控制器名写进动作文件 |
| P8 | **可复现** | 记录 `source_hash + mapping_profile_id + solver params + pipeline_version`，同输入必得同输出 | 只存结果，不知道当初用什么参数解出来的 |
| P9 | **向后兼容** | 未知扩展统一放 `x_extensions`，解析器必须忽略未知字段 | 新增字段直接破坏旧解析器 |
| P10 | **流式友好** | 通道按需加载（NPZ 支持按 key 读、Parquet 支持列裁剪），10 分钟动作可只读首尾 | 全量反序列化才能取一帧 |

---

## 2.2 三层数据模型

```text
┌──────────────────────────────────────────────────────────────────────┐
│ L0  RAW（源层，不可变，永久存档）                                     │
│  原始骨架树 + 原始动画曲线 + 原始坐标约定 + 源文件 hash                │
│  保留原因：任何转换 bug 可回放；许可审计需要原始证据                    │
└───────────────────────────┬──────────────────────────────────────────┘
                            │ Ingest / Normalize（解析器 + 映射档案）
┌───────────────────────────▼──────────────────────────────────────────┐
│ L1  CANONICAL（规范层，UMF 1.0，本项目对外唯一口径）                   │
│  CST 骨架(Core 22 / Std 52 / Full 55 骨) + 局部旋转 + root 轨迹 + 接触 + 事件   │
│  + 风格参数 + 体型参数 + 质检 + 溯源                                 │
└───────────────────────────┬──────────────────────────────────────────┘
                            │ Feature builder（确定性）
┌───────────────────────────▼──────────────────────────────────────────┐
│ L2  FEATURES（特征层，面向训练/检索/聚类）                             │
│  定长张量：root-relative 位置 + 6D 旋转 + 速度 + 接触；可对齐到 20/30fps│
└──────────────────────────────────────────────────────────────────────┘
```

**关键决策：为什么 L1 用"局部旋转"而不是"关节位置"？**

- 位置表示会**隐式携带体型**（同一个动作换个体型，位置全变），无法跨体型复用，正是本需求第 2 点最忌讳的。
- 旋转表示是**体型无关**的：同一个"抬腿 60°"在 1.6m 与 1.9m 的角色上是同一份数据，体型差异由目标骨架的长度自然体现，或在 retarget 阶段用 IK 校正。
- 代价：位置类指标（脚是否打滑、末端是否到位）不能直接从旋转读出，因此 L1 提供**可重算缓存** `motion.channels.global_translation`，并强制记录 `morphology.bone_lengths`——有骨头长度 + 旋转即可无损重算全部世界位置。

---

## 2.3 UMF 1.0 字段语义（按重要性排序）

### 2.3.1 权威通道（三个）

| 通道 | 形状 | 空间 | 语义 |
|---|---|---|---|
| `root_translation` | `[T,3]` | world | 根（Hips）世界位置，米。含水平位移与竖直起伏 |
| `root_rotation` | `[T,4]` | world | 根朝向，`xyzw`。决定角色面朝方向 |
| `local_rotation` | `[T,J,4]` | parent | 每关节相对父关节的**实际局部旋转**，`xyzw`。**这是唯一权威的姿势数据**；不再隐含"额外乘一次参考姿态"（需要参考姿态增量时另设字段并声明组合顺序） |

派生量（可重算，缓存可选）：`global_translation[T,J,3]`、`joint_velocity`、`contact_probability`、`bone_direction`。

### 2.3.2 root motion 的三种模式

| 模式 | 含义 | 适用 |
|---|---|---|
| `world` | 根带真实世界位移（走 5 米就走 5 米） | 游戏 root motion、仿真、生物力学 |
| `in_place` | 根水平位移归零，只保留竖直起伏与朝向 | 动画层叠加、循环位移、跑步机式预览 |
| `world_virtual` | 世界位移存在但不可信（单目视频估计） | GVHMR/WHAM 类结果，需要置信度与"仅用于预览"标记 |

> 同一份动作可以同时导出两种模式：`world` 存权威值，`in_place` 由减去累计位移得到，不进文件，作为视图。

### 2.3.3 接触与事件

- `contacts.probability[joint][T]`：0~1 连续概率（模型/启发式输出）。
- `contacts.binary[joint][T]`：阈值化标签，供训练与脚锁使用。
- `contacts.windows[]`：`{joint, start, end, type, position_world}`，**这是 retarget 阶段脚锁（foot locking）真正的约束来源**；窗口内目标世界位置固定，窗口外自由。
- `events[]`：`foot_strike / toe_off / jump_land / turn / clip_marker`，用于节奏对齐、风格峰值、剪辑点。

### 2.3.4 风格与体型（第 5 点的核心）

- `style.params`：可解释参数（见 05 文档 SPS-12），归一化取值，用户可以"读出来"再"调回去"。
- `style.latent`：32 维残差隐变量，用于保留参数表达不了的细节；**没有 latent 也能工作**（降级为纯参数）。
- `style.per_joint_weights`：哪些关节受风格影响（例如只改上半身）。
- `morphology.bone_lengths` + `ratios` + `shape_model`：来源体型；`applied_adaptation` 记录本次 retarget 实际施加的适配权重，保证可复现。

### 2.3.5 溯源与质检

- `provenance.derived_from[]` 构成 DAG：`原始 FBX → 统一化 → retarget → 风格化`，每一步都有 id 和参数。
- `qc` 是**准入门槛**而非装饰：`foot_slide_ratio`、`ground_penetration_mm`、`joint_limit_violations`、`jerk_rms` 超阈值直接拒绝入库/拒绝导出。

---

## 2.4 容器与目录约定（v1.1）

```text
motion_asset/<asset_id>/
├─ manifest.json                 # 资产清单：ID、版本、双视图、通道 shape、接触/事件、风格/体型、溯源、QC
├─ source/                       # L0 原始层（不可变，内容寻址库可只存引用）
│  ├─ original.fbx               #   或 original.bvh / .npz / .c3d …
│  ├─ skeleton.json              #   源骨架（命名、父子、局部轴、rest）
│  └─ evaluated_motion.npz       #   DCC/解析器求值后的原始采样（不是文件里的曲线字面值）
├─ canonical/                    # L1 规范层
│  ├─ skeleton_native.json       #   源比例实例（CST 拓扑 + 源骨长/局部轴）
│  ├─ motion_native.npz          #   **权威** payload
│  ├─ motion_reference.npz       #   参考人体视图（派生 + 缓存，可重算，非权威）
│  └─ view_meta.json             #   两视图配方、残差、derived_from
├─ annotations/
│  ├─ contacts.json
│  ├─ events.json
│  └─ style.json
├─ preview/
│  ├─ reference.fbx              # 同源展示文件（携带同一 asset_id / skeleton_version / recipe_id）
│  └─ thumbnail.png
└─ processing/
   ├─ mapping.json               # 语义映射与人工校准记录
   ├─ recipe.json                # 处理配方（解析器/校准/求解器参数/版本）
   └─ quality.json               # 质检与不可达约束报告
```

要点：① 原始文件可放**内容寻址资产库**（`sha256` 引用），目录内只留指针，避免重复存储；② `local_translation`、`valid_mask` 与 `local_rotation` 同属权威 payload；③ `preview.fbx` 必须由规范数据生成并做往返误差检查，不能反过来当母格式；④ 双视图对应关系与残差写入 `view_meta.json`。

| 用途 | 格式 | 理由 |
|---|---|---|
| 权威交换 | `umf.json + data.npz` | JSON 可读可 diff、可手改；NPZ 零依赖、随机访问 |
| 大规模数据湖 | Parquet（长表：clip_id, frame, joint, qx..qw） | 列裁剪、谓词下推、便宜 |
| 高性能 C++ 内核 | FlatBuffers（可选 v1.1） | 零拷贝、跨语言、无解析开销 |
| DCC 预览 | FBX ASCII/Binary | 所有 DCC 原生支持 |
| Web/引擎预览 | GLB | 生态最广 |
| 未来互操作 | USD Skel + SkelAnimation | 影视/引擎通用场景描述 |

---

## 2.5 CST 统一骨架模板

### 2.5.1 三级关节集

| 级别 | 骨骼 / 节点 | 内容 | 用途 |
|---|---|---|---|
| `core` | 22 骨 / 30 节点（含 `motion_root` + 7 个标记点） | 髋、脊柱×3、颈、头（+HeadEnd 标记）、锁骨/上臂/前臂/手（+HandEnd 标记）×2、大腿/小腿/脚/**脚掌(Ball 骨骼)**/趾（+Toe、Heel 标记）×2 | 覆盖 SMPL / Mixamo / Biped / VRM / UE5 的共同子集，满足 95% 的动画与训练需求 |
| `std` | 52 骨 / 60 节点 | core + 30 手指（每手 拇指×3 + 食指/中指/无名指/小指×3） | 手部动作、精细动画（**可选**） |
| `full` | 55 骨 / 63 节点 | std + 眼×2 + 颌 | 面部可选，v1 不强制 |

### 2.5.2 语义枚举（唯一主键）

```text
hips, spine_lower, spine_mid, spine_upper, neck, head, head_end,
clavicle, upper_arm, lower_arm, hand, hand_end,
finger_thumb_1..3, finger_index_1..3, finger_middle_1..3, finger_ring_1..3, finger_pinky_1..3,
upper_leg, lower_leg, foot, toe_base, toe_end, eye, jaw
```

每条记录同时带 `side ∈ {left, right, center}`。**检索键 = `(semantic, side)`**，例如 `("upper_arm","left")`。这比任何命名规则都稳定：Mixamo 叫 `LeftArm`、UE5 叫 `upperarm_l`、Biped 叫 `Bip01 L UpperArm`、Rigify 叫 `upper_arm.L`、SMPL-X 叫 `left_shoulder`——它们在语义层是同一个键。

### 2.5.3 与主流骨架的典型对应（**实际绑定需按 profile 标定**）

| CST `(semantic, side)` | SMPL-X | Mixamo | VRM 0.x | UE5 Mannequin | Unity Humanoid | 3ds Max Biped | Blender Rigify |
|---|---|---|---|---|---|---|---|
| `hips` | `pelvis` | `Hips` | `hips` | `pelvis` | `Hips` | `Bip01` | `spine` |
| `spine_lower` | `spine1` | `Spine` | `spine` | `spine_01` | `Spine` | `Bip01 Spine` | `spine.001` |
| `spine_mid` | `spine2` | `Spine1` | `chest` | `spine_02` | `Chest` | `Bip01 Spine1` | `spine.002` |
| `spine_upper` | `spine3` | `Spine2` | `upperChest` | `spine_03` | `UpperChest` | `Bip01 Spine2` | `spine.003` |
| `neck` | `neck` | `Neck` | `neck` | `neck_01` | `Neck` | `Bip01 Neck` | `spine.004` |
| `head` | `head` | `Head` | `head` | `head` | `Head` | `Bip01 Head` | `spine.005` |
| `clavicle,left` | `left_shoulder` | `LeftShoulder` | `leftShoulder` | `clavicle_l` | `LeftShoulder` | `Bip01 L Clavicle` | `shoulder.L` |
| `upper_arm,left` | `left_arm` | `LeftArm` | `leftUpperArm` | `upperarm_l` | `LeftUpperArm` | `Bip01 L UpperArm` | `upper_arm.L` |
| `lower_arm,left` | `left_forearm` | `LeftForeArm` | `leftLowerArm` | `lowerarm_l` | `LeftLowerArm` | `Bip01 L Forearm` | `forearm.L` |
| `hand,left` | `left_hand` | `LeftHand` | `leftHand` | `hand_l` | `LeftHand` | `Bip01 L Hand` | `hand.L` |
| `upper_leg,left` | `left_hip` | `LeftUpLeg` | `leftUpperLeg` | `thigh_l` | `LeftUpperLeg` | `Bip01 L Thigh` | `thigh.L` |
| `lower_leg,left` | `left_knee` | `LeftLeg` | `leftLowerLeg` | `calf_l` | `LeftLowerLeg` | `Bip01 L Calf` | `shin.L` |
| `foot,left` | `left_ankle` | `LeftFoot` | `leftFoot` | `foot_l` | `LeftFoot` | `Bip01 L Foot` | `foot.L` |
| `toe_base,left` | `left_foot` | `LeftToeBase` | `leftToes` | `ball_l` | `LeftToes` | `Bip01 L Toe0` | `toe.L` |

> 这张表的价值不在"精确"（各家版本会有差异），而在于：**它是自动映射的初始猜测**。profile 标定会修正差异并记录证据。

### 2.5.4 链与重采样

`chains.spine/arm_l/arm_r/leg_l/leg_r` 显式定义。当源链骨骼数与目标链不一致（如 Biped 3 节脊柱 vs VRM 4 节 vs 某些绑定 5 节）时，必须做**链重采样**：

1. 计算源链每个关节相对链根的累计旋转 `Q_k = q_1 ⊗ q_2 ⊗ … ⊗ q_k`；
2. 把链根到链末的"旋转弧参数"按目标链骨骼长度比例重参数化到 `t_i ∈ [0,1]`；
3. 目标关节 `i` 的世界朝向 = `slerp(Q_root, Q_tip, t_i)`，再转回局部；
4. 末节强制对齐链末世界朝向（误差补偿到最后一节）。

这一条决定了"Biped ↔ VRM ↔ Rigify"能不能对上，是工程里最容易翻车的地方（见 04 文档）。

### 2.5.5 体型通道

`morphology_channels` 定义了 8 个体型自由度（MPS-8）：`height / head_ratio / torso_ratio / leg_ratio / arm_ratio / shoulder_width / hip_width / foot_size`（另可加 `mass_proxy` 作为体量代理）。它们既是**从骨架量出来的量**（用于匹配源与目标体型），也是**用户可以调的权重**（用于第 5 点的"体型权重参考适配"）。

---

## 2.6 映射档案（Mapping Profile）——第 3 点的基础设施

一个 profile = 一份"统一骨架关节 ↔ 某 DCC 某绑定控制器"的完整对应 + 标定参数 + 动画层配置。**v1.1 起拆成两层**（见 [04 文档 §4.11](04-DCC集成与动画层.md)）：`SkeletonProfile`（角色语义、链、参考姿态、局部轴、骨长、体形）与 `RigProfile`（控制器、可写通道、IK/FK、空间、偏移、层策略），关系为 `1 SkeletonProfile ← N RigProfile`。要点：

| 字段组 | 作用 |
|---|---|
| `target_rig` | DCC 名、绑定名、根节点、命名空间、单位换算、骨骼轴约定、rest hash |
| `joint_map[]` | `cst_joint → {node, attribute, space, axis_map, rest_offset_q/t, scale, sign, role}` |
| `chain_resampling[]` | 源链/目标链不一致时的重采样规则 |
| `layer` | 层名模板、混合模式、默认权重、暴露给用户的风格滑杆槽位 |
| `dcc_specific` | Maya 的 animLayer、Max 的 Biped 前缀、Blender 的 Armature/NLA track、UE 的 IK Rig 路径 |
| `validation` | 期望关节数、rest 校验、容差、已知问题 |

**标定流程（这是产品体验的关键，必须做成向导）**

1. **自动猜测**：语义表（2.5.3）+ 命名正则 + 几何特征（层级深度、对称性、相对长度、T/A-pose 检测）→ 给出初始映射与置信度；
2. **人工确认**：只让用户看"低置信度 + 左右对称不匹配 + 链长度不一致"的条目，通常 5~15 个，而不是 54 个；
3. **标定（Calibration）**：记录 rest 偏移四元数、轴映射、单位比例；可选"驱动 T-pose 后与源比对"的自动标定；
4. **验证**：驱动一组测试姿势（T-pose / A-pose / 举手 / 抬腿），与预期世界方向比对，误差 >0.5° 报警；
5. **归档**：`profile_id + rest_pose_hash + 版本`，绑定改版自动失效并要求重标（而不是静默出错）。

---

## 2.7 各源格式的转换要点（"读得进来"的坑）

| 格式 | 权威内容 | 关键陷阱 | 处理 |
|---|---|---|---|
| **BVH** | 层级 + 通道 + 欧拉关键帧 | 单位/up 轴不写在文件里；欧拉序（ZXY 等）；root 同时含位移；脚接触需推断 | 用 `unit_scale` 配置 + 探测髋高；欧拉按文件声明序转四元数；接触由脚高/速度启发式生成 |
| **FBX** | 骨架 + 动画曲线 + PreRotation/PostRotation | `PreRotation`、`GeometricTransform`、`InheritType`、轴向与单位；Mixamo 为 A-pose | 统一先解算为局部四元数；把 Pre/Post 合并进 rest；显式处理继承类型 |
| **glTF/GLB** | 节点 TRS + 四元数 | 四元数为 `xyzw`（与 UMF 一致，无需换序）；Y-up 右手；骨骼常带非均匀缩放 | 非均匀缩放骨需先解算为关节位置再转 CST |
| **AMASS npz** | SMPL-X 参数（`trans, root_orient, pose_body(63), pose_hand(90), betas, gender`） | 需要 SMPL-X 前向模型才能得关节；轴距/单位随数据集版本 | 用官方 SMPL-X 模型前向 → 关节位置 + 局部旋转 → CST |
| **HumanML3D (263)** | 特征向量（root 4 + 位置 63 + 旋转 126 + 速度 66 + 接触 4） | 是**特征不是运动**，含 6D 旋转与 root-relative；反解有损 | 只作为 L2 特征来源，或经专门反解器还原为关节运动（精度受限） |
| **C3D / TRC** | 标记点轨迹 | 无骨架拓扑、无旋转；需解算 | 走 IK/骨架拟合，转成 CST 后标记为 `derived`，QC 必填 |
| **USD Skel** | `SkelAnimation` + 关节层级 | 需 USD 运行时；时间采样与插值模式 | 作为未来互操作路径，v1.1 支持 |
| **VMD** | MMD 骨骼（日文名）+ 曲线 | 命名体系完全不同；坐标系 | 走自定义 profile，不建议优先支持 |

---

## 2.8 验收标准（UMF v1.0 可以宣布"完成"的条件）

1. **往返无损**：`FBX → UMF → FBX`，在相同 CST 骨架下，关节世界朝向误差 `< 0.01°`，位置误差 `< 0.1mm`（浮点极限内）。
2. **跨骨架一致**：同一动作分别以 SMPL-X、Mixamo、UE5、Biped 表达并转成 UMF，两两之间关节角度误差 `< 0.5°`（不含手型）。
3. **体型无关**：把同一动作挂到 1.5m / 1.8m / 2.0m 三个骨架上，UMF 的 `local_rotation` 完全一致，`global_translation` 随体型正确变化。
4. **可复现**：同输入 + 同 profile + 同版本 → 输出逐字节一致（四元数符号规整 + 确定性求解器）。
5. **可降级**：删除 `global_translation` 缓存后，所有下游功能仍可从旋转 + 骨长重算。
6. **可演进**：新增字段不破坏旧解析器；`x_extensions` 之外的未知字段必须报错而不是静默忽略。

---

## 2.9 标准依据与关键取舍（对齐 `research/01-canonical-representation.md`）

| 议题 | 取舍 | 理由 |
|---|---|---|
| **人形语义命名基准** | CST 的 `semantic` 枚举对外 1:1 映射 **VRM 1.0 Humanoid**（55 骨 / 15 必需，唯一有正式 spec 的公开人形标准），内部仍用 CST 短名 | 有 spec 就能被第三方工具消费；自造命名无法互操作 |
| **求解层骨架** | 语义层（CST）与求解层分离；高密度求解骨架可选参考 **SOMA（77 关节，Apache-2.0）** | 语义稳定 ≠ 可蒙皮；15→342 关节的任何"按索引对齐"都会失败 |
| **旋转表示** | L1 存四元数（无损、精确）；L2 特征存 **6D rotation**（Zhou et al., CVPR 2019） | 网络训练/插值需要连续性；6D 是当前事实标准，但不可作为"权威存储"（需正交化，非最小表示） |
| **接触通道** | UMF 按 `Foot/Ball/Toe × L/R` 存概率与窗口；对外可聚合为 **heel/toe × L/R 四通道** 以兼容 100STYLE/HumanML3D 生态 | 脚锁需要"踝+脚掌"两点约束，两通道不够；四通道便于与文献对齐 |
| **root 与 pelvis** | UMF 的 `root_translation` = 根节点位移，`Hips` 是语义髋 | Biped/UE 天然 root 与 pelvis 分离；Mixamo/VRM 的 `Hips` 即根 → 由适配器合成/拆分，规则写进 profile |
| **rest 姿势** | 不强制统一 T/A-pose，只记录 `rest_pose` 类型，传递公式中抵消 rest | 强制统一会引入二次转换误差；A-pose（UE4/UE5）与 T-pose（Mixamo/VRM）必须能共存 |
| **时间基准** | 默认 30 fps（对齐 AMASS / HumanML3D），保留 `source_fps` 与重采样日志；高帧率动作**降采样而非丢帧** | 训练与评测生态以 30 fps 为主；原始帧率是溯源证据 |
| **坐标/单位** | 内部统一右手 / Y-up / 米（与 glTF、USD 默认一致）；Unity/UE 左手系在适配器层翻转 Z 并记录 | 只在边界做一次 basis 变换，避免误差累积 |
| **内部表示不用 SMPL pose 参数** | 只用"语义关节 + 局部旋转"；SMPL-X 仅作为**可选导入格式**与外部对照 | ①SMPL 系非商用许可会传染数据链；②pose 参数与体型耦合，违反"体型无关"原则；③无法表达任意 DCC 骨架 |
| **身份/形状参数** | 存 `morphology`，**不烘焙进动作通道** | 同一动作要能复用到任意体型（需求 5） |
| **交换格式分工** | USD Skel（管线中间层）→ glTF（运行时/预览）→ FBX（仅 DCC 出入） | 各有不可替代生态位；不要把 FBX 当唯一真相 |

---

## 2.10 v1.1 增补（吸收外部方案，见 [10 文档](10-方案评审与吸收.md)）

### 2.10.1 双视图：`native` 与 `reference`

| 视图 | 骨架 | 体型 | 用途 | 权威性 |
|---|---|---|---|---|
| **`native`** | CST 拓扑 + **源角色**骨长/局部轴 | 源角色 | 制作、控制器回写、QC、溯源 | **权威（唯一）** |
| **`reference`** | CST 拓扑 + 1.70 m 中性参考人体 | 固定参考 | 训练、检索、跨体型比较、风格/体型解耦 | **派生视图**（缓存，可重算） |

规则：

1. **回写只允许 `native`**。用 reference 回写会把目标角色的体型抹平——适配器 API 层直接拒绝（`write_back(view="reference")` 抛错）。
2. `reference` 由 `native + 参考人体 + 重定向配方` 确定性生成，写入 `view_meta.json`（`derived_from`、配方 id、残差），不一致则拒绝缓存。
3. 两视图的 `local_rotation` **不相同**（体型适配必然改关节角），只保证"语义映射、接触事件、时长"一致。
4. 参考人体 1.70 m 是**项目约定**；冻结前必须交付含实际坐标、局部轴与蒙皮的参考 FBX（只冻结骨名不算完成）。

### 2.10.2 `motion_root` 与 23 节点基础模板

```
motion_root                     ← 独立运动根：水平轨迹 + 朝向（+ 可选竖直），不参与蒙皮
└─ pelvis                       ← 高度（竖直残差）+ 骨盆姿态
   ├─ spine_01 ─ spine_02 ─ spine_03
   │   ├─ neck ─ head
   │   ├─ clavicle_l ─ upperarm_l ─ forearm_l ─ hand_l
   │   └─ clavicle_r ─ upperarm_r ─ forearm_r ─ hand_r
   ├─ thigh_l ─ calf_l ─ foot_l ─ toe_l
   └─ thigh_r ─ calf_r ─ foot_r ─ toe_r
```

- **22 个身体关节 + 1 个 `motion_root` = 23 节点**，与 CST `core` 的 22 骨完全对齐；`HeadEnd/HandEnd/Toe` 等末端在 CST 中标记为 `role: "tip"`、`skinning: false`，即**语义标记点**而非动画骨骼。
- 分解语义：`motion_root` 承担水平轨迹与朝向，`pelvis` 承担高度与剩余姿态；**两者必须能精确重建原始世界变换**（分解可逆是验收项）。
- 翻滚/倒立等朝向不稳定场景：标记 `root_confidence`，允许切换分解策略（例如以骨盆为参考），并在 `quality.json` 记录。
- Biped/UE 的 `root` 与 `pelvis` 天然分离，此结构可直接映射；Mixamo/VRM 的 `Hips` 即根，由适配器合成/拆分。

### 2.10.3 Profile 与有效位（固定索引）

| Profile | 内容 | 用途 |
|---|---|---|
| `body22` | 22 身体关节，`motion_root` 单独保存 | 训练、检索、基础迁移（**默认**） |
| `body22_hands30` | body22 + 左右手各 15 手指 | 手势、手部动作 |
| `extended` | + 可选掌骨、额外脊柱节、扭转骨、下颌、眼球 | 保留制作数据、精细回写 |

- **固定 Profile 的节点索引不随文件变化**；源骨架缺节点时用 `valid_mask` 置 0，不改变索引，也不允许"用 0 填充导致畸形姿势"。
- 语义映射仍用 `(semantic, side)` 键；Profile 只决定"该资产预期包含哪些语义槽位"。
- 链映射支持**一对多、多对一**（脊柱 3↔4↔5、扭转骨 0↔2），规则存 `chain_resampling`。

### 2.10.4 字段增补与约定

| 项 | v1.1 约定 |
|---|---|
| 时间 | `timestamps[T]`（秒）+ **有理数帧率** `fps_rational`（如 `30000/1001`），避免 29.97 累积漂移 |
| 旋转 | 单位四元数 **`xyzw`**，并显式声明 `rotation_encoding: "quat_xyzw"`；训练派生 6D（由四元数计算，不反向依赖） |
| 局部位移 | `local_translation[T,J,3]` **升为一等公民**（纯旋转链可为 0；Biped pelvis、IK 偏移、拉伸骨必须保留） |
| 有效位 | `valid_mask[T,J]`（0/1），缺失/不可信通道不参与求解与训练 |
| 缓存 | `global_position[T,J,3]`（FK 派生，可重算）用于分析/训练/评测 |
| 版本三元组 | `template_version` + `skeleton_instance_hash` + `processor_version`（写入 manifest 与 FBX 元数据） |
| 左右 | 一律指**角色自身**的左右（不是观察者视角） |

### 2.10.5 手指与脚部的扩展策略（D1 细化）

**手指：作为可选层级，不进入默认模板。**

| 项 | 决定 |
|---|---|
| 层级 | `std`（+30 关节），**默认不启用**；`valid_mask=0` 表示该资产无手指数据 |
| 为什么不做进 core | ① 大量 mocap/视频数据无手指（SMPL 22 无手指）；② 解算维度从 22 涨到 52，DLS 成本与歧义都上升；③ 风格估计、检索、训练默认不依赖手指 |
| 何时启用 | 手势动作、手部精细回写、虚拟人直播；由资产或项目配置显式开启 |
| 手部接触 | 手部接触（摸头/抱胸/持物）用 `Hand` + 掌面偏移 + 可选指尖标记点表达；不要求手指骨骼齐全 |
| 数据治理 | 手指通道单独声明 `present_mask`，缺失时不得用 0 填充（会变成"拳头"），必须标 invalid |

**脚部：Ball 保留为骨骼，Toe/Heel 作为标记点。**

| 节点 | 类型 | 理由 |
|---|---|---|
| `Foot`（踝） | 骨骼（core） | 踝关节旋转、IK 末端 |
| `Ball`（脚掌/跖趾） | **骨骼**（core） | 脚掌滚动（foot roll）、接触相位 heel→ball→toe 需要可动关节，否则无法表达"脚掌离地、仅脚尖着地" |
| `Toe` | 标记点 | 多数绑定有 toe 骨，但它的主要用途是接触点与朝向；作为标记点即可，需要时可由 `extensions.foot_detail.bones` 升级为骨骼 |
| `Heel` | 标记点 | 脚跟位置由 `Foot` 的局部偏移决定，不需要独立自由度；但脚锁与"脚跟触地"判定需要它 |

**缺失合成**：源骨架无 Ball/Toe（如 SMPL 22）时，按足长比例（Ball 约在足长 72% 处、Toe 在 100% 处）合成标记/骨骼，并标 `inferred`；质报告必须列出推断项。

**反转脚（reverse foot）不属于动作数据。** 它是绑定侧为脚掌滚动建立的控制机制（见 §2.10.6 与 04 §4.15），UMF 始终保存 `Foot → Ball → Toe` 的正向解剖链。

### 2.10.6 反转脚（reverse foot）在 RigProfile 中如何表达

反转脚是影视/游戏绑定里常见的脚部控制结构：把控制器的父子关系**反向**串起来（`heel_ctl → toe_ctl → ball_ctl → ankle_ctl`，或 `toe → ball → ankle`），使脚可以绕脚跟/脚掌/脚尖依次滚动，而不用手 K 三个旋转。

| 层次 | 表达 |
|---|---|
| **动作数据（UMF）** | 永远是正向解剖链：`Foot(踝) → Ball → Toe`；接触点 `Heel/Ball/Toe` 的世界位置由 FK 求得 |
| **绑定（RigProfile）** | `foot_control.mode = "reverse_foot"`；`pivot_order = ["heel","ball","toe"]`；`controls` 映射 ankle/heel/ball/toe/knee_pole 到具体控制器；`inversion.method = "reverse_chain"` |
| **回写（适配器）** | ① 由目标姿势求三点（heel/ball/toe）世界位置 → ② 反解枢轴顺序与各段旋转 → ③ 分配到 roll 自定义属性 + 踝 IK → ④ 烘焙 → ⑤ 回读三点验证 |
| **无法反解时** | 降级为"踝 + toe 两通道 + 忽略 roll"，`quality.json` 标 `degraded: true` 并给出原因 |

**注意区分两件事**（常被混淆）：

- **反转脚**：控制器的父子方向相反 → 是 rig 机制，属于 RigProfile。
- **foot 骨骼指向相反**（bone direction 指脚跟）→ 是**局部轴约定**，属于 SkeletonProfile 的 `local_axis` + RigProfile 的 `axis_map`，与拓扑无关，不需要特殊机制。
