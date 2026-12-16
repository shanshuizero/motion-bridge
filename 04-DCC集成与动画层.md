# 04 · DCC 集成：非破坏性动画层 + 用户绑定控制器映射

> 目标：把 UMF 里的动作，**非破坏性**地落到用户自己的绑定控制器上（Maya FK/IK、3ds Max Biped、Blender Rigify/ARP…），单独成层，用户可继续调、可回退、可回读。
> 详细 API 调研见 `research/04-dcc-integration.md`（含官方文档链接与「需在目标版本验证」标注）。本文是产品化设计。

---

## 4.1 核心抽象：把"层"和"映射"从 DCC 里拔出来

三个 DCC 的机制完全不同（Maya blend 节点层、Max Biped 姿态层 / Layer Controller、Blender NLA strip），**不能用同一套代码直接写**。统一抽象如下：

```python
class DccAdapter(Protocol):
    name: str                                    # "maya" | "max" | "blender"
    def connect(ctx) -> None
    def enumerate_rigs() -> list[RigRef]         # 含 namespace/引用/父子关系
    def describe_skeleton(rig) -> SkeletonDesc   # rest 矩阵、up/handedness、unit_scale
    def list_controllers(rig) -> list[ControllerDesc]  # 是否 IK、是否可 key、是否可入层
    def ensure_layer(rig, name, mode) -> LayerRef      # 幂等
    def apply_layer(rig, layer, samples, profile) -> ApplyReport
    def set_weight(rig, layer, w) -> None
    def bake(rig, layer, frame_range, opts) -> BakeReport
    def read_back(rig, frame_range, controllers) -> dict[str, list[Matrix]]
    def verify(rig, layer, expected, tol) -> VerifyReport
    def load_profile(path) -> MappingProfile
    def save_profile(rig, path) -> None
```

**三条铁律**

1. `apply_layer` 只"往层里写"，**绝不碰 base 层**。写前写后对用户 rig 做 diff（节点属性、约束、base key 数），必须零变更。
2. `read_back` + `verify` 是所有适配器必须实现的（哪怕慢）。没有回读能力的 DCC 适配器等于不可回归，不允许合入。
3. 层操作幂等：同一 clip 重复 apply，层数不变、曲线数值不变。

---

## 4.2 层语义映射表（这是最容易被低估的设计）

| 需求 | Maya | 3ds Max | Blender |
|---|---|---|---|
| 加一层（不破坏原动画） | `cmds.animLayer(name, override=False)` + 把属性加入层 | Biped：`biped.createLayer`；通用：Layer Controller | `nla_tracks.new()` + `strips.new()`，`blend_type="ADD"` |
| 权重可调 | `animLayer(q/edit, weight=)` | Biped Layer active / LayerController `setLayerWeight(idx, time, w)` | `strip.influence`（可 key） |
| 静音对比 | `mute=True` | `setLayerActive(idx, False)` | `track.mute` / `is_solo` |
| 叠在原有动画之上 | 默认 additive（override=False） | Biped 姿态层天然增量；LayerController 需设混合 | `blend_type="ADD"`（REPLACE/COMBINE/SUBTRACT 可选） |
| 最终交付 | `bakeResults` 或保留层 | `biped` 逐帧 key 或 collapse（破坏性，需用户确认） | NLA 保留，或 `bpy.ops.nla.bake` |

**关键差异**：Maya 的"层"是对象属性级的 blend 节点图，Blender 的"层"是 track 上的 strip（有时间范围），Max Biped 的"层"是整只 Biped 的姿态增量。所以 `LayerRef` 必须携带 `mode` 与 `time_range` 两个维度，适配器内部翻译。

---

## 4.3 Maya 落地

| 项 | 方案 |
|---|---|
| 动画层 | `cmds.animLayer(name, override=False, passthrough=False, weight=1.0)`；**必须先把属性 `animLayer(lay, edit=True, attribute=[...])` 挂进层**，否则 `setKeyframe(animLayer=...)` 被静默忽略——这是最高频事故 |
| 写曲线 | 批量用 `MFnAnimCurve.addKeys`（比逐帧 `setKeyframe` 快一个量级）；单帧/交互用 `cmds.setKeyframe(..., animLayer=lay, minimizeRotation=True)` 防欧拉翻转 |
| 控制器类型 | ①FK 控制器直接 key ②IK 控制器：写 IK handle 目标 + pole vector（世界空间）③自定义属性（IK/FK switch、foot roll）一并写入层 |
| 任意绑定映射 | 自建 profile 为主；**HumanIK characterization 只作为可选的一次性 bake 参考**（其 Python 命令面是 MEL，非稳定公开 API，不适合做运行时映射层） |
| 坑 | 无 `MFnAnimLayer`（只能 `cmds.animLayer` + animCurve 间接操作）；`MFnAnimCurve.getTangentXY` 返回内部单位（秒/厘米/弧度）；引用文件的 reference edit；命名空间前缀必须进层名；rotateOrder 与万向节 |

## 4.4 3ds Max 落地

| 项 | 方案 |
|---|---|
| Biped 写入 | `biped.setTransform <node> #rotation <quat> <setKey>`、`biped.getTransform`、`biped.addNewKey`；**位置与旋转都是世界空间**，必须自 root 向下逐层设置；通用 `addNewKey/deleteKeys` 对 Biped 无效 |
| Biped 层 | `biped.numLayers/createLayer/setLayerActive/getCurrentLayer/setCurrentLayer`；`collapseAtLayer` 是破坏性操作，必须二次确认 |
| 通用对象 | Layer Controller（`AnimLayerManager.addLayer`）+ `LayerInterface`（`getLayerWeight/setLayerWeight`，权重带时间参数 → 可动画）；或 List Controller 叠加 |
| FBX 路径 | FBX → 临时骨架 → 逐帧 `biped.setTransform`（最稳）；或转 BVH 用 `biped.loadMocapFile`（弹映射对话框）；或 MotionBuilder 中转 |
| pymxs 限制 | by-reference 参数（`&TSTR`/`&node array`）无法直译，要用 `rt.execute()` 跑 MAXScript wrapper；跨语言逐帧开销大 → 批量脚本化 |
| 坑 | Euler↔TCB 混用会触发逐帧 collapse；Biped scale 仅在 Figure Mode 生效；CAT 无公开脚本层接口 |

## 4.5 Blender 落地

| 项 | 方案 |
|---|---|
| 写关键帧 | `pb.rotation_mode="QUATERNION"`、`pb.rotation_quaternion=q`、`keyframe_insert("rotation_quaternion", frame=f)` |
| 动画层 | NLA track + strip：`blend_type="ADD"`、`influence`、`extrapolation`；Action Constraint 可做单骨叠加 |
| Rigify | 不能 key `DEF-`/`MCH-`（约束驱动）；写 `ORG-`/FK 控制链或 IK 控制器（`hand_ik.L`/`foot_ik.L`/pole），**并写 IK/FK 切换属性**；属性名随版本变化，用 `pbone.keys()` 探测 |
| Auto-Rig Pro | 无官方 API 文档，按命名约定 + 用户 profile 映射；profile 与 ARP 版本绑定 |
| 坑 | bone roll 导致直接拷四元数整体旋转错（必须用 rest 矩阵求相对旋转）；`visual_keying=True` 才能烤约束结果；**Blender 4.4+ Action 是 slotted 的**，`action.fcurves` 直接遍历会空，要走 `action.layers[0].strips[0].channelbag(slot).fcurves` |
| 许可 | Blender 插件必须 GPL-3.0-or-later（见 08 文档合规章节），商业价值放服务端/企业版 |

## 4.6 引擎侧（后续，非 v1）

| 平台 | 层机制 | 映射 |
|---|---|---|
| UE5 | Anim Layer Interface + Linked Anim Layer + additive | IK Rig / IK Retargeter 链映射 + Control Rig |
| Unity | Animator Layer（Additive + AvatarMask） | Humanoid Avatar 肌肉骨映射 |
| USD Skel | **没有动画层**（USD 的 layer 是 composition，不是动画层） | SkelAnimation 仅作交换格式，别指望承载层语义 |

---

## 4.7 控制器映射向导（产品体验的核心）

用户面对 54 个关节不该手工点 54 次。向导流程：

```text
[1] 自动猜测（<1s）
    ├─ 语义命名表（02 文档 2.5.3）
    ├─ 命名正则（"L_UpperArm"/"upperarm_l"/"Bip01 L UpperArm"）
    ├─ 几何特征（层级深度、左右对称、相对骨长、T/A-pose 检测）
    └─ 图匹配（把骨骼树当图做同构/近似同构匹配）
        ↓ 置信度排序
[2] 人工确认（通常 5~15 项）
    只暴露：低置信度 / 左右不对称 / 链长度不一致 / 多候选
    提供"镜像填充"：确认 Left 后自动填 Right
[3] 标定（自动 + 可选手调）
    ├─ 写 T-pose/A-pose 探针，回读世界矩阵，解出 rest_offset
    ├─ 轴映射 / 符号 / 单位（cm↔m）
    ├─ IK/FK 属性、pole vector、foot roll 的 slot
    └─ 链重采样规则（脊柱 3↔4↔5 节、手指 3↔2 节）
[4] 验证
    identity 测试（零动作 → 等于绑定 rest）+ 轴探针 + 回读误差
[5] 归档
    profile_id + rest_pose_hash + dcc_version + 绑定版本
    → 绑定改版（rest hash 变化）自动失效并提示重标，而不是静默出错
```

**profile 分发**：随绑定资产一起走（`<rig>/motionbridge/profile.json`），也可集中存 studio 资产库。同一绑定在三个 DCC 的三份 profile 用同一个 `rig_family_id` 关联，保证"同一个角色在三处映射一致"。

---

## 4.8 应用流程与性能预算

```text
选动作（UMF） → 选绑定（profile） → 预览（可选低采样） → 写入层
   → 自动 verify（回读指定帧） → 输出报告 → 用户继续在层上调
```

| 操作 | 目标耗时（50 控制器 × 300 帧） |
|---|---|
| Maya 写入层（批量 MFnAnimCurve） | < 5 s |
| 3ds Max Biped 逐帧写入 | < 30 s（pymxs 开销，可接受） |
| Blender 写入 + NLA | < 3 s |
| 回读 + verify（10 帧采样） | < 2 s |
| 全量 preview 渲染 | 不计入（异步） |

**大场景策略**：>2000 帧或 >200 控制器时走内核批量求解 + 单次写入，避免 Python 循环。

---

## 4.9 回归测试五件套（每个 DCC 必跑）

| # | 测试 | 判据 |
|---|---|---|
| 1 | Identity：零动作 | 回读 = 绑定自身 rest（旋转 < 0.1°，位置 < 0.5mm） |
| 2 | 轴探针：每关节每轴 ±90° | 世界方向与期望一致，左右不反、Y/Z up 不混 |
| 3 | 层语义：weight 0/0.25/0.5/0.75/1 + mute/solo | 与线性/替换模型拟合残差 < 1%；层关 = 回原动画 |
| 4 | 回读误差：起止/中间帧 | 位置 < 1mm、旋转 < 0.5°（跨 DCC 两两比较 ≤ 2 倍容差） |
| 5 | 破坏性 diff：apply 前后 | base 层 key 数、约束数、节点属性零变更 |

CI 里用 Blender headless（`blender -b -P`）做主力回归；Maya/Max 用 `mayapy` / `3dsmaxbatch` 做夜间回归；三端结果统一进 `verify_report.json`。

---

## 4.10 与"风格/体型滑杆"的结合

层不只是"放动画"，还是**参数载体**：

```text
层属性：
  layer.weight          # 整体强度（Maya animLayer weight / Blender influence / Max layer weight）
  MB_energy             # 风格参数：能量
  MB_snappiness         # 风格参数：节奏锐度
  MB_heavy              # 风格参数：重量感
  MB_morph_weight       # 体型适配权重（0=保角度，1=保末端）
```

两种实现路径：

- **A. 烘焙式（简单、稳）**：参数变化时由内核重新求解 → 覆盖层内曲线。适合参数少、离线。
- **B. 节点式（实时、贵）**：参数作为 Maya `MPxNode` / Blender driver / Max 表达式控制器的输入，在 DCC 内实时变形。适合动画师边调边看，但三端行为一致性难保证。

**产品建议**：v1 用 A（保证一致性与可回归），v2 对高频参数（整体 weight、能量）提供 B 的轻量实现，并把"实时预览"明确标注为近似。

---

## 4.11 Profile 拆分：SkeletonProfile × RigProfile（v1.1）

原方案把"骨架语义"和"控制器"塞进同一份 `dcc-mapping-profile`，导致同一角色在三个 DCC 要各维护一份骨架语义。拆开后：

| Profile | 内容 | 变更频率 |
|---|---|---|
| **SkeletonProfile** | 语义映射（`(semantic, side)` → 关节）、链定义与重采样规则、参考姿态、局部轴、骨长、体形参数、缺失标记、`skeleton_instance_hash` | 绑定结构变化时才改 |
| **RigProfile** | 控制器与可写通道、IK/FK 与空间切换、偏移、自定义属性槽、动画层策略、烘焙采样率、`dcc_version`、`rig_fingerprint` | 每次绑定改版/换 DCC 时改 |

关系：`1 个 SkeletonProfile ← N 个 RigProfile`（Maya/Max/Blender 各一份）。换 DCC 只写 RigProfile；换角色只写 SkeletonProfile。两者的维护量从 O(n×m) 降到 O(n+m)。

**RigProfile 必须表达的任务映射**：骨盆（COG/pelvis/root 职责划分）、手部末端（IK 手控 / FK 链 / 腕偏移）、肘部方向（pole / 默认弯曲平面）、足部末端（足底偏移、脚跟/脚掌/脚尖控制）、脊柱（FK 链 / 胸腰控制器 / 样条）、朝向空间（世界/角色/胸部）、自定义属性（IK/FK、foot roll、stretch）、写入策略（允许通道、旋转顺序、层模式、采样率）。字段见 `schema/dcc-mapping-profile.schema.json` 的 `joint_map/layer/dcc_specific`。

---

## 4.12 Rig inversion：把"目标姿势"反解成"控制器值"

写层的本质是一个反问题：

```text
RigEvaluate(u_t) ≈ TargetPose_t        u_t = 控制器通道值
```

- 正问题（给定 `u_t` 求姿势）由 DCC 求值器完成，可靠；
- 反问题**多解**：同一骨架姿态可能对应多组控制器值（IK/FK 混合、腕偏移、脊柱分配）。选择依据：**时间连续性（上一帧解优先）+ 默认姿态（rest）+ 动画师偏好（profile 权重）**。
- 实现：先用解析/半解析反解（FK 直接对应、两骨 IK 解析、pole 由极向量），残差再用数值迭代（DLS）修正；每次求解后必须 `read_back` 验证。
- 解不出唯一解时，**不要猜**：写入主解 + 把歧义项写入 `ApplyReport.ambiguities[]`，UI 提示"该控制器有多解，已按默认策略选择"。

---

## 4.13 回写支持层级（按投入递增）

| 层级 | 支持对象 | 方法 | 覆盖度 |
|---|---|---|---|
| L1 | 标准 FK 控制链 | 直接写旋转通道 | 大多数影视/游戏绑定 |
| L2 | 已配置的手脚 IK + pole | 写 IK 目标（世界空间）+ pole，或写 FK 链 | 主流绑定 |
| L3 | 已知框架：mGear / Rigify / Biped / ARP | 框架专用适配器（读框架属性布局、IK/FK 开关） | 大量存量资产 |
| L4 | 自定义复杂 rig | 数值反求（`RigEvaluate(u)≈Pose`）+ 用户提供的 RigProfile | 长尾，需要人工标定 |

建议按 L1→L3 交付 v1，L4 作为"支持但需人工标定"的能力，并在 UI 明确标注该绑定属于哪一级。

---

## 4.14 Additive 层必须写"增量"（最高频事故）

叠加层的语义是"**在下层求值结果之上再加一个增量**"。直接把求解出的**绝对**控制器值写进 Additive 层，结果会变成"绝对值 + 下层值"，姿态翻倍或乱飞。

正确做法：

```text
1. 先求下层在当前帧的求值结果  u_base = Evaluate(layers_below, t)
2. 求解本层需要的绝对通道值      u_abs  （由 Rig inversion 得到）
3. 写入增量                      u_delta = u_abs ⊖ u_base   ← 旋转用各自宿主的组合规则（四元数/欧拉/矩阵）
4. 回读校验                      Evaluate(all_layers, t) ≈ TargetPose_t
```

- Maya：`animLayer(override=False)` 是叠加语义，但**层内存的是通道值**，需按上述方式计算增量；若用 `override=True`，则写绝对值。
- Blender：NLA `blend_type="ADD"` 时 strip 值即增量；`REPLACE` 时写绝对值。
- 3ds Max：Biped 层为姿态增量（写增量）；通用 LayerController 需按混合模式判断。

**回写后必须重读最终骨架**（不是读层里的通道），与求解目标比较：
`位置误差 < 1mm、旋转误差 < 0.5°` 才算成功；失败时输出 `ApplyReport`，而不是"看起来写完了"。

---

## 4.15 脚部控制器回写：正视脚 / IK 脚 / 反转脚

脚是"接触 + 滚动"复合运动，也是回写最容易翻车的部位。先分清三种绑定形态：

| 形态 | 结构 | 回写方式 |
|---|---|---|
| **正视 FK 脚** | `Foot → Ball → Toe` 纯 FK | 直接写三段局部旋转；最简单 |
| **IK 脚** | ankle IK 手柄 + pole + 可选 toe 控制 | 写 IK 目标世界位置/朝向 + pole；toe 单独写 |
| **反转脚（reverse foot）** | 控制器父子反向（heel→toe→ball→ankle）+ roll 自定义属性 | 需要**反解**：由目标三点姿态求 roll 与各段旋转（见 §4.12 Rig inversion） |

### 4.15.1 回写顺序（不可交换）

```text
1) 从 UMF 取接触窗口与目标三点（Heel / Ball / Toe）世界位置
2) 解踝（ankle）：位置 + 朝向（IK 或 FK）
3) 按 pivot_order（heel → ball → toe）分配滚动：
   接触阶段决定哪个枢轴固定（支撑点不动），其余段绕它旋转
4) 解 Ball / Toe 局部旋转（正向链）或 roll 属性（反转脚）
5) 烘焙到动画层
6) 回读 Heel / Ball / Toe 三点世界位置，与目标比对
```

**为什么必须先锁位置再解 roll**：脚锁要求接触点在窗口内世界位置不变，roll 会移动其它两点。顺序反了会出现"锁住脚踝但脚跟穿地"或"roll 把脚拉离地面"的反复拉锯。

### 4.15.2 反转脚的反解

```text
已知：目标姿态（踝位置/朝向、Heel/Ball/Toe 三点世界位置）
求：  ankle 控制值、roll 属性值（heel_roll / toe_roll / …）、必要时 ball/toe 局部旋转
约束：支撑点（接触相）世界位置固定；骨长不变；roll 范围受限（profile.roll_attributes）
```

- 优先解析解（三点定平面 + 枢轴顺序已知）；残差用数值迭代（DLS）修正。
- **多解**是常态：先按"上一帧解 + 默认姿态 + profile 中动画师偏好"选一组，其余写入 `ApplyReport.ambiguities[]`。
- 反解失败（超出 roll 范围/可达域）→ 降级为"踝 + toe 两通道、忽略 roll"，并标 `degraded: true`，**不要静默丢 roll**。

### 4.15.3 常见问题与验证

| 问题 | 现象 | 处理 |
|---|---|---|
| roll 属性欧拉奇异 | roll 到 90° 附近姿态跳变 | 用四元数内部计算，只在写入时转欧拉；或限制 roll 范围 / 改用四元数曲线 |
| roll 与 IK 互相打架 | 脚抖动、穿地 | 固定求解顺序（先 IK 位置后 roll）+ 一帧内迭代收敛后再写 key |
| 脚跟偏移单位错 | 脚整体前后偏移 | `foot_control` 的偏移必须按 profile 单位换算（cm↔m） |
| 脚尖翻转 | 脚趾反折 | toe 局部旋转限幅 + 接触时约束 toe 不穿地 |
| 三点不同步 | heel 抬起时 toe 也动 | pivot 顺序错；按 `pivot_order` 重排并检查支撑点定义 |

**验证（每次回写必跑）**：接触窗口内 `Heel/Ball/Toe` 三点世界位置误差 <5mm；支撑点速度 <2cm/s；`roll` 与"支撑点不动"同时成立；层关闭后回到原动画。
