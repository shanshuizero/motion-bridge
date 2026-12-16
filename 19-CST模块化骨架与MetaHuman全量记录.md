# 19 · CST 模块化扩展：MetaHuman 全量蒙皮骨骼 + A/T 双姿态记录

> 目标：**保留 MetaHuman 的 A-pose 作为源 bind**，同时让 CST 以模块化方式**完整记录 MetaHuman 的所有蒙皮骨骼**，并把 **T-pose 作为 canonical rest** 一并记录，便于后续任意骨架扩展、重定向与写回。
>
> 数据：`umf-data/metahuman/metahuman_cst_modules.json`（1185 骨骼，含 A/T 两套局部变换）
> 生成器：`examples/tools/metahuman_full_modules.py`
> 运行时 API：`umf/modules.py`
> 规范：`schema/cst-modules.schema.json` / `schema/cst-modules.policy.json`

---

## 19.1 设计决策

| 项 | 决策 |
|---|---|
| 源 bind | **保留 MetaHuman 默认 A-pose**（pose 第 1 帧；上臂下垂 54.86°、肘弯 39.17°、膝弯 5.13°） |
| CST canonical rest | **T-pose**（手臂 aim 到 ±X；其余骨骼保持源 bind 局部变换） |
| 记录范围 | 源骨架 **1185 根骨骼全部记录**（1178 根被蒙皮引用；7 根未被权重引用但保留） |
| 模块 | `core` / `fingers` / `face` / `body_helpers` / `controls` |
| 默认开关 | core ✅、fingers ✅（主链）、face ❌、body_helpers ❌、controls ❌ |
| 命名 | 保留 MetaHuman 原名；能对应 CST 63 关节的写 `cst_slot`，不强制改名 |
| 单位/坐标 | 米、右手、Y-up、+Z 前；脚底接地（ground shift 0.009305 m） |

---

## 19.2 模块划分（实测计数）

| 模块 | 数量 | 默认 | 内容 | 用途 |
|---|---:|---|---|---|
| `core` | **26** | ✅ | root、pelvis、spine_01..05、neck_01..02、head、四肢主链 | CST 30 核心；有 slot 的映射到 canonical 63 |
| `fingers` | **210** | ✅ | 30 根主链（5 指×3 节×左右）+ 180 根 helper | 手部动画；helper 可选 |
| `face` | **843** | ❌ | FACIAL_*（眼睑、嘴、舌、颌、耳…） | 独立面部模块，不进入身体 retarget |
| `body_helpers` | **106** | ❌ | twist 26、corrective 8、body_helper 50、toe 22 | 扭转/修正/脚趾等修型骨，可选 |
| `controls` | **0** | ❌ | CTRL_/FRM_/GRP_（该骨架内无控制骨） | 控制/引导骨，不参与蒙皮 |
| **合计** | **1185** |  |  |  |

子类计数：`body_core 26`、`core_finger 30`、`finger_helper 180`、`facial 843`、`twist 26`、`corrective 8`、`body_helper 50`、`toe 22`。

---

## 19.3 两套姿态记录

每根骨骼同时记录：

| 字段 | 含义 |
|---|---|
| `a_pose.t` / `a_pose.q` | **A-pose（bind）**：相对父骨的局部平移/四元数（米） |
| `a_pose.world` | A-pose 世界位置（米） |
| `t_pose.t` / `t_pose.q` | **T-pose（canonical）**：相对父骨的局部平移/四元数 |
| `t_pose.world` | T-pose 世界位置 |

生成方式：

1. **A-pose**：取 FBX **pose 帧 1** 的 `pose.bones[*].matrix`，计算 `parent^-1 * matrix` 得到局部 t/q；再整体下移 0.009305 m 使脚底 y=0（该文件的 rest 空间有约 1.6 m 偏移，**不能直接用 rest**）。
2. **T-pose**：只对 `upperarm/lowerarm/hand` 三节做 aim（目标 ±X），并补偿每根骨骼的 `rest_q`：
   `local = conj(rest_q) · conj(parent_world) · new_world`
   其余骨骼（腿、脊柱、面部、手指、twist/corrective）保持 A-pose 局部变换，因此 T-pose 的手臂水平、手跟随，腿部仍保留 5.13° 膝弯。
3. 实测 T-pose：`upperarm_l/world=(0.195,1.423,−0.024)`、`hand_l=(0.714,1.413,−0.024)`，手臂 dy≈0。

> 若需要“严格 T-pose”（腿完全伸直、脚掌严格水平），可在此基础上对 thigh/calf/foot 再做一次 aim/flatten；当前版本保留腿的 bind 微屈，避免破坏脚底接触。

---

## 19.4 CST slot 映射（63 canonical 关节）

- `cst_slots` 共 **63** 项：**59 项有源骨骼** + **4 个合成标记**（`motion_root`、`HeadEnd`、`Heel_L`、`Heel_R`）。
- core：26 根源骨映射到 CST 30 中的对应关节；`spine_02/04`、`neck_02` 等仍是 `core` 记录但 **无 slot**（用于 5→3 重采样或未来 spine5 扩展）。
- fingers：30 根主链 → CST `std` 30 关节；180 根 helper 无 slot。
- face：`FACIAL_L_Eye`、`FACIAL_R_Eye`、`FACIAL_C_Jaw` → CST `full` 3 关节；其余 840 根面部骨无 CST slot。

无 slot 的 core 细节骨：`root`、`spine_02`、`spine_04`、`neck_02`、`spine_04_latissimus_l/r`。

---

## 19.5 记录结构（示例）

```json
{
  "source": {
    "bone_count": 1185, "mesh_count": 466,
    "skinned_bone_count": 1178, "deform_bone_count": 1185,
    "frame": 1, "ground_shift_m": 0.009305,
    "coordinate": { "up": "Y", "forward": "Z", "unit": "m", "handedness": "right" }
  },
  "modules": {
    "core": { "default": true, "count": 26 },
    "fingers": { "default": true, "count": 210 },
    "face": { "default": false, "count": 843 },
    "body_helpers": { "default": false, "count": 106 },
    "controls": { "default": false, "count": 0 }
  },
  "pose_modes": { "bind": "A-pose", "canonical": "T-pose" },
  "cst_slots": { "Hips": "pelvis", "Spine1": "spine_01", "…": "…" },
  "bones": [
    {
      "name": "upperarm_l", "parent": "clavicle_l",
      "module": "core", "subtype": "body_core",
      "deform": true, "skinned": true,
      "cst_slot": "UpperArm_L", "mirror": "upperarm_r",
      "a_pose": { "t": [0,0,0], "q": [0,0,0,1], "world": [0.195,1.422,-0.024] },
      "t_pose": { "t": [0,0,0], "q": [0,0,0,1], "world": [0.195,1.423,-0.024] }
    }
  ]
}
```

字段含义：

| 字段 | 说明 |
|---|---|
| `module` / `subtype` | 模块与子类（body_core/core_finger/finger_helper/facial/twist/corrective/body_helper/toe/control） |
| `deform` | Blender `use_deform`（该文件全部为 true） |
| `skinned` | 是否被任一 mesh 顶点组引用（1178 true / 7 false） |
| `cst_slot` | 对应 CST canonical 关节（无则为 null） |
| `mirror` | 左右镜像骨名 |
| `a_pose` / `t_pose` | 两套姿态的局部 t/q 与世界坐标 |

---

## 19.6 运行时 API

```python
from umf.modules import load_record, build_skeleton, cst_skeleton

rec = load_record("umf-data/metahuman/metahuman_cst_modules.json")

# 身体 retarget：core + 手指主链（默认 helper 关闭）
body_a = build_skeleton(rec, pose="a", modules=["core", "fingers"])   # A-pose bind  → 26+30 = 56 joints
body_t = build_skeleton(rec, pose="t", modules=["core", "fingers"])   # T-pose canonical

# 可选：身体修型骨（twist/corrective/toe/helper）
helpers = build_skeleton(rec, pose="a",
                         modules=["core", "fingers", "body_helpers"],
                         include_helpers=True)

# 独立面部模块
face = build_skeleton(rec, pose="a", modules=["face"])

# CST canonical 63 关节（位置从 slot 映射 + 合成标记）
cst = cst_skeleton(rec, pose="t")       # 63 joints，身高 1.6885 m
```

模块默认值来自 `umf.modules.DEFAULT_MODULES = {core:True, fingers:True, face:False, body_helpers:False, controls:False}`。

---

## 19.7 扩展到其他骨架的步骤

1. **提取**：导入 FBX/其他格式，记录每根骨骼的 name/parent、bind 姿态局部矩阵、蒙皮引用（顶点组）。
2. **分类**：按 `cst-modules.policy.json` 的 assignment_rules 落入 `core/fingers/face/body_helpers/controls`；无法分类的放入 `body_helpers` 并 `subtype=unclassified`。
3. **CST slot**：能对应 CST 63 关节的骨骼填写 `cst_slot`；不能对应的保留 null，但必须保留 parent/transform。
4. **双姿态**：bind 用源默认帧；canonical T 用 aim/IK 生成，注意补偿 rest_q；记录局部 t/q 与世界坐标。
5. **镜像/接地**：填 `mirror`；统一到 Y-up、米、脚底 y=0。
6. **校验**：模块计数、slot 总数（59+4=63）、A/T 手臂水平、左右对称、接地。
7. **注册**：把记录路径放进 Profile；body retarget 只启用 core+fingers，face/body_helpers 按需。

---

## 19.8 retarget / 写回的使用建议

| 场景 | 做法 |
|---|---|
| 身体重定向 | 源 bind=A-pose、CST canonical=T-pose；`core+fingers` 参与；面部/helpers 不参与 |
| 只吃 UE/MetaHuman 动画 | 可用 `pose_variant="A"` 的 profile，canonical 也用 A-pose，减少常量旋转 |
| 目标 rig 支持 twist/corrective | 启用 `body_helpers`，按源语义 1:1 或按父骨旋转分配 twist |
| 面部 | 独立模块，独立映射/驱动（CST full 只包含双眼+颌 3 个 slot） |
| 脚趾 | `body_helpers/toe` 可选；CST core 只保留 Ball+Toe 标记 |
| 写回 DCC | 目标 rig 用自身 bind；用 canonical CST 与目标 slot 反算 local，再应用目标 rest_q |

---

## 19.9 校验与实测

| 项 | 结果 |
|---|---|
| 源骨骼/网格 | 1185 / 466 |
| 蒙皮引用骨骼 | 1178（7 根未被引用：root、spine_05、FACIAL_C_FacialRoot、MouthUpper、MouthLower、Neck1Root、Neck2Root） |
| 模块计数 | core 26 / fingers 210 / face 843 / body_helpers 106 / controls 0 |
| CST slots | 59 源 + 4 合成 = 63 |
| A-pose | 对称（x 镜像误差 0.0008 m）；上臂 54.86°、肘 39.17°、膝 5.13° |
| T-pose | 手臂水平（dy≈0）；hand_l=(0.714,1.413,−0.024)；脚底 y=0 |
| CST canonical | 63 关节，身高 **1.6885 m** |
| 控制骨 | 该骨架内 0 根（CTRL_* 是网格，不是骨骼） |

---

## 19.10 限制与下一步

- **严格 T-pose**：当前只把手臂 aim 到水平，腿保留 5.13° 膝弯与脚掌 bind 角；需要严格 T 可再加腿/脚 aim + 脚掌找平。
- **面部**：843 根记录为独立模块，但只有 3 个 CST slot；面部重定向需要单独的 FACS/映射方案。
- **helpers**：twist/corrective 已记录但未定义驱动规则；高保真需要扭转分配/烘焙。
- **controls**：该 FBX 无骨骼级控制；若源来自 Maya rig，可把控制器记录在 `controls` 模块但不参与蒙皮。
- **FBX rest 偏移**：任何工具读取该文件都必须用 pose 帧，不能直接用 rest。
- **下一步**：把该模块记录接入 `CharacterProfile`（source_bind=A、canonical=T），用真实动画验证 `core+fingers` / `body_helpers` 两条路径，并补一个严格 T-pose 生成选项。

---

## 19.11 文件清单

| 文件 | 内容 |
|---|---|
| `umf-data/metahuman/metahuman_cst_modules.json` | **1185 骨骼全量记录**（模块、slot、A/T 局部 t/q + 世界坐标） |
| `umf-data/exports/metahuman/MetaHuman_full_Tpose.fbx` | 全量 1185 骨骼的 T-pose FBX |
| `umf-data/metahuman/metahuman_cst_analysis.json` | 63 关节 canonical CST 分析数据 |
| `umf-data/exports/metahuman/CST_metahuman_tpose.fbx` | CST 63 关节 T-pose FBX |
| `schema/cst-modules.schema.json` | 模块记录 JSON Schema |
| `schema/cst-modules.policy.json` | 模块策略、分类规则、扩展规则、使用方式 |
| `umf/modules.py` | 运行时加载/构建 API |
| `examples/tools/metahuman_full_modules.py` | 记录生成器（Blender 无头） |
