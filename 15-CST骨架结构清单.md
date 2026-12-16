# 15 · CST 标准骨架结构清单（当前默认版本）

> 事实来源：`schema/canonical-skeleton.template.json`（`template_id = CST-1.0`），由 `umf.core.load_cst_template(tier=...)` 加载。
> 本文数据由模板 + 默认参考 Profile（`profile.cst_reference_170`，1.70 m，男性）实测生成，不是凭记忆描述。

---

## 15.1 结论先行

| 问题 | 答案 |
|---|---|
| 默认标准角色用哪一级？ | **core 级**：30 个节点（1 根 + 22 变形骨 + 7 标记点） |
| 有手指吗？ | **默认没有**。手指在 **`std` 级**（+30 关节，左右各 15），默认 profile 的 `has_fingers=false`；按需开启 |
| 有脚部吗？ | **有**，而且是完整接触结构：`Foot(踝) → Ball(脚掌) → Toe(趾尖标记)`，另有 `Heel(脚跟标记)` |
| 模板总规模 | **63 关节**，分三级：`core 30 / std 30 / full 3` |
| 根节点 | `motion_root`（独立运动根，不蒙皮，承载世界位移/朝向） |
| 手/脚末端 | 是 `role=tip` 的标记点（HeadEnd / HandEnd / Toe / Heel），不是独立动画骨 |

---

## 15.2 三级关节集

| tier | 新增 | 累计节点 | 默认 |
|---|---|---:|---|
| `core` | 1 root + 22 变形骨 + 7 标记点 | **30** | ✅ UMF/Profile 默认 |
| `std` | +30 手指（左右各 15） | 60 | ❌ 默认关闭 |
| `full` | +2 眼 + 1 颌 | 63 | ❌ 需要面部时开启 |

---

## 15.3 core（默认）层级树

```text
motion_root                        ← 运动根（root，不蒙皮）
└─ Hips                            ← 骨盆（髋中心）
   ├─ Spine1 ─ Spine2 ─ Spine3      ← 脊柱 3 段
   │  ├─ Neck ─ Head ─ HeadEnd      ← 颈 / 头 / 头顶（HeadEnd 为标记点）
   │  ├─ Clavicle_L ─ UpperArm_L ─ LowerArm_L ─ Hand_L ─ HandEnd_L
   │  │     （std 级在 Hand_L 下挂：Thumb1..3 / Index1..3 / Middle1..3 / Ring1..3 / Pinky1..3）
   │  └─ Clavicle_R ─ UpperArm_R ─ LowerArm_R ─ Hand_R ─ HandEnd_R
   │        （std 级同理挂右手）
   ├─ Thigh_L ─ Calf_L ─ Foot_L
   │  ├─ Ball_L ─ Toe_L            ← 脚掌（趾根）为骨骼，Toe 为趾尖标记
   │  └─ Heel_L                    ← 脚跟标记（skinning=false）
   └─ Thigh_R ─ Calf_R ─ Foot_R
      ├─ Ball_R ─ Toe_R
      └─ Heel_R
```

> 左右对称：`_L` / `_R` 后缀，`side = left/right`。
> 标记点（`role=tip`）：`HeadEnd / HandEnd_L / HandEnd_R / Toe_L / Toe_R / Heel_L / Heel_R`，共 7 个；其中 `Heel` 与 `motion_root` 显式 `skinning=false`。

---

## 15.4 core 30 节点明细

字段说明：
- **offset**：相对父关节的 bind 平移长度（模板单位米）；
- **segment**：该关节到其（首选变形）子关节的段长，也就是"骨头长度"（`|child.rest_t|`）；
- **DOF/limits**：允许的自由度与关节限位（度）。

| # | name | parent | semantic | side | role | offset (m) | segment (m) | DOF | limits (°) |
|---:|---|---|---|---|---|---:|---:|---|---|
| 1 | `motion_root` | — | motion_root | center | root | 0 | — | tx,ty,tz,rx,ry,rz | — |
| 2 | `Hips` | motion_root | hips | center | deform | 1.0000 | 0.1000 | tx,ty,tz,rx,ry,rz | — |
| 3 | `Spine1` | Hips | spine_lower | center | deform | 0.1000 | 0.1200 | rx,ry,rz | — |
| 4 | `Spine2` | Spine1 | spine_mid | center | deform | 0.1200 | 0.1200 | rx,ry,rz | — |
| 5 | `Spine3` | Spine2 | spine_upper | center | deform | 0.1200 | 0.1000 | rx,ry,rz | — |
| 6 | `Neck` | Spine3 | neck | center | deform | 0.1000 | 0.0800 | rx,ry,rz | rx[-45,45] ry[-80,80] rz[-40,40] |
| 7 | `Head` | Neck | head | center | deform | 0.0800 | 0.1800 | rx,ry,rz | rx[-40,40] ry[-70,70] rz[-35,35] |
| 8 | `HeadEnd` | Head | head_end | center | **tip** | 0.1800 | — | — | — |
| 9 | `Clavicle_L` | Spine3 | clavicle | left | deform | 0.1077 | 0.1600 | rx,ry,rz | — |
| 10 | `UpperArm_L` | Clavicle_L | upper_arm | left | deform | 0.1600 | 0.2800 | rx,ry,rz | — |
| 11 | `LowerArm_L` | UpperArm_L | lower_arm | left | deform | 0.2800 | 0.2600 | rx,ry,rz | rx[0,145]（肘） |
| 12 | `Hand_L` | LowerArm_L | hand | left | deform | 0.2600 | 0.0900 | rx,ry,rz | — |
| 13 | `HandEnd_L` | Hand_L | hand_end | left | **tip** | 0.0900 | — | — | — |
| 14 | `Thigh_L` | Hips | upper_leg | left | deform | 0.0985 | 0.4200 | rx,ry,rz | rx[-120,45]（髋） |
| 15 | `Calf_L` | Thigh_L | lower_leg | left | deform | 0.4200 | 0.4000 | rx | rx[0,150]（膝） |
| 16 | `Foot_L` | Calf_L | foot | left | deform | 0.4000 | 0.1020 | rx,ry,rz | rx[-50,50]（踝） |
| 17 | `Ball_L` | Foot_L | toe_base | left | deform | 0.1020 | 0.0500 | rx | rx[-30,60]（脚掌） |
| 18 | `Toe_L` | Ball_L | toe_end | left | **tip** | 0.0500 | — | — | — |
| 19 | `Heel_L` | Foot_L | heel | left | **tip** | 0.0671 | — | — | skinning=false |
| 20 | `Clavicle_R` | Spine3 | clavicle | right | deform | 0.1077 | 0.1600 | rx,ry,rz | — |
| 21 | `UpperArm_R` | Clavicle_R | upper_arm | right | deform | 0.1600 | 0.2800 | rx,ry,rz | — |
| 22 | `LowerArm_R` | UpperArm_R | lower_arm | right | deform | 0.2800 | 0.2600 | rx,ry,rz | rx[0,145] |
| 23 | `Hand_R` | LowerArm_R | hand | right | deform | 0.2600 | 0.0900 | rx,ry,rz | — |
| 24 | `HandEnd_R` | Hand_R | hand_end | right | **tip** | 0.0900 | — | — | — |
| 25 | `Thigh_R` | Hips | upper_leg | right | deform | 0.0985 | 0.4200 | rx,ry,rz | rx[-120,45] |
| 26 | `Calf_R` | Thigh_R | lower_leg | right | deform | 0.4200 | 0.4000 | rx | rx[0,150] |
| 27 | `Foot_R` | Calf_R | foot | right | deform | 0.4000 | 0.1020 | rx,ry,rz | rx[-50,50] |
| 28 | `Ball_R` | Foot_R | toe_base | right | deform | 0.1020 | 0.0500 | rx | rx[-30,60] |
| 29 | `Toe_R` | Ball_R | toe_end | right | **tip** | 0.0500 | — | — | — |
| 30 | `Heel_R` | Foot_R | heel | right | **tip** | 0.0671 | — | — | skinning=false |

**注意**：表格里的 `offset` 是"关节相对父关节的位置偏移"，**不等于骨长**。例如 `Thigh_L` 的 offset 只有 0.0985 m（髋宽方向的偏移），真正的大腿骨长是 `Calf_L` 的 offset = **0.42 m**。骨长 = 子关节 offset。

**默认参考角色（profile.cst_reference_170，1.70 m，男性）的段落长度**：

| 部位 | 长度 | 占身高 |
|---|---:|---:|
| 大腿 | 0.42 m | 24.7% |
| 小腿 | 0.40 m | 23.5% |
| 上臂 | 0.28 m | 16.5% |
| 前臂 | 0.26 m | 15.3% |
| 躯干（Hips→Neck） | 0.34 m | 20.0% |
| 颈 | 0.08 m | 4.7% |
| 头 | 0.18 m | 10.6% |
| 肩宽（UpperArm 间距） | 0.40 m | 23.5% |
| 髋宽（Thigh 间距） | 0.18 m | 10.6% |
| 足长（Foot→Ball 方向） | 0.102 m | 6.0% |

bind 姿态（T/A 混合：手臂水平）关键世界坐标：Hips y=1.000、Spine3 y=1.340、Neck y=1.440、Head y=1.520、HeadEnd y=1.700、Hand_L x=0.740/y=1.440、Thigh_L y=0.960、Calf_L y=0.540、Foot_L y=0.140、Ball_L (0.09,0.12,0.10)、Toe_L z=0.15、Heel_L z=-0.06。

---

## 15.5 std：手指（默认关闭）

左右各 **15** 个关节，每指 3 节（不含独立掌骨；拇指第 1 节兼作掌骨位）：

| 手指 | 链（从左/右手 Hand 出发） | 关节数 |
|---|---|---:|
| 拇指 Thumb | `Thumb1 → Thumb2 → Thumb3` | 3 |
| 食指 Index | `Index1 → Index2 → Index3` | 3 |
| 中指 Middle | `Middle1 → Middle2 → Middle3` | 3 |
| 无名指 Ring | `Ring1 → Ring2 → Ring3` | 3 |
| 小指 Pinky | `Pinky1 → Pinky2 → Pinky3` | 3 |

右手为同名 `_R`。命名规则：`{Thumb|Index|Middle|Ring|Pinky}{1|2|3}_{L|R}`，语义 `finger_{thumb|index|middle|ring|pinky}_{1|2|3}`。
模板中默认 profile **不启用**（`has_fingers=false`），需要手势/精细动画时用 `load_cst_template("std")` 并加载 `body22_hands30` 级映射。

---

## 15.6 full：面部（默认关闭）

| 关节 | 父级 | 语义 | DOF |
|---|---|---|---|
| `Eye_L` / `Eye_R` | Head | eye | rx, ry |
| `Jaw` | Head | jaw | rx |

`has_face=false`（默认 profile）。

---

## 15.7 脚部结构（重点：接触语义）

```text
Foot_L (踝) ── Ball_L (脚掌/趾根) ── Toe_L (趾尖标记)
      └────── Heel_L (脚跟标记)
```

| 节点 | 类型 | 用途 |
|---|---|---|
| `Foot` | 变形骨 | 踝关节：IK 末端、脚掌整体朝向 |
| `Ball` | 变形骨 | 脚掌滚动（foot roll）与"仅脚尖着地"姿态；接触相位 `heel→ball→toe` 的中间枢轴 |
| `Toe` | 标记点 | 趾尖位置/朝向、接触判定；需要时可升级为骨骼 |
| `Heel` | 标记点（skinning=false） | 脚跟落点与脚锁锚点，不需要独立自由度 |

模板配套字段：

- `foot_chains`：`left: [Foot_L, Ball_L, Toe_L]`、`right: [Foot_R, Ball_R, Toe_R]`
- `contact_points`：`heel: [Heel_L, Heel_R]`、`ball: [Ball_L, Ball_R]`、`toe: [Toe_L, Toe_R]`
- `foot_roll_pivot_order`: `["heel", "ball", "toe"]`
- `contact_candidates`: `Heel_L/Foot_L/Ball_L/Toe_L`（右同）+ `Hand_L/Hand_R`
- `end_effectors`: `Hand_L, Hand_R, Ball_L, Ball_R, HeadEnd`

> 脚部三个枢轴（heel/ball/toe）正好对应 05/03 文档里的接触相位与反转脚反解语义。

---

## 15.8 默认角色如何实例化

CST 是**拓扑模板**，每个角色用 Profile 实例化（真实比例/朝向）：

```python
from umf.core import load_cst_template
from umf.profile import CharacterProfile

cst = load_cst_template("core", include_markers=True)      # 30 节点拓扑
prof = CharacterProfile.load("umf-data/profiles/profile.cst_reference_170.fcccf7d6.json")
prof.cst_skeleton   # 1.70m 实例：rest_t/rest_q 为真实比例
prof.morphology     # 身高/性别/四肢/躯干/颈/肩宽/髋宽/指趾标志
```

当前默认参考角色：

| 项 | 值 |
|---|---|
| profile id | `profile.cst_reference_170.fcccf7d6` |
| 身高 / 性别 | 1.700 m / male |
| 体形分类 | broad_shoulder |
| has_fingers / has_toes | **false / true** |
| 关节数 | 30（core） |

---

## 15.9 文件与接口

| 文件 | 内容 |
|---|---|
| `schema/canonical-skeleton.template.json` | CST-1.0 模板（63 关节、tiers、foot_chains、contact_points、morphology_channels） |
| `umf/core.py::load_cst_template(tier, include_markers)` | 加载 core/std/full |
| `umf/profile.py::build_cst_instance` | 把任意源骨架投影成 CST 实例 |
| `umf-data/profiles/*.json` | 具体角色的 Profile（含映射、体形、T-pose） |
| `02-UMF规范与骨架模板.md` | 与 Mixamo/UE5/VRM/Biped/Rigify 的语义映射表 |

---

## 15.10 完整骨架 FBX（full 级，63 关节）

已从模板直接生成一套可用的完整骨架文件（**无网格、无动画、T-pose bind**，Y-up、米）：

| 文件 | 说明 |
|---|---|
| `umf-data/exports/CST_full.fbx` | **完整 63 关节骨骼 FBX**（Y-up、米、无动画、无叶子骨） |
| `umf-data/exports/CST_full.blend` | 同上的 Blender 骨架文件（可直接检查/改） |
| `umf-data/exports/CST_full.json` | 63 关节清单：name/parent/semantic/side/role/tier/rest_t/rest_q/world |
| `umf-data/exports/CST_full_preview.png` | 骨架可视化预览（球=关节，杆=骨） |

**生成与校验**：

```bash
blender -b --factory-startup -P examples/tools/build_cst_fbx.py -- umf-data/exports full
blender -b --factory-startup -P examples/tools/verify_cst_fbx.py -- \
    umf-data/exports/CST_full.fbx umf-data/exports/CST_full.json
```

**实测（Blender 5.1.2 回导）**

| 项 | 结果 |
|---|---|
| 骨骼数 | **63**（= core 30 + 手指 30 + 眼 2 + 颌 1） |
| 分类计数 | 变形骨 55 / 标记点 7 / 根 1 |
| 快捷分组 | fingers 30、eyes 2、jaw 1、feet 8、spine 7 |
| 关节高度 | **1.700 m**（HeadEnd 关节；含末端骨 tail 的包围盒 1.811 m） |
| 关节位置误差 | **0.000000 m**（与 JSON 清单逐关节一致） |
| 坐标/单位 | 回导后单位矩阵、Z-up（Blender）；FBX 内为 Y-up、米 |
| 层级 | `motion_root → Hips → …` 完整保留，手指/眼/颌挂在正确父级下 |

**说明**：

- FBX 只存关节变换（head/矩阵），**bone tail 长度是显示用的**；回导后末端骨 tail 由导入器估算（如 HeadEnd 显示 1.81），不影响关节位置与动画。
- `motion_root`、7 个标记点（HeadEnd/HandEnd/Toe/Heel）的 `use_deform=False`；眼/颌保留为 deform，便于面部扩展。
- 需要"纯变形骨"版本（去掉 root 与标记点）时，可用 JSON 里的 `role` 过滤后重新导出。
- 若要作为 Maya/mGear 的对齐参考，建议配合 13 文档的 `CST_reference` 31 关节版本（含 neck/head 细分），或直接用本 FBX 的 63 关节做吸附。

---

## 15.11 T-pose + 自然微屈 + 贴地版本（推荐默认）

`CST_full.fbx` 是“模板比例 + 完全笔直 T-pose”（脚底在 y=0.14，用于参考/对比）。
**日常使用推荐 `CST_full_tpose_bent.fbx`**：基于实测标准角色（1.696 m），保持 T-pose 但关节有自然微屈、脚掌水平贴地。

| 文件 | 说明 |
|---|---|
| `umf-data/exports/CST_full_tpose_bent.fbx` | **推荐默认**：63 关节、T-pose、微屈、贴地（Y-up、米、无动画） |
| `umf-data/exports/CST_full_tpose_bent.blend` | 可编辑骨架文件 |
| `umf-data/exports/CST_full_tpose_bent.json` | 关节清单 + 默认角度/贴地指标 + 微屈参数 |
| `umf-data/exports/CST_full_tpose_bent_preview.png` | 预览 |

**默认微屈参数（脚本顶部可改）**

| 部位 | 角度 | 说明 |
|---|---:|---|
| 膝 `Calf` | **−6°** | 微屈，避免 IK 奇异；配合踝 +6° 保持脚掌朝向 |
| 踝 `Foot` | 世界空间找平 | 使 heel→ball 水平（sole angle = 0°） |
| 肘 `LowerArm` | **±6°**（绕 Y） | 前臂略向前，左右镜像 |
| 手指 | 4°/节 | 朝掌心微屈（左右镜像） |
| 脊柱 | Spine2 +1° / Spine3 −1° | 轻微曲率，保持整体竖直 |

**实测指标（回导 FBX 校验）**

| 项 | 结果 |
|---|---|
| 骨骼数 | **63**（fingers 30 / eyes 2 / jaw 1 / feet 8） |
| 关节高度 | **1.696 m**（HeadEnd 关节；含末端骨 tail 的包围盒 1.87） |
| 手臂水平（T-pose） | `|HandEnd.y − UpperArm.y| = 0.000 m`（左右） |
| 膝角 | **8.95°**（不再笔直） |
| 肘角 | **6.0°** |
| 脚底最低点 | **0.000 m**（贴地） |
| 脚掌水平 | sole angle **0.0°** |
| 关节位置误差 | 1e-6 m（回导与 JSON 一致） |

**复现命令**

```bash
blender -b --factory-startup -P examples/tools/build_cst_tpose_bent.py -- \
    work/skeleton_joints.json umf-data/exports
```

> 说明：FBX 的 bone tail 仅用于显示，回导后末端 tail 会略超出关节（所以包围盒 1.87 m），关节位置本身是 1.696 m。
