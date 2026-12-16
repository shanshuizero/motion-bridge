# 18 · MetaHuman 基础骨架 → CST 标准骨架：多维度拆解与初始 Pose 决策

> 输入：`D:\cursor_work\transform_animation\metahuman\base_body\metahuman_base_joints.fbx`（UE 5.7.4 MetaHuman 导出，2026-11-17）
> 工具：Blender 5.1.2 无头导入 + `umf` 核心库；数据：`umf-data/metahuman/metahuman_cst_analysis.json`
> 产出骨架：`umf-data/exports/metahuman/CST_metahuman_tpose.fbx` / `CST_metahuman_apose.fbx`

---

## 18.1 结论摘要

| 问题 | 结论 |
|---|---|
| 能否映射到 CST？ | 能，**63/63 关节全部映射**（core 30 + 手指 30 + 面部 3） |
| MetaHuman 默认 Pose 是什么？ | **对称 A-pose**：上臂下垂 **54.86°**、肘弯 **39.17°**、膝弯 **5.13°**、脊柱近直（1.94°） |
| 默认 A-pose 能直接作为 retarget 初始 Pose 吗？ | **能，但只作为“源骨架 bind”**；不建议作为 CST 的 canonical rest |
| CST 标准骨架的初始 Pose | **推荐 T-pose 作为 canonical rest**；每个源骨架保留自己的 native bind（MetaHuman 用 A-pose） |
| 为什么 | rest-relative 公式下两者数学等价；T-pose 让跨源映射/测量/校验/自动生成更统一；A-pose 保留用于源动画与蒙皮 |
| 代价/风险 | 5 spine→3、2 neck→1、843 面部→3、26 twist/8 corrective 不映射；A→T 存在 55°/39° 常量旋转，需 roll/twist 对齐 |

---

## 18.2 数据与方法（两个关键坑）

1. **FBX 导入 bug**：Blender 5.1 的 FBX 导入器在 `blam_read_light` 里访问已移除的 `lamp.cycles.cast_shadow`，导致导入失败。已用运行时 monkey-patch 绕过（`umf-data/metahuman/patch_fbx_light.py`），不影响骨架数据。
2. **rest 与 pose 不是同一空间**：该 FBX 的 armature rest 骨架整体偏移约 **1.6 m**（rest 骨盆 y≈−66.8 cm，pose 骨盆 y≈+93.5 cm），但两者是同一 A-pose 几何的两种表达。**必须使用 pose（第 1 帧）坐标作为源 bind/默认姿态**，不能直接用导入后的 rest。

实测：FBX 含 1 个 armature（`joints_grp`，**1185 骨骼**）+ **466 个网格**；单位 cm；pose 坐标轴为 **X 左右（左正）、Y 上、Z 前**；转换为 UMF 后脚底落到 y=0。

> **骨架图与坐标约定（重要）**：本报告所有骨架截图/坐标均取自 **pose（第 1 帧）**，不是导入后的 rest。
> rest 仅用于绑定矩阵；该文件 rest 与 pose 相差约 1.6 m，混用会导致“骨架图与源文件不一致”（本图已按 pose 重新渲染修正）。
>
> 参考渲染：`umf-data/metahuman/check/pose_front.png` / `pose_side.png`（pose 帧 A-pose 骨架）
> 对比图：`umf-data/metahuman/pose_compare.png`

---

## 18.3 源骨架多维度拆解

### 18.3.1 规模与分类

| 类别 | 数量 | 说明 |
|---|---:|---|
| 身体核心 | 26 | root/pelvis/spine_01..05/neck_01..02/head + 四肢主链 |
| 身体辅助 | 50 | upperarm_bck/fwd/in/out、bicep/tricep、thigh_fwd/bck、knee 等 |
| 扭转骨 twist | 26 | upperarm/lowerarm/thigh/calf_twist_01/02（左右） |
| 修正骨 corrective | 8 | upperarm/lowerarm/thigh/calf_correctiveRoot |
| 手指核心 | 30 | thumb/index/middle/ring/pinky × 01..03 × 左右 |
| 手指辅助 | 192 | metacarpal、bulge、half、in/out、mcp/pip/dip、palm 等 |
| 脚趾/脚掌 | 22（命名含 ball/toe） | ball + 5 趾 × 2 节 × 左右 |
| 面部 | 843 | FACIAL_*（眼睑、嘴、舌、下颌、耳朵等）+ CTRL_* 辅助 |
| **合计** | **1185** | |

### 18.3.2 身体核心层级（简化）

```text
root
└─ pelvis
   ├─ spine_01 ─ spine_02 ─ spine_03 ─ spine_04 ─ spine_05
   │  ├─ neck_01 ─ neck_02 ─ head
   │  │            └─ FACIAL_C_FacialRoot / FACIAL_*（843）
   │  ├─ clavicle_l ─ upperarm_l ─ lowerarm_l ─ hand_l ─ 手指(15 主链/手)
   │  └─ clavicle_r ─ upperarm_r ─ lowerarm_r ─ hand_r
   ├─ thigh_l ─ calf_l ─ foot_l ─ ball_l ─ 5 趾 × 2 节
   └─ thigh_r ─ calf_r ─ foot_r ─ ball_r ─ 5 趾 × 2 节
```

### 18.3.3 单位、坐标与对称性

| 项 | 值 |
|---|---|
| 单位/缩放 | 源 cm，转换后米；armature 对象 scale 0.01 |
| 坐标约定 | pose 空间：X 左右（左 +）、Y 上、Z 前 |
| 对称性 | 166 对 `_l/_r`，x 镜像误差最大 **0.0008 m** → **完全对称** |
| 身高（头骨顶） | **1.6885 m**；CST 体形测量 **1.7085 m** |

### 18.3.4 关键长度与比例

| 部位 | 长度(m) | 占身高 |
|---|---:|---:|
| 大腿 Thigh | 0.4477 | — |
| 小腿 Calf | 0.3969 | — |
| 全腿 | 0.8446 | 49.4% |
| 上臂 UpperArm | 0.2692 | — |
| 前臂 LowerArm | 0.2502 | — |
| 全臂 | 0.5194 | 30.4% |
| 脊柱（CST 3 段） | 0.5365 | 31.4% |
| 颈（CST 1 段） | 0.1052 | 6.2% |
| 头（CST 头段） | 0.1208 | 7.1% |
| 肩宽（UpperArm 间距） | 0.3896 | 22.8% |
| 髋宽（Thigh 间距） | 0.2120 | 12.4% |
| 足（Foot→Ball） | 0.1698 | 9.9% |

### 18.3.5 默认 Pose（A-pose）实测角度

| 角度 | 左 | 右 |
|---|---:|---:|
| 上臂相对水平（下垂角） | **54.86°** | **54.86°** |
| 肘弯（180°−上肢夹角） | **39.17°** | 39.17° |
| 膝弯 | **5.13°** | 5.13° |
| 锁骨相对水平 | 8.78° | 8.78° |
| 脊柱总倾角（相对竖直） | 1.94° | — |
| 颈相对竖直 | 13.73° | — |
| 脚相对水平 | −24.29° | −24.26° |

> 即：**默认 Pose = 对称 A-pose（手臂下垂约 55°、肘部弯曲 39°、膝盖微屈 5°）**。

---

## 18.4 映射到 CST 标准骨架

### 18.4.1 映射策略

| CST | MetaHuman | 说明 |
|---|---|---|
| motion_root | 合成 (0,0,0) | 源 root 异常偏移，不直接使用 |
| Hips | pelvis | |
| Spine1 / Spine2 / Spine3 | spine_01 / spine_03 / spine_05 | 5 段脊柱 → 3 段（spine_02/04 不单独映射） |
| Neck | neck_01 | 2 段颈 → 1 段（neck_02 不映射） |
| Head | head | |
| HeadEnd | FACIAL_C_Skull（头骨顶） | 标记点 |
| Clavicle_L/R | clavicle_l/r | |
| UpperArm / LowerArm / Hand | upperarm / lowerarm / hand | |
| HandEnd_L/R | middle_01_l/r（掌指关节） | 标记点 |
| Thigh / Calf / Foot | thigh / calf / foot | |
| Ball_L/R | ball_l/r | |
| Toe_L/R | middletoe_02 tail（中趾尖） | 标记点 |
| Heel_L/R | 合成（脚踝后 7 cm、贴地） | 标记点 |
| 手指 ×30 | thumb/index/middle/ring/pinky ×01..03 | 与 CST `std` 级一一对应 |
| Eye_L/R | FACIAL_L_Eye / FACIAL_R_Eye | CST `full` |
| Jaw | FACIAL_C_Jaw | CST `full` |

**未映射的辅助结构**：spine_02/04、neck_02、50 身体辅助、26 twist、8 corrective、192 手指辅助、840 面部细节；见 18.6 限制。

### 18.4.2 CST A-pose 关键坐标（m，UMF：X 左 / Y 上 / Z 前）

| 关节 | 位置 |
|---|---|
| Hips | (0, 0.9258, 0.0241) |
| Spine1 / Spine2 / Spine3 | (0, 0.9683, 0.0226) / (0, 1.1127, 0.0459) / (0, 1.3847, 0.0085) |
| Neck / Head | (0, 1.4987, −0.0113) / (0, 1.6012, 0.0120) |
| Clavicle_L | (0.0154, 1.4406, −0.0159) |
| UpperArm_L / LowerArm_L / Hand_L | (0.1948, 1.4129, −0.0241) / (0.3496, 1.1928, −0.0179) / (0.4659, 1.0420, 0.1444) |
| Thigh_L / Calf_L / Foot_L | (0.1060, 0.9120, 0.0275) / (0.1303, 0.4649, 0.0278) / (0.1467, 0.0699, −0.0072) |
| Ball_L / Toe_L / Heel_L | (0.1654, 0.0001, 0.1465) / (0.1961, 0.0329, 0.1793) / (0.1383, 0, −0.0766) |

### 18.4.3 转 T-pose：需要施加的旋转

| 关节 | 局部旋转（A→T） | 说明 |
|---|---:|---|
| UpperArm_L/R | **54.897° / 54.896°** | 上臂从下垂抬到水平 |
| LowerArm_L/R | **39.167° / 39.165°** | 肘部伸直 |
| Hand_L/R | **36.591° / 36.613°** | 手腕跟随手臂方向拉平 |
| 世界空间累计 | UpperArm 54.9° / LowerArm 65.3° / Hand 100.8° | 手末端的累计变化 |

T-pose 下：`LowerArm_L = (0.4639, 1.4129, −0.0241)`、`Hand_L = (0.7141, 1.4129, −0.0241)`，手臂水平（dy=0）。

### 18.4.4 体形测量（A/T 一致，长度不变）

| 指标 | 值 |
|---|---|
| 身高 | 1.7085 m |
| 指/趾/面 | has_fingers = true、has_toes = true、has_face = true |
| 体形分类 | broad_shoulder |
| 腿/臂/躯干/颈/头/肩/髋/足 | 见 18.3.4 |

### 18.4.5 生成文件

| 文件 | 说明 |
|---|---|
| `umf-data/metahuman/metahuman_cst_analysis.json` | 全部拆解数据（源/映射/A/T 位置/角度/测量） |
| `umf-data/exports/metahuman/CST_metahuman_tpose.fbx` | **CST 标准骨架（T-pose，MetaHuman 比例，63 关节）** |
| `umf-data/exports/metahuman/CST_metahuman_apose.fbx` | 同一骨架的 A-pose 版本（对照） |
| `umf-data/exports/metahuman/CST_metahuman_tpose_front/side.png` | T-pose 预览 |
| `umf-data/metahuman/pose_compare.png` | MetaHuman A-pose（pose 帧）vs CST T-pose 对比图 |
| `umf-data/metahuman/check/pose_front.png` / `pose_side.png` | **pose 帧**骨架正/侧视图（与源文件姿态一致） |

---

## 18.5 初始 Pose 决策：A-pose 还是 T-pose？

### 18.5.1 数学事实：world 姿态与 rest 选择的关系

我们的 rest-relative 传递公式：

```text
src:  world = T(root) · Π [ rest_q_src · local_src ]
cst:  local_cst = conj(rest_q_src) ⊗ src_local
      world_cst = rest_q_cst · local_cst = rest_q_cst · conj(rest_q_src) · src_local
```

只要 `rest_q_cst` 与 `rest_q_src` 记录正确，**最终 world 姿态与“CST rest 选 A 还是 T”无关**——A/T 的差异会被 rest_q 补偿。因此选择的关键不在“数学正确性”，而在：

1. 映射/测量/校验是否方便、统一；
2. 跨不同源骨架（T-pose 的 Mixamo/CMU/BVH、A-pose 的 UE/MetaHuman、其它 30–60° 的绑定）是否稳定；
3. 局部轴/roll/twist 的可解释性与解算质量；
4. 与 DCC 目标 rig 的 bind pose 如何衔接。

### 18.5.2 用 A-pose 作为 canonical rest

**优点**
- MetaHuman/UE 原生一致：源和目标都是 A-pose 时，常量旋转为 0，局部旋转值更“接近动画”。
- 肩部蒙皮/形变更自然（若这套 CST 还要用于蒙皮/写回）。
- 直接复用 MetaHuman 的测试动画时，视觉偏差最小。

**缺点**
- A-pose 的“A 角度”不统一：不同 rig 常见 30°/45°/55°/60°，canonical 方向不唯一，自动映射与姿态比较需要每源归一化。
- 左右验证、T-pose 数据（Mixamo、CMU、大部分 BVH）来的时候需要额外常量旋转；若 roll/twist 不一致会放大误差。
- 对“任意骨架结构动画数据”的目标不够通用。

### 18.5.3 用 T-pose 作为 canonical rest

**优点**
- 肢体方向统一为 ±X、腿竖直、脚水平，自动映射/测量/可视化/校验最简单。
- 与 Mixamo、CMU BVH、多数动捕库的 T-pose 一致，跨源数据无需先做 pose 归一化。
- CST 模板本身是 T-pose 语义；现有 `derive_tpose`/profile/测量工具链都是按 T-pose 设计的。
- 作为“标准记录”时，左右对称、轴对齐、便于定义 IK pole/aim 方向。

**缺点**
- 从 MetaHuman/UE 的 A-pose 源转 T-pose 需要常量旋转（本文件：上臂 54.9°、肘 39.2°、手 36.6°）；如果 roll/twist 不对齐，常量旋转会转化为扭转误差。
- 若把 T-pose 直接当作蒙皮 bind（例如重绑 MetaHuman mesh），肩部形变可能不如 A-pose；但本项目只把 T-pose 当作 **retarget 中间层**，不改变 MetaHuman 自身 bind。

### 18.5.4 决策建议（可执行）

| 层面 | 采用 |
|---|---|
| **CST canonical rest（映射记录/测量/校验/跨源统一）** | **T-pose** |
| **MetaHuman 源骨架 bind（动画作者空间）** | **保留原生 A-pose**（54.86°/39.17°/5.13°） |
| **目标 DCC rig bind** | 保留目标 rig 自己的 bind（Rigify/mGear/UE 等），不强制 T |
| **重定向计算** | rest-relative：`delta = conj(src_bind) · anim_local` → `cst_local = cst_rest · delta`（或反向往回写） |
| **MetaHuman 专用快速路径** | 可提供 `pose_variant: "A"` 的 profile，canonical rest 直接用 A-pose，用于“只吃 UE/MetaHuman 动画”的场景 |

**一句话：CST 标准骨架记录成 T-pose；MetaHuman 的默认 A-pose 作为“源 bind pose”记录并保留，不要为了统一而把 MetaHuman 的 bind 改成 T-pose。**

### 18.5.5 Profile 需要记录的信息（建议扩展）

```json
{
  "source": {
    "bind_pose": "A-pose",
    "bind_angles_deg": { "shoulder_down": 54.86, "elbow_bend": 39.17, "knee_bend": 5.13 },
    "coordinate": { "up": "Y", "forward": "Z", "unit": "m", "handedness": "right" }
  },
  "canonical": {
    "rest_pose": "T-pose",
    "rest_source": "CST-1.0"
  },
  "bind_to_canonical": {
    "UpperArm_L": { "axis": "...", "angle_deg": 54.897 },
    "LowerArm_L": { "axis": "...", "angle_deg": 39.167 },
    "Hand_L": { "axis": "...", "angle_deg": 36.591 }
  }
}
```

### 18.5.6 校验清单

- **T-pose canonical**：手臂水平（|HandEnd.y − UpperArm.y| < 1 cm）、脚底 y≈0、脚掌水平、脊柱竖直、左右镜像 x 和≈0。
- **A-pose source bind**：肩下垂 54.86°、肘弯 39.17°、膝弯 5.13°、左右对称（x_sum < 1 mm）。
- **映射**：63/63 覆盖；5 spine→3、2 neck→1 为已知损失。

---

## 18.6 限制与风险

1. **脊柱 5→3 / 颈 2→1**：spine_02/04、neck_02 不映射，躯干弯曲细节会丢失；MetaHuman 级精度建议扩展 CST 为 `spine5 + neck2` 变体。
2. **面部 843 骨**：CST full 只有 Eye_L/R + Jaw 3 个；面部动画不在本链路范围。
3. **辅助骨**：26 twist + 8 corrective + 50 body helper + 192 手指辅助不映射；高保真蒙皮/扭转需要额外方案（扭转分配、corrective 烘焙或扩展 profile）。
4. **FBX rest 偏移**：该文件 rest 与 pose 差约 1.6 m；必须用 pose 帧作为源 bind，导入后不要直接拿 rest 当动画参考。
5. **Blender 5.1 FBX 灯光导入 bug**：需要 monkey-patch 才能导入（脚本已提供）。
6. **手指辅助**：MetaHuman 每指有 metacarpal/多段辅助；CST std 只取 3 段主链，手指细节会简化。
7. **单位/缩放**：源为 cm、armature scale 0.01；导出/写回时必须统一单位与缩放。

---

## 18.7 下一步

1. 用 `CST_metahuman_tpose.fbx` + `metahuman_cst_analysis.json` 生成 MetaHuman 的 **CharacterProfile**（source bind = A-pose，canonical = T-pose）。
2. 跑一组真实动画验证：MetaHuman 自身动画（A-pose 源）+ Mixamo/CMU（T-pose 源），比较 rest-relative 结果与回写。
3. 视需要扩展 CST：`spine5`/`neck2`、twist/corrective 通道、手指辅助。
4. 对肩/肘常量旋转做 roll 对齐（aim+twist）与误差量化，决定是否需要 per-source twist 校准。

---

### 附：可复现命令

```bash
# 1) 修补 Blender 5.1 FBX 灯光导入 bug 后分析
blender -b --factory-startup \
  --python umf-data/metahuman/patch_fbx_light.py \
  --python examples/tools/metahuman_to_cst.py -- \
  "D:/cursor_work/transform_animation/metahuman/base_body/metahuman_base_joints.fbx" \
  umf-data/metahuman/metahuman_cst_analysis.json

# 2) 生成 CST T/A-pose FBX 与预览
blender -b --factory-startup -P examples/tools/build_cst_from_metahuman.py -- \
  umf-data/metahuman/metahuman_cst_analysis.json umf-data/exports/metahuman
```
