# examples · 参考资产获取与 RigProfile 示例

本目录放的是 **P0 两项前置交付的可执行起点**：
1. `12-参考资产与下载清单.md` 说明从哪下载许可干净的 1.70m 参考人体与反转脚测试绑定；
2. 本目录放两份 **RigProfile 示例**（Maya reverse foot / Blender Rigify）与**控制器发现脚本**。

---

## 文件

| 文件 | 说明 |
|---|---|
| `rigprofile_maya_mgear_reversefoot.json` | mGear（MIT）生成的 Maya 双足绑定，`foot_control.mode = reverse_foot` |
| `rigprofile_blender_rigify.json` | Blender Rigify 生成的绑定，`foot_control.mode = reverse_foot`（Rigify 用 pivot 控制实现脚掌滚动） |
| `tools/inspect_base_mesh.py` | 检查 Human Base Meshes 资产包：对象名/身高/脚底/修改器/朝向建议 |
| `tools/prepare_reference_body.py` | 从资产包提取一个完整身体 → 归一化 1.70m/脚底 Z=0/原点归零 → 另存工作文件 |
| `tools/export_fbx_for_maya.py` | Blender → Maya 的参考 FBX 导出（Y-up、米、不含动画） |
| `tools/discover_blender_rig.py` | 枚举 Blender 骨架/控制骨/自定义属性/NLA，输出 JSON（含世界坐标） |
| `tools/discover_maya_rig.py` | 枚举 Maya 层级/控制器/自定义属性/animLayer，输出 JSON（含世界坐标） |
| `tools/compare_rest_skeletons.py` | 比对两端 rest 骨架，输出差异表（PASS/FAIL） |
| `tools/skeleton_joints.py` | 从 `Skeleton - Realistic` 骨骼网格自动解算关节（PCA 端点 + 椎骨切分） |
| `tools/align_metarig_to_joints.py` | 自动吸附 Rigify metarig → 生成 rig → 自动权重（保留原始 use_connect） |
| `tools/verify_rig.py` | 校验零权重顶点 / DEF 骨误差，并渲染姿态测试图 |
| `tools/rig_control_inventory.py` | 枚举 Rigify 控制骨/自定义属性（生成 RigProfile 用） |
| `tools/export_for_maya.py` | 导出静态网格 + CST 参考骨架 FBX（Y-up/米/无动画） |
| `tools/check_fbx_import.py` | 回导 FBX 校验尺寸、轴向、骨架 |
| `tools/maya_build_cst_reference.py` | Maya 内按 JSON 生成 CST 参考关节（米→cm） |
| `tools/maya_align_guides.py` | dump/plan/apply：把 mGear guide 吸附到 CST 关节（先 plan 后 apply） |
| `tools/maya_smoke_test.py` | mayapy 无头验证：FBX 导入 + CST 参考骨架 + guide 吸附全流程 |
| `tools/blender_export_source.py` | Blender：FBX/Blend → `skeleton.json + motion.npz`（UMF source dir，Z-up→Y-up） |
| `tools/make_test_animation.py` | 给任意 armature 加测试动画（验证 FBX 逐帧导入） |
| `tools/build_cst_fbx.py` | 从 CST 模板生成完整骨架（full=63 关节）并导出 FBX/blend/JSON/预览 |
| `tools/verify_cst_fbx.py` | 回导 FBX 校验骨骼数、层级、关节位置误差 |
| `tools/build_cst_tpose_bent.py` | T-pose + 关节微屈 + 脚掌找平贴地的 63 关节骨架（推荐默认） |

> 完整操作流程见 [13-双DCC绑定实操教程](../13-双DCC绑定实操教程.md)。

> ⚠️ 两份 profile 里的**控制器名是"待核对"的占位**（`confidence` 0.4–0.6）。Rigify 与 mGear 的命名随版本/组件前缀变化，**必须先用发现脚本枚举真实名字，再回填**，不要照抄。

---

## 操作顺序（每步 0.5 天量级）

### 步骤 1：拿 1.70m 参考人体（推荐 MakeHuman + MPFB2）

1. 从 https://makehumancommunity.org/ 安装 MakeHuman 与 MPFB2（资产 CC0，代码 GPL/AGPL）；
2. Blender 中 MPFB2 → Create Human → **Measurements → Height = 1.700 m**；
3. Create Rig（标准骨架）→ 检查蒙皮权重；
4. 导出 `reference_human_170.fbx`（Y-up、米、T-pose、无动画）；
5. 跑发现脚本：
   ```bash
   blender -b reference_human_170.blend -P tools/discover_blender_rig.py -- reference_human_170.json
   ```
6. 据此写 `SkeletonProfile.reference_170.json`（语义映射 + 局部轴 + 骨长 + 体形）。

### 步骤 2：Maya 反转脚测试绑定（mGear，MIT）

1. 安装 mGear 4：https://github.com/mgear-dev/mgear_dist ；
2. Shifter → Biped 指南 → 双腿 `leg_2jnt_01`（或 `leg_3jnt_01`）+ `foot_bk_01` → Build；
3. 保存 `.ma` 并导出 `mgear_biped_reversefoot.fbx`；
4. 枚举控制器：
   ```python
   # mayapy
   mayapy tools/discover_maya_rig.py -- mgear_biped.json
   ```
5. 把真实名字回填 `rigprofile_maya_mgear_reversefoot.json` 的 `joint_map` 与 `foot_control.controls`。

### 步骤 3：Blender Rigify 测试绑定

1. Blender 添加 `Human` metarig → 对齐身高 1.70 → Generate；
2. 跑 `discover_blender_rig.py`，重点确认：`foot_ik.L` / `foot_roll.L` / `toe_ik.L` / `thigh_fk.L` 等是否存在；
3. 回填 `rigprofile_blender_rigify.json`；
4. 用一份 UMF 动作跑"写层 → 回读 → 三点误差"。

### 步骤 4：CI 夹具（建议）

mGear/Rigify 都要宿主软件，CI 跑不动。用 CST 的 `Foot/Ball/Toe/Heel` 生成一个 **10 骨最小反转脚 rig**（`.ma` + `.blend`），作为反解算法的单元测试夹具，不依赖第三方绑定。

---

## 回写验证清单（反转脚必查）

| # | 检查 | 判据 |
|---|---|---|
| 1 | 三点世界位置（Heel/Ball/Toe） | 接触窗口内误差 <5 mm |
| 2 | 支撑点不动 | 接触窗口内支撑点速度 <2 cm/s |
| 3 | roll 范围 | 不超过 `foot_control.roll_attributes[].range_deg` |
| 4 | IK/FK 一致 | 切换后无翻转、roll 值不被重置（mGear 已知问题） |
| 5 | 回读 | 层求值后的最终骨架 vs 求解目标：位置 <1 mm、角度 <0.5° |
| 6 | 幂等 | 连续 apply 两次，层数/曲线不变 |
| 7 | 破坏性 | base 层 key 数、约束数、节点属性零变更 |

---

## 回填字段对照

| 发现脚本输出 | 填到 profile 的哪里 |
|---|---|
| `controller_candidates.ik/pole/roll` | `foot_control.controls`、`joint_map[].target.node` |
| `bones[].rest_matrix` | `SkeletonProfile.local_axis` + `target_rig.rest_pose_hash` |
| `bones[].custom_props` | `foot_control.roll_attributes[].name`、`layer.style_param_slots` |
| `nla_tracks` / `anim_layers` | `dcc_specific`、`layer.blend_mode` |
| `unit_scale` / `units` | `target_rig.unit_scale_to_m` |

---

## 注意

- **许可**：Rigify（GPL，工具输出可随资产走）、mGear（MIT）、MakeHuman/MPFB2 资产（CC0）、Rain（CC-BY 4.0 需署名）。Advanced Skeleton 免费版、Mixamo、UE Mannequin、SMPL 系**不能**用于产品测试资产。
- **命名**：不要相信本文里的控制名，一律以发现脚本输出为准。
- **单位**：Maya 默认 cm（位移 ×100），Blender 默认 m；导出 FBX 统一 Y-up + 米。
