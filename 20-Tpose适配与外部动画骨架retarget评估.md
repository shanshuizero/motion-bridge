# 20 · T-pose 适配与外部动画骨架 retarget 评估

> 评估对象：
> - `umf-data/exports/metahuman/MetaHuman_full_Tpose.fbx`（MetaHuman 1185 骨骼全量 T-pose）
> - `E:\work\animation\kelly_rig.FBX`（56 骨骼 + 151 帧动画，无网格/蒙皮）
> - `E:\work\animation\export_error\GroupAnim_Yinyang24_Female.FBX`（ASCII FBX；37 骨骼 + 221 帧动画，无网格/蒙皮）
>
> 结论：**MetaHuman_full_Tpose 左右对称，可作为手臂/躯干的 T-pose 目标；但严格来说不是“标准 T-pose”**（腿保留 5.13° 膝弯、脚保留 bind 角）。两个外部动画骨架都能解析、映射到 CST core 并转换为 UMF，但都需要**归一化 + 逐源 Profile + 部分人工映射**，不是即插即用。

---

## 20.1 MetaHuman_full_Tpose 的对称性与标准性

| 项 | 实测 |
|---|---|
| 骨骼数 | 1185（全部记录；含 face/helpers） |
| 对称性 | 332 对 `_l/_r`；lateral 轴 = X；镜像平面偏移 0.00007 m；**非 lateral 最大差 0.00101 m（约 1 mm）** |
| 手臂 | 上臂相对水平 0°；肘关节 180°（伸直）→ 标准 T 手臂 |
| 腿 | 大腿相对水平 86.89°（离竖直约 **3.11°**）；膝弯 **5.13°** |
| 脊柱 | 相对竖直 1.03° |
| 脚 | 保留 A-pose bind 的脚掌角（非严格水平） |

**判定**：
- ✅ **左右对称**（1 mm 级），用于左右匹配/镜像没有问题；
- ⚠️ **不是严格标准 T-pose**：它是“**手臂水平 + 腿/脚保留 A-pose bind**”的混合 T-pose。
- 对跨骨架**位置匹配**来说，腿部 3°~5° 的常量差会引入固定偏差；对 **rest-relative retarget 数学**来说可以补偿，但做“骨骼位置对齐/可视化匹配”时不如严格 T-pose。

> 建议：如果目标是“其他绑定骨架都能对齐到这个 T-pose”，应生成**严格 T-pose**（腿竖直、脚掌水平贴地、手指伸直/掌心向下）。当前文件可以作为“手臂 T-pose”的 canonical 目标；严格版本建议单独生成。

---

## 20.2 kelly_rig.FBX（Biped/Mixamo 混合命名）

| 项 | 实测 |
|---|---|
| 对象 | 1 armature，**0 mesh / 0 skin**（骨架 + 动画） |
| 骨骼数 | 56（含 hair 辅助骨） |
| 根 | `Bip001 Pelvis`；armature scale 0.01 |
| 动画 | actions 1–151 帧（30 fps） |
| 绑定姿态 | **A-pose**：肩下垂 38.7°、肘弯 9.35°、膝弯 5.46°、大腿离竖直 4.14°、脊柱 0.37° |
| 左右 | 左右角度一致（对称） |
| 命名 | `LeftShoulder/LeftArm/LeftForeArm/LeftHand`、`LeftUpLeg/LeftLeg/LeftFoot/LeftToeBase`、`Spine/Spine1`、`Neck/Head`、`Bip001 L/R ...Nub`、`Hair_*` |

**自动映射（CST core 30）**：**23/30**
- 已映射：Spine1/Spine3、Hips、Neck、Head、Clavicle、UpperArm、LowerArm、Hand、Thigh、Calf、Foot、Ball、Toe；
- 缺失：Spine2（由插值合成）、HeadEnd（合成）、Heel（合成）、Ball/Toe 部分按标记合成；
- 手指：仅有 `HandThumb1/2`、`HandIndex1/2` 与少量 Nub，**不足 CST std 的 15 关节/手**，手指只能部分映射；
- 未映射：Hair 辅助骨、Nub 末端。

**实测转换**：已导出 source dir → profile（profile.kelly.79d22738）→ UMF 151 帧 → `validate OK`。  
但 profile 的体形测量显示 thigh 0.212、shin 0.185（源骨架单位/比例需要校准），style 指标也异常（stance 2033），说明**单位/缩放/接地需要先归一化**。

---

## 20.3 GroupAnim_Yinyang24_Female.FBX（ASCII FBX，Maya 风格骨架）

| 项 | 实测 |
|---|---|
| 格式 | **ASCII FBX**；Blender 5.1 不支持导入 → 用 Maya 2024 `FBXExport` 转二进制后再分析 |
| 对象 | 1 armature，**0 mesh / 0 skin**（骨架 + 动画） |
| 骨骼数 | 37（Blender 导入）/ 38（Maya joint 计数） |
| 动画 | Blender：1–221 帧；Maya：369 条 animCurve；导入后多个 action |
| 绑定姿态 | **不是干净的 T/A-pose**：肩 41.5°/43.7°、肘弯约 86°、左右差约 2.2°；手臂/腿位置像 posed/anim 姿态，且整体悬空约 4.8 m（cm 单位偏移） |
| 命名 | `bone_Hips/Spine/Spine1/Neck/Head`、`bone_LeftClav/LeftArm/LeftForeArm/LeftHand`、`bone_LeftLegUpper/LeftLeg/LeftAnkle/LeftToe`、`bone_Left_Finger01/02...`、`Bip01 L/R ForeTwist` |
| 辅助 | 4 根 twist；3 指 × 2 节/手（不完整 15 关节手） |

**自动映射（CST core 30）**：**21/30**
- 已映射：Hips、Spine1/Spine3、Neck、Head、Clavicle、UpperArm、LowerArm、Hand、Thigh、Calf、Foot、Toe；
- 缺失：Spine2（合成）、HeadEnd/Heel/Ball（合成）、部分 Toe/Ball；
- 未映射：12 根手指骨、4 根 ForeTwist。

**实测转换**：转二进制后导出 source dir → profile → UMF 221 帧 → `validate OK`；但 style 出现 `lean 80° / stance 217816`，说明**坐标系/接地/root 位置严重需要归一化**（源骨架悬空、单位 cm、bind 姿态本身不标准）。

---

## 20.4 能否适配 T-pose 并 retarget？

### 可行性结论

| 目标 | 结论 |
|---|---|
| 只做**动作重定向**（skeleton motion） | ✅ 可以；两个文件都已成功导出 source dir、映射 core、转 UMF 并通过 validate |
| 直接“即插即用” 
| ❌ 不行；需要逐源归一化、Profile 与人工映射 |
| 作为 **MetaHuman T-pose 目标** | ✅ 可以；当前 T-pose 对称，core 映射可用；建议严格 T-pose 提高位置匹配质量 |
| 完整蒙皮/动画写回验证 | ⚠️ 这两个 FBX **没有 mesh/skin**，无法验证蒙皮；需要带网格的版本或另外绑定 |

### 必要条件（缺一不可）

1. **单位/缩放/接地归一化**：kelly scale 0.01 且比例异常（thigh 0.21）；yinyang 悬空 4.8 m、cm 单位 → 必须先统一到米、脚底 y=0。
2. **Bind pose 捕获**：kelly 是 A-pose（38.7°/9.35°/5.46°）；yinyang 的 bind 不标准，需确认 FBX 的 bind/rest 或手工定义 rest，不能拿动画帧当 bind。
3. **逐源 Profile 映射**：自动映射 core 23/30（kelly）、21/30（yinyang）；Spine2、HeadEnd、Heel、Ball 需要合成；手指模块不完整（kelly 4 个、yinyang 12 个），CST std 30 不能全映射。
4. **动画导出**：用 `blender_export_source.py` 输出 `skeleton.json + motion.npz`（yinyang 需先 Maya 转二进制）。
5. **目标 Profile**：MetaHuman T-pose 作为 target rest；写回时按目标 rig 的 slot/rest_q 反算。

### 与 MetaHuman T-pose 的匹配方式

- **数学上**：retarget 用 rest-relative：
  `delta = conj(src_rest_q) ⊗ src_local`，`cst_local = cst_rest_q ⊗ delta`。
  所以源 A-pose/非标准 bind 不需要先“摆成 T-pose 再烘焙”；只要 bind 记录正确，动作可以正确重定向到 T-pose 的 CST。
- **工程上**：为可视化/自动映射，把 CST canonical 设为 T-pose；源保持自己的 bind。当前 MetaHuman T 的腿部常量差（膝盖 5.13°、大腿 3.11°）会在 CST/目标位置比较中体现，但不影响 world 姿态正确性。

---

## 20.5 建议的执行流程

```text
源 FBX
  ├─ (ASCII) Maya: 转二进制 FBX
  ├─ Blender: 导出 source dir（skeleton.json + motion.npz）
  ├─ 归一化：单位→m、脚底→0、轴向、根位置
  ├─ auto_map + 人工修正（Spine2/Heel/Ball/手指）
  ├─ build profile（source bind = 原生 A/rest；canonical = T-pose）
  └─ convert → UMF（CST core 30）

UMF（源动作，CST canonical）
  └─ 目标 Profile（MetaHuman T / 其他 rig）
       └─ 写回 DCC 控制器 / 导出动画
```

已实测命令：

```bash
# kelly（二进制 FBX）
blender -b --factory-startup -P examples/tools/blender_export_source.py -- \
  "E:/work/animation/kelly_rig.FBX" umf-data/retarget_check/kelly_src 30
python -m umf profile build --source-dir umf-data/retarget_check/kelly_src --name kelly --height 1.7
python -m umf convert --source-dir ... --profile ... --out umf-data/retarget_check/kelly.umf
python -m umf validate --umf umf-data/retarget_check/kelly.umf

# yinyang（ASCII -> Maya 二进制 -> Blender）
mayapy umf-data/retarget_check/maya_export_yinyang2.py -- \
  "E:/work/animation/export_error/GroupAnim_Yinyang24_Female.FBX" \
  umf-data/retarget_check/yinyang_binary.fbx
blender ... blender_export_source.py -- yinyang_binary.fbx yinyang_src 30
python -m umf profile build --source-dir yinyang_src ...
```

---

## 20.6 实测产物

| 文件 | 内容 |
|---|---|
| `umf-data/retarget_check/metahuman_tpose.json` | MetaHuman T-pose 骨骼/对称性/角度检查 |
| `umf-data/retarget_check/kelly.json` | kelly 骨架/动画/角度检查 |
| `umf-data/retarget_check/yinyang.json` | yinyang（转二进制后）检查 |
| `umf-data/retarget_check/kelly_src/` | kelly source dir（skeleton + motion） |
| `umf-data/retarget_check/yinyang_src/` | yinyang source dir |
| `umf-data/retarget_check/kelly.umf` / `yinyang.umf` | 转 CST 后的 UMF（validate OK） |
| `umf-data/profiles/profile.kelly.*.json` / `profile.yinyang.*.json` | 两个源的 Profile |
| `motion-bridge/examples/tools/inspect_retarget_candidates.py` | 通用骨架/动画检查工具 |
| `umf-data/retarget_check/maya_export_yinyang2.py` | ASCII FBX -> Maya 二进制导出 |

---

## 20.7 限制与下一步

1. **严格 T-pose**：已生成（见 20.8）；当前 MetaHuman 原始 T 文件仍保留，严格版用于跨 rig 位置匹配。
2. **单位/接地归一化**：kelly 的 profile 腿长异常、yinyang style 崩坏，都说明需要先做归一化再建 Profile；已提供 `umf profile normalize` 工具（见文档 21）。
3. **部分映射**：两个源都缺完整手指链；CST `fingers` 模块可关闭或只映射已有手指。
4. **蒙皮缺失**：两个 FBX 都没有 mesh/skin，当前只能验证 motion retarget；完整蒙皮/写回需要带网格的资产。
5. **目标写回**：需要为 MetaHuman T 建立 target profile，再做 CST→目标控制器的反算（本仓库已有 RigProfile schema，待实现）。

---

## 20.8 严格 T-pose（已生成）

生成脚本：`examples/tools/build_strict_tpose.py`（从 `metahuman_cst_modules.json` 的 A-pose 重新 aim）。

| 文件 | 内容 |
|---|---|
| `umf-data/exports/metahuman/MetaHuman_strict_Tpose.fbx` | 全量 **1185 骨骼** 严格 T-pose（1,133,116 bytes） |
| `umf-data/exports/metahuman/CST_metahuman_strict_Tpose.fbx` | CST **63 关节**严格 T-pose（66,652 bytes） |
| `umf-data/exports/metahuman/strict_tpose.json` | 严格 T 世界位置/旋转 + 指标 |

指标（构建脚本实测）：

| 项 | 严格 T |
|---|---|
| 肩下垂 | 0.0°（左右） |
| 肘弯 | 0.0° |
| 大腿离竖直 | 0.0° |
| 膝弯 | 0.0° |
| 脚底最低点 | 0.0 m |
| 对称性 | 332 对；非 lateral 最大差 **0.00103 m**；lateral 和最大差 **0.00055 m** |

> 说明：脚保留 MetaHuman 的自然踝-脚掌角（脚底贴地），没有强行把脚掌转成完全水平；手指保留 bind 曲度。若需要“脚掌完全水平/手指伸直”，可在此基础上再做一次 foot/finger aim。

---

## 20.9 kelly → MetaHuman strict T 的实际 retarget 样例

已执行完整链路：

```text
kelly_rig.FBX
  -> Blender 导出 source dir（56 骨，151 帧）
  -> umf profile normalize（1.0586m -> 1.7m，23/30 映射，补 Spine2/HeadEnd/Heel）
  -> kelly 动画 apply_animation -> CST 30 local rotations
  -> aim retarget 到 CST_metahuman_strict_Tpose（CST 30）
  -> UMF + 对比预览
```

| 项 | 结果 |
|---|---|
| 帧数 | 151（30fps） |
| 重定向方法 | 逐骨 aim（源子关节方向 → 目标子关节方向） |
| 方向误差 mean | **0.423°** |
| 方向误差 p95 | **3.667°** |
| 方向误差 max | **5.694°** |
| 输出 UMF | `umf-data/retarget_check/kelly_to_metahuman_t.umf`（validate OK） |
| 对比预览 | `umf-data/retarget_check/kelly_to_metahuman_t_preview.png` |
| 指标 JSON | `umf-data/retarget_check/kelly_to_metahuman_t.json` |

对比图说明：蓝色为 kelly 源姿态，橙色为 MetaHuman strict T 目标姿态（按目标骨长重建）；两者逐骨方向对齐，肢体长度/肩宽按目标 MetaHuman 比例显示。该样例只覆盖 CST **core 30**；手指/face/helpers 未参与（kelly 只有部分手指链）。

### 为什么用 aim 而不是 copy local rotation

- 源 kelly 是 **A-pose bind**，目标 MetaHuman strict T 是 **T-pose rest**；
- 直接复制 local rotation/rest delta 会让目标保持在 T 或产生 ~90° 偏差；
- 逐骨 aim 到源动画的**世界方向**，可以跨不同 bind/rest 正确复现动作，同时保留目标骨长。
