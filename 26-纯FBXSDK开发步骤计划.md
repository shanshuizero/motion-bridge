# 26 · 纯 FBX SDK 管线开发步骤计划

> 本文给出从“DCC 桥接”迁移到“纯 FBX SDK、无 Blender/Maya”的完整开发阶段、任务、验收标准与风险。  
> 状态标记：✅ 已完成 / 🟡 部分完成 / ⬜ 待开发

---

## 26.1 总目标

在 `D:\GAT\Python\GDesktop310` 的 Python 3.10 + FBX SDK 2020.3.9 环境下，后台可执行：

1. **MetaHuman 标准 T-pose → CST 信息**；
2. **任意双足 FBX → 归一化 CharacterProfile**；
3. **任意动画 FBX → MetaHuman 标准骨架 retarget FBX**；
4. 全过程不调用 Blender / Maya / 3ds Max；
5. 每一步有可复现命令、JSON 产物、验证指标和开发文档。

---

## 26.2 阶段与任务

### Phase 0 · 环境与 SDK 验证 ✅

| 任务 | 验收 | 状态 |
|---|---|---|
| 确认 GDesktop310 Python | 3.10.20 x64 | ✅ |
| 确认 fbx SDK | `import fbx`、`FbxManager.Create()` 成功 | ✅ |
| 安装 numpy | 1.26.4（ensurepip + pip） | ✅ |
| 验证 FBX 读写 | 读 1185 骨骼、写测试 FBX、回读 | ✅ |
| 验证 ASCII 支持 | Yinyang ASCII 直接导入成功 | ✅ |

### Phase 1 · CST 信息提取 ✅

| 任务 | 验收 | 状态 |
|---|---|---|
| 骨骼遍历 | 1185 个 `eSkeleton` 节点 | ✅ |
| bind/rest 采样 | 清空 animation stack 后 `EvaluateGlobalTransform` | ✅ |
| CST slot 映射 | 63/63 slot 有来源或合成 | ✅ |
| 合成 HeadEnd/Heel/Ball | 记录 `synthesized` | ✅ |
| 输出 JSON | `metahuman_tpose_cst_fbx.json` | ✅ |
| 对称性校验 | **0.00076 m** | ✅ |

### Phase 2 · 任意骨架 Profile ✅

| 任务 | 验收 | 状态 |
|---|---|---|
| 骨架读取 | kelly 55 骨、Yinyang 38 骨 | ✅ |
| 单位/身高归一化 | kelly 105.859→1.7m；Yinyang 176.45→1.7m | ✅ |
| 接地 | 脚底最低点 y=0 | ✅ |
| bind 保留 | 不强制改 T-pose | ✅ |
| 自动映射 | kelly 23/30；Yinyang 21/30 | ✅ |
| Spine2/HeadEnd/Heel/Ball 合成 | 两者均成功 | ✅ |
| 手指部分映射 | kelly 8；Yinyang 12 | ✅ |
| Profile + sidecar | `profile.*_fbx_sdk.json` | ✅ |

### Phase 3 · Retarget + FBX 写回 ✅（MVP）

| 任务 | 验收 | 状态 |
|---|---|---|
| 源动画读取 | 当前 stack / fps / 帧范围 | ✅ |
| 源 local rotation | rest-relative | ✅ |
| 源 CST FK | 30 关节 | ✅ |
| aim retarget | 骨段方向对齐 | ✅ |
| 目标根位移缩放 | 按髋高比例 | ✅ |
| 全骨架输出 | 1185 骨骼新场景 | ✅ |
| CST core 动画曲线 | 29 根（motion_root 除外） | ✅ |
| 输出回读 | 1185 bones / 1 stack / 30fps | ✅ |
| kelly 样例 | 151 帧 / 1.68MB | ✅ |
| Yinyang 样例 | 276 帧 / 1.58MB | ✅ |

### Phase 4 · 验证与预览 🟡

| 任务 | 验收 | 状态 |
|---|---|---|
| 回读 FBX 检查 | 骨骼数、帧数、fps、stack | ✅ |
| 方向一致性 | 源/目标 CST 方向对比 | ✅（≈0） |
| PIL 对比图 | `kelly_sdk_preview.png` | ✅ |
| 脚部接触/滑步 | 需要接触点分析 | ⬜ |
| 多帧完整性 | 逐帧 FK 误差统计 | 🟡 |
| 可视化蒙皮 | 需要 mesh | ⬜ |

### Phase 5 · 生产硬化 ⬜

| 任务 | 说明 | 优先级 |
|---|---|---|
| 多 animation stack | 按名字导出多个 take | P0 |
| 输出动画合并回带 mesh 的 MetaHuman FBX | 保留 skin/mesh，只替换骨骼动画 | P0 |
| fingers/face/helpers 动画 | 现在静止；后续映射/重定向 | P1 |
| 曲线精简/插值 | 逐帧欧拉 -> 关键帧压缩 | P1 |
| 脚部 IK / ground lock | 防滑步 | P1 |
| 单位自动识别 | 当前按身高归一化；可加 cm/inch 检查 | P1 |
| CLI 打包 | `fbxpipe` 入口/批处理清单 | P2 |
| 单元测试 | 用固定 FBX 做回归 | P0 |
| 异常处理 | 多根、重名骨、无 Head/Foot | P1 |

---

## 26.3 交付物清单

| 交付物 | 位置 | 状态 |
|---|---|---|
| 纯 SDK 读/写/采样 | `fbxpipe/core.py` | ✅ |
| CST 信息提取 | `fbxpipe/pipeline.py` | ✅ |
| Profile 生成 | `fbxpipe/pipeline.py` | ✅ |
| Retarget | `fbxpipe/pipeline.py` | ✅ |
| 全骨架写回 | `fbxpipe/writer_full.py` | ✅ |
| 预览 | `fbxpipe/preview.py` | ✅ |
| CLI | `fbxpipe/cli.py` | ✅ |
| 项目文档 22–26 | `motion-bridge/` | ✅ |
| 回归测试 | `tests/test_umf.py` + FBX 样例 | 🟡 |

---

## 26.4 验收标准（MVP）

1. 在**不安装/不启动 Blender/Maya**的机器上，GDesktop310 Python 能跑通三条命令；
2. `metahuman_tpose_cst_fbx.json` 的 63 个 CST 关节、对称性 ≤ 1cm；
3. 任意 FBX 生成 profile，含 mapping/synthesis/finger/ normalization sidecar；
4. 输出 FBX 可被 FBX SDK 回读：1185 骨骼、≥1 animation stack、帧率 30；
5. 目标 CST core 骨段方向与源方向一致（方向误差 ≤ 1°）；
6. 文档包含环境、命令、输入/输出、每步原理、失败点。

---

## 26.5 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 源 FBX 根节点有 Armature 父变换 | 写回坐标翻转/偏移 | 新建 scene，按世界矩阵反算 local；已踩坑并修正 |
| 目标 FBX 旋转顺序/pivot | 直接改原场景会错 | 新建骨架，逐骨写 local matrix |
| 源动画只有 1 个 take | 只能导出一个动画 | Phase 5 多 stack |
| 源单位不是米 | 身高/位移错误 | 用身高归一化；sidecar 记录 scale |
| 输出无 mesh/skin | 不能直接渲染 | Phase 5 合并回带 mesh 的 FBX |
| FBX SDK ASCII 兼容性 | 旧工具不支持 | 已验证 SDK 2020.3.9 可直接读 ASCII |
| 逐帧曲线文件大 | 1.5–1.7MB/动画 | Phase 5 曲线压缩 |

---

## 26.6 建议排期

| 阶段 | 内容 | 工期（估） |
|---|---|---|
| Phase 0 | 环境 + SDK 验证 | 0.5 天 |
| Phase 1 | CST 信息 | 0.5 天 |
| Phase 2 | Profile | 1 天 |
| Phase 3 | Retarget + 写回 | 2 天 |
| Phase 4 | 验证/预览/回归 | 1 天 |
| Phase 5 | 生产硬化 | 3–5 天 |

> 当前 Phase 0–3 已完成 MVP；Phase 4 部分完成；Phase 5 是下一阶段重点。
﻿
---

## 26.7 本轮增量（mesh 合并 / 多 take / fingers-face / ground lock）

| 能力 | 代码 | 状态 | 实测 |
|---|---|---|---|
| 多 animation take 枚举与切换 | `fbxpipe/core.py` | 已实现 | kelly 单 stack 已跑通；多 stack 仍需专门样例 |
| fingers/face 目标扩展 | `fbxpipe/advanced.py::aim_full` | 部分 | 目标 CST full 63；源有手指则驱动，源无 face 则 face 保持 rest |
| 脚部 ground lock（垂直） | `fbxpipe/advanced.py::ground_lock` | 已实现 | 每帧按 Foot/Ball/Toe/Heel 最低点补偿 root.y |
| 动画合并回带 mesh 的 MetaHuman FBX | `fbxpipe/advanced.py::retarget_mesh` + CLI `retarget-mesh` | 输出成功、坐标待修 | 保留 1185 骨骼 / 466 mesh；当前全局姿态有 Y/Z/root 偏移，目标 FBX 的 Armature/PreRotation 未完全抵消 |

### 26.7.1 已验证

- 原始 MetaHuman mesh FBX：`D:\cursor_work\transform_animation\metahuman\base_body\metahuman_base_joints.fbx`（约 68.7MB，1185 bones / 466 meshes）。
- `retarget-mesh` 输出：`umf-data/retarget_check/kelly_metahuman_mesh_merged*.fbx`（约 136MB，1185 bones / 466 meshes / animation stack）。
- 回读发现全局姿态 Y/Z/root 偏移，说明目标 scene 的父级变换/PreRotation 仍未完全抵消；**不能作为生产结果**。

### 26.7.2 下一轮修复项（P0）

1. `merge_takes_mesh` 用「target rest local × aim local delta」写回，而不是直接由 target CST world 反算 TRS；完整处理 PreRotation/PostRotation/Pivot。
2. 构造/寻找 2-take FBX，验证输出多个 `FbxAnimStack`。
3. face 映射：源无 face 保持目标 rest；有 `Eye_L/R/Jaw` 时映射。
4. ground lock 增加水平滑步抑制与接触窗口统计。
5. 回归：回读输出与 CST 目标逐帧比较（位置 ≤ 1e-3 m，方向 ≤ 1°）。
