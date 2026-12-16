# 25 · 纯 FBX SDK Retarget 到 MetaHuman 标准骨架并写回 FBX

> 输入：source animation FBX + source profile + MetaHuman strict T FBX  
> 输出：`*_to_metahuman_full_fbx_sdk.fbx`（1185 骨骼，CST core 动画）  
> 代码：`fbxpipe/pipeline.py::retarget_fbx` + `fbxpipe/writer_full.py`

---

## 25.1 流程

```text
source FBX
  ├─ 读当前 AnimationStack / time mode / frame range
  ├─ 每帧 EvaluateGlobalTransform -> world T/Q
  └─ 由 bind 反推 local rotation
        │
        ▼
source profile.apply_animation()
        │  CST local rotations
        ▼
source CST FK  ────────┐
                       │ aim（逐骨方向对齐）
target CST skeleton ◄──┘
        │
        ▼
target local rotations + root translation
        │
        ▼
writer_full: 目标 1185 骨骼新场景 + 29 根 CST core 曲线
        │
        ▼
retargeted_full.fbx
```

---

## 25.2 步骤细节

### Step 1 · 读取源动画

```python
stack = scene.GetCurrentAnimationStack()
span = stack.GetLocalTimeSpan()
fps  = scene.GetGlobalSettings().GetTimeMode()
frames = round((stop-start) * fps)
```

逐帧：

```python
ev = scene.GetAnimationEvaluator()
t = FbxTime(); t.SetFrame(f, eFrames30)
mat = ev.GetNodeGlobalTransform(bone.node, t)
world_pos = mat.GetT()
world_q   = mat.GetQ()  # xyzw
```

### Step 2 · 源 local rotation

对每根骨骼：

```text
local = conj(rest_q) * conj(parent_world_q) * world_q
```

root 用 `parent = identity`；root translation = world_pos - rest_root_pos。

### Step 3 · 源动画 -> CST

`profile.apply_animation(local_rot)` 得到 CST local rotations；  
`profile.cst_skeleton.fk_sequence()` 得到源 CST 世界位置。

### Step 4 · Aim retarget

目标 CST 30（来自 MetaHuman strict T FBX）逐骨：

- 当前子关节方向 = `R(parent_world * rest_q) @ child_rest_t`
- 期望方向 = 源 CST 对应子关节方向
- 旋转差 `q_from_to(current, desired)` 左乘到目标骨世界旋转
- 反算目标 local

目标骨长保持 MetaHuman 比例；方向与源一致。

### Step 5 · 根位移

```text
target_root_t = source_root_t * (target_hips_y / source_hips_y)
```

### Step 6 · 写回完整骨架

`writer_full.write_full_skeleton()`：

1. 新建 FBX scene；
2. 从目标 FBX 的 1185 根骨骼读取 **rest_t/rest_q**，建同名/同层级骨架；
3. 用目标 CST 每帧世界矩阵，反算每根 CST 节点的 **desired local matrix**；
4. 写入 LclTranslation/LclRotation/LclScaling；
5. 创建 `Take 001` / `BaseLayer`，逐帧写关键帧（30fps）；
6. 导出 FBX。

> 新建场景的原因：目标 FBX 可能有 Armature 父级变换、旋转顺序、pivot；直接改原场景会把坐标搞反。新建场景并显式写 local matrix 可绕过这些坑。

---

## 25.3 命令

```powershell
$PY = "D:\GAT\Python\GDesktop310\.venv\Scripts\python.exe"
cd E:\MotionBridgeWorkspace\motion-bridge

& $PY -m fbxpipe.cli retarget `
  --source "E:\work\animation\kelly_rig.FBX" `
  --profile ..\umf-data\profiles\profile.kelly_fbx_sdk.json `
  --target ..\umf-data\exports\metahuman\MetaHuman_strict_Tpose.fbx `
  --out ..\umf-data\retarget_check\kelly_to_metahuman_full_fbx_sdk.fbx `
  --summary ..\umf-data\retarget_check\kelly_to_metahuman_full_fbx_sdk.json
```

---

## 25.4 实测结果

| 源 | 帧数 | 输出大小 | 输出骨骼 | 动画骨骼 |
|---|---|---|---|---|
| kelly_rig.FBX | 151 @30fps | 1.68 MB | 1185 | CST core 29 |
| Yinyang24_Female.FBX | 276 @30fps | 1.58 MB | 1185 | CST core 29 |

回读输出 FBX 验证：

- 1185 bones；
- 1 个 AnimationStack，0–150 帧（kelly）；
- 关键关节位置与目标 CST FK 一致；
- core 骨段方向与源 CST 一致（对比预览 `kelly_sdk_preview.png`，direction error ≈0）。

---

## 25.5 注意

1. **全骨架 ≠ 全动画**：输出 1185 根 rest 骨骼，但只有 CST core 29 根写入动画；fingers/face/helpers 静止。
2. **无 mesh/skin**：输出是动画骨架；要驱动 MetaHuman 网格，需要把动画绑定到原 MetaHuman 骨架/ControlRig，或后续把动画曲线合并回带 mesh 的源 FBX。
3. **动画源可能很“静”**：kelly 的 take 在帧 1 之后基本恒定，属于源文件特性；不是 retarget 丢帧。
4. **多 take**：当前只取 `GetCurrentAnimationStack()`；多动画文件需循环 stack。
5. **曲线插值**：逐帧欧拉关键帧；未做曲线简化。
