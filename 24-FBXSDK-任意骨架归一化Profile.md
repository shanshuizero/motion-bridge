# 24 · 纯 FBX SDK 生成任意双足骨架的归一化 Profile

> 输入：任意 biped FBX（二进制/ASCII 均可）  
> 输出：`profile.<name>.<hash>.json` + `.normalize.json`  
> 代码：`fbxpipe/pipeline.py::build_profile_from_fbx`

---

## 24.1 目标

不依赖 Blender，把任意输入动画文件的骨架变成 CST Profile：

- 统一单位/比例到目标身高（默认 1.7m）；
- 脚底接地；
- 保留源 bind 姿态；
- 自动映射 + 人工覆盖；
- 合成缺失的 Spine2/HeadEnd/Heel/Ball；
- 手指部分映射；
- 输出可被 `CharacterProfile` / retarget 使用的 JSON。

---

## 24.2 步骤

### Step 1 · 读取 FBX 骨架

`FbxFile.skeleton()`：

1. 遍历 `eSkeleton` 节点；
2. 清空 animation stack，读 bind `EvaluateGlobalTransform()`；
3. 由世界位置/旋转反推局部 `rest_t/rest_q`；
4. 得到 `umf.core.Skeleton`。

### Step 2 · 单位/比例归一化

`umf.normalize.normalize_skeleton()`：

```text
height = max(Head/HeadEnd/Neck) - min(Foot/Ball/Toe/Heel)
scale  = target_height / height
x,z   *= scale
y      = (y - ground) * scale
```

| 输入 | 原始单位/身高 | scale | ground shift |
|---|---|---|---|
| kelly_rig.FBX | 105.859（cm） | **0.01606** | 0.77294 |
| Yinyang24_Female.FBX | 176.453（cm） | **0.00963** | 366.947 |

> 注意：kelly/Yinyang 的 FBX 全局坐标是 cm 量级；归一化后 profile 是米。

### Step 3 · 自动映射

`umf.mapping.auto_map()`：

- 关键词 + 左右识别（CamelCase、`_l`、`Left`、`Bip001 L` 等都覆盖）；
- 脊柱链按层级排序后取 Spine1/Spine3（2 根时补 Spine2）；
- 支持 `--mapping-json` 人工覆盖。

实测：

| 输入 | 映射数 | 缺失/合成 |
|---|---|---|
| kelly | **23/30** | Spine2、HeadEnd、Heel_L/R |
| Yinyang | **21/30** | Spine2、HeadEnd、Heel_L/R、Ball_L/R |

### Step 4 · 手指部分映射

`map_fingers()`：

- `HandThumb1/2`、`HandIndex1/2` → `Thumb1_L`、`Index1_L` 等；
- `Finger01/02、11/12、21/22` → Index/Middle/Ring 链；
- 只映射存在的节，不要求完整 15 关节/手。

实测：kelly **8 根**，Yinyang **12 根**。

### Step 5 · 合成 CST 关节

`_synthesize_cst()`：

| 关节 | 合成方式 |
|---|---|
| Spine2 | Spine1/Spine3 中点，朝向 slerp |
| HeadEnd | Head/Skull 顶部 + 0.02 |
| Heel_L/R | Foot 往后 7cm、y=0 |
| Ball_L/R | Foot + (Toe-Foot)*0.72 |

### Step 6 · build_profile + 保存

`umf.profile.build_profile()`：

- 生成 CST 实例（真实比例）；
- 估算 morphology（身高/四肢/肩宽/髋宽）；
- 计算 T-pose；
- 保存 profile + sidecar。

---

## 24.3 命令

```powershell
$PY = "D:\GAT\Python\GDesktop310\.venv\Scripts\python.exe"
cd E:\MotionBridgeWorkspace\motion-bridge

# 二进制
& $PY -m fbxpipe.cli profile `
  --fbx "E:\work\animation\kelly_rig.FBX" `
  --name kelly_fbx_sdk --height 1.7 `
  --out ..\umf-data\profiles\profile.kelly_fbx_sdk.json

# ASCII（FBX SDK 直接支持，无需 Maya）
& $PY -m fbxpipe.cli profile `
  --fbx "E:\work\animation\export_error\GroupAnim_Yinyang24_Female.FBX" `
  --name yinyang_fbx_sdk --height 1.7 `
  --out ..\umf-data\profiles\profile.yinyang_fbx_sdk.json
```

---

## 24.4 输出

```json
{
  "profile_id": "profile.kelly_fbx_sdk...",
  "source": {"format": "fbx", "file": "...", "joint_count": 55},
  "source_skeleton": {"joints": [...]},
  "cst_skeleton": {"joints": [...]},
  "mapping": {"Hips": "Hips", "...": "..."},
  "mapping_stats": {
    "normalization": {"source_height_m": 105.859, "target_height_m": 1.7, "scale": 0.01606},
    "finger_mapped": {"LeftHandThumb1": "Thumb1_L"},
    "synthesized": ["Spine2", "HeadEnd", "Heel_L", "Heel_R"]
  },
  "morphology": {"height_m": 1.7, ...},
  "tpose": {...}
}
```

---

## 24.5 注意

1. **bind 与动画**：profile 记录 bind；retarget 时源动画 local rotation 用 bind 做 rest-relative。
2. **root 父级**：FBX 根骨可能有非骨骼父节点（Armature），已按全局变换计算。
3. **ASCII**：FBX SDK 可直接导入，不需要 Maya；这是相对 Blender 桥的主要优势。
4. **蒙皮**：本工具只读骨架，不验证 mesh/skin；蒙皮需另处理。
