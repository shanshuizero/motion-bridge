# 23 · 纯 FBX SDK 提取 MetaHuman T-pose 的 CST 信息

> 输入：`umf-data/exports/metahuman/MetaHuman_strict_Tpose.fbx`（1185 骨骼）  
> 输出：`umf-data/retarget_check/metahuman_tpose_cst_fbx.json`（CST 63）  
> 代码：`fbxpipe/pipeline.py::cst_info_from_fbx`

---

## 23.1 目标

不经过 Blender，直接用 FBX SDK 回答：

- 标准 MetaHuman T-pose 骨架有哪些骨骼？
- 每根 CST 关节对应哪根 MetaHuman 骨骼？
- CST 关节的世界位置、局部 rest 变换是什么？
- 左右是否对称？
- 哪些 CST 关节是合成的（HeadEnd/Heel/Ball/motion_root）？

---

## 23.2 步骤

### Step 1 · 加载 FBX

```python
manager = fbx.FbxManager.Create()
ios = fbx.FbxIOSettings.Create(manager, fbx.IOSROOT)
manager.SetIOSettings(ios)
importer = fbx.FbxImporter.Create(manager, "")
importer.Initialize(path, -1, ios)
scene = fbx.FbxScene.Create(manager, "scene")
importer.Import(scene)
```

### Step 2 · 找骨骼节点

遍历 scene 根节点下的所有节点，筛选：

```python
attr.GetAttributeType() == fbx.FbxNodeAttribute.EType.eSkeleton
```

MetaHuman strict T 文件实测：

| 项 | 值 |
|---|---|
| 总节点 | 1187 |
| 骨骼节点 | **1185** |
| 非骨骼父级 | 例如 Armature 之类的对象节点 |

> 注意：FBX SDK 的枚举是 `FbxNodeAttribute.EType.eSkeleton`，不是 `FbxNodeAttribute.eSkeleton`。

### Step 3 · 读取 bind/rest 世界变换

关键：当前 scene 可能带 animation stack。先暂时清空，再读 bind：

```python
old = scene.GetCurrentAnimationStack()
scene.SetCurrentAnimationStack(None)
mat = node.EvaluateGlobalTransform()
t = [mat.GetT()[0], mat.GetT()[1], mat.GetT()[2]]
q = mat.GetQ()  # GetAt(0..3) = x,y,z,w
scene.SetCurrentAnimationStack(old)
```

### Step 4 · CST slot 映射

读取 `metahuman_cst_modules.json` 的 `cst_slots`：

| CST 名称 | MetaHuman 骨骼 |
|---|---|
| Hips | pelvis |
| Spine1 | spine_01 |
| Spine2 | spine_03 |
| Spine3 | spine_05 |
| Neck | neck_01 |
| Head | head |
| UpperArm_L | upperarm_l |
| ... | ... |

合成关节：

- `motion_root`：世界 `(0,0,0)`，identity；
- `HeadEnd`：Head/FACIAL_C_Skull 顶部；
- `Heel_L/R`：Foot/Ball 向后 7cm、y=0；
- `Ball/Toe` 等优先使用目标实际骨骼。

### Step 5 · 由世界位姿构造 CST Skeleton

对每个 CST 关节：

```text
rest_q = conj(parent_world_q) * world_q
rest_t = R(parent_world_q)^-1 * (world_pos - parent_world_pos)
```

得到 `umf.core.Skeleton`（30/63 关节），可继续 FK、重定向。

### Step 6 · 校验

| 指标 | 实测 |
|---|---|
| CST 关节数 | 63（full） |
| FBX 骨骼数 | 1185 |
| 对称性（L/R 非 lateral 最大差） | **0.00076 m** |
| 合成关节 | HeadEnd |
| 单位 | m |
| 坐标 | Y-up（FBX 全局坐标） |

---

## 23.3 输出 JSON 结构

```json
{
  "source_fbx": ".../MetaHuman_strict_Tpose.fbx",
  "tier": "full",
  "bone_count_fbx": 1185,
  "cst_joint_count": 63,
  "fps": 24,
  "unit": "m",
  "slots": {"Hips": "pelvis", "Spine1": "spine_01", "...": "..."},
  "synthesized": ["HeadEnd"],
  "symmetry_max_non_lateral_m": 0.00076,
  "joints": [
    {"name": "Hips", "parent": "motion_root", "source_bone": "pelvis",
     "world": [0, 0.915, 0.024],
     "rest_t": [0, 0.915, 0.024],
     "rest_q": [-0.0178, 0, 0, 0.9998]}
  ]
}
```

---

## 23.4 出错点

| 现象 | 原因 | 处理 |
|---|---|---|
| 找不到骨骼 | 枚举名写错 | 用 `FbxNodeAttribute.EType.eSkeleton` |
| 世界位置像 bind 但不是 | animation stack 处于激活状态 | 先 `SetCurrentAnimationStack(None)` |
| 目标根节点有父级变换 | Armature 对象节点 | 读世界矩阵，不要用局部 TRS 猜 |
| 合成关节缺坐标 | HeadEnd/Heel/Ball 无源骨 | 用 Head/Skull、Foot/Ball 合成 |
| 单位不对 | 源文件 cm | 由 profile 归一化处理；CST JSON 记录原始单位 |
