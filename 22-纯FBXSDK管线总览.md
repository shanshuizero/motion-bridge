# 22 · 纯 FBX SDK 管线总览（不依赖 Blender / Maya）

> 目标：在 `D:\GAT\Python\GDesktop310` 的 Python 环境里，仅用 **Autodesk FBX SDK** 完成：
> 1）读取 MetaHuman 标准 T-pose 骨架并输出 CST 信息；
> 2）把任意双足 FBX 骨架归一化成 CharacterProfile；
> 3）把输入动画 FBX retarget 到 MetaHuman 标准骨架并写回 FBX。
>
> 代码：`motion-bridge/fbxpipe/`  
> 运行 Python：`D:\GAT\Python\GDesktop310\.venv\Scripts\python.exe`

---

## 22.1 环境

| 项 | 值 |
|---|---|
| Python | **3.10.20**（GDesktop310 venv） |
| FBX SDK | **fbx 2020.3.9**，`fbx.cp310-win_amd64.pyd` |
| numpy | **1.26.4**（原 venv 无 numpy，已用 `ensurepip` + `pip install numpy==1.26.4` 安装） |
| PIL | 12.3.0（预览用） |
| DCC | **无**；不调用 Blender / Maya / 3ds Max |
| 工作目录 | `E:\MotionBridgeWorkspace\motion-bridge` |

```powershell
$PY = "D:\GAT\Python\GDesktop310\.venv\Scripts\python.exe"
& $PY -c "import fbx, numpy, PIL; print('fbx/numpy/PIL ok')"
```

---

## 22.2 为什么用纯 FBX SDK

| 维度 | Blender/Maya 桥接 | 纯 FBX SDK |
|---|---|---|
| 部署 | 需要安装 DCC、版本/插件/许可证 | 只需 Python + fbx pyd |
| 后台/服务器 | 重、启动慢 | 轻、可批处理 |
| 可重复性 | DCC 导入器版本差异 | SDK 固定版本 |
| 控制力 | 受 DCC 场景/坐标转换影响 | 直接读写 FBX 节点/动画曲线 |
| 代价 | 有可视化/渲染 | 需要自己实现坐标/姿态/导出逻辑 |

本管线**只使用** `fbx`、`numpy`、`PIL`；不导入 `bpy`、`maya`、`pymxs`。

---

## 22.3 代码结构

```text
motion-bridge/
  fbxpipe/
    __init__.py
    core.py         # FBX 加载、骨骼遍历、rest/动画采样、Skeleton 构建
    pipeline.py     # CST 信息、Profile、retarget 主流程
    writer_full.py  # 输出完整 1185 骨骼 + CST core 动画的 FBX
    preview.py      # 纯 PIL 对比预览（可选）
    cli.py          # 命令行
```

数据流：

```text
MetaHuman_standard_Tpose.fbx
        │ cst-info
        ▼
metahuman_tpose_cst_fbx.json  (CST 63 信息)

任意 biped.fbx
        │ profile
        ▼
profile.*.json + *.normalize.json

source animation.fbx
  + profile.json
  + MetaHuman_standard_Tpose.fbx
        │ retarget
        ▼
retargeted_full.fbx (1185 骨骼，CST core 29 根被动画)
        + summary.json
```

---

## 22.4 命令

```powershell
cd E:\MotionBridgeWorkspace\motion-bridge
$PY = "D:\GAT\Python\GDesktop310\.venv\Scripts\python.exe"

# 1) MetaHuman 标准 T-pose -> CST 信息
& $PY -m fbxpipe.cli cst-info `
  --target ..\umf-data\exports\metahuman\MetaHuman_strict_Tpose.fbx `
  --tier full `
  --out ..\umf-data\retarget_check\metahuman_tpose_cst_fbx.json

# 2) 任意 FBX -> 归一化 Profile
& $PY -m fbxpipe.cli profile `
  --fbx "E:\work\animation\kelly_rig.FBX" `
  --name kelly_fbx_sdk --height 1.7 `
  --out ..\umf-data\profiles\profile.kelly_fbx_sdk.json

# 3) 动画 FBX -> MetaHuman 标准骨架
& $PY -m fbxpipe.cli retarget `
  --source "E:\work\animation\kelly_rig.FBX" `
  --profile ..\umf-data\profiles\profile.kelly_fbx_sdk.json `
  --target ..\umf-data\exports\metahuman\MetaHuman_strict_Tpose.fbx `
  --out ..\umf-data\retarget_check\kelly_to_metahuman_full_fbx_sdk.fbx `
  --summary ..\umf-data\retarget_check\kelly_to_metahuman_full_fbx_sdk.json

# 4) 预览（可选）
& $PY -m fbxpipe.cli preview `
  --source "E:\work\animation\kelly_rig.FBX" `
  --out ..\umf-data\retarget_check\kelly_to_metahuman_full_fbx_sdk.fbx `
  --profile ..\umf-data\profiles\profile.kelly_fbx_sdk.json `
  --png ..\umf-data\retarget_check\kelly_sdk_preview.png
```

---

## 22.5 已验证产物

| 产物 | 结果 |
|---|---|
| `umf-data/retarget_check/metahuman_tpose_cst_fbx.json` | CST **63 关节**；FBX **1185 骨骼**；对称性 **0.00076 m**；仅 HeadEnd 合成 |
| `umf-data/profiles/profile.kelly_fbx_sdk.json` | 55 骨；映射 23；合成 Spine2/HeadEnd/Heel；手指 8；raw height 105.859 → 1.7m |
| `umf-data/profiles/profile.yinyang_fbx_sdk.json` | 38 骨；映射 21；合成 Spine2/HeadEnd/Heel/Ball；手指 12；ASCII 直接读取 |
| `umf-data/retarget_check/kelly_to_metahuman_full_fbx_sdk.fbx` | 1185 骨骼；151 帧 @30fps；CST core 29 根动画；1.68 MB |
| `umf-data/retarget_check/yinyang_to_metahuman_full_fbx_sdk.fbx` | 1185 骨骼；276 帧 @30fps；1.58 MB |
| `umf-data/retarget_check/kelly_sdk_preview.png` | 纯 PIL 对比图；目标 core 方向与源一致 |

---

## 22.6 关键限制（当前 MVP）

1. **输出是全新骨架**：从目标 FBX 的 1185 根 rest 骨骼重建，CST core 29 根写入动画；没有 mesh/skin，因此不会生成蒙皮网格。
2. **只动画 CST core 30**：fingers/face/helpers 保持目标 rest，后续可扩展。
3. **只取当前 animation stack**：多 take 需要指定/拆分。
4. **曲线为逐帧欧拉 XYZ**：导出后由 FBX SDK 重新采样验证；尚未做曲线精简/插值策略。
5. **ASCII FBX 可直接读**：FBX SDK 支持，不再需要 Maya 转换。
6. **脚部/root**：当前 root translation 已按髋高比例缩放；脚掌贴地/IK 未做。
