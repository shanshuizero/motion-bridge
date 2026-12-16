# 21 · 任意双足人形骨架的归一化 Profile 工具

> 代码：`motion-bridge/umf/normalize.py`  
> CLI：`python -m umf profile normalize ...`  
> 目标：后台读取任意动画文件（FBX / source dir）的蒙皮/动画骨架，自动生成可用的 CST CharacterProfile。

---

## 21.1 它解决什么问题

直接把外部骨架交给 `auto_map` 会出现：

- 单位不对（cm / inch / 0.01 armature scale）；
- 悬空/脚底不在 y=0；
- 身高/比例与目标不一致；
- 只有 2~3 根脊柱骨，CST 需要 Spine1/2/3；
- 没有 Heel/Ball/HeadEnd 标记；
- 手指链只有 2 节，CST std 需要 3 节；
- bind 姿态不是 T/A 规范。

`umf.normalize` 把这些动作全部放在一个入口里：

| 步骤 | 行为 |
|---|---|
| 单位/比例 | 按身高缩放到 `--height`（默认 1.7 m） |
| 接地 | 脚底（foot/ball/toe/heel）最低点移到 y=0 |
| bind | **保留源 bind 姿态**；不强制把源改成 T-pose |
| 映射 | `auto_map` + `--mapping-json` 人工覆盖 |
| 合成 | Spine2（插值）、HeadEnd、Heel、Ball（缺失时） |
| 手指 | 识别 Thumb/Index/... 或 Finger01/02 链，映射到 CST std 名（部分链允许） |
| 输出 | `profile.<name>.<hash>.json` + `profile.<name>.<hash>.normalize.json` sidecar |

---

## 21.2 输入方式

### A. 已有 source dir（最快）

source dir 由 Blender 导出器产生：`skeleton.json + motion.npz + meta.json`。

```bash
cd motion-bridge
python -m umf profile normalize \
  --source-dir ../umf-data/retarget_check/kelly_src \
  --name kelly_norm --height 1.7
```

### B. 直接给 FBX（后台自动桥接）

```bash
python -m umf profile normalize \
  --fbx "E:/work/animation/kelly_rig.FBX" \
  --name kelly_norm --height 1.7
```

- 二进制 FBX：调用 Blender 5.1（自动加载 `patch_fbx_light.py`）导出 source dir；
- ASCII FBX：先自动调用 Maya `mayapy` 转二进制，再走 Blender；
- 可用 `--blender` / `--mayapy` 指定路径，或环境变量 `BLENDER_EXE`。

### C. 人工映射覆盖

```json
{
  "Bip001 Pelvis": "Hips",
  "LeftUpLeg": "Thigh_L",
  "LeftLeg": "Calf_L",
  "LeftFoot": "Foot_L",
  "LeftToeBase": "Ball_L"
}
```

```bash
python -m umf profile normalize --source-dir <src> --name <n> \
  --mapping-json manual.json
```

---

## 21.3 Python API

```python
from umf.normalize import normalize_biped_profile, export_fbx_source

# 可选：先把 FBX 变成 source dir
src_dir = export_fbx_source(r"E:/work/animation/kelly_rig.FBX",
                            "../umf-data/source/kelly_rig")

prof, profile_path, sidecar = normalize_biped_profile(
    src_dir, name="kelly_norm", height=1.7,
    mapping_overrides={"LeftLeg": "Calf_L"},
)

print(profile_path)
print(sidecar["normalization"])
print(sidecar["synthesized"])
print(sidecar["finger_mapping"])
```

`normalize_skeleton(skel, target_height=1.7)` 也可以单独使用，返回 `(归一化 Skeleton, info)`。

---

## 21.4 sidecar 内容

`*.normalize.json`：

```json
{
  "normalization": {
    "source_height_m": 1.0586,
    "target_height_m": 1.7,
    "scale": 1.60591,
    "ground_shift_m": -0.48641,
    "up_axis": "Y",
    "height_reference": "Head"
  },
  "mapping": {"Bip001 Pelvis": "Hips", "...": "..."},
  "finger_mapping": {"LeftHandThumb1": "Thumb1_L", "...": "..."},
  "synthesized": ["Spine2", "HeadEnd", "Heel_L", "Heel_R"],
  "normalized_source_dir": "umf-data/source/kelly_src_normalized"
}
```

工具会同时写出一份**归一化 source dir**（`skeleton.json + motion.npz + meta.json`），其中 root translation 已乘 `scale`。后续 `umf convert --source-dir <normalized_source_dir>` 直接使用即可，避免原单位/悬空导致的 stance 指标崩坏。

实测：`kelly_src_normalized` + `profile.kelly_norm_ns` 转换 151 帧，`windows=4`、`stance=0.0042`、`validate OK`。

---

## 21.5 实测

| 输入 | 原始身高/缩放 | 映射 | 合成 | 手指 | 结果 |
|---|---|---|---|---|---|
| `kelly_rig.FBX`（二进制，56 骨） | 1.0586 m → scale 1.60591 | 23/30 | Spine2、HeadEnd、Heel_L/R | 8（Thumb/Index ×2 节） | `profile.kelly_norm_cli.*.json` |
| `GroupAnim_Yinyang24_Female.FBX`（ASCII，37 骨） | 1.7343 m → scale 0.98019 | 21/30 | Spine2、HeadEnd、Heel_L/R、Ball_L/R | 12（3 指 ×2 节/手） | `profile.yinyang_fbx_norm2.*.json` |

两个 profile 都通过 `build_profile` 生成，带 source bind、CST 实例、morphology、T-pose 和归一化记录。

---

## 21.6 限制

1. **轴向**：当前按 Blender 导出的 Y-up 处理；如果源是 Z-up 且未转换，需要先在 DCC/导出器转换。
2. **一个 armature**：只处理第一个骨架；多角色场景需要拆分。
3. **没有 mesh 检查**：工具读骨架/动画，不依赖 mesh；是否蒙皮正确需另验。
4. **脊柱/手指仍可能需要人工覆盖**：2~3 根脊柱会自动映射 Spine1/Spine3，Spine2 合成；手指只映射已有节。
5. **目标 T-pose**：本工具保留源 bind；目标规范由 `CST_metahuman_strict_Tpose.fbx` 或目标 Profile 提供。
