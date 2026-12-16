# 14 · UMF 统一动作格式 / 角色 Profile 实现说明（纯 Python，v1.0）

> 本文对应代码：`motion-bridge/umf/`；测试：`motion-bridge/tests/test_umf.py`；运行产物：`default-workspace/umf-data/`。
> 范围：**不做 DCC 控制器回写**，先把"统一骨架记录 + bind/T-pose + 逐帧动画 + 风格参数 + 角色/体形档案 + profile 管理 + BVH/FBX 接入"做成可运行、可测试的实现。

---

## 14.1 代码结构

```
umf/
  core.py       # 四元数(xyzw)、CST 骨架、FK、T-pose 推导、体形测量
  profile.py    # CharacterProfile / build_cst_instance / ProfileStore
  mapping.py    # 源骨架 -> CST 自动语义映射；rest-relative 旋转传递
  bvh.py        # BVH 解析/写出（ZXY、Y-up、米）
  source.py     # 通用“源骨架 + motion.npz”目录读取（FBX/Blender 桥接）
  io.py         # UMFDocument：manifest.json + data.npz 构建/保存/加载/校验
  style.py      # SPS 子集：clip 参数 + 逐帧风格特征
  contacts.py   # 足部接触检测（高度+速度、迟滞、闭运算、脚级窗口）
  cli.py        # python -m umf ...
tests/test_umf.py
examples/tools/
  blender_export_source.py   # Blender: FBX/Blend -> skeleton.json + motion.npz
  make_test_animation.py     # 给任意 armature 加测试动画
```

依赖：`numpy`（无其他第三方依赖）。Python 3.10+。

---

## 14.2 三个对象

### 14.2.1 CST 骨架（统一拓扑）

来自 `schema/canonical-skeleton.template.json`（CST-1.0，core 级 30 节点）：
`motion_root → Hips → Spine1..3 → Neck → Head → HeadEnd`，四肢 + 标记点 `Toe/Heel/HandEnd/HeadEnd`。

```python
from umf.core import load_cst_template
skel = load_cst_template("core", include_markers=True)   # 30 joints
skel.fk()            # bind 姿态世界矩阵/位置
skel.bone_lengths()  # 每关节到父级的距离
```

### 14.2.2 CharacterProfile（角色档案）

一个 profile 描述"某个角色/某套绑定"：

| 字段 | 内容 |
|---|---|
| `source_skeleton` | 源骨架（任意拓扑，来自 BVH/FBX） |
| `cst_skeleton` | 按映射投影出的 **CST 实例**（真实骨长/朝向，bind pose） |
| `mapping` | source joint → CST joint |
| `morphology` | 身高、性别、体形分类、四肢/躯干/颈/头/肩宽/髋宽/足长、比例、**has_fingers/has_toes/has_face** |
| `tpose` | CST 拓扑下的 T-pose 局部旋转（由 bind 推导） |
| `fingerprint` | 源+骨架哈希，用于版本与匹配 |

`cst_skeleton` 的 `rest_t/rest_q` 是**真实比例**：从源骨架 bind 世界位置反解局部变换。因此 UMF 动作在 CST 上 FK 出来的尺寸就是该角色的尺寸。

### 14.2.3 UMF 文档（逐帧动作）

`umf.json/manifest.json + data.npz`：

| 层 | 字段 |
|---|---|
| 时基 | `fps / frame_count / duration_sec` |
| 世界 | 右手、Y-up、+Z 前、米 |
| 骨架 | `template_id + joints[{name,parent,semantic,side,role,rest{t,q}}]` |
| 运动 | `root_translation[T,3]`、`root_rotation[T,4]`、`local_rotation[T,J,4]`（xyzw，绝对局部旋转） |
| 接触 | 关节列表、阈值、ground_y、窗口 `{joint,start,end}` |
| 风格 | clip 参数 + `per_frame_keys`（逐帧数组存在 npz 的 `style_*`） |
| 体形 | profile.morphology 原样写入 |
| 溯源 | 源格式/文件、profile id + fingerprint、pipeline 版本 |
| QC | 帧数/接触比例 |

FK 语义（与 02 文档一致）：

```text
world_j = world_parent @ T(rest_t) @ R(rest_q) @ R(local_rotation)
world_root = T(root_translation) @ R(root_rotation) @ R(rest_q_root) @ R(local_rotation_root)
```

---

## 14.3 风格参数（SPS 子集，当前可计算）

clip 级（写进 `manifest.style.params`）：`energy / tempo / flow / bounce / lean / stance / impact / arm_swing / root_speed`。
同时给出粗略归一化 `sps`（[-1,1]，**未用 100STYLE 校准**，仅用于筛选/演示）。

逐帧（写进 `data.npz` 的 `style_*` 数组）：
`angular_speed / root_speed / root_height / com_proxy / contact_<joint>`

> 这是 SPS-12 的可计算子集；`snappiness / directness / anticipation / follow-through / exaggeration` 等需要参考集校准与算子实现，列在下一步。

---

## 14.4 Profile 管理

```python
from umf.profile import ProfileStore
store = ProfileStore("umf-data/profiles")
prof = store.list()[0]          # 加载全部
best, score = store.find_best(source_skeleton)   # 按源骨架匹配
```

- 文件：`<profile_id>.json`，含 source/cst 两套骨架、mapping、morphology、tpose；
- `find_best` 用 auto_map 的结果与每个 profile 的 mapping 做 Jaccard 匹配，score=1.0 表示完全一致；
- 同一源 rig 的多个动画复用同一 profile（mapping 不再重算）；
- profile 的 `fingerprint` 变化即表示骨架/体形变了，需要重新构建。

---

## 14.5 格式接入

| 格式 | 路径 | 状态 |
|---|---|---|
| **BVH** | 原生解析 → source skeleton + 逐帧局部旋转 → profile → UMF | ✅ 实测往返误差 **0.04°**，root 误差 5e-7 m |
| **FBX / .blend** | Blender 脚本 `blender_export_source.py` 导出 `skeleton.json + motion.npz` → `umf convert --source-dir` | ✅ 实测（参考人体 FBX + 60 帧测试动画） |
| glTF/GLB | 走 Blender 同一导出脚本（`bpy.ops.import_scene.gltf` 可加） | ⏳ 待接 |
| 参数化（SMPL/SOMA） | 后续用同一 `source dir` 约定导入 | ⏳ 待接 |

FBX 桥接做了三件事：Blender Z-up → UMF Y-up（`(x,z,-y)` + 旋转共轭）、rest-relative 局部旋转、root 增量（相对 bind）。

---

## 14.6 命令行

```bash
cd motion-bridge
python -m umf cst                                   # 查看 CST 30 关节
python -m umf demo                                  # 生成参考 profile + 合成步行 UMF
python -m umf profile list                          # 列出 profiles
python -m umf profile show --path <profile.json>    # 查看详情（含 mapping/morphology）
python -m umf profile build --bvh a.bvh --name demo --gender male --height 1.70
python -m umf profile build --source-dir <dir> --name fbx_rig --gender male --height 1.70
python -m umf convert --bvh a.bvh --profile <p.json> --out samples/a.umf
python -m umf convert --source-dir <dir> --profile <p.json> --out samples/a.umf
python -m umf info --umf samples/a.umf
python -m umf validate --umf samples/a.umf
python -m umf export-bvh --umf samples/a.umf --out samples/a.bvh
```

运行产物默认写到 `default-workspace/umf-data/`（profiles / samples / source / tests）。

---

## 14.7 实测结果（2026-11-13）

| 项 | 结果 |
|---|---|
| CST | 30 关节，语义键唯一 |
| 四元数 | quat↔matrix / quat↔ZXY 往返 **2.4e-6°** |
| 参考人体 profile（CST 模板 1.70m） | 大腿 0.42 / 小腿 0.40 / 上臂 0.28 / 前臂 0.26 / 躯干 0.34 / 颈 0.08 / 头 0.18 |
| 真实测量 profile（FBX 参考人体） | 大腿 0.444 / 小腿 0.399 / 上臂 0.336 / 前臂 0.224 / 脊柱 0.413 / 颈 0.103 / 头 0.166 / 肩宽 0.325 / 髋宽 0.168（与 `skeleton_joints.json` 一致） |
| 合成步行 UMF | 90 帧 @30fps；接触窗口 6；风格 `energy 0.31 / tempo 4.33 / lean 0.51 / stance 0.21 / arm_swing 0.41` |
| BVH 往返 | 旋转误差 **0.04°**，root **5e-7 m**，接触窗口与风格参数一致 |
| FBX 60 帧测试动画 | profile 映射 30/31，CST Hips 0.909 m，UMF 校验通过 |
| 测试套件 | **34 passed / 0 failed** |

---

## 14.8 限制与下一步

**限制**

- 手指/面部只记录 `has_fingers/has_face` 标志，CST core 不含手指骨骼（`std` 级模板已有，但 profile/动画链路尚未启用）；
- T-pose 由 bind 推导，扭转（roll）未做严格对齐；对"非 T/A-pose 绑定"可能需要人工校准；
- SPS 参数是未校准的启发式；风格"可解释滑杆"需要 100STYLE 参考集；
- 接触检测是启发式（脚高+速度），复杂接触（手扶、坐、持物）尚未建模；
- FBX 走 Blender 中转，依赖 Blender 安装。

**下一步（建议顺序）**

1. `std` 级手指通道：profile 记录手指映射，UMF 增加 `valid_mask`；
2. SPS-12 完整化：用 100STYLE 做参数校准与单调性回归；
3. 接触升级：脚级窗口 + 根轨迹补偿（foot locking 预研）；
4. 接入 DCC：用 04/13 文档的 RigProfile 把 UMF 动作写到 Blender/Maya 控制器（下一步再开）；
5. glTF/GLB 与参数化模型导入（同一 `source dir` 约定）。
