# 13 · 双 DCC 绑定实操教程（Blender Rigify + Maya mGear）

> 目标：用**同一个** `human_base_meshes_bundle.blend` 里的角色，在 Blender 里用 Rigify 建一套绑定，在 Maya 里用 mGear 建一套绑定，并且两套绑定**对齐到同一套 CST 参考骨架**，最终能接收同一份 UMF 动作。
> 资产路径（你提供的）：`E:\work\animation_lib\human-base-meshes-bundle-v1.4.1\human_base_meshes_bundle.blend`
> 说明：该路径不在本会话可读范围内，**对象名/尺寸/朝向需先用脚本实测**（见 §13.1），本文按"通用结构 + 实测回填"写。

---

## 13.0 先理解"对接"到底对什么

很多人第一反应是"把 Rigify 的绑定导出到 Maya / 把 mGear 的绑定导入 Blender"。**这条路走不通**：

| 层 | Rigify | mGear | 能否跨 DCC 传递 |
|---|---|---|---|
| 控制层（控制器、约束、驱动、自定义属性） | Blender 约束/driver | Maya 节点/约束 | ❌ 宿主私有，FBX 不携带 |
| 形变骨架（deform joints） | `DEF-` 骨 | `rig_deformers_grp` 里的 joint | ✅ 可通过 FBX/JSON 传递 |
| 动画数据 | Action/NLA | 关键帧/层 | ✅ 通过 UMF 传递 |
| 语义 | Rigify 命名 | mGear 命名 | ✅ 通过 CST/Profile 映射 |

所以"对接"= **两条独立绑定 + 同一参考骨架 + 同一份动作数据**：

```text
               ┌─ Blender Rigify 绑定 ──┐
CST 参考骨架 ──┤                        ├── 同一份 UMF 动作 → 两套绑定都能播放
（22骨+root）  └─ Maya mGear 绑定 ──────┘
                        │
                 两份 RigProfile（控制器映射）
```

**验收标准**（先定，再动手）：
1. 两套绑定的 deform 骨架、CST 参考骨架，三者 rest 世界位置误差 **< 2 cm**（相对身高 1.2%）；
2. 同一 UMF 动作写入两端后，回读 deform 世界矩阵误差 **< 1 cm / 1°**；
3. 脚部三点（heel/ball/toe）接触窗口误差 **< 5 mm**。

---

## 13.1 第一步：检查资产包（Blender，10 分钟）

用脚本 `examples/tools/inspect_base_mesh.py`：

```bash
blender -b "E:\work\animation_lib\human-base-meshes-bundle-v1.4.1\human_base_meshes_bundle.blend" ^
        -P examples/tools/inspect_base_mesh.py -- inspect_report.json
```

输出会告诉你：
- 有哪些对象（通常含写实/风格化、男/女等若干 base mesh，**以实测为准**）；
- 每个对象的顶点数、修改器（multires/subdiv）、材质、顶点组、shape keys；
- 世界包围盒、**实测身高**、脚底 Z、左右手 X 范围、朝向判断（脸朝 -Y 还是 +Y）；
- 建议的归一化操作（缩放到 1.70m、脚底归零、原点归位）。

**选哪个角色**：建议选"写实男/女"中的一个（拓扑更规整），或者"风格化"（面数低、绑起来快）。**只用基础层**：若带 multires/subdiv，先在视口级别 1 或应用修改器，不要用百万面去绑。

**实测结果（Blender 5.1.2，2026-11-13）**

| 项 | 结果 |
|---|---|
| 资产包结构 | 18 个集合、382 个网格；写实/风格化 × 男/女身体，另有头/手/脚/牙/眼/颅骨分件；`Skeleton - Realistic` 是 **135 个骨骼网格**（不是 armature，可作关节位置参考） |
| 身体对象 | `GEO-body_male_realistic`：10582 顶点、身高 **1.690 m**、Multires(3)、无材质/无顶点组、A-pose（手臂约 45° 下垂） |
| 归一化后 | 身高 **1.7001 m**、脚底 Z=0、包围盒 X/Y 居中、矩阵为单位阵、**面朝 -Y**（正视图渲染确认） |
| 工作文件 | `work/reference_body_male_170.blend`（由 `examples/tools/prepare_reference_body.py` 生成，原资产包未改动） |
| 坑 | 后台模式下 `bpy.ops.object.transform_apply` 会被静默取消；脚本改为 `mesh.transform(matrix)` 直接烘焙 |

---

## 13.2 统一约定（两端必须一致，否则后面全错）

| 项 | 约定 | 检查 |
|---|---|---|
| 身高 | **1.700 m**（±2 mm） | 两端测量包围盒高度 |
| 单位 | 米（Maya 场景按 cm 显示，1 m = 100 单位） | 导入后量身高 = 170 cm |
| 朝向 | Blender 中角色**面朝 -Y**（Blender 惯例） | 前视图（Numpad 1）看到正脸 |
| 轴向 | Blender Z-up → 导出 FBX 选 **Y-up** → 到 Maya 后与 UMF 的 Y-up/+Z 前一致 | 导入后角色面朝 +Z（Maya 的 -Z 是默认前视图方向，需实测确认） |
| 姿势 | **T-pose** 绑定（手臂水平） | Rigify metarig 与 mGear guide 都按 T-pose 摆 |
| 脚底 | Z=0（Blender）/ Y=0（导出后） | 包围盒最低点 = 0 |
| 原点 | 双脚之间地面中心 | 世界原点附近 |
| 命名 | 绑定内部随便，但 **deform 骨必须能映射到 CST 语义** | 发现脚本输出 + Profile 映射 |
| 版本 | 记录 Blender/Maya/mGear/Rigify 版本 | 写进 `recipe.json` |

> **为什么强调"面朝 -Y"**：Blender 的 FBX 导出（Forward=-Z, Up=Y）会把 Blender 的 -Y 映射成 FBX 的 +Z。这样导出后正好是 UMF 约定的"+Z 朝前、Y 向上、X 指角色左侧"，两端坐标系一次对齐，不用手工转。

---

## 13.3 Blender 侧：Rigify 绑定（首次约 2–4 小时）

### 13.3.1 启用与导前处理

1. `Edit > Preferences > Add-ons` → 搜索 **Rigify** → 勾选启用；
2. 打开 bundle，只保留你要绑的角色（其余隐藏或删掉）；
3. 归一化：
   - 物体模式选中角色 → `Object > Apply > All Transforms`（先应用缩放/旋转）；
   - 尺寸面板把高度改为 **1.700 m**（Z 尺寸）；
   - 3D 游标归零 → `Object > Set Origin > Origin to 3D Cursor`；
   - 移动到脚底 Z=0（可用包围盒最低点对齐）；
   - 再 `Apply > All Transforms` 一次；
4. 朝向检查：`Numpad 1` 前视图应看到脸；如果看到后脑勺，`R Z 180` 后应用变换。

### 13.3.2 加 metarig 并对齐

1. `Add > Armature > Human (Meta-Rig)`（部分版本叫 **Basic Human**，不含手指/面部；以你的版本菜单为准）；
2. 选中 metarig → 物体数据属性 → 勾选 **In Front**；打开 X-Ray（`Alt+Z`）；
3. 进入编辑模式，**先整体缩放**：全选骨骼 → `S`，把 metarig 高度缩到与角色一致（Rigify 假设 1 unit = 1 m，见[官方文档](https://docs.blender.org/manual/en/4.5/addons/rigging/rigify/basics.html)）；
4. 再逐段对齐（顺序：髋 → 脊柱 → 颈/头 → 肩/肘/腕 → 髋/膝/踝/趾）：
   - `G` 移动骨骼头/尾；按住 `Ctrl` 可吸附到网格顶点；
   - 脊柱链要落在躯干中心线上；膝盖略向前，肘部略向后（保证 IK 弯曲方向正确）；
   - 脚：踝在踝骨中心，脚掌在跖骨，脚趾在趾根；**脚跟位置决定 foot roll 枢轴**，要准确；
5. 手指（如需）：Rigify 的 Basic Human 不含手指时，可用 `Rigify` 的 finger 类型手动加，或改用带手指的 metarig/直接接受"无手指"（v1 其实够用）；
6. 对齐完成后 `Object Mode` 保存一次（`reference_rigify_metarig.blend`）。

### 13.3.3 生成、蒙皮、脚掌滚动

1. 选中 metarig → 物体数据属性 → **Rigify > Generate Rig**；生成名为 `rig` 的骨架（控制层）；
2. 蒙皮：先选**网格**，再 `Shift` 选 **`rig`**（激活），`Ctrl+P > With Automatic Weights`；
3. 测试：进入 Pose Mode 移动 `foot_ik.L` / `hand_ik.L`，看网格是否跟随；权重问题用 Weight Paint 修；
4. **脚掌滚动**：回到 metarig 编辑模式，选中脚部骨骼 → 骨骼属性里的 **Rigify Type** 面板，查看 leg 组件的 foot roll / pivot 选项（不同版本名称不同），启用后重新 Generate；确认生成的控制里有 `foot_roll.L` 一类控制；
5. 用发现脚本记录控制骨清单：
   ```bash
   blender -b reference_rigify.blend -P examples/tools/discover_blender_rig.py -- rigify_discovery.json
   ```

### 13.3.4 导出给 Maya 的 FBX

用 `examples/tools/export_fbx_for_maya.py`（或手动 `File > Export > FBX`）：

| 设置 | 值 | 理由 |
|---|---|---|
| Include | Selected Objects（网格 + `rig`） | 只导需要的 |
| Object Types | Armature + Mesh | 不要 Camera/Light |
| Apply Scalings | **FBX Units Scale**（或 1.0 不缩放） | 保持米制 |
| Apply Unit | ✅ | 单位换算正确 |
| Forward / Up | **-Z / Y** | Blender Z-up → FBX Y-up |
| Bake Space Transform | ❌（DCC 互导） | 让 Maya 自己按单位/轴解释 |
| Add Leaf Bones | ❌ | 避免多余末端骨 |
| Primary/Secondary Bone Axis | Y / X | 与 Rigify 骨骼轴向一致 |
| Animation | ❌（参考骨架只导 rest） | 动作走 UMF |

导出后用发现脚本对 FBX 再跑一次（Blender 重新导入校验），或直接在 Maya 里量身高/朝向。

---

## 13.4 Maya 侧：mGear 绑定（首次约 3–6 小时）

### 13.4.1 安装 mGear 4（Windows）

按官方 Quick Start（[文档](https://github.com/mgear-dev/mgear/blob/master/docs/source/quickStart.rst)）：

1. 从 [Releases](https://github.com/mgear-dev/mgear_dist/releases) 下载最新 release zip；
2. 解压，把 **release 文件夹的内容**复制到 `C:\Users\<你>\Documents\maya\modules`；
3. 启动 Maya → 菜单栏出现 **mGear**。

> 若公司环境不允许写 Documents，可用环境变量 `MAYA_MODULE_PATH` 指向解压目录（社区做法），并在启动脚本里设置。

### 13.4.2 导入网格并建 guide

1. `File > Import` 导入 Blender 导出的 FBX；**检查单位**：`Windows > Settings/Preferences > Preferences > Settings > Working Units`，Linear 设为 **cm**；量身高应为 **170 cm**；
2. 如果 FBX 里带了参考骨架，保留它作为对齐参照（改名为 `REF_skeleton`，锁定）；
3. `mGear > Shifter > Guide Template Samples > Biped Template`（官方 Quick Start 步骤）；
4. 先删右半边 guide（官方建议）：`eye_R0_root`、`shoulder_R0_root`、`leg_R0_root` 等，只对左半对齐后再 `mGear > Shifter > Duplicate Sym` 镜像。

### 13.4.3 对齐 guide（关键步骤）

官方 Quick Start 的 guide 结构：
- **root（红方块）**：组件顶层，决定位置与朝向；
- **position（黄球）**：关节位置（肘、腕、膝、踝…）；
- **blade（红色楔形）**：控制 up 轴/弯曲平面；
- **curve（灰线）**：仅参考。

操作顺序（照官方）：
1. 选中**最顶层 guide**，整体缩放到髋部落在角色骨盆中心；
2. 从脊柱开始向下逐段对齐：脊柱 → 颈 → 头 → 肩/臂/手 → 髋/腿/脚；
3. 移动父级 guide 前，先临时取消子级父子关系（否则子级跟着跑），对齐后再恢复；
4. **脚部 guide 要点**（官方明确）：
   - 底部三个 **heel / in-pivot / out-pivot** 决定脚掌滚动时的枢轴点 → 直接对应我们的 `Heel/Ball/Toe` 反解语义；
   - 踝前方叫 **eff** 的 guide 控制 FK 脚控制器的方向；
   - 膝盖/肘部的 pole vector 没有 guide，**由 build 时 guide 的朝向自动决定**，所以膝关节要朝前、肘关节要朝后；
5. 有参考骨架时，打开点吸附（`V`）把 guide 的 position 吸到参考 joint 上，这是保证两端骨架一致的最快方法；
6. 镜像：`mGear > Shifter > Duplicate Sym`。

### 13.4.4 构建与蒙皮

1. 选中 guide 的顶层节点 → `mGear > Shifter > Build from Selection`；
2. 隐藏 guide，测试控制器（IK/FK 切换、拉伸、脚 roll）；
3. 控制曲线不合适：选中控制曲线顶点缩放/移动 → `mGear > Shifter > Extract Controls` 存回 guide（重建时复用）；
4. **蒙皮**：build 后 `rig_sets_grp` 下会出现 **`rig_deformers_grp`** 选集，里面是全部可蒙皮 joint；选中网格 + 这些 joint → `Skin > Bind Skin > Smooth Bind`；权重用 Paint Skin Weights 修；
5. 注意：**蒙皮后不要再删 rig 重建**（会破坏权重）；要改关节位置，走 mGear 的 Data Centric Rigging 流程（导出 skin 权重 → 改 guide → 重建 → 导回权重）。

### 13.4.5 记录控制器清单

```python
# Maya Script Editor 或 mayapy
import sys; sys.path.append(r"E:\...\motion-bridge\examples\tools")
import discover_maya_rig
# 或直接跑：
# mayapy discover_maya_rig.py -- mgear_discovery.json
```

重点确认：`*_roll_ctl`、`*_ik_ctl`、`*_upv_ctl`、`*_fk0_ctl`、`foot_*_bk_ctl` 是否存在。

---

## 13.5 "对接"：三步对齐验证

### 13.5.1 第一步：rest 骨架比对（必须先过）

```bash
# Blender 端（deform 骨架）
blender -b reference_rigify.blend -P examples/tools/discover_blender_rig.py -- blender_skel.json
# Maya 端
mayapy discover_maya_rig.py -- maya_skel.json
# 比对（纯 Python，不依赖 DCC）
python examples/tools/compare_rest_skeletons.py --a blender_skel.json --b maya_skel.json --out rest_diff.md
```

脚本按 CST 别名表匹配同名关节，输出每个关节的世界位置差、最大误差、未匹配项。
**门槛**：最大误差 < 2 cm；脚/髋/手 < 1 cm。不达标就回去修 guide/metarig 再 build，**不要用动画去补骨架差异**。

### 13.5.2 第二步：同一动作写入两端

1. 取一段 UMF 动作（如走 30 帧），retarget 到 CST；
2. 分别用两份 RigProfile 写入 Blender NLA / Maya animLayer；
3. 回读 deform 骨架的世界矩阵（发现脚本的 `rest_matrix` 换成当前帧矩阵）；
4. 比对：位置 < 1 cm、旋转 < 1°。

### 13.5.3 第三步：脚部接触验证

| 检查 | 判据 |
|---|---|
| heel/ball/toe 三点世界位置（接触窗口） | 误差 < 5 mm |
| 支撑点不动 | 窗口内速度 < 2 cm/s |
| roll 范围 | 不超过 profile 的 `range_deg` |
| IK/FK 切换 | 不翻转、不重置 roll（mGear 已知问题，见 12 文档） |

---

## 13.6 常见坑（按出现频率排序）

| # | 坑 | 症状 | 处理 |
|---|---|---|---|
| 1 | 单位错 | Maya 里角色 1.7 cm 或 170 m | FBX 导出用 FBX Units Scale；Maya Working Units = cm；量身高 |
| 2 | 朝向错 | 导入后角色背对 | Blender 保持面朝 -Y，FBX Forward=-Z/Up=Y；Maya 里用 +Z 前视图确认 |
| 3 | Rigify 骨骼比例不对 | 生成的控制巨大/极小 | Rigify 假设 1 unit = 1 m，metarig 必须先缩到 1.7 |
| 4 | IK 弯曲方向反 | 膝盖/手肘朝反 | 编辑模式把膝盖略前、肘略后；或用 blade/pole 调整 |
| 5 | 蒙皮后改骨架 | 权重炸开 | 先定骨架再蒙皮；mGear 用 Data Centric 流程 |
| 6 | 脚掌滚动不对 | 脚滑、穿地 | guide 的 heel/in-out pivot 必须准确；Rigify 确认 foot roll 选项已开 |
| 7 | FBX 带多余末端骨 | 骨架多出叶子骨 | 导出关闭 Add Leaf Bones |
| 8 | 命名空间 | Maya 里控制器名带 `charA:` 前缀，映射找不到 | Profile 里写 namespace 字段；发现脚本用 short name 匹配 |
| 9 | deform 与 control 混淆 | 把 Rigify `DEF-`/`MCH-` 当控制器 key | 写层只能写 FK/IK 控制骨 |
| 10 | 两端骨架数值不一致 | 动作在两端表现不同 | 先跑 13.5.1 rest 比对，再谈动作 |

---

## 13.7 产出物与时间估算

| 产出 | 内容 | 预估 |
|---|---|---|
| `reference_base_mesh.blend` | 归一化后的 1.70m 角色（脚底 0、面朝 -Y） | 0.5 h |
| `reference_rigify.blend` | Rigify 绑定 + 蒙皮 + 脚 roll | 2–4 h |
| `reference_rigify.fbx` | 网格 + deform 骨架（Y-up、米） | 0.5 h |
| `mgear_biped.ma` | mGear 绑定 + 蒙皮 + 脚 roll | 3–6 h |
| `rigify_discovery.json` / `mgear_discovery.json` | 骨架/控制器清单 | 0.2 h |
| `rest_diff.md` | 两端骨架差异报告 | 0.2 h |
| 两份 `RigProfile`（12/examples 里已有模板） | 回填真实控制器名 | 1 h |

**建议顺序**：Blender 先做（资产在 Blender、Rigify 内置）→ 导出 FBX → Maya 导入并对齐 → 比对 rest → 写 Profile → 接 UMF。**不要并行开工**，否则两端骨架不一致时很难定位是谁的问题。

---

## 13.8 参考链接

- Rigify 基础用法（官方）：https://docs.blender.org/manual/en/4.5/addons/rigging/rigify/basics.html
- Rigify 四肢类型（含 foot roll）：https://docs.blender.org/manual/en/4.5/addons/rigging/rigify/rig_types/limbs.html
- mGear 安装与 Biped Quick Start（官方文档源）：https://github.com/mgear-dev/mgear/blob/master/docs/source/quickStart.rst
- mGear 文档站：https://mgear4.readthedocs.io/
- mGear Releases：https://github.com/mgear-dev/mgear_dist/releases
- Blender Human Base Meshes 资产包：https://download.blender.org/demo/asset-bundles/human-base-meshes/
- 参考资产与许可：`12-参考资产与下载清单.md`

---

## 13.9 自动化对齐脚本（Blender 5.1.2 实测通过）

手工点 20+ 个关节很慢，且容易左右不对称。本项目实现了一条**从骨骼网格自动算关节 → 自动吸附 metarig → 生成 rig → 自动蒙皮 → 校验**的流水线（`examples/tools/`）：

| 脚本 | 作用 | 输入 → 输出 |
|---|---|---|
| `skeleton_joints.py` | 读 `Skeleton - Realistic` 的 135 件骨骼网格，用 **PCA 主轴端点**求关节位置；按椎骨中心切分脊柱；按 metarig 比例切分颈/头；换算到 1.70m 归一化空间 | bundle → `skeleton_joints.json` |
| `align_metarig_to_joints.py` | 加 Human metarig，删除面部/手指/胸部辅助骨（保留 27 根），按 JSON 设置 head/tail，**保留原始 use_connect 标志**（否则 Rigify 的 spine/super_head 链会断开） | body + joints → metarig / rigged `.blend` |
| `verify_rig.py` | 校验零权重顶点、DEF 骨与关节误差；旋转 `torso` 做姿态测试并渲染 | rigged → 报告 + PNG |

**实测结果（2026-11-13，Blender 5.1.2）**

| 指标 | 结果 |
|---|---|
| 关节对齐误差 | **0.000 m**（spine/spine.003/spine.004/spine.006/upper_arm/thigh/foot/toe 全部为 0） |
| 骨架缩放 | `0.964385`（骨骼网格 1.7576 m → 头部顶端 1.695 m，留 5mm 头皮） |
| 人体比例校验 | 髋高 0.9087 m（0.535）、膝高 0.2738、踝高 0.0396；大腿 0.4439、小腿 0.3987、上臂 0.3357、前臂 0.2239 |
| 生成结果 | 216 根骨的 Rigify rig；33 个顶点组 |
| 蒙皮 | **零权重顶点 0，低权重顶点 0**；modifiers = MULTIRES + ARMATURE |
| 姿态测试 | 旋转 `torso` 后身体跟随、无撕裂（IK 腿因脚锁保持踩地，属预期） |

**复现命令**

```bash
B="C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"
T=motion-bridge\examples\tools
# 1) 从骨骼网格解算关节
& $B -b human-base-meshes-bundle-v1.4.1\human_base_meshes_bundle.blend -P $T\skeleton_joints.py -- work\skeleton_joints.json
# 2) 对齐 + 生成 + 蒙皮
& $B -b work\reference_body_male_170.blend -P $T\align_metarig_to_joints.py -- work\skeleton_joints.json work\reference_rigify_metarig.blend work\reference_rigify_rigged.blend
# 3) 校验
& $B -b work\reference_rigify_rigged.blend -P $T\verify_rig.py -- work\skeleton_joints.json work
```

**已知限制（v1）**

- 手指/面部未绑（metarig 里已删除对应骨）：当前是 `core` 级绑定，符合 CST `core` 设计；要手指可改用 `body22_hands30` 流程单独做。
- metarig 保持**A-pose**（贴合网格），不是默认 T-pose；Rigify 可正常生成，但若后续要严格 T-pose 绑定，需要在对齐后再把手臂抬平。
- `heel.02` 是近似放置（脚跟地面点），脚掌滚动效果需在 GUI 里实际测试微调。
- DEF 骨位置与关节完全一致，但**权重质量**（肩、髋、膝的过渡）仍需美术检查，自动权重只是起点。

---

## 13.10 Maya 侧对接：FBX + CST 参考骨架 + guide 吸附（已实现）

### 13.10.1 已导出的交付物

| 文件 | 内容 | 验证 |
|---|---|---|
| `work/export/reference_body_male_170_with_cst.fbx` | 静态网格（Multires L1，42,342 顶点）+ **CST 参考骨架 31 骨** | 回导验证：身高 1.7001 m、单位矩阵、米制、骨架名 `motion_root/hips/spine1..3/neck_base...` |
| `work/skeleton_joints.json` | 关节坐标（米）+ 比例报告 | 髋 0.909 / 膝 0.465 / 踝 0.067，大腿 0.444 / 小腿 0.399 |
| `work/rig_control_inventory.json` | Rigify 控制骨清单 | 78 CTRL / 33 DEF / 27 ORG / 78 MCH |
| `examples/rigprofile_blender_rigify.json` | 按**实测控制名**回填的 RigProfile | 关节名、foot_control、IK/FK 属性全部对齐实际绑定 |

> 说明：FBX 里**不含 Rigify 绑定**（约束/驱动不跨 DCC），网格是静态的，Maya 侧需重新绑定；参考骨架只用于 guide 点吸附与 rest 比对。

### 13.10.2 Maya 操作流程

```python
# 0) 导入 FBX
#    File > Import > reference_body_male_170_with_cst.fbx
#    检查：身高 170 cm、面朝 +Z、脚底 Y=0（若不对，检查 Working Units 是否为 cm）

# 1) 生成/校验 CST 参考骨架（可替代导入的骨架，坐标与 JSON 完全一致）
import sys
sys.path.append(r"E:\MotionBridgeWorkspace\motion-bridge\examples\tools")
import maya_build_cst_reference as cst
cst.main(r"E:\MotionBridgeWorkspace\work\skeleton_joints.json",
         unit_scale=100.0)

# 2) mGear > Shifter > Guide Template Samples > Biped Template，先摆个大概

# 3) 枚举 scene 里的 guide 节点，生成吸附建议（不改场景）
import maya_align_guides as al
al.dump()
al.plan(r"...\work\skeleton_joints.json", r"...\work\guide_snap_plan.json")

# 4) 人工检查 plan（每行 guide -> CST 关节 + 距离），确认后执行
al.apply(r"...\work\guide_snap_plan.json")

# 5) Shifter > Build from Selection；再绑定网格（rig_deformers_grp）
# 6) 导出 deform 骨架 → 跑 discover_maya_rig.py + compare_rest_skeletons.py 与 Blender 端比对
```

**注意**：`maya_align_guides.py` 的关键词映射是**启发式**，`plan` 只生成建议；`apply` 前务必检查 `guide_snap_plan.json`。若 mGear 模板的 guide 命名差异大，先在 `dump()` 输出里确认节点名，再手工改 plan。

### 13.10.3 Maya 实测结果（mayapy 2027，2026-11-13）

| 检查 | 结果 |
|---|---|
| FBX 导入 | FBX 插件加载正常；1 个网格；包围盒 X ±44.4 / Y 0–170.0 / Z ±14.64 cm；**身高 170.01 cm**（Y-up 正确） |
| 导入骨架 | 31 个 joint（与 Blender 端 CST 参考骨架一致） |
| JSON 生成参考骨架 | 31 joint，位置正确：hips Y=90.88、head_top Y=169.50、ankle_L Y=6.73、toe_tip_L Z=+15.53（+Z 朝前） |
| guide 吸附 | 4 个模拟 guide（初始偏移 3.7 cm）→ **4/4 正确映射**，apply 后精确落在关节位置 |
| 关键坑 1 | Maya 2026+ 节点名不接受 `.`（`ankle.L` 会变成 `ankle_L`），脚本已统一转换 |
| 关键坑 2 | JSON 是 Blender Z-up/米，Maya 是 Y-up/cm，必须做 `(x, z, -y)` 且 ×100；否则身高会跑到 Z 轴 |
| 关键坑 3 | `cmds.joint` 默认把新关节串到上一个关节下面，创建后要 `select(cl=True)` 或显式重设父级 |

> 复现：`mayapy examples/tools/maya_smoke_test.py <fbx> <skeleton_joints.json> <plan.json> <tools_dir>`

### 13.10.3 为什么用 JSON 而不是直接导骨架

| 方案 | 优点 | 缺点 |
|---|---|---|
| FBX 参考骨架 | Maya 里可直接点吸附 | 导入后有单位/轴向换算风险 |
| **JSON + Maya 脚本生成** | 坐标是米、无换算歧义、可重复执行 | 需要跑一次脚本 |
| 两端各导发现 JSON 比对 | 可验证误差（PASS/FAIL） | 需要两端都能跑脚本 |

建议：**FBX 给人看/对位，JSON 给脚本用**；最终以 `compare_rest_skeletons.py` 的数值为准。
