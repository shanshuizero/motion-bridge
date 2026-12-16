# 04 · 跨 DCC 集成：动画层 + 用户绑定控制器映射

> 目标：把 retarget 结果 **非破坏性** 写进用户自己的控制器（Maya FK/IK、3ds Max Biped、Blender Rigify…），独立成层便于继续调整；每个 DCC / 每个绑定可单独配置「控制器 ↔ 统一骨架关节」映射。
> 约定：`[已核实]` = 有官方文档页可查；`[需验证]` = 官方未给细节或版本相关，必须在目标版本实测。本文不臆造 API。

## 1. Maya

### 1.1 Animation Layer

**先纠正一个常见假设：Python API 里没有 `MFnAnimLayer`。** `maya.api.OpenMayaAnim` 只有 `MAnimControl / MAnimCurveChange / MFnAnimCurve / MFnGeometryFilter / MFnIkJoint / MFnSkinCluster / MAnimUtil` 等（[API 2.0 namespace 参考](https://help.autodesk.com/cloudhelp/2026/ENU/MAYA-API-REF/py_ref/namespace_open_maya_anim.html)）。层只能由 `cmds.animLayer` 建，层内曲线用 `MFnAnimCurve` 写。

`cmds.animLayer` 关键 flag（[命令页](https://help.autodesk.com/cloudhelp/2026/ENU/Maya-Tech-Docs/CommandsPython/animLayer.html) `[已核实]`）：`override`（默认 false＝叠加，true＝替换）、`passthrough`（默认 true，**数学语义官方未展开，需实测**）、`weight` 0–1、`mute/solo/lock/preferred`、`parent`（层可嵌套）、`attribute`（把属性加入层）、`findCurveForPlug`（查层内曲线）、`blendNodes/layeredPlug`（层由 `blendTwoAttr`/`pairBlend` 实现）。

```python
import maya.cmds as cmds
lay = cmds.animLayer("MB_retarget", override=False, passthrough=False, weight=1.0)
# 必须先把属性挂进层，否则下面的 animLayer flag 被静默忽略
cmds.animLayer(lay, edit=True, attribute=["ctrl_L_upperarm.rotateX"])
cmds.setKeyframe("ctrl_L_upperarm", attribute="rotateX", t=1, value=0.0,
                 animLayer=lay, minimizeRotation=True)  # minimizeRotation [已核实]
```

`setKeyframe -animLayer` 原文：被 key 对象**不属于该层时 flag 被忽略** `[已核实]`——最常见的「key 落到 base 层」事故。`identity=True` 可在层上写「恒等 key」（把该层效果归零）。

批量写曲线（性能更好，[MFnAnimCurve](https://help.autodesk.com/cloudhelp/2026/ENU/MAYA-API-REF/py_ref/class_open_maya_anim_1_1_m_fn_anim_curve.html)）：`addKey(at, value, tangentInType, tangentOutType, change)`、`addKeys(times, values)`（仅 TA/TL/TU 曲线）、`insertKey`、`setValue`。取层内曲线：

```python
cn = cmds.animLayer(lay, q=True, findCurveForPlug="ctrl_L_upperarm.rotateX")
fn = oma2.MFnAnimCurve(om2.MSelectionList().add(cn).getDependNode(0))
fn.addKey(om2.MTime(1.0, om2.MTime.uiUnit()), 0.0)
```

> 精度：`MFnAnimCurve.getTangentXY` 返回 **Maya 内部单位（秒/厘米/弧度）** `[已核实]`，与 UI 单位不同，写前统一 `cmds.currentUnit`。

**referenced rig**：对引用节点 key 产生当前文件的 reference edit，不改源文件；`animLayer` 节点属于当前场景层栈（根 `BaseAnimation`），若绑定文件自带 layer 会随引用进入并可能撞名 → 层名带命名空间前缀。`[需验证]`：引用 unload/reload 后层与 edit 的行为、`lockNode` 节点上层的写权限。

### 1.2 控制器写入三条路径

| 路径 | 做法 | 适用 |
|---|---|---|
| **A 直接 key**（首选） | `setKeyframe`/`MFnAnimCurve` 写进专用 additive 层 | FK 控制器、IK/FK 切换、pole、foot roll 等自定义属性 |
| **B 约束 + 隐藏烘焙** | 隐藏 bake 骨架用 `parentConstraint/orientConstraint/pointConstraint`（`maintainOffset`）驱动 → `cmds.bakeResults(simulation=True, sampleBy=1)` → 删约束 | 无法解析求解控制器值的复杂绑定 |
| **C 自定义节点** | `om2.MPxNode` + `MFnPlugin.registerNode`，输入关节 `matrix` 属性，`compute()` 做轴向/静置偏移 | 需要实时可调偏移；缺点是 Python 节点单线程开销、需分发插件 |

坑：**DG 循环**（单向：源骨架→bake 骨架→控制器，`cmds.cycleCheck`）；**同属性既有约束又有 key 时 key 无效**。

### 1.3 HumanIK（`hik*`）

HumanIK 提供 characterization（任意命名人形骨架 → HIK 定义）、自动 Control Rig、retarget solver、bake，正是「任意两足绑定映射」的现成方案。但 `[需验证]`：**官方 Python 命令参考未收录 `hik*` 命令**，入口主要是 humanIK 插件注册的 MEL 命令与 `CharacterizeTool.mel` 里的 procedure（`characterizationCreate`、`characterizationControlRigCreate` 等），需 `maya.mel.eval`；社区可见 `hikCharacterList`、`hikSourceList`、`hikUpdateCurrentCharacterFromUI`、`cmds.ls(type="HIKCharacterNode")`。映射存在 `HIKCharacterNode` 私有属性里。

- 优点：两足开箱即用，处理肩髋扭转与地面接触；Control Rig 直接给 FK/IK 控制器；可 bake 成普通关键帧再进层。
- 缺点：只覆盖两足（+少量道具），无四足/尾巴；命令非稳定公开 API；characterization 与文件强绑定；**不能直接产出「每绑定 JSON profile」**。

建议：HumanIK 只做一次性参考/bake，长期可控映射仍由本工具 profile 驱动。

### 1.4 Maya 陷阱

1. **旋转顺序/万向节**：`rotateOrder`（0–5）每节点独立；跨 180° 翻转用 `minimizeRotation=True` 或四元数曲线（`kAnimCurveTA` + `setQuaternionW`）。
2. **单位**：默认 cm；欧拉曲线写入按内部单位；矩阵方案抗单位问题但骨骼长度差会带来位置偏移，按 profile `unit_scale` 换算。
3. **命名空间**：全用 `long=True` 与 `ns:` 前缀；`:` 绝对路径处理多引用同构。
4. **引用与层**：见 1.1；另查 `referenceQuery -isNodeReferenced`。
5. **精度**：属性为 double，曲线落 `.ma` 后是单精度量级 `[需验证]`——用 `0.1+k*1e-4` 序列 read-back，误差应 <1e-5；要求亚毫米长期一致时用约束/节点实时驱动而非落曲线。
6. **性能**：逐帧 `setKeyframe` 极慢，改用 `addKeys` 批量；50 控制器 × 300 帧应在数秒级。

## 2. 3ds Max

### 2.1 Biped 写入

Biped 骨有内置 IK 与自有控制器，不能被通用控制器随意覆盖。官方方法 `[已核实，[Biped Transform Methods](https://help.autodesk.com/view/MAXDEV/2026/JPN/?guid=GUID-556BE0EA-341E-4934-B2B7-2813D318E3D3)]`：

```
biped.setTransform <node> (#pos|#rotation|#scale) <value> <bool_setkey> [limb:<node>]
biped.getTransform <node> (#pos|#rotation|#scale) [limb:<node>]
biped.addNewKey <biped_ctrl> <time> [#select]
biped.deleteKeys <biped_ctrl> [#allKeys|#selection]
biped.setKey <biped_node> copyHor: copyVer: copyTrn:   // biped.setSelectedKey / setSlidingKey / setFreeKey
```

要点 `[已核实]`：**位置与旋转均为世界空间**，位置必须从 Biped root 自上而下逐层设（否则被 IK 推翻）；**scale 只在 Figure Mode 生效**；通用 `addNewKey`/`deleteKeys` **不能**用于 Biped 控制器，必须用 `biped.addNewKey`/`biped.deleteKeys`。

```python
from pymxs import runtime as rt
rt.biped.setTransform(rt.getNodeByName("Bip001"), rt.Name("rotation"), rt.quat(0,0,0,1), False)
```

### 2.2 Biped Layers（`[已核实，[Biped Layers](https://help.autodesk.com/view/MAXDEV/2027/ENU/?guid=GUID-AD28D4D6-D961-43EF-8F8C-DC3EBB6655BA)]`）

```
biped.numLayers / createLayer <idx> <name> / deleteLayer <idx> / collapseAtLayer <idx>
biped.getCurrentLayer / setCurrentLayer / getLayerActive <idx> / setLayerActive <idx> <bool>
biped.getLayerName <idx> / setLayerName <idx> <name>
```

0 层为基础层，上层是**整只 Biped 的姿态增量**；`collapseAtLayer` 破坏性。与 2.3 的通用动画层是两套系统，不可混用在同一 track。

### 2.3 通用 Animation Layers 与控制器

**(a) Layer Controller**：先 `AnimLayerManager.addLayer <&TSTR>name <&node array>nodes <bool>`（[官方页](https://help.autodesk.com/cloudhelp/2017/ENU/MAXScript-Help/files/GUID-3086F415-5316-41CA-A4BD-85BBCE068C0A.htm)），再对 track 用 `LayerInterface`（[官方页](https://help.autodesk.com/cloudhelp/2026/ENU/MAXScript-Help/files/3ds-Max-Objects-and-Interfaces/Animation-Controllers/Animation-Layer-Controllers/GUID-410B5268-A497-48B9-AE4E-1210BA9E6A4C.html) `[已核实]`）：`.count/.active`、`getCount()`、`setLayerActive <idx>`、`getLayerName/setLayerName`、`getSubCtrl`、**`getLayerWeight <idx> <time>` / `setLayerWeight <idx> <time> <w>`**（带时间 → 权重可动画）、`getLayerMute/setLayerMute`、`collapseLayer`、`disableLayer`。

**(b) List Controller**（叠加/程序化）：`float_list/point3_list/position_list/rotation_list/scale_list`，接口 `.count/.active`、`getCount()`、`setActive <idx>`、`getActive()`、`.weight` 权重数组、`rotation_list.average`（[scale_list 官方页](https://help.autodesk.com/cloudhelp/2024/ENU/MAXScript-Help/files/3ds-Max-Objects-and-Interfaces/Animation-Controllers/Controller-Types/Scale-Controllers/GUID-A94294ED-1558-4286-9BD7-D2ADF8DBC25E.html) `[已核实]`）。控制器：`Bezier_Float/Linear_Float/Euler_XYZ/TCB_Rotation/PRS`，如 `obj.rotation.controller = Euler_XYZ()`。Euler 与 TCB 混用会触发逐帧 collapse（[动画层文档](https://help.autodesk.com/cloudhelp/2024/ENU/3DSMax-Animation/files/GUID-ACAD407C-B079-4DAB-9DD0-6C8DC22389EF.htm)），把层塌成逐帧 key。

**CAT**：Layer Manager 无公开脚本接口 `[需验证]`，CAT 绑定只走「逐帧烘焙到控制器」。

### 2.4 FBX → Biped 路径

1. **逐帧烘焙（推荐）**：解到临时骨架 → 每帧 `biped.setTransform(bone, #rotation, worldQuat, True)`，root 位置单独处理；无 IK 语义、脚滑需修。
2. **mocap 转换**：转 `.BVH/.BIP/.CSM` 后 `biped.loadMocapFile <biped_ctrl> <file> [#prompt] [#noRedraw]`（[官方页](https://help.autodesk.com/view/MAXDEV/2027/ENU/?guid=GUID-0BEE71B1-4C68-4419-959F-0BFBA7ED70B6) `[已核实]`），`#prompt` 弹 **Motion Capture Conversion Parameters** 做映射与精简；FBX 本身不是支持格式。
3. **MotionBuilder 中转**：HumanIK 重定向后回写。

### 2.5 pymxs 限制

能：调用几乎全部 MAXScript、`rt.Name()` 表达 `#enum`、`rt.Matrix3/Quat/Point3` 互转、`rt.execute()`。限制：无 C++ SDK 级访问（`MaxPlus` 已废弃，按版本确认）；**by-reference 参数（`&TSTR`、`&node array`）与 `#select` 语法糖无法直译**；跨语言调用开销大，逐帧循环应合成一段 `rt.execute`；只能跑在主线程 / 3ds Max 内部（无头需 3dsmaxbatch）。

## 3. Blender

### 3.1 pose bone / Action

```python
pb = ob.pose.bones["upper_arm.L"]; pb.rotation_mode = "QUATERNION"
pb.rotation_quaternion = q                      # 局部 rest 空间
pb.keyframe_insert("rotation_quaternion", frame=f, group="upper_arm.L")
```

**4.4 起 Action 是 slotted 的**（`Action.slots / Action.layers / ActionStrip / ActionChannelbag`，[API 类型表](https://docs.blender.org/api/current/bpy.types.Action.html)）→ 4.4+ 直接遍历 `action.fcurves` 会是空，需走 `action.layers[0].strips[0].channelbag(slot).fcurves`，并指定 `anim_data.action_slot`。**这是 4.x 最大断层** `[需验证具体路径]`。

### 3.2 NLA 作为动画层

```python
tr = ad.nla_tracks.new(); tr.name = "MB_retarget"
st = tr.strips.new("MB_retarget", 1, act)   # (name, start, action)
st.blend_type = "ADD"      # REPLACE/COMBINE/ADD/SUBTRACT/MULTIPLY
st.influence = 1.0         # 0..1，可被 key
st.extrapolation = "HOLD"  # NOTHING/HOLD/HOLD_FORWARD
```

`[已核实]`：`NlaStrip.blend_type` 枚举含 `REPLACE/COMBINE/ADD/SUBTRACT/MULTIPLY`（[NlaStrip](https://docs.blender.org/api/current/bpy.types.NlaStrip.html)），`influence` 为 0–1 factor（"Amount the strip contributes"），`extrapolation` 三值。tracks 自下而上叠加，上层 REPLACE 覆盖；用 `mute`/`is_solo` 隔离验证。另有 Action Constraint（`constraints.new('ACTION')`）可做单骨叠加，其 `mix_mode`/`eval_time` 字段随版本变动 `[需验证]`。

### 3.3 Rigify / Auto-Rig Pro

- **Rigify**：metarig 参数在 `pose.bones[..].rigify_parameters`；生成后 IK/FK 开关是 limb 控制骨上的自定义属性 + driver（旧版 `ikfk_switch`，新版面板属性名不同，如 `IK_FK` 类）`[需验证：用 pbone.keys() 枚举]`。关键限制：**`DEF-`/`MCH-` 骨由约束驱动不能 key**，必须写 `ORG-`/FK 控制链或 IK 控制器（`hand_ik.L/foot_ik.L/pole`），并把 IK/FK 属性一并写入层。
- **Auto-Rig Pro**：无官方 Python API 文档，控制器是 bone + custom shape，属性靠 `pbone.keys()`；只能「命名约定 + 用户 profile」映射，profile 需绑定 ARP 版本 `[需验证]`。

### 3.4 Blender 陷阱

1. **bone roll**：`EditBone.roll` 改变局部轴与 `matrix_local`，直接拷贝四元数会整体错；须用 rest 矩阵求相对旋转（`M_rest_src⁻¹·M_pose`）再转到目标 rest 空间；`Bone.convert_local_to_pose()` 可用于父链空间转换 `[需验证签名]`。
2. **姿态空间**：`pbone.matrix`（armature 空间）/`matrix_basis`（rest 局部）/`pbone.location`（父空间）不可混用。
3. **约束与 IK 烘焙**：先 `bpy.context.view_layer.update()` 更新 depsgraph；`bpy.ops.nla.bake(frame_start, frame_end, step=1, only_selected=True, visual_keying=True, clear_constraints=False, use_current_action=True, bake_types={'POSE'})`——**`visual_keying=False` 会烤出约束前的值** `[已核实参数](https://docs.blender.org/api/4.5/bpy.ops.nla.html)`。
4. **4.x 变化**：slotted Action（4.4）、pushdown/action-slot 行为变化、`anim_data.action` 与 NLA tweak mode 互斥（tweak 时改 action 会污染原 action）。

## 4. 其它平台（简要）

| 平台 | 动画层机制 | 控制器映射 | 脚本 API | 非破坏性 |
|---|---|---|---|---|
| **MotionBuilder** | Story/`FBStoryClip`、Take | `FBCharacter` + characterization + `FBCharacterMarkerSet`；`InputCharacter`+`InputType=kFBCharacterInputCharacter`；`PlotAnimation(FBCharacterPlotWhere.kFBCharacterPlotOnSkeleton\|kFBCharacterPlotOnControlRig, FBPlotOptions())`（[FBCharacter](https://help.autodesk.com/cloudhelp/2025/ENU/MOBU-PYTHON-API-REF/classpyfbsdk_1_1_f_b_character.html) `[已核实]`） | `pyfbsdk` | 中 |
| **UE5** | Linked Anim Layer（`UAnimLayerInterface` + `FAnimNode_LinkedAnimLayer.Interface`）、Layered Blend per Bone、additive 节点；Retargeter 的 op stack | IK Rig/Retargeter 链映射 + Control Rig（`FRigUnit`/`UControlRig`） | `unreal.IKRetargeterController.get_controller()`、`get_num_retarget_ops/get_retarget_op_at_index`（[官方 API](https://dev.epicgames.com/documentation/unreal-engine/API/Plugins/IKRigEditor/UIKRetargeterController/GetChainMapping)） | 强 |
| **Unity** | Animator Layer：`AnimatorControllerLayer.blendingMode = AnimatorLayerBlendingMode.Additive` + `AvatarMask` + `SetLayerWeight` | Humanoid：`AvatarBuilder.BuildHumanAvatar(go, HumanDescription)`（`human`/`skeleton` 骨骼映射、armStretch 等）（[BuildHumanAvatar](https://docs.unity.com/en-us/engine/6000.5/script-reference/unityengine/avatarbuilder/buildhumanavatar) `[已核实]`） | C# | 强 |
| **USD Skel** | **无动画层**（USD layer 是 composition，不是动画层），单 `skel:animationSource` | `UsdSkelSkeleton`（`joints/bindTransforms/restTransforms`）+ `UsdSkelAnimation`（joints tokens、translations、rotations 32-bit、scales 16-bit，joint-local TRS，S-R-T 顺序）（[UsdSkelAnimation](https://openusd.org/23.02/api/class_usd_skel_animation.html) `[已核实]`） | `UsdSkelCache/UsdSkelAnimQuery` | 靠 composition arc，无层混合 |

## 5. 横向对比

| 平台 | 动画层机制 | 控制器映射方式 | 脚本 API | 非破坏性 | 主要限制 |
|---|---|---|---|---|---|
| Maya | `animLayer`（blend 节点，可嵌套，override/additive，weight/mute/solo/lock） | 直接 key / 约束烘焙 / MPxNode | `cmds.animLayer`、`MFnAnimCurve`、MEL(HIK) | ✅ 强 | 无 `MFnAnimLayer`；ref edit、命名空间、万向节 |
| 3ds Max | ①Biped Layers ②对象 Layer Controller ③List Controller | Biped `setTransform`；通用控制器直 key | MAXScript / `pymxs` | ⚠️ 中（collapse 破坏） | Biped 世界空间 + 通用 key 函数不可用 |
| Blender | NLA track/strip（influence/blend_type/extrapolation）+ Action Constraint | FK/IK 控制器直 key、约束烘焙 | `bpy` | ✅ 强 | bone roll、visual keying、4.4 slotted action |
| MotionBuilder | Story/Take | HumanIK 映射 + Plot | `pyfbsdk` | ⚠️ 中 | 层语义弱 |
| UE5 | Anim Layer Interface + additive | IK Retargeter + Control Rig | Blueprint / Python | ✅ 强 | 5.6 op stack 重构 |
| Unity | Animator Layer（Additive + AvatarMask） | Humanoid Avatar | C# | ✅ 强 | 仅人形肌肉空间 |
| USD Skel | 无 | SkelAnimation 数据 | `UsdSkel*` | ✅（composition） | 无层混合语义 |

## 6. 统一适配器接口

```python
class DccAdapter(Protocol):
    name: str
    def connect(self, ctx) -> None: ...
    def enumerate_rigs(self) -> list[RigRef]: ...
    def describe_skeleton(self, rig) -> SkeletonDesc:   # joints/parents/rest/up_axis/handedness/unit
    def list_controllers(self, rig) -> list[ControllerDesc]:  # name, attrs, is_ik, settable, layerable
    def ensure_layer(self, rig, name: str, mode: str) -> LayerRef   # 幂等；mode: additive|override
    def apply_layer(self, rig, layer, samples: dict[str, list[tuple[int, Matrix]]], profile) -> ApplyReport
    def set_weight(self, rig, layer, weight: float) -> None
    def bake(self, rig, layer, frame_range, opts) -> BakeReport
    def read_back(self, rig, frame_range, controllers) -> dict[str, list[Matrix]]
    def verify(self, rig, layer, expected, tol) -> VerifyReport
    def save_profile(self, rig, path) -> None
    def load_profile(self, rig, path) -> MappingProfile
```

`apply_layer` 只写层，`bake` 独立，`read_back/verify` 是所有适配器都必须实现的回归地基。层语义差异（Maya `override=False`、Blender `blend_type="ADD"`、Max 的 Biped Layer / LayerController）由适配器内部消化。

**Mapping profile 字段**（节点名要含命名空间）：

```json
{"profile_version": 1, "dcc": "maya", "dcc_version": "2026",
 "rig": {"name": "*:rig_grp", "namespace": "charA", "up_axis": "y",
         "handedness": "right", "unit": "cm", "unit_scale": 1.0,
         "rig_fingerprint": "sha1-of-rest-matrices"},
 "unified_rig": {"name": "mb_humanoid_v1"},
 "joint_map": [{"joint": "upperarm_l", "node": "ctrl_L_upperarm",
    "attrs": {"rotate": "rotate", "translate": null}, "space": "world|parent|local",
    "axis_map": {"x": "z", "y": "x", "z": "-y"},
    "pre_rot_deg": [0,0,90], "post_rot_deg": [0,0,0],
    "rest_offset": {"t": [0,0,0], "r_deg": [0,0,0]},
    "unit_scale": 1.0, "sign": 1, "enabled": true}],
 "layer": {"name": "MB_retarget", "mode": "additive", "weight_attr": "weight",
           "ik_fk": {"attr": "IK_FK", "host": "hand_ik.L", "value": 1.0}},
 "bake": {"start": 1, "end": 240, "step": 1, "reduce": "none"},
 "validation": {"pos_tol_mm": 0.5, "rot_tol_deg": 0.1, "frames": [1,60,120,240]}}
```

## 7. 陷阱清单与回归验证

| # | 陷阱 | 验证方法 |
|---|---|---|
| 1 | Maya `-animLayer` 被忽略（属性未入层） | `cmds.keyframe(q=True, animLayer=层)` 计数应为 0 才通过 |
| 2 | 层语义（additive/override/passthrough）与预期不符 | weight 0/0.25/0.5/0.75/1 采样，对线性/替换模型拟合残差 |
| 3 | 世界 vs 局部空间混用（Max 世界；Maya/Blender 局部+父链） | 单关节单轴 ±90°，回读世界矩阵比对 |
| 4 | 轴向/手性错（左右反、Y-up vs Z-up） | 6 方向「轴探针」动作 |
| 5 | bone roll / 静置偏移 | identity 动作 → read_back 应等于绑定自身 rest pose |
| 6 | 单位（cm/m、度/弧度） | 平移 1.0 动作，世界位移应等于 `unit_scale` |
| 7 | 命名空间 / 引用 / 同名控制器 | 两套同构 rig 同时加载，验证互不串写 |
| 8 | 约束循环 / 求值顺序 | `cycleCheck`；bake 前后 read_back 对比 |
| 9 | IK/FK 未显式写入 | 层 weight=0 时应完整回到原始 IK 姿态 |
| 10 | 4.4 slotted action / fcurve 读取 | 4.2 与 4.4 文件各跑一次读回 |
| 11 | 非幂等（层重复创建、key 叠加） | 连续 apply 两次，层数与曲线值一致 |
| 12 | 性能 | 50 控制器 × 300 帧：Maya <10s，Max <30s，Blender <5s |

**统一回归套件**：① identity（零动作→rest）；② 轴探针（每关节 6×±90°）；③ 层语义（weight 扫描 + mute/solo，层关闭应回到原动画）；④ read_back 帧集回读与统一骨架空间比较（mm/deg）；⑤ 破坏性 diff（apply 前后 base 层 key 数、约束数必须零变更）；⑥ 跨 DCC 一致性（同动作在三个 DCC 回读世界矩阵两两比较）。

## 8. 结论

Maya 唯一同时具备成熟动画层、可选 HumanIK 两足映射、MPxNode 自定义节点三件套，但 HIK 脚本面是 MEL、`MFnAnimLayer` 不存在；3ds Max 的 Biped 层可脚本化（`biped.createLayer/numLayers/setLayerActive`），但写入必须走世界空间 `setTransform`+`biped.addNewKey`，FBX 需转 BVH 或逐帧烘焙；Blender NLA 是最干净的非破坏层（influence 可 key、blend_type 多模式），代价是 bone roll、visual keying 与 4.4 slotted action 断层。统一适配器应以 `ensure_layer + apply_layer + set_weight + bake + read_back` 抽象层，用 JSON profile 承载映射，回归以 identity／轴探针／层语义／回读误差／破坏性 diff 为基线。
