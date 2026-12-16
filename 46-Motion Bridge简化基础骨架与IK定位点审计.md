# Motion Bridge 简化基础骨架与 IK 定位点审计

**这份 FBX 适合作为带参考点的简化人体骨架。** 左右肘、膝的预弯和定位点方向吻合，脚跟、前掌、趾尖的父级也合理。主骨名与 V2 一致，主要需要补充的是定位点角色、右侧代理网格的命名，以及四肢 IK 的交换数据。当前 FBX 里的三个 `ikHandle` 是静态 Null。同目录的 Maya 源文件有三个连接完整的 Single-Chain IK，分别驱动左臂和双腿，右臂只有单独的效应器。项目后台的两段 IK 已使用此 FBX 的骨长、轴向和定位点通过四肢求解验证。 [待审 FBX](../base_joint/base_joint_fbx.fbx) · [对应 Maya 源文件](../base_joint/base_joint_maya.ma)

## 1. FBX SDK 实测资产

| 项目 | 结果 |
|---|---|
| 文件 | Binary FBX 7700，250,192 字节，SHA-256 `82ec70f54d95bac613f4731fda06506dc61eb9dbcff666ad88ccad23945c3470`。 |
| 坐标与单位 | FBX 全局为右手系、Y-up、厘米。对项目规范的 SDK 轴转换为单位阵。实测 +Z 向前，+X 为角色左侧。 |
| 节点 | 44 个 Skeleton 节点，其中 28 个身体、面部及运动根关节，16 个定位或手部简化节点。另有 25 个 Mesh 节点、3 个 Null。 |
| 网格和蒙皮 | 25 个网格挂在驱动骨下，属于刚性随动代理。SDK 读到 0 个 Skin deformer、0 个 FBX Pose 对象。参考姿态取默认求值，皮肤权重与 bind pose 需来自带蒙皮的角色资产。 |
| 时基 | `Take 001` 有 1 个动画层，24 fps，源时域第 1–150 帧。0 基采样为 0–149。未发现带关键帧的平移、旋转或缩放曲线。全段回读的 14 个关键关节与 Null 均保持静止。 |
| 参考高度 | 头部代理网格最高处约 170.00 cm。从头部骨枢轴 `head` 读取的高度为 153.50 cm。做身高标定时建议定义 `head_top` 标记，或在记录中明确以网格顶点为依据。 |

**导入时有两项轴向细节。** 第一，根节点 `root` 的局部缩放是 `(100,100,100)`，场景全局单位仍然是 cm。子关节的原始 `LclTranslation` 尚未乘父链的缩放。应先由 SDK 求出全局点位，按场景单位转米，再用去缩放的父基矩阵重建求解器的局部偏移。第二，左侧四肢的局部 +X 指向链的子级，右侧实测接近局部 −X 指向子级。两侧去缩放后的旋转系仍为右手系。运行时应保存各自的原生轴与求解轴换基，避免按统一 +X 直接套两侧旋转。

## 2. 骨骼链和命名建议

本文件可以用 `root → motion_root` 作导入别名。其余的 `pelvis`、`lumbar_lower`、`lumbar_upper`、`thorax_lower`、`chest`、`neck_base`、`neck_upper`、`head`、`jaw`、`eye_l/r` 以及左右肢体主链可直接使用现行 V2 语义。保留 FBX 原节点名和完整路径，由 Profile 声明语义，再将此文件作为简化骨架配置接入。 [V2 现行定义](rig_v2/spec.py) · [通用命名与模型映射](<45-Motion Bridge通用人体骨架命名与跨模型规格.md>)

~~~text
root → pelvis
  ├─ lumbar_lower → lumbar_upper → thorax_lower → chest
  │    ├─ neck_base → neck_upper → head → jaw / eye_l / eye_r
  │    ├─ chest_front
  │    └─ clavicle_{s} → upper_arm_{s} → forearm_{s} → wrist_{s}
  │                         └─ arm_back_{s}              └─ hand_mid_{s}
  │                                                          ├─ hand_end_{s}
  │                                                          └─ hand_down_{s}
  ├─ pelvi_front
  └─ thigh_{s} → shin_{s} → ankle_{s} → ball_{s} → toes_end_{s}
       └─ leg_front_{s}       └─ heel_{s}
~~~

| FBX 当前名 | 父节点与测量 | 推荐规范名和角色 |
|---|---|---|
| `pelvi_front` | `pelvis` 子级，向世界 +Z 偏移 **27.02 cm**。 | `pelvis_forward_ref`。修正 `pelvi` 拼写，标为骨盆前向参考，可与左右髋线建立骨盆坐标。当前位置距骨盆较远，适合作方向标。 |
| `chest_front` | `chest` 子级，+Z 偏移 **19.95 cm**，Y 比胸低 **1.42 cm**，朝前偏下约 **4.09°**。 | `chest_forward_ref`。胸前向以此点为参考，和肩线正交化得到胸廓坐标。若还需要胸骨表面点用于动作线、抱胸及接触，单独定义贴近胸廓的 `sternum`。 |
| `arm_back_l/r` | `upper_arm_l/r` 子级，约向 −Z **20.10 cm**。 | `elbow_pole_ref_l/r`。标记为肘弯折侧的参考点。若还要直接拖拽，新增独立控制 `elbow_pv_l/r`。 |
| `leg_front_l/r` | `thigh_l/r` 子级，约向 +Z **33.89 cm**、向上 **1.78 cm**。 | `knee_pole_ref_l/r`。用作膝弯折参考。可编辑的控制命名为 `knee_pv_l/r`，由不受该腿解算驱动的空间承载。 |
| `hand_mid_l/r` | `wrist_l/r` 子级，沿手伸展方向约 **9.32 cm**。它还带动一块合并手指代理 Mesh。 | 只承担掌部测量时可映射 `palm_center_l/r`。如果计划单独转动整组手指，保留为 `finger_group_l/r`，再从腕骨单独挂掌中心和法线标记，以隔离手指组屈伸。 |
| `hand_end_l/r` | `hand_mid_l/r` 子级，继续向外约 **7.40 cm**。 | `hand_tip_l/r`，表示合并手指或整手的远端。标成末端观测。 |
| `hand_down_l/r` | `hand_mid_l/r` 子级，方向接近 −Y，偏离约 **0.68°**。与手部前向夹角约 **90°**。 | `palm_normal_ref_l/r`。从掌中心指向该点的向量用于确定掌面朝下的符号。 |
| `ball_l/r`、`toes_end_l/r`、`heel_l/r` | `ball` 是踝的子关节，`toes_end` 是 `ball` 的子节点，`heel` 是踝的另一条子节点。 | 保留 `ball_l/r` 作为前掌滚动枢轴。将 `toes_end` 映射到 V2 的 `toe_tip_l/r`。保留 `heel_l/r` 作为后跟参考。真正的地面接触点可用单独标定的足底表面位置。 |

16 个定位或简化节点在 FBX 都存为 `FbxSkeleton`，仅按 FBX 节点类型枚举会把它们全部当成可动画骨。Profile 应将参考点、末端标记和可能需要转动的手指组分开记录。导入旧资产时只做别名映射。需要输出清洁版时，可用 `mark_*` 的 Null 承载纯测量标记，保留真实前掌与所需手指组自由度。

右侧 9 个网格仍有 `_l1` 后缀，可按其父级归为右侧。包括大臂、前臂、手、肩、合并手指、前掌、后足、小腿和大腿。建议右侧统一用 `_r`，同时将两侧的 `geo_fingger_surface` 规范为 `geo_finger_group_surface`。目前可用父级路径区分左右，按名称后缀自动识别会有歧义。

## 3. 参考姿态的平面与方向

| 检查 | FBX SDK 实测 | 对求解的含义 |
|---|---|---|
| 双臂 | 上臂约 **26.62 cm**、前臂 **24.16 cm**，双侧肘预弯约 **4.20°**，肘向后。肩到腕的整体弦接近水平。将 `arm_back` 投影到垂直于肩腕弦后，与几何肘折向相差左 **<0.001°**、右 **0.029°**。 | 两侧可共用语义，保留各自骨轴与长度。此预弯有助于定义稳定的肘分支。 |
| 双腿 | 大腿 **42.70 cm**、小腿 **39.00 cm**，双侧膝预弯约 **6.00°**，膝向前。将 `leg_front` 投影到垂直于髋踝弦后，与几何膝折向吻合。 | 用这些点标定参考 Pole。现有链平面分析的动态几何门槛约为 **7°**，这份静态参考的预弯低于门槛，读取时应将其作为已定义的参考方向。 [当前几何门槛](rig_v2/chain_planes.py) |
| 掌部 | 手腕、掌中心、手端沿两侧各自的伸展方向。掌向下标记近乎正交。 | 用掌→手端为前向，掌→下点为法线符号，重新正交化得到掌坐标。没有独立手指的关节旋转覆盖。 |
| 膝足姿态 | 每侧髋、膝、踝、前掌、趾和跟几乎处于固定 X 的 YZ 平面，X 约为 +9.30 和 −9.30 cm。跟→趾的水平航向约 **0°**，俯仰约 **+0.92°**。 | 足尖与膝朝前一致。当前足部标记给出了明确的前后向和滚动枢轴。若需测内外翻、全掌着地或侧边支撑，应再定义前足内侧与外侧的足底点。 |
| 足底与地面 | 左右脚跟 Y 约 **+0.013 cm**，趾尖约 **+0.443 cm**，前掌旋转骨枢轴约 **+2.352 cm**。左前掌和后足的代理网格最低点分别约为 **−1.551 cm** 和 **−1.119 cm**。 | 地面锁定需要明确使用鞋底表面偏移或标定足底锚点。以当前代理 Mesh 做碰撞时应先校准底面，避免脚掌位置满足标记而网格仍穿地。 |

这是**带对称预弯的参考 T 形姿态**。将来若需要精确直臂、直腿的展示姿态，可以另存几何参考，继续保存现有预弯角和 Pole 供 IK 初始化。运行中源动画的肘膝方向应与角色自身的中性平面、关节范围和时序证据一起使用。

## 4. 四肢 IK 的实际状态

| 链 | Maya ASCII 实际连接 | FBX SDK 实际读出 | 建议控制名 |
|---|---|---|---|
| 左腿 `thigh_l → shin_l → ankle_l` | `ikHandle1` 连接 `thigh_l`、`effector1`、`ikSCsolver`。效应器跟随 `ankle_l` 的平移。 | `ikHandle1` 是场景根下的 Null，初始位置与左踝重合。 | `foot_ik_l` |
| 左臂 `upper_arm_l → forearm_l → wrist_l` | `ikHandle2` 连接 `upper_arm_l`、`effector2`、`ikSCsolver`。效应器跟随 `wrist_l` 的平移。 | `ikHandle2` 是场景根下的 Null，初始位置与左腕重合。 | `hand_ik_l` |
| 右腿 `thigh_r → shin_r → ankle_r` | `ikHandle3` 连接 `thigh_r`、`effector4`、`ikSCsolver`。效应器在 `shin_r` 下。 | `ikHandle3` 是场景根下的 Null，初始位置与右踝重合。 | `foot_ik_r` |
| 右臂 `upper_arm_r → forearm_r → wrist_r` | 有 `forearm_r` 下的 `effector5`，未发现与其相接的 `ikHandle`。 | 未发现右手目标 Null 或 IK 对象。 | `hand_ik_r` |

SDK 枚举结果为 **0 个 `FbxConstraint`、0 个 `FbxConstraintSingleChainIK`、0 个 Character/ControlSet**。三个 Null 的来源只有各自的 Null 节点属性。独立在内存中将它们各自沿世界方向移动 `(0, 5, 10)` cm，三者都发生了对应位移，三条骨链末端位移均为 **0 cm**。此 FBX 因此只能提供静态目标位置和预弯参考。 [Maya 三条 Handle 连接](../base_joint/base_joint_maya.ma#L6909)

Maya 源文件的三条 Handle 使用 `ikSCsolver`，未发现 `poleVectorConstraint`。Autodesk 将显式的 Pole 控制配置到 Rotate Plane IK 上。用于 Maya 交互编辑时，可为四肢都配置 `ikRPsolver`、末端目标和独立 Pole 控制。现有 `arm_back` 和 `leg_front` 附在会被解算的骨上，适合作参考，若直接驱动同一条链的 Pole，会形成骨链与控制间的反馈。可先把静态参考转到胸/锁骨空间和骨盆空间，再生成独立控制。FBX 可以把姿态烘焙成骨骼曲线供其他应用读取。可编辑的 IK 配置由支持相应约束的 DCC 或 Motion Bridge Profile 重建。 [Maya IK 求解器](https://help.autodesk.com/cloudhelp/2024/ENU/Maya-CharacterAnimation/files/GUID-952FC4B3-19A6-4055-B034-3A7D15EC66D6.htm) · [Maya Pole Vector](https://help.autodesk.com/cloudhelp/2025/ENU/Maya-CharacterAnimation/files/GUID-73C8C5B2-B0F8-4B96-9BB3-8AD257747E3D.htm) · [FBX 约束和烘焙](https://help.autodesk.com/cloudhelp/2025/ENU/Maya-Basics/files/GUID-FE8DBEAA-C2DD-43B3-9933-4BA4CDDEAA89.htm)

## 5. 无 DCC 解算的接入与实测

可用 FBX 作为静态参考资产，通过 Profile 记录每条链的近端、中间和末端关节、两段骨长与三维原生参考基、Pole 在独立上级空间的方向，以及帧间分支处理。手臂的方向参考存到胸廓或锁骨空间，腿部存到骨盆空间。设近端为 A，目标为 C，参考 Pole 点为 P。将 `P−A` 去掉沿 `C−A` 的分量，归一化得到弯曲方向。用目标骨长限制可达域并用两段 IK 求出肘或膝，再把几何结果换回目标原生局部旋转。腕掌朝向和足掌滚动单独求解。接触锁定生效时，根据踝至接触点的目标偏移共同修正足姿、踝位、膝和根高。 [现有两段 IK 与固定偏移 FK](rig_v2/solve.py)

**验证结果。** 用 FBX SDK 提取本文件的 28 个原生主关节。在内存中构建临时参考，按本文件的定位点配置四肢 Pole，调用现有 `Pose.seed_limb`。每条链测试参考末端、一个可达的变化目标、一个超最大可达距离 5 cm 的目标，共 12 项。参考与可达目标的末端位置残差均小于 **0.001 mm**，四肢的非根局部偏移保持不变。原参考中间点最大重建偏差约 **0.0047 mm**，来自右肘。超可达项在最大伸展处停止并报告 **5 cm** 的剩余误差。数值验证只使用当前静态骨架。下一轮写回测试应加入过伸临界、弯折过渡、左右镜像、足底接触和实际动作的逐帧校验。

这份骨架可用来验证身体、方向参考、四肢平面和末端约束。当前输入没有独立手指，适合把手掌及整手运动用作统一意图，保留有指动作的原始通道供需要的角色另行读取。机器处理保留 FBX 作为姿态和网格交换文件，将可求值的 IK 链、Pole、长度和限制记录到 Profile 和动作 NPZ。
