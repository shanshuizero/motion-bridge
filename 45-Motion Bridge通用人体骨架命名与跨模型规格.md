# Motion Bridge 通用人体骨架命名与跨模型规格

**推荐保留 V2 作为动画中转骨架，以 VRM 1.0 交换角色语义，以 HumanML3D 22 关节接文生动画，以 SMPL 系列接视频动捕和人体模型。** 需要让视频和文本模型共享一个更细的外部骨架时，可增加 SOMA 77 接口，分别接 GEM-X 与 Kimodo。四类接口各自保留骨架版本、关节顺序、绑定姿态和来源。本文以 2026-11-24 核对的公开规范和官方实现为依据。

## 1. 如何选标准

| 用途 | 采用的规范或事实标准 | 对 Motion Bridge 的含义 |
|---|---|---|
| **正式人体层级与名称** | ISO/IEC 19774-1:2019 H-Anim 2.0 按关节精度级别 LOA 定义命名与父子结构。第 2 部分提供运动数据和映射示例。 | 适合建立人体部位字典及外部规范导出。H-Anim 的 `humanoid_root`、`sacroiliac` 是其特定结构，应按功能映射到运动根和骨盆。 [H-Anim 层级](https://www.web3d.org/documents/specifications/19774/V2.0/Architecture/concepts.html) · [LOA 和参考尺寸](https://www.web3d.org/documents/specifications/19774-1/V2.0/Architecture/BodyDimensionsAndLOAs.html) · [运动映射](https://www.web3d.org/documents/specifications/19774-2/V2.0/MotionDataAnimation/Concepts.html) |
| **角色语义交换** | VRM 1.0 用 `humanoid.humanBones` 绑定 15 个必需语义以及可选语义到 glTF 节点索引。VRMA 使用同一人形语义表达动画。普通 glTF 的 `skin.joints` 提供节点索引与蒙皮关系，人体语义来自扩展或 Profile。 | 导入 VRM 时优先用显式映射。迁移到新目标角色时，检查角色 bind、层级及可选骨位。 [VRM 语义](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_vrm-1.0/humanoid.md) · [必需字段](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_vrm-1.0/schema/VRMC_vrm.humanoid.humanBones.schema.json) · [VRMA](https://github.com/vrm-c/vrm-specification/tree/master/specification/VRMC_vrm_animation-1.0) · [glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#skins) |
| **研究、数据集和人体参数** | SMPL / SMPL+H / SMPL-X、AMASS、HumanML3D。 | 用可验证的关节顺序和模型资产版本解析。参数人体的体型系数、模型关节变换和检测关键点应分开记录。 [SMPL 论文](https://is.mpg.de/ps/publications/smpl-2015) · [SMPL-X](https://smpl-x.is.tue.mpg.de/) · [AMASS 论文](https://arxiv.org/abs/1904.05866) · [HumanML3D 论文](https://openaccess.thecvf.com/content/CVPR2022/html/Guo_Generating_Diverse_and_Natural_3D_Human_Motions_From_Text_CVPR_2022_paper.html) |
| **工程制作与重定向** | Maya HumanIK 使用角色定义槽位，Unity 使用 Humanoid Avatar，Unreal IK Rig 使用链。FBX、BVH 和普通 GLB 可各自存放任意骨架名称。 | 导出保持目标原始节点路径、父子关系和蒙皮。对 Maya Blaze 等角色单独提供控制器 Profile。 [Maya HumanIK](https://help.autodesk.com/cloudhelp/2026/ENU/Maya-CharacterAnimation/files/GUID-5DEFC6E5-033C-45D5-9A0E-224E7A35131B.htm) · [Unity Avatar](https://docs.unity.com/en-us/engine/6000.3/manual/animation-section/animation-mecanim/avatar-creationand-setup/class-avatar) · [Unreal IK Retargeting](https://dev.epicgames.com/documentation/en-us/unreal-engine/ik-rig-animation-retargeting-in-unreal-engine) · [BVH 层级与通道](https://research.cs.wisc.edu/graphics/Courses/cs-838-1999/Jeff/BVH.html) |
| **骨轴、角度和接触分析** | ISB 的关节坐标系建议定义髋、踝、脊柱、肩、肘、腕的运动表述。 | 参考解剖轴定义测量屈伸、外展和扭转。没有解剖标定时，明确记录几何代理及置信度。 [ISB 下肢与脊柱](https://pubmed.ncbi.nlm.nih.gov/11934426/) · [ISB 上肢](https://pubmed.ncbi.nlm.nih.gov/15844264/) |

例如，H-Anim LOA-2 左臂用 `l_sternoclavicular → l_acromioclavicular → l_shoulder → l_elbow → l_radiocarpal`，左腿用 `l_hip → l_knee → l_talocrural` 继续接中足与脚趾。V2 将肩带自由度简化在锁骨链，将位置观测与独立旋转分开。导出 H-Anim 时保留这种简化的来源，按目标 LOA 处理多出的节点。 [H-Anim LOA-2 图 4.11](https://www.web3d.org/documents/specifications/19774/V2.0/Architecture/concepts.html)

## 2. 建议采用的 V2 骨架命名和层级

沿用仓库 `motion-bridge.biped-rig@2.0.0`。英文小写加下划线，`_l`、`_r` 代表角色自身的左、右。以下是完整关节结构的简写，`{s}=l,r`，`{digit}=thumb,index,middle,ring,pinky`。

~~~text
motion_root
└─ pelvis
   ├─ lumbar_lower
   │  └─ lumbar_upper
   │     └─ thorax_lower
   │        └─ chest
   │           ├─ neck_base → neck_upper → head
   │           │                           ├─ jaw
   │           │                           ├─ eye_l
   │           │                           └─ eye_r
   │           └─ clavicle_{s} → upper_arm_{s} → forearm_{s} → wrist_{s}
   │                                                          └─ {digit}_1_{s} → {digit}_2_{s} → {digit}_3_{s}
   └─ thigh_{s} → shin_{s} → ankle_{s} → ball_{s}
~~~

| 类型 | 数量与关键命名 | 使用方式 |
|---|---|---|
| 身体关节 | 25，含 `motion_root`、骨盆、脊柱颈头和双侧主链 | `motion_root` 承载独立路径和整体航向。骨盆负责剩余垂向位移与姿态。走路、转身和腾空时用明确的分解规则，同一位移只应用一次。 |
| 手指与面部关节 | 33，含双手各 15 指关节及 `jaw`、`eye_l`、`eye_r` | 输入缺失时沿用目标局部参考姿态并保留有效位。手指端点、目视方向及面部表情系数单独记录。 |
| 骨骼驱动标记 | 33，例如 `sternum`、`head_top`、`face_frame`、`palm_frame_l`、`heel_l`、`toe_tip_l` | 通过父骨和标定的局部偏移恢复。足底跟、前掌两侧及趾尖可构成接触和朝向约束。用 `ball_l` 表示前掌旋转枢轴，用 `toe_tip_l` 表示末端位置。 |
| 链与控制 | 36 条链、18 个控制 | `arm_basic_l`、`leg_basic_l` 用两段 IK 与 Pole，`arm_complete_l`、`leg_complete_l` 再纳入肩带和足掌。用 `trunk`、`neck_head`、`head_face` 保留姿势线与朝向。用 `full_body` 与双手、双足关系处理全身约束。控制器名、极向量和辅助骨保留各自的类型。 |

项目内部使用右手系、米、秒，+Y 向上、+Z 朝前、+X 指向角色左侧。V2 的局部主轴为 +X，每个关节保存真实参考基矩阵。交换时以各资产声明和已校验的基矩阵换轴。原生 bind、分析用参考姿态与 DCC 控制器零位分别存储。V2 的 1.70 m 参考模板用于一致的分析与测试，实际角色骨长和表面随各自资产保存。 [V2 关节、参考轴和标记定义](rig_v2/spec.py) · [CST 模板](schema/canonical-skeleton.template.json) · [V2 骨骼链方案](<41-Motion Bridge链式统一骨架V2方案.md>)

## 3. HumanML3D 22 与各骨架逐点对照

下面的索引从 0 开始，22 项是 HumanML3D 与 SMPL 家族共享的身体前缀顺序。表中父级来自 HumanML3D 的运动链。V2 栏是语义锚点，V2 原生父链以第 2 节为准。SOMA 栏使用 Kimodo 的 `somaskel77` 名称，**它有自己的独立索引**。VRM 括号内的项是可选语义。 [HumanML3D 数据](https://github.com/EricGuo5513/HumanML3D) · [22 点的运动链](https://github.com/EricGuo5513/HumanML3D/blob/main/paramUtil.py) · [SMPL 各命名表](https://github.com/vchoutas/smplx/blob/main/smplx/joint_names.py) · [Kimodo SOMA 节点与父级](https://github.com/nv-tlabs/kimodo/blob/main/kimodo/skeleton/definitions.py)

| 索引 | HumanML3D / SMPL | 父索引 | V2 锚点 | VRM 1.0 | SOMA 77 |
|---:|---|---:|---|---|---|
| 0 | `pelvis` | — | `pelvis` | `hips` | `Hips` |
| 1 | `left_hip` | 0 | `thigh_l` | `leftUpperLeg` | `LeftLeg` |
| 2 | `right_hip` | 0 | `thigh_r` | `rightUpperLeg` | `RightLeg` |
| 3 | `spine1` | 0 | `lumbar_lower` | `spine` | `Spine1` |
| 4 | `left_knee` | 1 | `shin_l` | `leftLowerLeg` | `LeftShin` |
| 5 | `right_knee` | 2 | `shin_r` | `rightLowerLeg` | `RightShin` |
| 6 | `spine2` | 3 | `lumbar_upper` | （`chest`） | `Spine2` |
| 7 | `left_ankle` | 4 | `ankle_l` | `leftFoot` | `LeftFoot` |
| 8 | `right_ankle` | 5 | `ankle_r` | `rightFoot` | `RightFoot` |
| 9 | `spine3` | 6 | `chest` | （`upperChest`） | `Chest` |
| 10 | `left_foot` | 7 | `ball_l`（前足代理） | （`leftToes`） | `LeftToeBase` |
| 11 | `right_foot` | 8 | `ball_r`（前足代理） | （`rightToes`） | `RightToeBase` |
| 12 | `neck` | 9 | `neck_base` | （`neck`） | `Neck1` |
| 13 | `left_collar` | 9 | `clavicle_l` | （`leftShoulder`） | `LeftShoulder` |
| 14 | `right_collar` | 9 | `clavicle_r` | （`rightShoulder`） | `RightShoulder` |
| 15 | `head` | 12 | `head` | `head` | `Head` |
| 16 | `left_shoulder` | 13 | `upper_arm_l` | `leftUpperArm` | `LeftArm` |
| 17 | `right_shoulder` | 14 | `upper_arm_r` | `rightUpperArm` | `RightArm` |
| 18 | `left_elbow` | 16 | `forearm_l` | `leftLowerArm` | `LeftForeArm` |
| 19 | `right_elbow` | 17 | `forearm_r` | `rightLowerArm` | `RightForeArm` |
| 20 | `left_wrist` | 18 | `wrist_l` | `leftHand` | `LeftHand` |
| 21 | `right_wrist` | 19 | `wrist_r` | `rightHand` | `RightHand` |

- **胸和颈需按链适配。** 三节脊柱的映射以骨盆与胸为主要锚点，中间按参考链长及弯曲分布重采样到 V2 的四节躯干。SOMA 还有 `Neck2`，可对应 `neck_upper`。VRM 只有 `chest` 或只映射 `spine` 时，结合肩颈挂接与实测躯干曲线确定锚点。
- **肩、手和脚的名称容易歧义。** VRM / SOMA 的 `leftShoulder` / `LeftShoulder` 指肩带，SMPL 的 `left_shoulder` 指大臂根。HumanML3D 的 `left_foot` 是踝的子点，可约束前足方向。VRM 的 `leftFoot` 对应踝。SMPL24 还有索引 22、23 的 `left_hand`、`right_hand`，应按手腕的远端子关节处理。
- **手指按枢轴确认。** V2 的非拇指三节通常对应指近、中、远三节的旋转枢轴。VRM 1.0 拇指语义是 `leftThumbMetacarpal → leftThumbProximal → leftThumbDistal`。SOMA77 的非拇指有四个关节再接末端，映射时核对基部与指节枢轴，可将多余掌骨旋转分配给目标支持的部位。真实掌骨、趾根骨与非蒙皮末端各自记录。 [VRM 手指语义](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_vrm-1.0/humanoid.md) · [SOMA 手指结构](https://github.com/nv-tlabs/kimodo/blob/main/kimodo/skeleton/definitions.py)

### 3.1 已用 FBX SDK 核对的本地目标

以下是工作区关联的两份 FBX 实测结果。MetaHuman 的不同导出资产可能使用不同脊柱节数和辅助骨。每次接入以所选 FBX 为准。 [Epic MetaHuman 自定义 IK Retargeter](https://dev.epicgames.com/documentation/metahuman/create-a-custom-ik-retargeter) · [本项目既有 MetaHuman 记录](<19-CST模块化骨架与MetaHuman全量记录.md>)

| 身体链 | MetaHuman `base_rig_male_170cm.fbx`，78 个骨骼节点、9 个网格节点 | AdvancedSkeleton `adv_rig_jnt.fbx`，79 个骨骼节点、0 个网格节点 |
|---|---|---|
| 根与躯干 | `root → pelvis → spine_01 → spine_02 → spine_03 → spine_04 → neck_01 → neck_02 → head` | `Root_M → Spine1_M → Spine2_M → Chest_M → Neck_M → Head_M`。此文件的 `Root_M` 还是左右髋的父节点。 |
| 左臂 | `clavicle_l → upperarm_l → lowerarm_l → hand_l` | `Scapula_L → Shoulder_L → ShoulderPart1_L → Elbow_L → ElbowPart1_L → Wrist_L`。主关节和 Part 节点分别标注。 |
| 左腿与脚 | `thigh_l → calf_l → foot_l → ball_l`。 `heel_l` 是 `foot_l` 的子节点。 | `Hip_L → HipPart1_L → Knee_L → KneePart1_L → Ankle_L → Toes_L → ToesEnd_L`。 |
| 左手 | `hand_l → index_metacarpal_l → index_01_l`。 `thumb_01_l` 直接挂 `hand_l`。 | 手腕下有独立指链。按实测父级与末端角色区分每个指节点。 |

Maya 控制器动画仍需目标场景的控制器 ID、局部零位、约束、IK/FK 切换和动画层映射。上述 AdvancedSkeleton FBX 提供骨骼与层级证据。

## 4. 视频转动画的命名与输入

### 4.1 图像或三维关键点

| 观测角色 | COCO 17 索引（左 / 右） | MediaPipe Pose 33 索引（左 / 右） | V2 使用方式 |
|---|---|---|---|
| 肩、肘、腕 | 5/6、7/8、9/10 | 11/12、13/14、15/16 | 分别进入大臂根、肘、腕的位置观测。肩带前伸、掌法线和前臂扭转需要额外证据。 |
| 髋、膝、踝 | 11/12、13/14、15/16 | 23/24、25/26、27/28 | 作为髋、膝、踝代理。双髋中点可估计骨盆位置，结合肩线与时序拟合躯干。 |
| 跟、前足 | — | 29/30、31/32（`foot_index`） | 用于足向、接触候选及落地相位。需结合可见度、地面与足点高度。 |
| 面部 | 鼻 0、眼 1/2、耳 3/4 | 鼻 0、眼中心 2/5、耳 7/8 | 面向线索，和头骨枢轴、眼球旋转分开。 |

COCO 的关键点连线用于检测和标注。MediaPipe 同时提供图像关键点和以双髋中点为原点的米制三维关键点。两种数据都缺少目标角色的 bind 和旋转，使用时记录遮挡、有效位、相机标定和深度来源。场景根路径需要相机/场景估计或其他位移证据。 [MMPose COCO 官方配置](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/coco.py) · [MediaPipe Pose Landmarker 输出](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)

### 4.2 可提供人体模型参数或骨架动画的项目

| 项目 | 实际输入输出和骨架 | 建议采用的接入点 |
|---|---|---|
| **WHAM**，CVPR 2024 | 单目视频恢复 SMPL 运动。官方 demo 提供世界路径或仅相机坐标的运行方式。 | 读取对应模式的姿态、平移和体型。先验收重建，在目标端另算脚面和锁足。 [官方项目](https://wham.is.tue.mpg.de/) · [代码](https://github.com/yohanshin/WHAM) |
| **GVHMR**，SIGGRAPH Asia 2024 | 官方 demo 分别存 `smpl_params_incam`、`smpl_params_global`，并用 SMPL-X 模型解码。 | 世界运动使用 global 轨迹。身体、手指和面部的实际可用性按字段及模型配置记录。 [论文及代码](https://github.com/zju3dv/GVHMR) · [官方 demo](https://github.com/zju3dv/GVHMR/blob/main/tools/demo/demo.py) |
| **FlowHMR / FlowHMR-Windows** | FlowHMR 用 SAM 3D Body 提取视频人体特征，原始动作最终以 SMPL+H 表示。官方工具可保存 NPZ 并选用 FBX 导出。Windows 分支还可导出到已匹配的角色。 | 首选原始 SMPL+H FBX 作为现有 SDK 管线的夹具。直读 NPZ 时固定上游版本、数组键、帧率与关节顺序。角色导出版按角色 Profile 摄取。 [FlowHMR](https://github.com/flowhmr/flowhmr) · [推理说明](https://github.com/flowhmr/flowhmr/blob/main/docs/inference.md) · [Windows 导出说明](https://github.com/xiaoerofficial021-collab/FlowHMR-Windows/blob/main/docs/retarget-export.md) |
| **SAM 3D Body** | 单图人体重建，使用 MHR。官方代码提供 MHR70 关键点定义及独立的人体模型参数。 | 视频流程逐帧使用时另做身份跟踪、时序和相机恢复。将 MHR70 当作观测表，模型骨骼读取相应 MHR 资产。 [代码和权重入口](https://github.com/facebookresearch/sam-3d-body) · [MHR70 定义](https://github.com/facebookresearch/sam-3d-body/blob/main/sam_3d_body/metadata/mhr70.py) |
| **GEM-X** | 公开代码提供 Body Pose、Hand Pose 和时序 Body Motion。Body Motion 输出相机及世界空间的 SOMA 参数。 | 按版本读取 SOMA 参考资产和有效旋转。体型保留为源模型参数，与目标角色的长度和碰撞代理各自存储。 [GEM-X](https://github.com/NVlabs/GEM-X) · [模型与数据接口](https://github.com/NVlabs/GEM-X/blob/main/docs/MODEL_OVERVIEW.md) |

**SMPL 家族的数量口径。** 计入模型根骨盆时，SMPL 为 **24**，SMPL+H 为 **52**（身体 22 加双手 30），SMPL-X 为 **55**（身体 22 加双手 30、眼和下颌 3）。SMPL-X 代码的 `NUM_JOINTS=54` 对应由不同 pose 参数提供的非根关节，根在 `global_orient`。完整输出 `joints` 还可能含表面点或重排点。应以官方父索引、运动学资产、模型参数字段和已校准映射读取。AMASS 的常见官方数据用 SMPL+H 参数保存动作，导入再读取形体系数、全局位移和原始帧率。 [模型参数和父索引实现](https://github.com/vchoutas/smplx/blob/main/smplx/body_models.py) · [AMASS](https://amass.is.tue.mpg.de/) · [AMASS 官方加载示例](https://github.com/nghorbani/amass)

## 5. 文生动画的命名、结构和输出

| 项目或数据 | 关节与表示 | 接入规则 |
|---|---|---|
| **HumanML3D**，CVPR 2022 | 22 个身体点，数据集常规采样 20 fps。提供三维关节位置和动作特征。KIT-ML 是另一套 21 点拓扑。 | 按第 3 节的索引解码。保留原始时基与裁切信息。以 `humanml22` 和 `kit21` 两个明确的 profile 区分。 [数据与预处理](https://github.com/EricGuo5513/HumanML3D) · [论文](https://openaccess.thecvf.com/content/CVPR2022/html/Guo_Generating_Diverse_and_Natural_3D_Human_Motions_From_Text_CVPR_2022_paper.html) |
| **MDM、MoMask、MotionGPT** | 都有 HumanML3D 路线。MDM 用扩散，MoMask 用离散标记与掩码建模，MotionGPT 使用动作标记和语言。 | 同一套 HumanML3D 解码器可复用，权重版本和模型输出文件模式单独处理。由 263 维特征还原根路径和输出姿态，用 FK / IK 回读检查。 [MDM 论文](https://arxiv.org/abs/2209.14916) · [MDM 代码](https://github.com/GuyTevet/motion-diffusion-model) · [MoMask 论文](https://openaccess.thecvf.com/content/CVPR2024/html/Guo_MoMask_Generative_Masked_Modeling_of_3D_Human_Motions_CVPR_2024_paper.html) · [MoMask 代码](https://github.com/EricGuo5513/momask-codes) · [MotionGPT](https://github.com/OpenMotionLab/MotionGPT) |
| **Motion-X**，NeurIPS 2023 | 提供配对动作语言与全身 SMPL-X 参数，发布目录含 `smplx_322`。官方解析分别读取身体、双手、下颌、面部参数、位移和体型。 | 适合需要手势和表情的训练或验证。322 是该数据发布的参数向量宽度，关节层级使用对应人体模型。眼球与其他面部通道按实际字段覆盖判断。 [数据和解析示例](https://github.com/IDEA-Research/Motion-X) |
| **Kimodo** | 支持文本加稀疏或全身姿势约束。SOMA 预设内部使用 30 点，公开导出扩成 SOMA 77，另有 22 点 SMPL-X 身体路线和 G1 机器人路线。 | SOMA NPZ 可读 `posed_joints`、`local_rot_mats`、`root_positions`，亦可用 SOMA BVH。区分由生成器直接支持的通道和由 30→77 补全的通道。与 GEM-X 共享语义映射前先对照绑定版本和关节顺序。 [Kimodo 方法](https://research.nvidia.com/labs/sil/projects/kimodo/) · [官方代码](https://github.com/nv-tlabs/kimodo) · [骨架版本](https://research.nvidia.com/labs/sil/projects/kimodo/docs/key_concepts/skeleton.html) · [输出字段](https://research.nvidia.com/labs/sil/projects/kimodo/docs/user_guide/output_formats.html) |

HumanML3D 的 **263 维**使用 `4 + 21×3 + 21×6 + 22×3 + 4` 的布局，依次为根的转向增量、地面位移增量和高度共 4 维，非根关节的旋转不变位置 63 维，非根 6D 旋转 126 维，22 点局部位移特征 66 维，以及 4 路足接触代理。按发布模型的均值、标准差和官方解码器还原，根平面速度积分采用官方的帧间约定。接触代理来自编码规则，进入 V2 后仍根据实际足部、时基与相位复核。普通 22 点输出可表达基础全身时序与姿势，对手指、掌法线、足内外翻、脸部表情的精度受输入证据约束。 [MDM / HumanML3D 特征和解码代码](https://github.com/GuyTevet/motion-diffusion-model/blob/main/data_loaders/humanml/scripts/motion_process.py)

**什么时候增加 SOMA。** 若目标是同一套外部名称覆盖视频和文本两条链路，SOMA-X 提供参数人体与统一网格骨架的实现，GEM-X 与 Kimodo 提供上下游样例。若主要目标是接已有 FBX、MetaHuman、Blaze 和 HumanML3D 模型，V2 加 VRM / SMPL 适配的迁移工作量较小。SOMA 的模型资产、推理代码和各权重需分别核对许可与版本。机器人方向的 SOMA Retargeter 可对照约束构建，与动画角色写回的目标 Profile 分别评估。 [SOMA-X 代码](https://github.com/NVlabs/SOMA-X) · [SOMA 技术报告](https://research.nvidia.com/labs/dair/soma-x/soma-x-technical-report.pdf) · [SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter)

## 6. Motion Bridge 接入契约与验收

### 6.1 每套映射的最小记录

| 字段 | 具体内容 |
|---|---|
| 数据身份 | `source_format`、导出器或模型版本、权重标识、`source_joint_order`、`source_parents`、骨架指纹和时间戳。FBX 记录 take、原始节点路径、单位、轴和旋转约定。 |
| 语义映射 | V2 槽位、源节点 ID 或数组索引、源父链、侧别、数据类型、人工确认与候选置信。类型至少区分变形关节、末端/表面标记、辅助骨、控制器。 |
| 参考与几何 | 源和目标 bind、可选原生动作参考、关节轴、父空间偏移、骨段长度和旋转自由度。虚拟点带 `driver_joint` 和局部偏移。肩髋宽、肢体长、手足尺寸及碰撞代理作为角色属性。 |
| 动作与证据 | 位置、旋转和根结构分别保存有效位。额外记录观测来源、朝向是否标定、接触是否推定、脚跟或前掌接触类型、极向量和构成平面的关节。模型生成、推断、目标默认姿态有不同来源。 |
| 分析与编辑 | 按胸廓或骨盆参考系存关节点轨迹、角度、速度、加速度、jerk、相位、接触和动作意图。目标输出记录实际 FK 与目标动画层。 |

映射优先级依次为**当前资产的人工覆盖、文件内显式语义、已确认的同骨架 Profile、名称和候选打分**。每条映射经过层级、左右和枢轴几何校验，歧义记录后供人工确认。已知模型的数组按格式与版本选取固定 Profile，并核对关节数、顺序与父边。任意未知骨架可沿用项目的本地候选排序，同一骨架家族保留已确认映射。 [本地自动映射](rig_v2/mapping.py) · [V2 到 CST 的现有适配](rig_v2/transfer.py) · [Skeleton-Aware Networks 论文](https://arxiv.org/abs/2005.05732) · [对应开源实现](https://github.com/DeepMotionEditing/deep-motion-editing)

### 6.2 从命名走到可用姿势

1. **读原生证据。** 视频关键点保留相机/世界空间与遮挡标志。人体参数按原模型权重求出关节和转动。文生动画按所用模型恢复根、关节和有效通道。FBX、GLB、BVH 用真实父级和本地变换求值。
2. **对齐语义与关节局部空间。** 同一个关节词不保证参考旋转或枢轴相同。局部增量可按 `Δsrc = Rsrc_refᵀ Rsrc(t)` 提取。有标定的基变换 `C` 时，目标局部姿态先用 `Rtgt_ref · (C Δsrc Cᵀ)` 初始化。多节胸腰和辅助扭转骨沿链分配。只有三维点时以链向、肘膝平面和末端轨迹求姿态，轴向扭转使用带置信的先验。
3. **按意图在目标骨架求解。** 固定非根骨段和原生挂接，以源方向、归一伸展率、曲线时序、组合角及接触为任务。在长臂和短臂、长腿和短腿之间保持动作的相对幅度与节奏。明确接触才进行点锚、鞋底法向或脚掌滚动。前足代理与完整足朝向分别计算。
4. **按目标导出。** 向原生 FBX 写回姿态。Maya Blaze 的控制器与动画层另经控制器 Profile 和回读验收。任何中转资产的 `names`、父级数组和骨架哈希须与清单一致。 [链平面与轨迹规则](<44-Motion Bridge V2动画师生存手册与骨骼链曲线校验.md>)

### 6.3 最小验收清单

| 测试夹具 | 通过条件 |
|---|---|
| HumanML3D 22 点静止、单侧抬臂、向前转身 | 22 个索引和 21 条父边与权威定义一致。左右和根方向正确，体型差异时仍保留摆动相位。缺手指、脚跟和掌法线时按缺失记录。 |
| SMPL24 / SMPL+H52 / SMPL-X55 各一条 | 同模型同时间的官方 FK 与解析结果对齐。只在支持范围内报告手指与面部旋转。对单侧测试动作检查手指顺序、平移单位与旋转分量。 |
| VRM 15 槽和完整 VRM 各一份 | 语义索引有效、骨位唯一、祖先关系合法。可选链按实际有无处理。 |
| SOMA30 与 SOMA77 | 按官方版本验证父链、关节名及旋转序列的 FK。30→77 的补全关节在报告中标注来源。GEM-X 和 Kimodo 分别进行源重建校验。 |
| MetaHuman 与 AdvancedSkeleton 两个目标 | FBX SDK 对原生节点、目标非根偏移、时基、绑定及写回结果核验。以单手触碰、步行转身和有脚尖滚动的动作分别检查掌、膝足、支点与身体姿势。 |

本文完成命名、层级、模型规格与本地目标的核对。新建适配器和推理质量验证按上表分别执行。
