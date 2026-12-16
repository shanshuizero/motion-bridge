# Motion Bridge V2 动作库验证与 Blaze 写回准备

V2 摄取已接入源动画库的 FBX。动作从源骨架的关节空间、肢体平面和接触证据转为 V2 动作包，生成 58 骨 V2 预览 FBX。Blaze 准备阶段从动作包恢复原始观测，在实测 Blaze 骨架上重新求解，再换算成现有 Maya FK 写回适配器使用的轨道。

## 1. 映射模型和来源

| 项目 | 本地实现 |
|---|---|
| 训练记录 | 从前次 ADV 批量回读结果提取每种精确拓扑的一份对应关系，回查源文件 SHA-256。实际使用 30 个拓扑、9 个命名与骨架家族。历史对应关系是已有管线校验的标签，可用于工程回归。独立人工真值仍需补充。 |
| 输入特征 | 关节和父节点名称的 2–4 字符片段、归一高度、父子距离和方向、层级深度、分叉、下游比例、候选辅助结构和侧别。左右共用部位得分，由侧别与链搜索负责分配。 |
| 学习 | NumPy 加权岭回归，权重按家族和正样本平衡。单模型 1,881 个系数。产物含全量权重和 9 组留出家族权重，CPU 推理无需额外机器学习框架。 |
| 解码 | 输入 FBX 默认参考以米与 Y-up 求值。对四条主肢体整链评分，约束单槽唯一、左右、祖先顺序及段长比。骨架可能以坐姿或侧卧作为默认参考，长度过滤同时考虑其三维范围。保存候选、得分和原因。匿名骨或拓扑冲突时输出诊断。 |
| 可选链 | 锁骨、头颈及脚部末端通过可辨认标签与实际层级补充。当前训练准确率只统计骨盆与双侧主手臂、主腿共 13 个槽位。 |

按骨架家族留出，每次用其余家族拟合模型。表中的总数为 30 × 13 个核心槽位。开发期间用这些回归结果修正了过滤条件，数字是家族留出的开发回归。新的拓扑样本另记在探索报告。 [训练清单与逐拓扑结果](../umf-data/motion-bridge-v2-retarget-library/training.json)

| 方法 | 正确槽位 | 已匹配槽位 |
|---|---:|---:|
| 原名称规则 | 312 | 312 |
| 本轮名称与拓扑约束，关闭学习得分 | 342 | 342 |
| 模型与拓扑，关闭名称规则加分 | 378 | 390 |
| 学习评分、名称与拓扑共同解码 | **390** | **390** |

在另外 6 个训练集中未出现的精确拓扑上，三份人形 FBX 通过自动映射与 V2 SDK 回读。匿名骨 `dance4`、局部上肢 `hand_jive` 和带尾部且呈四足支撑的 `cat_quadraped` 返回弃判。新拓扑的输出验证覆盖结构、求解和回读，阶段报告未提供独立人工语义标注。 [新拓扑结果](../umf-data/motion-bridge-v2-retarget-library/unseen-topology/summary.json)

## 2. 动作观测传到 V2 的路径

1. **采样原 take。** 保留原 FBX 栈名、起止 tick、逐帧时标和帧率，同时保存 SDK 读取的原生关节位置和旋转。根据源资产的实际父空间复验 FK、肢体 IK 和全身 IK 三种重建。
2. **提取意图观测。** 保存源参考与运动 FK、源和清洗后的轨迹、肘膝弯曲与 Pole 平面、关节可见或可用状态、根轨迹、脚掌方向和接触证据。链数据保留一到三阶导数。双腕间距、全身组合角、头颈与身体方向保存为曲线与统计。当前意图是这些可测量的关系、幅度与时序。
3. **按 V2 身材求解。** V2 腰胸曲线按弧长分配。目标保持肩胯偏移和各段骨长，使用解析肢体 IK 建立全身初值，再结合相对位置、组合角、足部方向和接触任务校准。根轨迹按源与目标腿长比例适配。来自脚趾、踝部或腿平面的足向证据各有方法标签。源缺证据的关节保留目标默认局部姿态。当前运行通道覆盖身体、头颈、腕与踝。独立掌面、手指、眼、颌和前掌滚动动画留在参考或记录层。
4. **保存可复现资产。** 案例目录把源 FBX 与 V2 FBX 并排放置。V2 动作包保留原生和标准视图。后续换角色可用同一份源观测重求解。SDK 复验全部 58 骨的输出姿势及原采样时刻。

| 每条动作的文件 | 内容 |
|---|---|
| `source.fbx` 与 `v2.fbx` | 原文件字节副本与 V2 标准骨架动画。 |
| `source-rig.json` 与 `mapping.json` | 源骨架参考、节点及 CST 适配、模型版本、候选和约束诊断。 |
| `native.npz`、`solver.npz` 与 `v2.npz` | 原生采样、可重新求解的 FK/IK/全身观测、标准骨架局部及世界姿势。 |
| `chains.npz`、`motion.npz` 与 `pose.npz` | V2 链成员对应的点轨迹与有效位、逐段姿势与角度速度、接触和拟合误差。没有观测到的源标记保留无效位。 |
| `quality.json` | 源重建、目标骨长和父子挂接、SDK 回读、时相相关性及待复审项。 |

## 3. 实测范围和使用界限

主批次通过 **21 条源 FBX、9 个家族、12 种精确拓扑、35,802 帧、1,259.28 秒**。包含跑步、滑雪、划船、演讲、投掷、跳绳与潜行回归。最长为 `walking_shopng_dep_store_long` 的 300.60 秒与 9,019 帧。跨 21 个导出，SDK 回读相对 V2 求解结果的最大位置误差为 0.00136 mm，最大旋转误差为 0.000472°。所有 273 个主批次核心槽位与历史对应一致，其中 42 个槽位由模型排序和链搜索补足。 [主批次](../umf-data/motion-bridge-v2-retarget-library/summary.json) · [独立复核](../umf-data/motion-bridge-v2-retarget-library/verification.json)

`intent-review.csv` 记录四肢屈伸、躯干前倾、双腕间距的时间对齐相关性和误差。全身校准使 5 条动作的整体相对位置 RMS 下降，16 条上升，其中多条换取了更小的支撑滑移。例如最长步行动作的滑速 RMS 从 0.115 m/s 降至 0.002 m/s，左右膝屈伸相关性为 0.61 和 0.63。时基、动作曲线和接触各有独立的验收信号。 [逐 take 指标](../umf-data/motion-bridge-v2-retarget-library/intent-review.csv)

`betty` 缺乏可用于强约束的稳定支撑窗，V2 足部比名义地面最低约 94.6 cm。部分舞蹈或低姿动作的组合姿势也需复审。`review_flags` 报告穿入名义地面超过 6 cm、支撑滑速 RMS 高于 0.20 m/s 或整体位置拟合 RMS 高于 20 cm 的样本。主批次有 9 条触发复审。该实现沿用骨架接触与表面代理规则，真实地板、坐具、道具接触和皮肤穿插尚缺直接测量。 [复审清单](../umf-data/motion-bridge-v2-retarget-library/verification.json)

## 4. Blaze 的离线交接

在同一个 V2 标准动作包中，Blaze 准备阶段读取 `solver.npz` 的可移植观测和 `native.npz` 的测量参考。用实测 Blaze Profile 的腿长、肩胯挂接和局部参考进行全身求解。输出保留源时标和目标固定偏移。经现有 Blaze 校准矩阵转换成 `RootX_M` 与 `FK…` 控制器的局部轨道，旋转顺序来自绑定。除 `RootX_M` 外，轨道校验要求局部平移与绑定一致。

每条动作输出与现有烘焙器兼容的关节 NPZ、控制器 NPZ 和 `blaze.json`。骨骼矩阵为 Maya 行向量约定且平移单位为厘米。当前交付验证到所测量的绑定参考与离线控制器数学往返。Maya 场景写入、动画层设置、IK/FK 模式切换以及网格回读属于实际写回阶段。 [Blaze 准备清单](../umf-data/motion-bridge-v2-retarget-library/blaze-ready/summary.json) · [已有 Maya FK 烘焙器](../umf-data/motion-bridge-blaze-maya-20261123/full_body/bake_full_body.py)

## 5. 复现

从 `motion-bridge` 目录使用已安装 FBX SDK 与 NumPy 的 Python 3.10。下列命令中的批量目录也可换成新的输出路径。批量支持 `--include` 选择历史索引里的回归和长片，`--family-holdout` 可对指定单文件启用留出推理。

~~~powershell
$library = '../new_animation_lib'
$previous = '../umf-data/motion-bridge-adv-rig-batch-20261120'
$workout = '../umf-data/motion-bridge-v2-retarget-library'
$blazeRig = '../umf-data/motion-bridge-blaze-maya-20261123/full_body/target_rig.json'
$env:OPENBLAS_NUM_THREADS = '1'

python -m rig_v2.pipeline train $library $previous $workout
python -m rig_v2.pipeline batch $library $previous $workout --count 21 --min-seconds 4.5 --max-seconds 100 --workers 8 --include 001_skiing --include 002_run4_jshh_2 --include 003_canoeing --include 004_ntsc_political_address2 --include 006_throw_ball --include 010_walking_shopng_dep_store_long --include 031_skip_ropex --include 076_sneakh1
python -m rig_v2.pipeline prepare-batch $workout $blazeRig --workers 6
python -m rig_v2.pipeline transfer "$library/running/run_stop.fbx" "$workout/joint-ranker.npz" "$workout/new-run_stop"
~~~
