# Throw Ball 首帧修复与长动画验证

## 根因

`throw_ball.fbx` 的 take `Scene` 有 179 帧，首样本约为 `0.033333 s`。上一版和新版的 SDK 采样时刻都与原片逐样本一致。源文件有 53 根骨骼，使用 `Hip`、`Abdomen`、`Chest` 和 `Left/Right_Shoulder` 等骨名，FBX 中没有 Bind Pose 记录。

SDK 在默认时刻读到的关节变换与首帧几乎重合。全骨架最大位置差为 `5.78 × 10⁻⁶ m`，最大旋转差约为 `0.000013°`。这组默认值本身是投掷准备姿势。旧流程用它作为跨骨架旋转增量的零位，使首帧的手臂下垂、屈肘、骨盆与躯干前倾在计算增量时被抵消。随后全身 IK 又用同一零位生成拟合目标，令旧报告漏掉了肉眼可见的首帧差异。

## 修复方式

1. 绑定相对解算记录取用的参考姿态。提供明确 Biped 参考时使用该参考。无明确参考且 FBX 默认肢体相对 T-pose 的偏离超过 30° 时，在原骨长上构造严格传递参考。原始 FK 重放仍直接读取 SDK 的原骨架采样。
2. 在这类资产上，用每帧原片量得的上臂、前臂、大腿和小腿方向，分别乘以目标绑定骨长。双骨 IK 从目标肩或髋出发复现弯曲。脚腕用原片踝至趾方向调整整只脚，脚趾保留绑定局部变换。
3. 全身校准同时拟合骨盆相对关键点和独立骨段向量。肩、头颈、躯干可以按实际目标拓扑调整，骨段方向任务约束双臂、双腿和脚，减小肩带拟合对肢体姿势的牵扯。写回按目标 FBX 绑定轴求旋转，非根关节的局部偏移作为 SDK 验收项。
4. 除目标拟合误差外，报告增加 `raw_link_directions_deg`。在各自固定朝向下，直接比较源 FBX 的骨段和目标 FBX 回读的骨段。该指标不依赖解算器生成的目标，能检查初始 pose 被错误地中和的情况。

## throw_ball 独立复测

按 15 条可对照的骨段，在各自固定角色朝向下比较原片与输出。首帧平均方向误差从 41.21° 降到 3.20°，逐帧汇总从 42.43° 降到 5.22°。 [诊断数据](../umf-data/motion-bridge-long-retarget/throw_ball_diagnosis.json) · [首帧前视和侧视](../umf-data/motion-bridge-long-retarget/throw_ball_first_pose.png)

| 首帧骨段 | 上一版 | 优化版 |
|---|---:|---:|
| 左大臂 | 81.7° | 3.18° |
| 左前臂 | 50.1° | 0.58° |
| 右大臂 | 53.9° | 2.81° |
| 右前臂 | 69.0° | 0.79° |
| 骨盆到颈根 | 31.9° | 0.79° |

肩带受源角色与 MetaHuman 锁骨长度和挂点的差异影响。优化版首帧左、右锁骨至肩根方向仍有约 14.3° 和 9.3° 偏差。首帧对照图将骨盆和朝向对齐，源骨架按平均腿长整体等比缩放，方便辨认姿势和体型差异。 [原片](../umf-data/motion-bridge-long-retarget/throw_ball.source.fbx) · [优化版](../umf-data/motion-bridge-long-retarget/throw_ball.retarget.fbx)

## 较长动作复跑

候选按 FBX take 实际时长筛选，并抽样检查头、手、脚或骨盆在时间范围内的移动。测试覆盖长对话、坐姿、列车站立、舞蹈、划艇、滑雪、跑步和步行。原片和目标 FBX 放在同一目录。每条从原始库重新摄取，并记录三套源回放、逐帧 SDK 写回、目标蒙皮、骨长和接触误差。 [批次入口](../umf-data/motion-bridge-long-retarget/README.md)

```powershell
$mb = 'D:/GAT/Python/GDesktop310/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $mb -m examples.tools.validate_pose_library '../new_animation_lib' '../umf-data/long-retarget-rerun' `
  --guide 'D:/cursor_work/transform_animation/metahuman/base_body/max_biped_joint.fbx' --suite long --workers 3
```
