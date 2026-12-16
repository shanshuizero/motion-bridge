# Motion Bridge 产品版实施与校验记录

Windows 11 工作台采用 Tauri 2、React、TypeScript、Three.js 和独立的 Python 3.10 / FBX SDK 进程。当前产物供本地验证。首发仍以 P0–P3 的完整准出为条件。

## 工作台与运行方式

工作台的 Mapping 窗口显示源骨架树、语义槽位、候选链及骨轴。人工确认后按骨架参考指纹保存语义与参考旋转。同一骨架的新动画可读取最新确认档案。动作窗口使用已缓存的源、V2 和目标世界姿势采样，支持多轴 FK、IK 末端及极向量偏移、帧段过渡、版本前进后退和关节世界坐标曲线。

两个窗口共享视图操作。左键选择关节，Alt 加左键、中键、右键分别环绕、平移、推拉，F 聚焦选中，A 查看全部。Q 选择，E 显示本地、父级或世界空间的旋转环。动作窗口的 W 切换到 IK 末端工具。通道栏显示父级局部平移与相对参考姿势的 XYZ 旋转，旋转可用回车确认数值。Mapping 的调整通过「确认当前映射」保存，动作的调整通过「提交姿势修正」写入当前帧或所选帧段。

1. 在本机试用安装包时，运行目录使用本地应用数据目录下的 `Motion Bridge`。有独立 Python SDK 环境时，可用 `MOTION_BRIDGE_PYTHON` 或目录内的 `python-path.txt` 指明解释器。
2. 打开 `run_stop.fbx`，检查源骨架、take 和 `Hips` 等映射槽位。确认档案后点击「求解并校验」。
3. 在姿势窗口选择 `wrist_r`，设置 `[30,45)` 和两端过渡，提交修正。米制和厘米制出口均通过 FBX SDK 回读后发布。
4. 在 Maya 2025 通过 Plug-in Manager 加载 `product/maya_connector.py`。用 `MOTION_BRIDGE_DESKTOP` 或应用数据目录内的 `desktop-path.txt` 指向桌面程序。在未编辑的 Blaze 场景打开菜单中的工作台，选择会话，读取目标绑定，生成控制器计划，应用动画层。
5. 查看 `MotionBridge` 覆盖层，使用工作台回读或静音该层进行对照。Maya 菜单可以另存新的 `.ma` 副本。

开发环境可以直接打开浏览器版本。在两个终端分别于项目目录和 `desktop` 运行以下命令。

```powershell
python -s -E -m product.service serve
```

```powershell
npm.cmd ci
npm.cmd run dev
```

打开 `http://127.0.0.1:5173`。开发服务可用 `--project` 和 `--discovery` 指定测试目录。对应的 Vite 进程用 `MOTION_BRIDGE_DISCOVERY` 读取该发现文件。

正式构建使用 Rust MSVC x64、Windows SDK 和 Node，版本以 `Cargo.lock` 和 `package-lock.json` 为准。本机验证使用 Rust 1.100.0、Python 3.10.20、FBX 绑定 2020.3.9、NumPy 1.26.4 和 pygltflib 1.16.5。`MOTION_BRIDGE_PORTABLE_PYTHON` 可指向带这些依赖的独立解释器目录，本地构建会将其放入引擎资源。构建命令为 `npm.cmd run tauri build`。测试构建可加 `-- --debug`。

### NSIS 临时文件报错

出现 `Error writing temporary file. Make sure your temp folder is valid.` 时，可以使用文件名带 `setup-tempfix` 的安装包。原包的完整性和诊断进程下的临时目录读写通过校验。重新打包时关闭 NSIS 整包压缩，移除了安装启动时用于整包解压的临时缓存路径。新版约 121 MiB，适用当前用户的安装方式，已通过包完整性校验。自动发起新版安装时 Windows 返回了取消状态。随后确认本机已有当前用户安装，工作台窗口与后台服务均已启动，且程序、服务、标准骨架和 SDK 文件的指纹与新版内容一致。

便携版本适用于已具备 WebView2 的 Windows 11。将 ZIP 解压到可写的目录，打开解压目录中的 `motion-bridge.exe`。同级的 `engine` 目录包含 Python、FBX SDK、标准骨架和模型，需随程序一起移动。便携目录与当前安装目录中的 Python 3.10.20 / FBX SDK 2020.3.9 均通过了 101 帧源动作的双单位输出与回读。 [已安装引擎实测](../work/mb-installer-test/installed-check/bundled-runtime-verified/smoke.json)

## 数据流与关键代码

| 环节 | 实现与验证 |
|---|---|
| 摄取与匹配 | [product/workflow.py](product/workflow.py) 读取 FBX 动画栈、GLB/glTF skin 与插值、BVH 通道与真实时钟。校验槽位唯一性、父链和运动根与骨盆的关系。BVH 单位与上轴由用户选择。 |
| 版本化动作 | `take.umf/manifest.json` 关联源指纹、时钟、Profile、V2 参考和证据。原始姿势和关节观测存于 `native.npz` 与 `solver.npz`。锁根的实际交付姿势存于任务的 `pose.npz`，并记录移除的水平根轨迹。 |
| V2 姿势 | `process_take` 复用已有意图解算流程，依次做关节参考轴标定、目标 FK、肢体 IK、轨迹和接触修正。锁定 `motion_root` 的原点和朝向，允许骨盆补偿高度。固定骨长和定位骨相对变换由 SDK 回读比较。 |
| 局部编辑 | `EditPatch` 采用零基半开区间。编辑回读同时核对区间外世界姿势、掩码外局部旋转和局部位置。编辑产物记录父任务 ID，支持重播和版本切换。 |
| 目标控制器 | [product/target.py](product/target.py) 通过当前 V2 修订提供统一运动证据，在目标骨长和参考轴上求解。`BakePlan` 关联宿主、会话、场景和目标绑定指纹。Blaze 的 NPZ 同时包含 FK 局部矩阵、IK 末端世界矩阵、极向量和阶跃切换曲线。 |
| 主线程写回 | [product/maya_bake.py](product/maya_bake.py) 依据当前父空间和 `offsetParentMatrix` 转换控制器目标。原生层包含 Blaze 肩部跟随以及脊柱、脖子偏置设定。双向切换分别在同一个采样时刻比较两种模式。超出门槛的正式写入触发回退。 |
| 本地任务 | [product/service.py](product/service.py) 使用回环 HTTP 和会话事件。进度与错误按任务保存，验证后发布任务目录。DCC 网络线程负责长轮询，插件在宿主主线程执行场景操作和回读。 |

## 三项独立评估

[product/evaluation.py](product/evaluation.py) 提供 `evaluate` 任务。提交内容含 `stage` 和 JSON 清单的绝对路径 `manifest`。三项评估可用同一动作分别固定已确认的上游输入。

| 任务 | 清单字段与准出 |
|---|---|
| `mapping` | `cases[]` 包含 `family`、`split`、`input`、`sha256`、`reviewer`、`label_source` 和节点到槽位的 `mapping`。按家族切分训练、校准、盲测，按校准集确定阈值，在盲测集报告覆盖率、精度、关键错误和家族自助置信区间。准出需 120 拓扑、至少 12 个家族、关键槽位精度 ≥99%，且覆盖率高于基线。 |
| `evidence` | 清单输入为冻结的 `solver.npz`，另指定 `labels` 和可选 `orientation`。标签的 `phase` 为逐帧双足数组，`-1` 表示未知，`0/1/2/3` 分别表示离地、脚跟、全掌与前掌。方向标注 NPZ 提供相同时钟及极向量、足底、掌向的 `truth/raw/filtered/valid` 轨道。报告宏平均 F1、时间误差、有效帧与额外跳变。准出需 240 条片段、宏平均 F1 优于基线、触地与离地时刻中位误差 ≤33 ms。 |
| `target` | 清单提供独立的接触窗口和 `points` 轨道，窗口含 `first,last,point,phase`。`quality` 指向 SDK 或宿主回读报告。稳定窗的滑移目标为 ≤0.05 m/s，写回目标为 ≤1 mm 和 ≤1°。脚跟、滚动、腾空可按相位分别记录。 |

既有 53 种拓扑模型继续作为候选基线。历史家族留出得到 660/676 覆盖，660 个已映射槽位与参考一致。首发盲测另外统计人工复核样本，历史标签和模型自动输出单独记录。接触评估也要求保存人工标注依据。

## 逐步复跑

```powershell
$env:PYTHONPATH = (Resolve-Path .).Path
python tests/test_fbx_pipeline.py
python tests/test_motion_library.py
python tests/test_umf.py
python tests/test_v2_fk_intent.py
python -m product.batch ../new_animation_lib ../work/motion-bridge-product-q3 `
  --q3 ../retarget_anims/motion-quality-v2-comparison.json `
  --include running/run_stop.fbx `
  --include walking_1/walking_shopng_dep_store_long.fbx `
  --include ballet/ballet_14.fbx `
  --include truebones_mocap/incredi_bones_107/backflip.fbx `
  --workers 6 --benchmark-suggestions
```

批处理可复用已验证的同输入产物。用 `--profiles` 指向已确认档案库可执行确认组。运行固定回归时，已有 Q3 映射记录提供源分支和映射，且核对源指纹。报告区分已确认、基线试跑、待确认、无动画和失败。输出目录中的 `batch.json` 为逐样例索引。

## 当前实测与发布门槛

| 阶段 | 当前证据 | 待验证 |
|---|---|---|
| P0 | Rust/Tauri 可执行文件与 NSIS 测试安装包已构建。确认本机当前用户安装、工作台窗口及后台服务。隔离的随包 Python 通过 SDK 任务、取消、重试和服务退出。24、30、30000/1001 fps 双 take 夹具、蒙皮与绑定对照通过。 | 仍需复验修正版的干净环境安装、WebView2 窗口复用和完整桌面生命周期。 |
| P1 | 已接入 Mapping、运动证据、目标解算、编辑、回读报告与批处理。源动画等价夹具的 V2 最大位置差在 GLB 为 0.00027 mm，在 BVH 为 0.01785 mm。 | 完成人工独立数据集、接触相位回归及多体型消融。 |
| P2 | Playwright 跑通档案确认、`run_stop` 求解、右腕帧段修正、曲线与版本切换。9,019 帧长动作在浏览器完成 12 个跳帧检查，两次刷新回调内的测量中位数为 33.3 ms，最慢 34.0 ms，浏览器报告的 JS 堆为约 641 MiB。 | 需要在原生 WebView2 分别测量 GPU 更新、姿势传输、内存和多窗口联动。 |
| P3 | `run_stop` 的 101 帧 Blaze 变形骨骼通过纯 FK、纯 IK 和切换模式。切换模式回读最大 **0.02034 mm / 0.00261°**，四肢共八次同帧切换对照通过。Maya ASCII 另存、重开、重复应用、静音和撤销已验证。独立进程的帧、选择、应用和回读联动通过。 | 增加原生足滚分解、非默认空间切换和更广的样例覆盖。 |
| P4 | Blender 5.1.2 的 Rigify 夹具已生成原生 Action Slot 和 NLA Strip。 | 当前四帧定位样例最大 **87.97 mm / 12.29°**。需要校准反向髋链、颈链和真实 DEF 蒙皮骨，复验完整序列与四肢切换。 |
| P5 | 3ds Max 2024.2.11 验证了真实 Biped 采集和原生层创建删除。原生 FK 试验最大 **717.94 mm / 179.37°**。分项定位到锁骨、前臂和膝的原生旋转限制。 | Biped 在姿态层编辑中拒绝原生 Free 键。后续需验证参考 Biped 转层或原生控制空间适配，并复验支撑状态、极向量和切换。 |
| P6 | 35 条 Q3 加额外夹具共 37 组完成双单位试跑，74 次 SDK 回读最大 **0.00081 mm / 0.00014°**。 | 全库重跑和发行矩阵待各项准出后执行。 |

同一动作的源文件轻微浮点舍入曾让近伸直肢体选择相反的初始极向量。修正后，低于弯曲观测阈值的区间从参考平面起步，并继续按可信度运送已有极向量。这个变更曾在等价 FBX 和 GLB 上将最大 V2 位置差从约 77.5 mm 降到约 0.00027 mm。

脚部物理指标独立验收。`ntsc_walk_to_run` 的原支撑窗口滑移 RMS 为 0.388 m/s。锁定水平根行程后，三个求解器请求的支撑窗从接近零升至 **1.52、2.31、1.65 m/s**。另一个请求窗从 0.466 升至 0.611 m/s。这些窗口按求解器观测来源记录，人工稳定窗的 ≤0.05 m/s 准出仍待验证。

## 可检查产物

- [本机测试安装包](<../work/mb-installer-test/release/Motion Bridge_0.1.0_x64-setup-tempfix.exe>) · [便携包](<../work/mb-installer-test/release/Motion Bridge_0.1.0_x64-portable.zip>)
- [Blaze 验证场景](../work/mb-product-smoke/run_stop.blaze.verified.ma) · [Blaze 回读及切换报告](../work/mb-product-smoke/maya-final-verified.json)
- [Blaze 纯 FK / IK 回读](../work/mb-product-smoke/maya-fk-ik-verified.json) · [Maya 连接协议实测](../work/mb-product-smoke/maya-protocol-verified.json)
- [固定回归记录](../work/mb-product-smoke/fixed-q3-frozen/batch.json) · [历史质量审计](../retarget_anims/retarget-quality-v2.html)
- [随包 SDK 和锁根接触实测](../work/mb-product-smoke/bundled-runtime-verified/smoke.json)
- [Rigify 定位样例](../work/mb-product-smoke/blender-short-report.json) · [Biped FK 回读](../work/mb-product-smoke/max-fk-report.json)
- [Blender Rigify 连接器](product/blender_connector.py) · [3ds Max Biped 连接器](product/max_connector.py) · [Biped 原生层 API](https://help.autodesk.com/cloudhelp/2023/ENU/MAXScript-Help/files/3ds-Max-Objects-and-Interfaces/MAXScript-Extensions/MAXScript-Extensions-in/Biped-MAXScript-Extensions/Biped-General-Topics/GUID-AD28D4D6-D961-43EF-8F8C-DC3EBB6655BA.html)
