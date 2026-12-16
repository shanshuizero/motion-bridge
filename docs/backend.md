# Motion Bridge 后台仓库导航

[使用说明](../backend/README.txt) · [公开 Python 接口](../motion_bridge/__init__.py) · [命令路由](../motion_bridge/cli.py) · [构建脚本](../backend/build.py)

## 目录职责

| 目录 | 责任 | 维护入口 |
| --- | --- | --- |
| motion_bridge | 对外 API 和 mb 命令。参数检查、退出码和各管线的衔接 | __init__.py、cli.py、__main__.py |
| product | 任务调度、档案与校准、后台服务、DCC 计划、批量容错 | native_batch.py、native_repair.py、workflow.py、service.py |
| rig_v2 | 骨架语义、目标求解与原骨架修复 | mapping.py、transfer.py、native_stable.py、native_multi_ik.py |
| fbxpipe | FBX SDK、FK 采样、蒙皮读写和导出 | core.py、readers.py、writer_full.py |
| umf 与 schema | 动画数据结构、语义、标准描述及校验 | core.py、semantic.py、*.json |
| research | 原始实验及评估脚本。仅显式选中的四个模块进入后台 | native_mesh_batch.py、native_skeleton_video.py、compose_posture_test.py、compose_inbetweens.py |
| backend | 依赖、隔离组装、NSIS 安装、验收及离线使用说明 | stage.py、build.py、release.py、setup.nsi、verify.py |
| tests | 求解算法和原有接口回归 | test_native_*.py、test_relative_mapping.py |
| desktop | 工作台源码。后台不加载 Tauri 或 React | stage-resources.ps1 |
| dist/1.0.0 | 可分发的内部产物及 SHA-256 | 由 build.py 生成，忽略版本控制 |

旧文档、直接调用的脚本和桌面入口保留原路径。代码与产物分开。现有目录未初始化 Git。不要把客户文件、批处理记录、服务 token、临时运行时、桌面构建缓存放进源码包。

## 主要路径

- 原骨架修复由 mb repair 调用 product.native_repair。它委托 native_batch 管理资源、缓存及日志。stable-biped 分支需要匹配的蒙皮。native_stable 应用接触意图、支撑保护和联合 IK。低可信结果的状态仍为 review。
- 重定向由 inspect 解析骨架和 T-pose。确认档案后 solve 调用 process_take。双单位 FBX、回读报告及 take.umf 由同一源时间轴产生。mb analyze 对这种包汇总 motion.json 与 quality.json，传统 UMF 走 fbxpipe.library。
- 渲染使用清单中的源和修复结果。蒙皮为特定 BBK 绑定，纯骨骼显示源与修复的双视图。页面会校验两种视频的文件指纹、源指纹、输出指纹和 take。动态预览使用独立的 mb preview。
- 服务仅绑定回环地址。mb serve 创建独立连接文件，沿用 product.service 的令牌及任务协议。DCC 操作需要对应宿主。不要在同一目录同时启动两个服务。
- 只有 motion_bridge 是公开导入路径。私有模块按原路径封装进 motion_bridge/_engine。CLI 子进程使用自身解释器及私有引擎目录。使用独立虚拟环境可避免与其他同名顶级包冲突。

## 重新构建

在仓库根目录使用 Windows x64、CPython 3.10、pip、setuptools 及 wheel。使用独立的固定工作区。先确认相关授权。路径以仓库为起点。

| 输入 | 路径 |
| --- | --- |
| 内部便携 CPython 3.10.20 及合法安装的 Autodesk Python SDK 2020.3.9 | ../work/motion-bridge-toolchain/runtime310 |
| 双单位参考、rig.json、标准清单 | ../base_joint/base_human_skeleton 及 ../base_joint/unified_biped_v2 |
| 骨架排序与朝向模型 | ../retarget_anims 下两个正式 NPZ |
| 运动预测模型与归一化 | desktop/src-tauri/resources/engine/product-assets/motion-forecast |
| 视频工具及编译器 | PATH 中的 ffmpeg.exe、ffprobe.exe，MAKENSIS 可指向 makensis.exe |
| 暂存目录 | ../work/mb-release-1 |

首次构建前需将经审批的独立模型及运行时放在上述位置。模型文件不应从客户动作中临时替代。该预测模型为自监督运动预测，训练记录没有声明监督修复模型就绪。

```powershell
py -3.10 -X utf8 backend/build.py download runtime wheel bundle
```

download 按 requirements-win310.txt 下载二进制依赖。runtime 校验本机 SDK 的原始 RECORD，并重建本机内部使用的绑定依赖包。它只接受新的运行时目录。wheel 将源文件与指定资源复制到独立暂存树，使用 backend/pyproject.toml 构建。bundle 只打包运行时和工具，生成完整性校验文件。不要直接在 backend 下执行 pip install。

修改求解器或命令后可复用同一依赖目录，运行下列命令。如果有模块删除、改名或依赖升级，请使用干净的暂存目录，避免旧模块残留。

```powershell
py -3.10 -X utf8 backend/build.py wheel bundle
```

## 独立校验

1. 在干净的 CPython 3.10 x64 虚拟环境解压离线 wheel 包，按使用说明以 --no-index 安装。运行 pip check 和 mb doctor --video。WHL 环境另需 FFmpeg 及 FFprobe。两个原生工具均随 Windows 便携包和安装器提供。
2. 在新建空目录安装。对测试目录可使用 NSIS 参数 /S /ISOLATED /D=绝对目录，/D= 必须位于参数末尾。ISOLATED 跳过菜单和注册表。执行下面的校验时请指定真实安装目录和可映射的源动作。脚本检查本地服务启动、未授权访问拒绝、授权任务、关停、发行包与安装内容一致性。
3. 用真实源动作和匹配蒙皮在新目录执行修复，检查 CSV、质量 JSON、两个 MP4 及 all.html。不要以退出码 1 作为导出失败的依据。
4. 在受控环境回归 DCC、GPU、路径、用户权限和多版本兼容性。对外发布前另行完成签名、SDK 许可、媒体编解码许可和模型授权审查。

```powershell
py -3.10 -X utf8 backend/verify.py "D:\MB-Test" "D:\fixtures\walk.fbx"
py -3.10 -m pytest -q tests/test_backend_cli.py tests/test_native_batch.py tests/test_native_multi_ik.py tests/test_native_contacts.py tests/test_native_intent.py tests/test_native_limits.py tests/test_native_plausibility.py tests/test_relative_mapping.py tests/test_native_cleanup.py
```

## 历史资料

- [产品工作台](<../49-Motion Bridge产品版实施与校验记录.md>)
- [源动画修复及训练](<../54-源骨架修复与本地训练.md>)
- [原有命令手册](<../55-Motion Bridge本地功能与CLI操作手册.html>)
- [离线打包历史方案](<../56-Motion Bridge后台CLI功能说明与离线打包计划.html>)
- [关节链与姿势判读](<../57-Motion Bridge业务流程、关节链与姿势判读.html>)
