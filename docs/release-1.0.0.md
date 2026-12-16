# Motion Bridge Backend 1.0.0 内部验收

2026-12-16，Windows 本机，x64。[产物目录](../dist/1.0.0/) · [SHA-256](../dist/1.0.0/SHA256SUMS.txt) · [仓库和构建](backend.md)

优先使用便携 ZIP。Windows 后台安装程序未签名，安装和运行通过，卸载尚未验证成功。未在全新 Windows 虚拟机执行验收。

| 项目 | 实测结果 |
| --- | --- |
| 离线安装 | 新建 CPython 3.10.8 x64 虚拟环境，pip --no-index 安装主包与依赖，pip check 无缺失 |
| 便携与安装版 | Python 3.10.20、FBX SDK 2020.3.9、NumPy 1.26.4、ONNX Runtime 1.23.2。GPU 上下文、PyAV、FFmpeg、FFprobe 可用 |
| 安装与文件校验 | NSIS 以 /S /ISOLATED /D= 测试两次，退出码均为 0。最终安装目录的 5,956 个文件与 ZIP 逐字节一致。跳过了注册表、开始菜单和普通安装界面 |
| 卸载 | 隔离测试下 Start-Process 启动 Uninstall.exe 时报“操作已被用户取消”。没有确认具体原因。两个测试目录保留于 work/mb-release-1，未覆盖用户桌面版 |
| 本机服务 | 缺少令牌返回 401。授权健康检查、inspect 异步任务、40 个映射槽位返回、正常关停及清理连接文件通过 |
| 自动回归 | [45 项通过](../../work/mb-release-1/pytest-final.log)。包含 CLI 复核分支、dry-run、映射确认、V2 运动报告、原骨架修复、资源调度、接触与多点 IK |
| 实际动作 | P686613_R_throw_2 及 M_CMN_Base。原 87 帧、30 fps。保留部分修复、待复核状态。对照 fix_11_anim_02 的同一条输出，100 节点 × 87 帧世界矩阵最大绝对差为 0 |
| 媒体 | [安装版示例](../../work/mb-release-1/验收结果/动作修复/all.html)。纯骨骼与蒙皮 MP4 独立解码均为 87 帧、30 fps。HTML 重建无异常 |
| 映射、重定向 | 对测试样例显式采用模型建议，输出双单位 FBX。SDK 回读米制最大位置差约 0.29001 mm，厘米制约 0.29004 mm，最大骨段方向差均低于 0.008°。回读一致性不能替代人工动作验收 |
| 运动分析 | [V2 对照数据](../../work/mb-release-1/验收结果/analysis.json)。94 项，WHL 与安装版输出一致 |

这次只对单个实际动作验证发布一致性。没有重跑全库，也没有重新训练模型。独立发布包不含角色、动画库、工作台或 Maya、Max、Blender 宿主。没有对训练工具、独立刚体仿真实验和各 DCC 连接器进行发行验收。视频参考绑定的适用范围见 [README](../backend/README.txt)。

## 离线 WHL 校验

在解压后的离线依赖包目录运行。使用授权的 Windows CPython 3.10 x64。视频功能需要 PATH 上有 FFmpeg 和 FFprobe。命令行日志重定向时建议显式使用 UTF-8。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --find-links .\wheels "motion-bridge[video,compose]==1.0.0"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -X utf8 -m motion_bridge doctor --video
```

仅供已获授权的内部环境验证。对外发布前须完成软件签名、第三方再分发许可、编解码及模型授权审核。
