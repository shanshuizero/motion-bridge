Motion Bridge Backend 1.0.0 · Windows 11 x64 · 内部离线版

在本目录打开 PowerShell。用短路径解压整个便携包。安装版默认目录为
%LOCALAPPDATA%\Motion Bridge Backend\1.0.0
已有同版本时先卸载或使用便携包。安装器不修改 PATH，不注册自启，不覆盖工作台。
建议已安装 Microsoft Visual C++ 2015–2022 x64 运行库。视频需要 OpenGL 3.3 和微软雅黑字体。

1. 检查运行环境
.\mb.cmd doctor --video
.\mb.cmd --help

2. 原骨架修复
.\mb.cmd repair "D:\input" --solver stable-biped --skin-reference "D:\rig\M_CMN_Base.fbx" --output "D:\result" --dry-run
去掉 --dry-run 才写入。参考蒙皮需匹配角色。此模式使用世界 Y=0，并按原时钟处理单 take 的 Biped。
.\mb.cmd repair "D:\input" --solver stable-biped --skin-reference "D:\rig\M_CMN_Base.fbx" --output "D:\result" --video both --html --workers 8 --cpu-percent 60 --memory-percent 75 --video-workers 6
--legpad-sources 可指定已确认穿戴护具的源文件 SHA-256 数组。不会根据文件名假设穿戴护具。
省略 --solver 和 --skin-reference 可使用通用修复。证据不足时可能只生成复核记录。
0 表示任务通过，1 表示有待复核项，2 表示失败或未完成，130 表示取消。检查清单.csv 与各动作的质量记录。
仅视频使用参考模型。BBK 修复输出沿用原动画骨架。请用新的输出目录，勿把源文件放入输出目录。
单独恢复 BBK 蒙皮与骨骼视频或重建页面
.\mb.cmd render --output "D:\result" --skin-reference "D:\rig\M_CMN_Base.fbx"
.\mb.cmd report --output "D:\result"
打开 all.html 查看。视频功能针对 BBK 的 M_CMN_Base 和 Bone_Bip001 命名，其他绑定需适配。

3. 映射与重定向
.\mb.cmd inspect "D:\walk.fbx" --output "D:\scan"
查看 result.json、profile.json 和可用的 tpose.json。mapping、calibrate 共用此入口。
.\mb.cmd retarget "D:\walk.fbx" --profile "D:\scan\profile.json" --accept-suggestion --output "D:\walk-v2"
仅在检查候选映射后使用 --accept-suggestion。多 take 请添加 --take。米制与厘米制结果在输出目录。
.\mb.cmd batch "D:\library" "D:\batch" --profiles "D:\profiles"
.\mb.cmd preview "D:\walk-v2" "D:\preview"
.\mb.cmd analyze --umf "D:\walk-v2\take.umf" --out "D:\analysis.json"
V2 分析汇总已计算的运动曲线、导数指标与质量记录。传统 UMF 使用旧有风格评估。
.\mb.cmd job "D:\request.json" --output "D:\job"
任务格式为 {"action":"inspect","inputs":{"source":"D:/walk.fbx"}}。建议使用绝对路径。
compose 为实验入口，仅面向同层级、同名、厘米、XYZ、30 fps 的 FF 片段。手动确认动作衔接。

4. 本地 API
.\mb.cmd serve --port 8765
仅监听 127.0.0.1。项目和 connection.json 位于 %LOCALAPPDATA%\Motion Bridge Backend 下。
客户端从连接文件读取 url 和 token。请求携带 Authorization: Bearer <token>。不要外传连接文件。
GET /health 检查，POST /jobs 提交任务，GET /jobs/<id> 查看状态，POST /shutdown 关闭。
服务按需启动。后台不负责启动 DCC 或执行宿主场景写回。

5. Python 用户
独立 WHL 需要 CPython 3.10 x64、原生依赖及正确的 SDK 许可。离线依赖包包含 Python 依赖。
使用 pip install --no-index --find-links .\wheels "motion-bridge[video,compose]==1.0.0"
视频需将 FFmpeg 和 FFprobe 所在目录加入当前 PowerShell 会话的 PATH。便携版及安装版已随附工具。
Python 接口示例
from motion_bridge import MotionBridge
r = MotionBridge().repair(source="D:/walk.fbx", output="D:/test", solver="stable-biped", skin_reference="D:/rig/M_CMN_Base.fbx")
print(r.status, r.output_fbx, r.quality_report)

内部测试用途。未经签名。安装前核验 SHA256SUMS.txt。
本包不含客户动作或角色蒙皮。请自行提供有权使用的源文件和匹配参考绑定。
使用 Autodesk FBX SDK 2020.3.9、Python、NumPy、PyAV、FFmpeg、x264 等第三方组件。
FBX SDK 必须按 Autodesk 许可使用。FFmpeg 许可可通过 tools\ffmpeg.exe -L 查看。
Python 许可见 python\LICENSE.txt，第三方声明随依赖保留。外部分发前须核实授权、源码及相应许可义务。
