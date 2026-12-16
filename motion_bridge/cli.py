"""Offline entry point for the packaged engine. The repository remains usable in place."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from . import __version__

HERE=Path(__file__).resolve().parent
ENGINE=HERE/"_engine" if (HERE/"_engine").is_dir() else HERE.parent
HOME=Path(os.getenv("LOCALAPPDATA",str(Path.home())))/"Motion Bridge Backend"
HELP="""Motion Bridge 1.0.0  |  Windows x64
mb doctor [--video]                    运行环境、模型及参考骨架检查
mb inspect / mapping / calibrate       骨架、映射与参考姿势
mb retarget                            单动作导出米制和厘米制标准 FBX
mb batch                               多动作重定向
mb repair                              原骨架修复，支持目录及视频
mb render                              从已有修复清单生成对比视频
mb report                              校验两种视频并重建 all.html
mb compose                             同一 FF 骨架片段的过渡合成
mb analyze                             V2 运动对照或传统 UMF 风格报告
mb evaluate                            通过 JSON 配置进行独立评估
mb job                                 运行已有工作流的 JSON 任务
mb serve                               启动 127.0.0.1 API
mb fbx / rig / umf / preview           原生工具及重定向预览
使用 mb <命令> --help 查看参数。"""


def doctor(video):
    from importlib import metadata
    failures=[]
    def check(label,fn):
        try:
            print("[OK]",label,fn())
        except Exception as error:
            print("[FAIL]",label,str(error))
            failures.append(label)
    def dependency(name,module):
        __import__(module)
        return metadata.version(name)
    def assets():
        from product.workflow import MODELS,REFERENCE
        from rig_v2.standard_asset import standard_version
        from fbxpipe.core import FbxFile
        import numpy as np
        for file in ("joint-ranker-quality-v2.npz","orientation-policy-quality-v2.npz"):
            with np.load(MODELS/file,allow_pickle=False) as weights:
                if not weights.files:
                    raise ValueError(file)
        for path in REFERENCE.values():
            with FbxFile(path) as f:
                if len(f.bones)<20:
                    raise ValueError(path)
        return standard_version()
    print("Motion Bridge",__version__,sys.executable,sys.version.split()[0])
    packages={"fbx":"fbx","numpy":"numpy","pygltflib":"pygltflib","onnxruntime":"onnxruntime"}
    if video:
        packages.update(Pillow="PIL.Image",av="av",moderngl="moderngl",glcontext="glcontext")
    for name,module in packages.items():
        check(name,lambda:dependency(name,module))
    check("FBX SDK / models / skeleton m + cm",assets)
    if video:
        import subprocess
        def gpu():
            import moderngl
            ctx=moderngl.create_standalone_context()
            try:
                return ctx.info['GL_RENDERER']
            finally:
                ctx.release()
        check("OpenGL",gpu)
        check("H.264",lambda:__import__('av').codec.Codec("libx264","w").name)
        for exe in ("ffmpeg","ffprobe"):
            check(exe,lambda:subprocess.check_output([exe,"-version"]).decode(errors="replace").splitlines()[0])
    return 2 if failures else 0


def call(fn,args):
    previous=sys.argv
    try:
        sys.argv=[fn.__module__,*args]
        return fn() or 0
    finally:
        sys.argv=previous


def videos(out,ref,workers,mode):
    from product.native_batch import exclusive
    from research import native_mesh_batch as mesh
    from product.workflow import file_hash
    if not (out/"清单.csv").is_file():
        raise ValueError("缺少修复清单")
    with exclusive(out):
        errors=0
        if mode=="both":
            from research.native_skeleton_video import generate
            if not ref or not all(shutil.which(tool) for tool in ("ffmpeg","ffprobe")):
                raise ValueError("请提供 --skin-reference 并安装 FFmpeg 和 FFprobe")
            errors+=mesh.review(mesh.setup(ref),out,file_hash(ref))
            errors+=generate(out,workers)
        errors+=mesh.index_videos(out)
    return 2 if errors else 0


def repairs(args):
    from product import native_repair
    from product.native_batch import DEFAULTS
    p=argparse.ArgumentParser(prog="mb repair")
    p.add_argument("sources",nargs="+",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--skin-reference","--reference",type=Path)
    p.add_argument("--solver",choices=["stable-biped","native"])
    p.add_argument("--stable-biped",action="store_true")
    p.add_argument("--legpad-sources",type=Path)
    p.add_argument("--video",choices=["none","both"],default="none")
    p.add_argument("--html",action="store_true",help="生成骨骼、蒙皮和 HTML")
    p.add_argument("--video-workers",type=int,choices=range(1,17),default=6)
    for key,(_,limit,label) in DEFAULTS.items():
        p.add_argument("--"+key.replace("_","-"),type=int,help=label)
    for key in ("profile","annotation","take","scope","ground-y-m","candidate-model","verified-report","forecast"):
        p.add_argument("--"+key)
    for key in ("dry-run","allow-sliding","scale-confirmed","batch"):
        p.add_argument("--"+key,action="store_true")
    a=p.parse_args(args)
    if a.stable_biped and a.solver=="native":
        p.error("冲突的求解器选项")
    out=a.output.resolve()
    flags=[str(x.resolve(strict=True)) for x in a.sources]+["--batch","--output",str(out)]
    if a.solver=="stable-biped" or a.stable_biped:
        flags.append("--stable-biped")
    for key,value in vars(a).items():
        if key in ("sources","solver","stable_biped","output","video","html","batch","video_workers"):
            continue
        if value is not None and value is not False:
            flags.append("--"+key.replace("_","-"))
            if value is not True:
                flags.append(str(value.resolve(strict=True) if isinstance(value,Path) else value))
    render=a.video=="both" or a.html
    if render and not a.skin_reference:
        p.error("蒙皮和骨骼联合对比需指定 --skin-reference")
    code=call(native_repair.main,flags)
    if render and not a.dry_run and code in (0,1,2):
        return videos(out,a.skin_reference.resolve(),a.video_workers,"both") or code
    return code


def workflow(cmd,args):
    from product import workflow as w
    p=argparse.ArgumentParser(prog="mb "+cmd)
    p.add_argument("source",type=Path)
    p.add_argument("--output",type=Path,required=True,help="新的输出目录")
    if cmd not in ("job","evaluate"):
        p.add_argument("--root")
        p.add_argument("--profile",type=Path)
        p.add_argument("--take")
        p.add_argument("--accept-suggestion",action="store_true",help="在已检查映射后显式采用候选结果")
    a=p.parse_args(args)
    out=a.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    def progress(n,label):
        print(f"{n:.0%} {label}",flush=True)
    code=0
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"result"
        stage.mkdir()
        if cmd in ("job","evaluate"):
            doc=w.read_json(a.source)
            action,data=(doc["action"],doc["inputs"]) if cmd=="job" else ("evaluate",doc)
            result=w.OPERATIONS[action](data,stage,progress)
        else:
            inputs={"source":str(a.source.resolve(strict=True))}
            if a.root:
                inputs["root"]=a.root
            if a.profile:
                inputs["saved_profile"]=str(a.profile.resolve(strict=True))
            result=w.inspect(inputs,stage,progress)
            if cmd=="retarget":
                profile=result.get("profile")
                if not profile or (not profile["confirmed"] and not a.accept_suggestion):
                    print("请先检查映射。未导出动画。")
                    code=1
                else:
                    names=[t["name"] for t in result["takes"]]
                    take=a.take or (names[0] if len(names)==1 else None)
                    if take not in names:
                        raise ValueError(f"请指定有效 --take {names}")
                    result=w.solve(dict(profile=dict(profile,confirmed=True),source=inputs["source"],take=take),
                                   stage,progress)
        w.write_json(stage/"result.json",result)
        stage.rename(out)
    print(out)
    return code


def main():
    sys.path.insert(0,str(ENGINE))
    os.environ.setdefault("MB_STANDARD_STORE",str(HOME/"projects/standards"))
    tools=Path(sys.executable).resolve().parent.parent/"tools"
    if (tools/"ffmpeg.exe").is_file():
        os.environ["PATH"]=str(tools)+os.pathsep+os.environ.get("PATH","")
    args=sys.argv[1:]
    if not args or args[0] in ("-h","--help"):
        print(HELP)
        return 0
    cmd,*args=args
    try:
        if cmd=="--version":
            print(__version__)
            return 0
        if cmd=="doctor":
            p=argparse.ArgumentParser(prog="mb doctor")
            p.add_argument("--video",action="store_true")
            return doctor(p.parse_args(args).video)
        if cmd=="repair":
            return repairs(args)
        if cmd in ("render","report"):
            p=argparse.ArgumentParser(prog="mb "+cmd)
            p.add_argument("--output",required=True,type=Path)
            if cmd=="render":
                p.add_argument("--skin-reference",type=Path,required=True)
                p.add_argument("--video-workers",type=int,choices=range(1,17),default=6)
            a=p.parse_args(args)
            return videos(a.output.resolve(),a.skin_reference.resolve() if cmd=="render" else None,
                          getattr(a,"video_workers",1),"both" if cmd=="render" else "index")
        if cmd in ("inspect","mapping","calibrate","retarget","job","evaluate"):
            return workflow(cmd,args)
        if cmd=="serve":
            from product import service
            return call(service.main,["serve","--project",str(HOME/"projects"),
                          "--discovery",str(HOME/"connection.json"),*args])
        if cmd=="compose":
            from research.compose_inbetweens import run
            p=argparse.ArgumentParser(description="实验功能。相同 FF 骨架，XYZ，厘米，30 fps")
            p.add_argument("clips",type=Path,nargs="+")
            p.add_argument("--output",type=Path,required=True)
            a=p.parse_args(args)
            if len(a.clips)<2 or len(set(x.name.lower() for x in a.clips))!=len(a.clips):
                p.error("请选择至少两个不同文件名的片段")
            if a.output.exists():
                raise FileExistsError(a.output)
            a.output.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=a.output.parent) as tmp:
                stage=Path(tmp)/"result"
                result=run([x.resolve(strict=True) for x in a.clips],stage)
                stage.rename(a.output)
            print(a.output,result["frames"])
            return 0
        if cmd=="analyze":
            p=argparse.ArgumentParser(prog="mb analyze")
            p.add_argument("--umf",type=Path,required=True)
            p.add_argument("--out",type=Path)
            a=p.parse_args(args)
            from product.workflow import read_json,write_json
            source=a.umf.resolve(strict=True)
            manifest=read_json(source/"manifest.json")
            if manifest.get("schema")=="motion-bridge.motion-package@1":
                # V2 process_take already computed chain measurements at the original sampling rate.
                measures=read_json(source/"motion.json")
                output=a.out or source/"analysis.json"
                if output.exists():
                    raise FileExistsError(output)
                output.parent.mkdir(exist_ok=True,parents=True)
                write_json(output,{"manifest":manifest,"measurements":measures,
                                   "quality":read_json(source/"quality.json")})
                print(output,len(measures),"项运动对照")
                return 0
            from fbxpipe.library import analyze_umf
            analyze_umf(source,a.out)
            print(a.out or source/"style.json")
            return 0
        modules={"batch":"product.batch","fbx":"fbxpipe.cli","rig":"rig_v2.cli","umf":"umf.cli",
                 "preview":"product.video_report"}
        if cmd in modules:
            from importlib import import_module
            return call(import_module(modules[cmd]).main,args)
        raise ValueError("未知命令，请运行 mb --help")
    except KeyboardInterrupt:
        return 130
    except (ValueError,KeyError,FileNotFoundError,FileExistsError,ImportError,RuntimeError) as exc:
        print(type(exc).__name__,str(exc),file=sys.stderr)
        return 2
