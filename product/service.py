"""Loopback HTTP service. SDK tasks run in isolated, cancellable child processes."""
from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
from threading import Condition, Thread
import time
import traceback
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
from rig_v2.standard_asset import FILES as STANDARD_FILES

OPERATIONS = {"inspect", "profile", "solve", "edit", "target", "evaluate","standard","target_fbx","native_repair"}
ALLOWED_ORIGINS = {"http://localhost:5173", "http://127.0.0.1:5173",
                   "http://tauri.localhost", "https://tauri.localhost", "tauri://localhost"}
PUBLIC_FILES = {"result.json", "profile.json", "quality.json", "preview.json", "motion.m.fbx", "motion.cm.fbx", "tpose.json",
                "source.f32", "v2.f32", "target.f32", "times.f64", "patch.json", "bake-plan.npz",
                "bake-plan.json", "evaluation.json", "v2-axes.f32", "target-axes.f32", "writeback.json",
                "joint-ranker.npz", "contact-model.npz","unified_biped_reference.fbx",
                "unified_biped_reference_maya_cm.fbx","review.json","target.fbx","target.all-takes.fbx"}
PUBLIC_FILES.update(STANDARD_FILES.values())
PUBLIC_FILES.update({"repaired.fbx","job.json","evidence.npz","forecast.npz"})


def read_json(path):
    return json.loads(retry_permission(lambda: path.read_text(encoding="utf-8")))


def retry_permission(operation):
    for attempt in range(5):
        try:
            return operation()
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.025*(attempt+1))


def atomic_json(path, data):
    partial = path.with_suffix(path.suffix+".partial")
    partial.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    retry_permission(lambda: partial.replace(path))


def default_project():
    return Path(os.environ.get("LOCALAPPDATA",Path.home()))/"Motion Bridge"


class Projects:
    def __init__(self, directory):
        self.directory = directory.resolve()
        self.directory.mkdir(parents=True,exist_ok=True)
        self.token = secrets.token_urlsafe(32)
        self.condition = Condition()
        self.events = deque(maxlen=512)
        self.sequence = 0
        self.processes = {}
        self.cancelled = set()
        self.sessions = {}
        self.profiles = self.directory / "profiles"
        self.profiles.mkdir(exist_ok=True)

    def publish(self, message):
        with self.condition:
            self.sequence += 1
            self.events.append({"sequence":self.sequence,**message})
            self.condition.notify_all()

    def directory_for(self, job):
        if len(job)!=32 or any(c not in "0123456789abcdef" for c in job):
            raise ValueError("无效任务 ID")
        return self.directory / job

    def set_status(self, path, result):
        atomic_json(path/"status.json",result)
        self.publish({"type":"job","job":path.name,**result})

    def enqueue(self, request):
        action = request["action"]
        if action not in OPERATIONS:
            raise ValueError("未知的任务类型")
        inputs = dict(request.get("inputs",{}))
        if action=="standard" and inputs.get("command")=="publish":
            inputs["reviewed"] = str(self.directory_for(inputs["reviewed"])/"result")
        if action in {"inspect","profile"}:
            inputs["profile_cache"] = str(self.profiles)
        if action in {"edit","target","target_fbx"}:
            base = self.directory_for(inputs["base"])
            if not (base/"result/pose.npz").is_file():
                raise ValueError("请选择已完成的基础求解任务")
            inputs["base"] = str(base/"result")
        path = self.directory / uuid4().hex
        path.mkdir()
        atomic_json(path/"request.json",{"action":action,"inputs":inputs})
        self.set_status(path,{"state":"queued","action":action})
        Thread(target=self.execute,args=(path,action),daemon=True).start()
        return {"job":path.name}

    def execute(self, path, action):
        stage = path/"staging"
        stage.mkdir()
        try:
            with self.condition:
                if path.name in self.cancelled:
                    return
                self.set_status(path,{"state":"running","action":action})
                with (path/"worker.log").open("wb") as log:
                    child = subprocess.Popen([sys.executable,"-s","-E","-B","-m","product.service","worker",str(path)],
                                              cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=log,
                                              creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                self.processes[path.name] = child
            code = child.wait()
            with self.condition:
                if path.name in self.cancelled:
                    return
                if code != 0:
                    error = read_json(path/"failure.json")["error"] if (path/"failure.json").exists() else "后台进程退出，详情见 worker.log"
                    self.set_status(path,{"state":"failed","action":action,"error":error})
                    return
                if action == "solve" or action == "profile" and (stage/"profile.json").is_file():
                    profile = read_json(stage/"profile.json")
                    if profile.get("confirmed"):
                        directory = self.profiles/profile["fingerprint"]
                        directory.mkdir(exist_ok=True)
                        atomic_json(directory/(path.name+".json"),profile)
                        atomic_json(directory/"latest.json",profile)
                        record = profile.get("tpose_calibration")
                        if record:
                            layout = record["layout"]
                            if len(layout) != 64 or any(c not in "0123456789abcdef" for c in layout):
                                raise ValueError("无效的 T-pose 骨架拓扑标识")
                            compatible = self.profiles/"tpose"/layout
                            compatible.mkdir(parents=True,exist_ok=True)
                            atomic_json(compatible/(profile["fingerprint"]+".json"),{**profile,"tpose_saved_at":time.time()})
                retry_permission(lambda: stage.replace(path/"result"))
                self.set_status(path,{"state":"done","action":action})
        except (OSError,ValueError) as error:
            self.set_status(path,{"state":"failed","action":action,"error":str(error)})
        finally:
            with self.condition:
                self.processes.pop(path.name,None)
                self.cancelled.discard(path.name)
            if stage.is_dir():
                shutil.rmtree(stage)

    def cancel(self, job):
        path = self.directory_for(job)
        with self.condition:
            previous = read_json(path/"status.json")
            if previous["state"] in {"done","failed","cancelled"}:
                return previous
            self.cancelled.add(job)
            child = self.processes.get(job)
            if child and child.poll() is None:
                child.terminate()
            result = {"state":"cancelled","action":previous["action"]}
            self.set_status(path,result)
            return result

    def updates(self, after, wait):
        with self.condition:
            self.condition.wait_for(lambda:self.sequence>after,timeout=wait)
            return {"events":[e for e in self.events if e["sequence"]>after],"sequence":self.sequence}

    def register(self, data):
        if data["host"] not in {"maya","blender","max","test"}:
            raise ValueError("未知宿主")
        session = uuid4().hex
        with self.condition:
            self.sessions[session] = {"host":data["host"],"scene":str(data.get("scene","")),"revision":0}
            self.publish({"type":"dcc_registered","session":session,**self.sessions[session]})
            return {"session":session,"sequence":self.sequence}

    def dcc_event(self, body):
        session = body["session"]
        if session not in self.sessions:
            raise ValueError("请重新连接 DCC")
        event = body["event"]
        if event not in {"context","frame","selection","capture","apply","verify","undo","response"}:
            raise ValueError("未知的 DCC 联动命令")
        payload = dict(body.get("payload",{}))
        sender = body.get("sender","host")
        with self.condition:
            state = self.sessions[session]
            pending = state.get("writing_job")
            if pending and sender=="desktop":
                if event in {"frame","selection"} or (event=="apply" and payload.get("job")==pending):
                    return {"sequence":self.sequence,"status":"writing"}
                if event in {"capture","apply","verify","undo"}:
                    raise ValueError("当前 DCC 会话正在应用动画层")
            if event=="context" and sender=="host":
                state["scene"] = str(payload["scene"])
                state["revision"] += 1
                state.pop("writing_job",None)
            if event=="apply":
                job = self.directory_for(payload["job"])
                plan = read_json(job/"result/bake-plan.json")
                if plan["session"]!=session or plan["scene"]!=state["scene"] or plan["host"]!=state["host"]:
                    raise ValueError("写入计划与当前 DCC 会话、宿主或场景不一致")
                payload = {"job":job.name,"plan":str(job/"result/bake-plan.json")}
                state["writing_job"] = job.name
            if event=="response" and sender=="host" and payload.get("action")=="apply":
                if "result" in payload:
                    job = self.directory_for(payload["job"])
                    plan = read_json(job/"result/bake-plan.json")
                    if plan["session"]!=session or plan["scene"]!=state["scene"]:
                        raise ValueError("回读结果与写入计划会话不一致")
                    atomic_json(job/"result/writeback.json",payload["result"])
                if pending and payload.get("job") in {None,pending}:
                    state.pop("writing_job",None)
            self.publish({"type":"dcc","session":session,"event":event,"payload":payload,"sender":sender})
            return {"sequence":self.sequence}


class Api(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    @property
    def projects(self):
        return self.server.projects

    def send(self, status, data, content="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type",content)
        self.send_header("Content-Length",str(len(data)))
        origin = self.headers.get("Origin")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin",origin)
            self.send_header("Vary","Origin")
            self.send_header("Access-Control-Allow-Headers","Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods","GET, POST, OPTIONS")
        self.end_headers()
        if not data:
            return
        try:
            self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
            pass

    def send_json(self,status,payload):
        self.send(status,json.dumps(payload,ensure_ascii=False,allow_nan=False).encode())

    def do_OPTIONS(self):
        self.send(204,b"")

    def do_GET(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch()

    def dispatch(self):
        if self.headers.get("Origin") not in ALLOWED_ORIGINS | {None}:
            self.send_json(403,{"error":"来源不受信任"})
            return
        if not secrets.compare_digest(self.headers.get("Authorization",""),"Bearer "+self.projects.token):
            self.send_json(401,{"error":"请连接本地 Motion Bridge 服务"})
            return
        parts = urlsplit(self.path)
        route = parts.path.strip("/").split("/")
        try:
            if self.command=="GET":
                data = self.get_data(route,parse_qs(parts.query))
                if data is not None:
                    self.send_json(200,data)
            else:
                amount = int(self.headers.get("Content-Length","0"))
                if not 0<=amount<=2_000_000:
                    raise ValueError("请求体超出限制")
                body = json.loads(self.rfile.read(amount)) if amount else {}
                self.send_json(200,self.post_data(route,body))
        except FileNotFoundError:
            self.send_json(404,{"error":"任务或结果文件不存在"})
        except PermissionError:
            self.send_json(503,{"error":"任务文件正被占用，请重试"})
        except (KeyError,ValueError,TypeError) as exc:
            self.send_json(400,{"error":str(exc)})

    def get_data(self, route, query):
        if route==["health"]:
            return {"version":1,"project":str(self.projects.directory),"sessions":self.projects.sessions}
        if route==["demo"]:
            from .workflow import WORKSPACE
            sample = WORKSPACE/"new_animation_lib/running/run_stop.fbx"
            return {"source":str(sample) if sample.is_file() else None}
        if route==["events"]:
            return self.projects.updates(int(query.get("after",[0])[0]),min(20,max(0,int(query.get("wait",[0])[0]))))
        if len(route)>=2 and route[0]=="jobs":
            task = self.projects.directory_for(route[1])
            if len(route)==2:
                with self.projects.condition:
                    status = read_json(task/"status.json")
                phase = task/"phase.json"
                return {**status,**(read_json(phase) if phase.is_file() and status["state"]=="running" else {})}
            if len(route)==4 and route[2]=="files" and route[3] in PUBLIC_FILES:
                file = task/"result"/route[3]
                if not file.is_file():
                    from .standards import LEGACY_FILES
                    for key, name in STANDARD_FILES.items():
                        if route[3] in (name, LEGACY_FILES[key]):
                            file = task / "result" / (LEGACY_FILES[key] if route[3]==name else name)
                            break
                mime = "application/json; charset=utf-8" if file.suffix==".json" else "application/octet-stream"
                self.send(200,file.read_bytes(),mime)
                return None
        raise FileNotFoundError

    def post_data(self, route, body):
        if route==["jobs"]:
            return self.projects.enqueue(body)
        if len(route)==3 and route[0]=="jobs" and route[2]=="cancel":
            return self.projects.cancel(route[1])
        if route==["dcc","register"]:
            return self.projects.register(body)
        if route==["dcc","disconnect"]:
            with self.projects.condition:
                self.projects.sessions.pop(body["session"],None)
                self.projects.publish({"type":"dcc_disconnected","session":body["session"]})
            return {"status":"disconnected"}
        if route==["dcc","event"]:
            return self.projects.dcc_event(body)
        if route==["shutdown"]:
            Thread(target=self.server.shutdown,daemon=True).start()
            return {"status":"stopping"}
        raise FileNotFoundError


def worker(path):
    os.environ["MB_STANDARD_STORE"] = str(path.parent/"standards")
    from .workflow import OPERATIONS as workflow
    request = read_json(path/"request.json")
    action = request["action"]
    def progress(fraction,label):
        atomic_json(path/"phase.json",{"progress":fraction,"label":label})
    try:
        result = workflow[action](request["inputs"],path/"staging",progress)
        atomic_json(path/"staging"/"result.json",result)
        return 0
    except Exception as error:
        atomic_json(path/"failure.json",{"error":str(error)})
        traceback.print_exc()
        return 1


def serve(project,discovery,port,generation=None):
    projects = Projects(project)
    with ThreadingHTTPServer(("127.0.0.1",port),Api) as server:
        server.projects = projects
        server.daemon_threads = True
        discovery.parent.mkdir(parents=True,exist_ok=True)
        connection = {"url":f"http://127.0.0.1:{server.server_port}","token":projects.token,
                      "pid":os.getpid(),"version":1,"generation":generation}
        atomic_json(discovery,connection)
        print(f"Motion Bridge listening at {connection['url']}",flush=True)
        try:
            server.serve_forever(poll_interval=.25)
        finally:
            with projects.condition:
                for job in list(projects.processes):
                    projects.cancel(job)
            if discovery.is_file() and read_json(discovery).get("pid")==os.getpid():
                discovery.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    run = sub.add_parser("serve")
    run.add_argument("--project",type=Path,default=default_project()/"projects")
    run.add_argument("--discovery",type=Path,default=default_project()/"connection.json")
    run.add_argument("--port",type=int,default=0)
    run.add_argument("--generation")
    sub.add_parser("worker").add_argument("path",type=Path)
    args = parser.parse_args()
    if args.command=="worker":
        return worker(args.path)
    serve(args.project,args.discovery,args.port,args.generation)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
