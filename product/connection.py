"""Local transport shared by DCC connectors. No DCC APIs run on the network thread."""
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Event, Thread
import time
from urllib.parse import urlsplit
from urllib.request import Request, ProxyHandler, build_opener


def app_dir():
    return Path(os.environ.get("MOTION_BRIDGE_APPDATA") or (Path(os.environ["LOCALAPPDATA"])/"Motion Bridge"))


def launch():
    path = os.environ.get("MOTION_BRIDGE_DESKTOP")
    if path:
        executable = Path(path)
    else:
        executable = Path(os.environ["LOCALAPPDATA"])/"Motion Bridge/motion-bridge.exe"
        preference = app_dir()/"desktop-path.txt"
        if preference.is_file():
            executable = Path(preference.read_text(encoding="utf-8-sig").strip())
    if not executable.is_file():
        raise FileNotFoundError(f"请在 MOTION_BRIDGE_DESKTOP 中填写工作台程序位置：{executable}")
    subprocess.Popen([str(executable)],creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))


class Connection:
    def __init__(self, host, scene):
        self.host, self.scene = host, scene
        self.incoming, self.outgoing = Queue(), Queue()
        self.stop = Event()
        self.session = None
        self.opener = build_opener(ProxyHandler({}))
        self.thread = Thread(target=self.poll,daemon=True)
        self.thread.start()

    def request(self, path, data=None):
        body = None if data is None else json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
        request = Request(self.url + path,data=body,
                          headers={"Authorization":"Bearer "+self.token,"Content-Type":"application/json"})
        with self.opener.open(request,timeout=5) as response:
            return json.load(response)

    def send(self,event,**payload):
        self.outgoing.put((event,payload))

    def poll(self):
        while not self.stop.is_set():
            try:
                config = json.loads((app_dir()/"connection.json").read_text(encoding="utf-8"))
                parsed = urlsplit(config["url"])
                if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.path or parsed.username:
                    raise ValueError("工作台发现文件的地址无效")
                self.url,self.token = config["url"],config["token"]
                status = self.request("/dcc/register",{"host":self.host,"scene":self.scene})
                self.session,sequence = status["session"],status["sequence"]
                self.incoming.put({"event":"connected","payload":{}})
                while not self.stop.is_set():
                    while not self.outgoing.empty():
                        event,payload = self.outgoing.get_nowait()
                        self.request("/dcc/event",{"session":self.session,"sender":"host","event":event,"payload":payload})
                    batch = self.request(f"/events?after={sequence}&wait=1")
                    sequence = batch["sequence"]
                    for item in batch["events"]:
                        if item.get("session") == self.session and item.get("sender") == "desktop":
                            self.incoming.put(item)
            except (OSError,ValueError,KeyError):
                self.session = None
                self.stop.wait(1.)
        if self.session:
            try:
                self.request("/dcc/disconnect",{"session":self.session})
            except (OSError,ValueError):
                pass

    def drain(self):
        while True:
            try:
                yield self.incoming.get_nowait()
            except Empty:
                return
