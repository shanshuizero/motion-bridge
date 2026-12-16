"""Load this Python module through Maya's Plug-in Manager."""
from pathlib import Path
import sys

from maya import cmds
from maya.api import OpenMaya as om

try:
    from product import maya_bake
except ModuleNotFoundError as error:
    if error.name != "product":
        raise
    # Maya supplies the source filename when compiling the plugin, but may omit __file__.
    filename = globals().get("__file__") or sys._getframe().f_code.co_filename
    sys.path.insert(0,str(Path(filename).resolve().parents[1]))
    from product import maya_bake
from product.blaze import FK, PARENTS
from product.connection import Connection, launch


_connection = None
_timer = None
_selection = None
_seconds = None
_reference = None
_last_plan = None
_applying = False
_menu = None


def context():
    global _reference, _last_plan
    scene = maya_bake.scene()
    if _connection.scene != scene:
        _connection.scene = scene
        _connection.send("context",scene=scene)
        _reference = _last_plan = None
    return scene


def pump():
    global _seconds, _selection, _reference, _last_plan, _applying
    if not _connection or _applying:
        return
    scene = context()
    applying_jobs = set()
    for item in _connection.drain():
        try:
            event, payload = item["event"],item["payload"]
            if event == "connected":
                _seconds = _selection = None
            elif event == "frame":
                _seconds = float(payload["seconds"])
                cmds.currentTime(maya_bake.ui_frame(_seconds)+1,update=True)
            elif event == "selection":
                node = payload.get("joint")
                if node in PARENTS:
                    _selection = maya_bake.resolve(node)
                    cmds.select(_selection,replace=True)
            elif event == "capture":
                binding = maya_bake.fingerprint(maya_bake.contract())
                if _reference is None or _reference["binding"] != binding:
                    if cmds.objExists(maya_bake.LAYER_NAME):
                        raise ValueError("请从未编辑的 Blaze 绑定场景校准后生成目标计划")
                    _reference = maya_bake.capture()
                _connection.send("response",rig={**_reference,"session":_connection.session})
            elif event == "apply":
                job = payload["job"]
                if job in applying_jobs:
                    continue
                applying_jobs.add(job)
                plan, _ = maya_bake.open_plan(payload["plan"])
                if plan["session"] != _connection.session or plan["scene"] != scene:
                    raise ValueError("写入计划不属于当前 Maya 会话和场景")
                def report_progress(percent,label):
                    _connection.send("response",action="apply_progress",job=job,progress=round(percent),
                                     label=f"Maya {round(percent)}% · {label}")
                _applying = True
                try:
                    result = maya_bake.apply(payload["plan"],progress=report_progress)
                finally:
                    _applying = False
                _last_plan = payload["plan"]
                _connection.send("response",action="apply",job=job,result=result,label="Blaze 动画层已写入并通过回读")
            elif event == "verify":
                if not _last_plan:
                    raise ValueError("当前 Maya 会话尚无动画层写回记录")
                _, tracks = maya_bake.open_plan(_last_plan)
                frames = [maya_bake.ui_frame(t-tracks["time"][0])+1 for t in tracks["time"]]
                current = cmds.currentTime(q=True)
                try:
                    report = maya_bake.validate(tracks,frames,maya_bake.contract()["linear_cm"])
                finally:
                    cmds.currentTime(current,update=True)
                _connection.send("response",action="verify",result=report,label="已回读变形骨骼")
            elif event == "undo":
                maya_bake.undo()
                _last_plan = None
                _connection.send("response",action="undo",label="已移除 Motion Bridge 动画层")
        except Exception as error:
            _connection.send("response",action=item.get("event"),job=item.get("payload",{}).get("job"),error=str(error))
    seconds = om.MTime(cmds.currentTime(q=True)-1,om.MTime.uiUnit()).asUnits(om.MTime.kSeconds)
    if _seconds is None or abs(seconds-_seconds)>1e-8:
        _seconds = seconds
        _connection.send("frame",seconds=seconds)
    selection = (cmds.ls(selection=True,long=True) or [""])[0]
    if selection != _selection:
        _selection = selection
        reverse = {control:n for n,control in FK.items()}
        name = selection.rsplit("|",1)[-1]
        _connection.send("selection",name=name,joint=reverse.get(name,name))


def open_workbench(*_):
    global _connection, _timer
    launch()
    if _connection is None:
        from PySide6.QtCore import QTimer
        _connection = Connection("maya",maya_bake.scene())
        _timer = QTimer()
        _timer.setInterval(120)
        _timer.timeout.connect(pump)
        _timer.start()


def save_copy(*_):
    destination = cmds.fileDialog2(fileFilter="Maya ASCII (*.ma)",dialogStyle=2,fileMode=0) or []
    if destination:
        maya_bake.save_ascii(destination[0])


def initializePlugin(_):
    global _menu
    if not cmds.about(batch=True):
        _menu = cmds.menu("motionBridgeMenu",label="Motion Bridge",parent="MayaWindow")
        cmds.menuItem(label="打开工作台",parent=_menu,command=open_workbench)
        cmds.menuItem(label="另存动画场景副本",parent=_menu,command=save_copy)


def uninitializePlugin(_):
    global _connection, _timer, _menu, _reference, _last_plan
    if _connection:
        _connection.stop.set()
    if _timer:
        _timer.stop()
    if _menu and cmds.menu(_menu,exists=True):
        cmds.deleteUI(_menu)
    _connection = _timer = _menu = _reference = _last_plan = None
