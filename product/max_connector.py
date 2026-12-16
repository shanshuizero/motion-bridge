"""3ds Max 2024 connector for Biped native pose layers and free/sliding/planted keys."""
import json
import os
from pathlib import Path
import sys

installed_runtime = Path(__file__).resolve().parents[1]/"python/Lib/site-packages"
if configured := os.environ.get("MOTION_BRIDGE_MAX_PYTHON_LIBS"):
    sys.path.insert(0,configured)
elif installed_runtime.is_dir():
    sys.path.insert(0,str(installed_runtime))
import numpy as np
import pymxs
from pymxs import runtime as rt

try:
    from product.blaze import fingerprint
except ModuleNotFoundError:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from product.blaze import fingerprint
from product.connection import Connection, launch


AXES = np.array([[1.,0,0],[0,0,1],[0,-1,0]])
LAYER = "Motion Bridge"
PARTS = {"Pelvis":"Hips","Spine":"Spine1","Spine1":"Spine2","Spine2":"Spine3","Neck":"Neck","Head":"Head"}
for side in "LR":
    PARTS.update({f"{side} {name}":f"{slot}_{side}" for name,slot in (
        ("Clavicle","Clavicle"),("UpperArm","UpperArm"),("Forearm","LowerArm"),("Hand","Hand"),
        ("Thigh","Thigh"),("Calf","Calf"),("Foot","Foot"),("Toe0","Ball"))})


def scene():
    return str(Path(str(rt.maxFilePath))/str(rt.maxFileName)) if rt.maxFileName else ""


def biped(name=None):
    target = rt.getNodeByName(name) if name else (rt.selection[0] if len(rt.selection)==1 else None)
    while target and str(rt.classOf(target.controller)) != "Vertical_Horizontal_Turn":
        target = target.parent
    if not target or name is not None and target.name != name:
        raise ValueError("请选择 Biped COM 或角色肢体")
    return target


def world(node):
    matrix = node.transform
    result = np.eye(4)
    result[:3,:3] = np.array([list(matrix.row1),list(matrix.row2),list(matrix.row3)]).T
    result[:3,3] = list(matrix.row4)
    return result


def branch(root):
    nodes = {root.name:root}
    mapping = {root.name:"motion_root"}
    for part,slot in PARTS.items():
        name = f"{root.name} {part}"
        node = rt.getNodeByName(name)
        if node:
            nodes[name] = node
            mapping[name] = slot
    return nodes,mapping


def calibration(root):
    if root.controller.figureMode:
        raise ValueError("请退出 Biped Figure Mode 再校准")
    nodes,mapping = branch(root)
    if not {"Hips","Hand_L","Hand_R","Foot_L","Foot_R"} <= set(mapping.values()):
        raise ValueError("Biped 目标缺少骨盆、手或脚")
    scale = 1./float(rt.units.decodeValue("1m"))
    parents,rest = {},{}
    saved = rt.sliderTime
    # Figure Mode exposes native bind positions and bone lengths independent of animation.
    try:
        root.controller.figureMode = True
        for name,node in nodes.items():
            parent = node.parent
            while parent and parent.name not in nodes:
                parent = parent.parent
            parents[name] = parent.name if parent else None
            matrix = world(node)
            ref = np.eye(4)
            u,_,v = np.linalg.svd(matrix[:3,:3])
            ref[:3,:3] = AXES@(u@v)@AXES.T
            ref[:3,3] = AXES@matrix[:3,3]*scale
            rest[name] = ref.round(10).tolist()
    finally:
        root.controller.figureMode = False
        rt.sliderTime = saved
    signature = {"object":root.name,"axes":"Z up","modes":["fk"],"meter_per_unit":scale,
                 "parents":parents,"rest_m":rest}
    return {"host":"max","scene":scene(),"binding":fingerprint(signature),"contract":signature,
            "reference":{"parents":parents,"rest_m":rest,"mapping":mapping}}


def max_time(seconds):
    return rt.execute(f"{round(float(seconds)*4800)}t")


def time_seconds(time):
    # MAXScript integer conversion exposes the TimeValue's 4800 Hz tick count.
    return float(rt.execute(f"({time} as integer)"))/4800.


def set_joint(node, transform, *, position=False):
    # rotationPart is defined on the host matrix and follows Max's quaternion convention.
    def v(*xyz):
        return rt.point3(*map(float,xyz))
    axes = transform[:3,:3].T
    m = rt.matrix3(v(*axes[0]),v(*axes[1]),v(*axes[2]),v(0,0,0))
    rt.biped.setTransform(node,rt.Name("rotation"),m.rotationpart,True)
    if position:
        rt.biped.setTransform(node,rt.Name("pos"),v(*transform[:3,3]),True)


def poses_max(motion, scale):
    result = motion.copy()
    result[...,:3,:3] = AXES.T @ result[...,:3,:3] @ AXES
    result[...,:3,3] = motion[...,:3,3] @ AXES / scale
    return result


def verify(nodes, motion, times, scale):
    peak_m,peak_angle,worst = 0.,0.,{}
    for i,t in enumerate(times):
        with pymxs.attime(t):
            actual = np.stack([world(n) for n in nodes])
        goal = motion[i]
        position = np.linalg.norm(actual[:,:3,3]-goal[:,:3,3],axis=-1)*scale
        r = actual[:,:3,:3]
        u,_,v = np.linalg.svd(r)
        delta = (u@v)@goal[:,:3,:3].swapaxes(-2,-1)
        angle = np.degrees(np.arccos(np.clip((np.trace(delta,axis1=-2,axis2=-1)-1)*.5,-1,1)))
        if position.max()>peak_m:
            peak_m,worst["position"] = float(position.max()),[i,nodes[position.argmax()].name]
        if angle.max()>peak_angle:
            peak_angle,worst["rotation"] = float(angle.max()),[i,nodes[angle.argmax()].name]
    return {"samples":len(times),"max_position_m":peak_m,"max_rotation_deg":peak_angle,
            "worst":worst,"passed":peak_m<=.001 and peak_angle<=1.}


def layer_by_name(controller):
    return next((i for i in range(1,rt.biped.numLayers(controller)+1)
                 if rt.biped.getLayerName(controller,i)==LAYER),None)


def bake(path, *, strict=True):
    path = Path(path)
    plan = json.loads(path.read_text(encoding="utf-8"))
    root = biped(plan["object"])
    rig = calibration(root)
    if plan["host"]!="max" or plan["binding"]!=rig["binding"] or plan["scene"]!=scene():
        raise ValueError("当前 Biped 绑定与写入计划不一致")
    if plan["mode"] not in rig["contract"]["modes"]:
        raise ValueError("当前 Biped 原生姿态层只开放 FK 驱动")
    with np.load(path.with_name("bake-plan.npz"),allow_pickle=False) as packet:
        names,clock,motion = [packet[key] for key in ("names","time","world_m")]
    controller = root.controller
    scale = rig["contract"]["meter_per_unit"]
    native = poses_max(motion,scale)
    nodes = [rt.getNodeByName(n) for n in names]
    times = [max_time(float(t-clock[0])) for t in clock]
    if any(a==b for a,b in zip(times,times[1:])):
        raise ValueError("采样间隔超过 3ds Max 时基精度")
    previous = rt.biped.getCurrentLayer(controller)
    existing = layer_by_name(controller)
    old_active = rt.biped.getLayerActive(controller,existing) if existing is not None else None
    layer = rt.biped.numLayers(controller)+1
    try:
        if existing is not None:
            rt.biped.setLayerActive(controller,existing,False)
        rt.biped.createLayer(controller,layer,LAYER+" · pending")
        rt.biped.setCurrentLayer(controller,layer)
        for i,time in enumerate(times):
            with pymxs.animate(True),pymxs.attime(time):
                for node,matrix in zip(nodes,native[i]):
                    set_joint(node,matrix,position=node==root)
        fit = verify(nodes,native,times,scale)
        if strict and not fit["passed"]:
            raise RuntimeError(f"Biped 原生层回读超差 {fit}")
        rt.biped.setLayerName(controller,layer,LAYER)
        if existing is not None:
            rt.biped.deleteLayer(controller,existing)
        return {"layer":LAYER,"fit":fit,"mode":plan["mode"],"object":root.name}
    except Exception:
        if rt.biped.numLayers(controller)>=layer:
            rt.biped.deleteLayer(controller,layer)
        if existing is not None:
            rt.biped.setLayerActive(controller,existing,old_active)
        rt.biped.setCurrentLayer(controller,previous)
        raise


_connection = None
_timer = None
_root = None
_clock = None
_selected = None
_plan = None


def pump():
    global _root,_clock,_selected,_plan
    current = scene()
    if current!=_connection.scene:
        _connection.scene = current
        _connection.send("context",scene=current)
        _root = _plan = None
    for item in _connection.drain():
        event,payload = item["event"],item["payload"]
        try:
            if event=="capture":
                root = biped()
                _root = root.name
                _connection.send("response",rig={**calibration(root),"session":_connection.session})
            elif event=="frame":
                rt.sliderTime = max_time(payload["seconds"])
                _clock = str(rt.sliderTime)
            elif event=="selection":
                node = rt.getNodeByName(payload.get("joint",""))
                if node:
                    rt.select(node)
            elif event=="apply":
                result = bake(payload["plan"])
                _plan = payload["plan"]
                _connection.send("response",action="apply",job=payload["job"],result=result,label="Biped 层已通过回读")
            elif event=="verify":
                if not _plan:
                    raise ValueError("当前 Biped 会话尚无已应用计划")
                path = Path(_plan)
                plan = json.loads(path.read_text(encoding="utf-8"))
                root = biped(plan["object"])
                scale = calibration(root)["contract"]["meter_per_unit"]
                with np.load(path.with_name("bake-plan.npz"),allow_pickle=False) as packet:
                    names,clock,world = [packet[k] for k in ("names","time","world_m")]
                times = [max_time(t-clock[0]) for t in clock]
                result = verify([rt.getNodeByName(n) for n in names],poses_max(world,scale),times,scale)
                _connection.send("response",action="verify",result=result,label="已回读 Biped 骨架")
            elif event=="undo":
                root = biped(_root)
                layer = layer_by_name(root.controller)
                if layer is not None:
                    rt.biped.deleteLayer(root.controller,layer)
                _plan = None
                _connection.send("response",label="已移除 Biped 姿态层")
        except Exception as error:
            _connection.send("response",action=event,error=str(error))
    key = str(rt.sliderTime)
    if key != _clock:
        _clock = key
        _connection.send("frame",seconds=time_seconds(rt.sliderTime))
    selected = rt.selection[0].name if len(rt.selection)==1 else ""
    if selected != _selected:
        _selected = selected
        _connection.send("selection",name=selected,joint=selected)


def open_workbench():
    global _timer,_connection
    from PySide2.QtCore import QTimer
    launch()
    if _connection is None:
        _connection = Connection("max",scene())
        _timer = QTimer()
        _timer.setInterval(120)
        _timer.timeout.connect(pump)
        _timer.start()


if __name__ == "__main__":
    open_workbench()
