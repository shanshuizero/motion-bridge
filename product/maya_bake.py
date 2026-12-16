"""Maya main-thread calibration and native animation layer readback."""
from contextlib import contextmanager
import json
from pathlib import Path
import re

import numpy as np
from maya import cmds
from maya.api import OpenMaya as om

from .blaze import FK, LIMBS, PARENTS, control_names, fingerprint as legacy_fingerprint
from .blaze import maya_fingerprint as fingerprint

CHANNELS = ("tx","ty","tz","rx","ry","rz")
UNITS = {"mm": .1, "cm": 1., "m": 100., "km": 1e5, "in": 2.54, "ft": 30.48, "yd": 91.44}
LAYER_NAME = "MotionBridge"
BLAZE_LAYER_DEFAULTS = {"FKIKSpine_M.FKIKBlend":0.,
                        "FKShoulder_L.follow":0.,"FKShoulder_R.follow":0.,
                        "FKSpine1_M.bias":10.,"FKNeck_M.bias":10.}


def resolve(name):
    paths = cmds.ls(name, long=True) or []
    if not paths:
        paths = cmds.ls("*:"+name,long=True) or []
    if len(paths) != 1:
        raise ValueError(f"Blaze 节点需要唯一匹配：{name}")
    return paths[0]


def shape(node):
    return np.asarray(cmds.xform(node, q=True, ws=True, m=True)).reshape(4, 4)


def scene():
    return cmds.file(q=True, sceneName=True)


def contract():
    axis = cmds.upAxis(q=True, axis=True)
    if axis != "y":
        raise ValueError("Blaze 校准要求 Maya Y-up 场景")
    scale = UNITS[cmds.currentUnit(q=True, linear=True)]
    deforms = {}
    for n in PARENTS:
        node = resolve(n)
        deforms[n] = {"path": node, "offset_cm": (scale*np.asarray(cmds.getAttr(node+".translate")[0])).round(8).tolist(),
                      "joint_orient": cmds.getAttr(node+".jointOrient")[0]}
    controls = {}
    for n in control_names():
        node = resolve(n)
        controls[n] = {"path":node,"order":cmds.getAttr(node+".rotateOrder"),
                       "rotate_axis":cmds.getAttr(node+".rotateAxis")[0],
                       "writable":[attr for attr in CHANNELS if not cmds.getAttr(node+"."+attr,lock=True)]}
    return {"deforms":deforms,"controls":controls,"linear_cm":scale,"up":axis}


def capture():
    binding = contract()
    scale = binding["linear_cm"]
    def world(node):
        value = shape(node)
        value[3,:3] *= scale
        return value.tolist()
    def control(n):
        path = binding["controls"][n]["path"]
        parent = path.rsplit("|",1)[0]
        local = np.asarray(cmds.getAttr(path+".matrix")).reshape(4,4)
        local[3,:3] *= scale
        return {"world":world(path),"parent_world":world(parent) if parent else np.eye(4).tolist(),
                "local":local.tolist(),"rotation_order":binding["controls"][n]["order"]}
    return {"host":"maya","scene":scene(),"binding":fingerprint(binding),"contract":binding,
            "reference":{"joints":{n:world(resolve(n)) for n in PARENTS},
                         "controls":{n:control(n) for n in control_names()}}}


def layer_track(layer, plug, frames, values, *, discrete=False):
    if discrete:
        indices = np.r_[0,np.flatnonzero(np.diff(values)!=0)+1]
        frames,values = np.asarray(frames)[indices],np.asarray(values)[indices]
    tangents = {"inTangentType":"linear","outTangentType":"step" if discrete else "linear"}
    cmds.animLayer(layer,e=True,attribute=plug)
    cmds.setKeyframe(plug,animLayer=layer,time=float(frames[0]),value=float(values[0]),noResolve=True,**tangents)
    curve = cmds.animLayer(layer,q=True,findCurveForPlug=plug)
    if not curve:
        raise RuntimeError(f"Maya 未生成动画轨道 {plug}")
    for frame,value in zip(frames[1:],values[1:]):
        cmds.setKeyframe(curve,time=float(frame),value=float(value),**tangents)


def eulers(values, order):
    previous = None
    result = []
    for matrix in values:
        angle = om.MEulerRotation.decompose(om.MMatrix(matrix.ravel().tolist()),order)
        if previous is not None:
            angle = angle.closestSolution(previous)
        result.append([angle.x,angle.y,angle.z])
        previous = angle
    return np.degrees(result)


def ui_frame(seconds):
    return om.MTime(float(seconds),om.MTime.kSeconds).asUnits(om.MTime.uiUnit())


def open_plan(path):
    path = Path(path)
    plan = json.loads(path.read_text(encoding="utf-8"))
    if plan.get("schema") != "motion-bridge.bake-plan@1" or plan.get("host") != "maya":
        raise ValueError("写入计划的版本或宿主不匹配")
    with np.load(path.with_name("bake-plan.npz"),allow_pickle=False) as archive:
        tracks = dict(archive)
    clock = tracks["time"]
    if len(clock) != plan["frames"] or not np.isfinite(clock).all() or np.any(np.diff(clock)<=0):
        raise ValueError("写入计划的源时间轴无效")
    return plan, tracks


def validate(tracks, frames, scale, progress=None):
    names = tracks["deform_names"].tolist()
    position, rotation = 0., 0.
    where = {"position": None, "direction": None}
    expected = tracks["expected_cm"]
    # Advanced Skeleton distributes axial twist across deformation helpers.
    axial = {v[0]:v[1] for v in LIMBS.values()}
    axial.update({v[1]:v[2] for v in LIMBS.values()})
    nodes = [resolve(n) for n in names]
    for i, frame in enumerate(frames):
        if progress and i%24 == 0:
            progress(i,len(frames))
        cmds.currentTime(frame,update=True)
        for j,node in enumerate(nodes):
            actual = shape(node)
            goal = expected[i,j]
            distance = float(np.linalg.norm(actual[3,:3]*scale-goal[3,:3]))
            angle_matrix = actual[:3,:3] @ goal[:3,:3].T
            if names[j] in axial:
                endpoint = names.index(axial[names[j]])
                edge = expected[i,endpoint,3,:3]-goal[3,:3]
                direction = edge @ goal[:3,:3].T @ actual[:3,:3]
                cosine = edge @ direction / (np.linalg.norm(edge)*np.linalg.norm(direction))
            else:
                cosine = (np.trace(angle_matrix)-1.)*.5
            degrees = float(np.degrees(np.arccos(np.clip(cosine,-1.,1.))))
            if distance > position:
                position,where["position"] = distance,[i,names[j]]
            if degrees > rotation:
                rotation,where["direction"] = degrees,[i,names[j]]
    return {"samples":len(frames),"max_position_cm":position,"max_direction_deg":rotation,"worst":where,
            "passed":position <= .1 and rotation <= 1.}


@contextmanager
def bake_feedback(progress):
    interactive = not cmds.about(batch=True)
    dialog = interactive and cmds.progressWindow(title="Motion Bridge",status="准备应用动画层",
                                                  progress=0,isInterruptable=True)
    try:
        if interactive:
            cmds.refresh(suspend=True)
        def update(percent,label):
            if dialog:
                if cmds.progressWindow(q=True,isCancelled=True):
                    raise RuntimeError("已取消动画层写入，本次修改已回退")
                cmds.progressWindow(edit=True,progress=int(percent),status=label)
            if progress:
                progress(percent,label)
        yield update
    finally:
        if dialog:
            cmds.progressWindow(endProgress=True)
        if interactive:
            cmds.refresh(suspend=False)


@contextmanager
def undo_chunk():
    if not cmds.undoInfo(q=True,state=True):
        raise RuntimeError("请启用 Maya 撤销后重新应用")
    failed = False
    cmds.undoInfo(openChunk=True,chunkName="Motion Bridge")
    try:
        yield
    except Exception:
        failed = True
        raise
    finally:
        cmds.undoInfo(closeChunk=True)
        if failed:
            cmds.undo()


def control_locals(name, world, frames, scale):
    node = resolve(name)
    parent = node.rsplit("|",1)[0]
    data = []
    for matrix,frame in zip(world,frames):
        cmds.currentTime(float(frame),update=True)
        parent_world = shape(parent) if parent else np.eye(4)
        offset = np.asarray(cmds.getAttr(node+".offsetParentMatrix")).reshape(4,4)
        if matrix.shape == (3,):
            pos = np.r_[matrix/scale,1.] @ np.linalg.inv(offset @ parent_world)
            data.append(pos[:3])
        else:
            local = matrix.copy()
            local[3,:3] /= scale
            data.append(local @ np.linalg.inv(offset @ parent_world))
    return np.stack(data)


def verify_switches(layer, tracks, frames, scale):
    comparison = []
    for limb in LIMBS:
        values = tracks["FKIK"+limb]
        changes = np.flatnonzero(np.diff(values)!=0)+1
        if not len(changes):
            continue
        plug = resolve("FKIK"+limb)+".FKIKBlend"
        names = [*LIMBS[limb],*(("Toes_"+limb[-1],) if limb.startswith("Leg") else ())]
        nodes = [resolve(n) for n in names]
        for frame in changes:
            time = float(frames[frame])
            cmds.currentTime(time,update=True)
            before = np.stack([shape(n) for n in nodes])
            try:
                cmds.setKeyframe(plug,animLayer=layer,time=time,value=float(values[frame-1]),noResolve=True,
                                  inTangentType="linear",outTangentType="step")
                cmds.currentTime(time,update=True)
                after = np.stack([shape(n) for n in nodes])
            finally:
                cmds.setKeyframe(plug,animLayer=layer,time=time,value=float(values[frame]),noResolve=True,
                                  inTangentType="linear",outTangentType="step")
            position = float(np.linalg.norm((before[:,3,:3]-after[:,3,:3])*scale,axis=-1).max())
            a,b = np.diff(before[:,3,:3],axis=0),np.diff(after[:,3,:3],axis=0)
            cosine = np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
            rotation = (np.trace(before[2,:3,:3]@after[2,:3,:3].T)-1.)*.5
            degrees = float(np.degrees(np.arccos(np.clip(np.r_[cosine,rotation],-1.,1.))).max())
            comparison.append({"limb":limb,"sample":int(frame),"mode_before":float(values[frame-1]),
                               "mode_after":float(values[frame]),"max_pose_cm":position,"max_direction_deg":degrees,
                               "passed":position<=.1 and degrees<=1.})
    return comparison


def apply(path, *, strict=True, progress=None):
    plan, tracks = open_plan(path)
    binding = contract()
    if plan["scene"] != scene() or plan["binding"] not in {fingerprint(binding),legacy_fingerprint(binding)}:
        raise ValueError("当前场景或 Blaze 目标绑定与写入计划不一致")
    scale = binding["linear_cm"]
    if cmds.objExists(LAYER_NAME) and not cmds.attributeQuery("motionBridgeOwned",node=LAYER_NAME,exists=True):
        raise ValueError("场景已有同名的用户动画层")
    initial = cmds.currentTime(q=True)
    clock = tracks["time"]
    frames = np.array([ui_frame(t-clock[0])+1 for t in clock])
    counts = {t:len(cmds.ls(type=t) or []) for t in ("joint","mesh","skinCluster")}
    try:
        with bake_feedback(progress) as update, undo_chunk():
            update(2,"准备 Blaze 动画层")
            if cmds.objExists(LAYER_NAME):
                cmds.delete(LAYER_NAME)
            layer = cmds.animLayer(LAYER_NAME,override=True,passthrough=True)
            cmds.addAttr(layer,longName="motionBridgeOwned",attributeType="bool",defaultValue=True)
            for channel,value in BLAZE_LAYER_DEFAULTS.items():
                control,attr = channel.split(".")
                layer_track(layer,resolve(control)+"."+attr,frames[:1],[value],discrete=True)
            for i,name in enumerate(tracks["names"]):
                update(5+30*i/len(tracks["names"]),f"写入 FK 控制器 {name}")
                node = resolve(str(name))
                values = tracks["local_cm"][:,i]
                angles = eulers(values,int(tracks["rotation_order"][i]))
                for j,axis in enumerate("xyz"):
                    layer_track(layer,node+".r"+axis,frames,angles[:,j])
                    if tracks["write_translation"][i]:
                        layer_track(layer,node+".t"+axis,frames,values[:,3,j]/scale)
            for i,label in enumerate(LIMBS):
                update(35+10*i,f"写入 {label} 的 IK 和切换")
                layer_track(layer,resolve("FKIK"+label)+".FKIKBlend",frames,tracks["FKIK"+label],discrete=True)
                if not tracks["FKIK"+label].any():
                    continue
                for name in ("IK"+label,"Pole"+label,*(("IKToes_"+label[-1],) if label.startswith("Leg") else ())):
                    update(35+10*i,f"求值并写入 {name}")
                    local = control_locals(name,tracks[name],frames,scale)
                    if local.ndim == 2:
                        for j,axis in enumerate("xyz"):
                            layer_track(layer,resolve(name)+".t"+axis,frames,local[:,j])
                    else:
                        angles = eulers(local,binding["controls"][name]["order"])
                        for j,axis in enumerate("xyz"):
                            if "t"+axis in binding["controls"][name]["writable"]:
                                layer_track(layer,resolve(name)+".t"+axis,frames,local[:,3,j])
                            if "r"+axis in binding["controls"][name]["writable"]:
                                layer_track(layer,resolve(name)+".r"+axis,frames,angles[:,j])
            fit = validate(tracks,frames,scale,
                           lambda n,total:update(75+22*n/total,f"回读变形骨骼 {n}/{total}"))
            update(98,"校验 FK / IK 切换")
            fit["switches"] = verify_switches(layer,tracks,frames,scale)
            fit["passed"] &= all(row["passed"] for row in fit["switches"])
            if strict and not fit["passed"]:
                raise RuntimeError(f"Blaze 变形骨骼回读超差 {fit}")
            if any(len(cmds.ls(type=t) or []) != n for t,n in counts.items()):
                raise RuntimeError("Blaze 绑定节点数量变化")
            cmds.playbackOptions(minTime=frames[0],maxTime=frames[-1],animationStartTime=frames[0],animationEndTime=frames[-1])
    finally:
        cmds.currentTime(initial,update=True)
    return {"layer":layer,"fit":fit,"scene":scene(),"mode":plan["mode"],"binding_counts":counts}


def undo():
    if cmds.objExists(LAYER_NAME) and cmds.attributeQuery("motionBridgeOwned",node=LAYER_NAME,exists=True):
        cmds.delete(LAYER_NAME)


def save_ascii(path):
    """Save a distinct editable scene and remove conflicting generated-manager UUID commands."""
    path = Path(path).resolve()
    if path.suffix.lower() != ".ma" or path.exists():
        raise ValueError("请选择尚未存在的 Maya ASCII 副本路径")
    original = scene()
    try:
        cmds.file(rename=str(path))
        cmds.file(save=True,type="mayaAscii",force=False)
        data = path.read_bytes()
        pattern = (rb'(?m)(^createNode (?:shapeEditorManager|poseInterpolatorManager) -n "[^"\r\n]+";\r?\n)'
                   rb'[\t ]*rename -uid "([0-9A-Fa-f-]{36})";\r?\n')
        fixed = re.sub(pattern,lambda match:match[1] if data.count(match[2])==1 else match[0],data)
        if fixed != data:
            staging = path.with_suffix(".ma.partial")
            staging.write_bytes(fixed)
            staging.replace(path)
    finally:
        if original:
            cmds.file(rename=original)
    return path
