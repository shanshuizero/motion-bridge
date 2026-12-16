"""Blender 5.1 Rigify connector for the Motion Bridge workbench."""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix
import numpy as np

try:
    from product.blaze import fingerprint
except ModuleNotFoundError:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from product.blaze import fingerprint
from product.connection import Connection, launch


bl_info = {"name":"Motion Bridge", "blender":(5,1,0), "category":"Animation", "version":(0,1,0)}
AXES = np.array([[1.,0,0],[0,0,1],[0,-1,0]])
ROOT = "root"
TRACK = "Motion Bridge"
FK = {"ORG-spine":"spine_fk","ORG-spine.001":"spine_fk.001","ORG-spine.002":"spine_fk.002",
      "ORG-spine.003":"spine_fk.003","ORG-spine.004":"neck","ORG-spine.006":"head"}
MAPPING = {ROOT:"motion_root","ORG-spine":"Hips","ORG-spine.001":"Spine1","ORG-spine.002":"Spine2",
           "ORG-spine.003":"Spine3","ORG-spine.004":"Neck","ORG-spine.006":"Head"}
LIMBS = {}
for side in "LR":
    for kind, parts, slots in (("arm",("upper_arm","forearm","hand"),("UpperArm","LowerArm","Hand")),
                               ("leg",("thigh","shin","foot","toe"),("Thigh","Calf","Foot","Ball"))):
        nodes = [f"ORG-{n}.{side}" for n in parts]
        LIMBS[f"{kind}_{side}"] = (nodes,f"{parts[0]}_parent.{side}",f"{parts[2]}_ik.{side}",
                                    f"{parts[0]}_ik_target.{side}")
        FK.update({n:f"{part}_fk.{side}" for n,part in zip(nodes,parts)})
        MAPPING.update({n:f"{s}_{side}" for n,s in zip(nodes,slots)})
    FK[f"ORG-shoulder.{side}"] = f"shoulder.{side}"
    MAPPING[f"ORG-shoulder.{side}"] = f"Clavicle_{side}"


def rig_object(name=None):
    obj = bpy.data.objects.get(name) if name else bpy.context.view_layer.objects.active
    if obj is None or obj.type != "ARMATURE" or "rig_id" not in obj.data:
        models = [o for o in bpy.context.scene.objects if o.type=="ARMATURE" and "rig_id" in o.data]
        if name is not None or len(models)!=1:
            raise ValueError("请选择由 Rigify 生成的目标骨架")
        obj = models[0]
    return obj


def contract(obj):
    names = {ROOT,"torso",*FK,*FK.values()}
    for chain,settings,effector,pole in LIMBS.values():
        names.update([*chain,settings,effector,pole])
    names.update(("toe_ik.L","toe_ik.R"))
    if any(n not in obj.pose.bones for n in names):
        raise ValueError("当前 Rigify 布局和校准的双足控制器档案不兼容")
    if obj.parent or not np.allclose(np.asarray(obj.matrix_world),np.eye(4),atol=1e-8):
        raise ValueError("Rigify 首版校准要求骨架对象使用单位变换")
    return {"object":obj.name,"data":obj.data.name,"meter_per_unit":bpy.context.scene.unit_settings.scale_length,
            "nodes":{n:{"matrix":np.asarray(obj.data.bones[n].matrix_local).round(8).tolist(),
                        "parent":obj.data.bones[n].parent.name if obj.data.bones[n].parent else None}
                     for n in sorted(names)},"modes":["fk","ik","switch"]}


def capture(obj=None):
    obj = obj or rig_object()
    signature = contract(obj)
    rest = {}
    for n in MAPPING:
        matrix = np.asarray(obj.data.bones[n].matrix_local)
        native = np.eye(4)
        native[:3,:3] = AXES @ matrix[:3,:3] @ AXES.T
        native[:3,3] = AXES @ matrix[:3,3] * signature["meter_per_unit"]
        rest[n] = native.tolist()
    parents = {}
    for n in MAPPING:
        parent = obj.data.bones[n].parent
        while parent and parent.name not in MAPPING:
            parent = parent.parent
        parents[n] = parent.name if parent else (None if n==ROOT else ROOT)
    return {"host":"blender","scene":bpy.data.filepath,"binding":fingerprint(signature),"contract":signature,
            "reference":{"parents":parents,"rest_m":rest,"mapping":MAPPING}}


def set_frame(scene, value):
    frame = int(np.floor(value))
    scene.frame_set(frame,subframe=float(value-frame))


def bone_worlds(world, scale):
    result = world.copy()
    result[...,:3,:3] = AXES.T @ world[...,:3,:3] @ AXES
    result[...,:3,3] = world[...,:3,3] @ AXES/scale
    return result


def set_transform(bone, matrix, frame, *, location=False, rotation=True):
    node = bone.id_data
    bone.matrix = Matrix(matrix)
    bpy.context.view_layer.update()
    if rotation:
        attr = {"QUATERNION":"rotation_quaternion","AXIS_ANGLE":"rotation_axis_angle"}.get(bone.rotation_mode,"rotation_euler")
        bone.keyframe_insert(data_path=attr,frame=float(frame),group=bone.name)
    if location:
        bone.keyframe_insert(data_path="location",frame=float(frame),group=bone.name)
    node.update_tag(refresh={"OBJECT"})


def readback(obj, native, names, frames, scale):
    scene = bpy.context.scene
    peak_position,peak_angle = 0.,0.
    worst = {}
    for i,frame in enumerate(frames):
        set_frame(scene,frame)
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        actual = np.stack([np.asarray(evaluated.pose.bones[n].matrix) for n in names])
        position = np.linalg.norm(actual[:,:3,3]-native[i,:,:3,3],axis=-1)*scale
        # Bone local +Y aims down the segment. Pole and twist diagnostics stay separate.
        normal = np.sum(actual[:,:3,1]*native[i,:,:3,1],axis=-1)
        normal /= np.linalg.norm(actual[:,:3,1],axis=-1)*np.linalg.norm(native[i,:,:3,1],axis=-1)
        angles = np.degrees(np.arccos(np.clip(normal,-1.,1.)))
        if position.max()>peak_position:
            peak_position,worst["position"] = float(position.max()),[i,names[position.argmax()]]
        if angles.max()>peak_angle:
            peak_angle,worst["direction"] = float(angles.max()),[i,names[angles.argmax()]]
    return {"samples":len(frames),"max_position_m":peak_position,"max_direction_deg":peak_angle,
            "worst":worst,"passed":peak_position<=.001 and peak_angle<=1.}


def bake(plan_path, *, strict=True):
    path = Path(plan_path)
    plan = json.loads(path.read_text(encoding="utf-8"))
    obj = rig_object(plan["object"])
    profile = contract(obj)
    if (plan.get("host")!="blender" or plan["binding"]!=fingerprint(profile) or plan["scene"]!=bpy.data.filepath):
        raise ValueError("当前 Rigify 绑定与写入计划不一致")
    with np.load(path.with_name("bake-plan.npz"),allow_pickle=False) as packet:
        names,clock,world,blend = [packet[k] for k in ("names","time","world_m","blend")]
    scene = bpy.context.scene
    scale = profile["meter_per_unit"]
    native = bone_worlds(world,scale)
    frames = 1.+(clock-clock[0])*(scene.render.fps/scene.render.fps_base)
    rest = {n:np.asarray(obj.data.bones[n].matrix_local) for n in profile["nodes"]}
    index = {n:i for i,n in enumerate(names)}
    order = sorted(FK,key=lambda n:len(obj.data.bones[FK[n]].parent_recursive))
    pose = obj.pose.bones
    animation = obj.animation_data_create()
    old_action,old_slot = animation.action,animation.action_slot
    old_tracks = [(track,track.mute) for track in animation.nla_tracks if track.name==TRACK]
    old_pose = {n:pose[n].matrix_basis.copy() for n in profile["nodes"]}
    old_properties = {p:{k:pose[p][k] for k in ("IK_FK","pole_vector","IK_Stretch")}
                      for _,p,_,_ in LIMBS.values()}
    old_frame = scene.frame_current+scene.frame_subframe
    action = bpy.data.actions.new("MB · "+plan["take"])
    slot = action.slots.new(id_type="OBJECT",name=obj.name)
    new_track = None
    try:
        for track,_ in old_tracks:
            track.mute = True
        animation.action = action
        animation.action_slot = slot
        for i,frame in enumerate(frames):
            set_frame(scene,frame)
            desired = native[i]
            for label,(chain,settings,effector,pole) in LIMBS.items():
                for key,value in (("IK_FK",0. if blend[i] and label in plan["ik_limbs"] else 1.),
                                  ("pole_vector",True),("IK_Stretch",0.)):
                    pose[settings][key] = value
                    pose[settings].keyframe_insert(data_path='["'+key+'"]',frame=float(frame),group=settings)
            obj.update_tag(refresh={"OBJECT"})
            bpy.context.view_layer.update()
            transform = lambda deform,control: desired[index[deform]] @ np.linalg.inv(rest[deform]) @ rest[control]
            set_transform(pose[ROOT],desired[index[ROOT]],frame,location=True)
            set_transform(pose["torso"],transform("ORG-spine","torso"),frame,location=True)
            for name in order:
                set_transform(pose[FK[name]],transform(name,FK[name]),frame)
            for label,(chain,_,effector,pole) in LIMBS.items():
                if label not in plan["ik_limbs"] or not np.any(blend):
                    continue
                a,b,c = [desired[index[n],:3,3] for n in chain[:3]]
                chord = c-a
                bend = b-a-chord*((b-a)@chord)/max(chord@chord,1e-12)
                if np.linalg.norm(bend)<1e-6:
                    bend = rest[pole][:3,3]-rest[chain[1]][:3,3]
                point = b+bend/np.linalg.norm(bend)*np.linalg.norm(c-a)
                pole_world = rest[pole].copy()
                pole_world[:3,3] = point
                set_transform(pose[pole],pole_world,frame,location=True,rotation=False)
                set_transform(pose[effector],transform(chain[2],effector),frame,location=True)
                if label.startswith("leg") and len(chain)>3:
                    toe = "toe_ik."+label[-1]
                    set_transform(pose[toe],transform(chain[3],toe),frame)
        for key_layer in action.layers:
            for strip in key_layer.strips:
                channel_bag = strip.channelbag(slot)
                for fcurve in channel_bag.fcurves:
                    constant = '["' in fcurve.data_path
                    for key in fcurve.keyframe_points:
                        key.interpolation = "CONSTANT" if constant else "LINEAR"
        animation.action = None
        new_track = animation.nla_tracks.new()
        new_track.name = TRACK+" · pending"
        nla = new_track.strips.new(plan["take"],1,action)
        nla.action_slot = slot
        nla.blend_type = "REPLACE"
        nla.extrapolation = "NOTHING"
        fit = readback(obj,native,names.tolist(),frames,scale)
        if strict and not fit["passed"]:
            raise RuntimeError(f"Rigify 回读超差 {fit}")
        for track,_ in old_tracks:
            animation.nla_tracks.remove(track)
        new_track.name = TRACK
        return {"track":new_track.name,"fit":fit,"mode":plan["mode"],"object":obj.name}
    except Exception:
        if new_track is not None:
            animation.nla_tracks.remove(new_track)
        animation.action = None
        bpy.data.actions.remove(action)
        for track,mute in old_tracks:
            track.mute = mute
        for n,matrix in old_pose.items():
            pose[n].matrix_basis = matrix
        for p,properties in old_properties.items():
            for key,value in properties.items():
                pose[p][key] = value
        raise
    finally:
        animation.action = old_action
        if old_action is not None:
            animation.action_slot = old_slot
        set_frame(scene,old_frame)


_connection = None
_frame = None
_bone = None
_plan = None


def pump():
    global _connection,_frame,_bone,_plan
    if not _connection or _connection.stop.is_set():
        return None
    scene = bpy.context.scene
    fps = scene.render.fps/scene.render.fps_base
    if _connection.scene != bpy.data.filepath:
        _connection.scene = bpy.data.filepath
        _connection.send("context",scene=bpy.data.filepath)
        _plan = None
    for item in _connection.drain():
        event,payload = item["event"],item["payload"]
        try:
            if event == "frame":
                set_frame(scene,1.+payload["seconds"]*fps)
                _frame = scene.frame_current+scene.frame_subframe
            elif event == "capture":
                _connection.send("response",rig={**capture(),"session":_connection.session})
            elif event == "apply":
                result = bake(payload["plan"])
                _plan = payload["plan"]
                _connection.send("response",action="apply",job=payload["job"],result=result,label="Rigify NLA 已通过回读")
            elif event == "verify":
                if not _plan:
                    raise ValueError("当前 Rigify 会话尚无已应用计划")
                path = Path(_plan)
                plan = json.loads(path.read_text(encoding="utf-8"))
                obj = rig_object(plan["object"])
                with np.load(path.with_name("bake-plan.npz"),allow_pickle=False) as packet:
                    clock,names,world = [packet[k] for k in ("time","names","world_m")]
                start = scene.frame_current+scene.frame_subframe
                try:
                    scale = contract(obj)["meter_per_unit"]
                    result = readback(obj,bone_worlds(world,scale),names.tolist(),1.+(clock-clock[0])*fps,scale)
                finally:
                    set_frame(scene,start)
                _connection.send("response",action="verify",result=result,label="已回读 Rigify 骨架")
            elif event == "selection":
                obj = rig_object()
                name = FK.get(payload.get("joint"),payload.get("joint"))
                if name in obj.data.bones:
                    obj.data.bones.active = obj.data.bones[name]
            elif event == "undo":
                obj = rig_object()
                if obj.animation_data:
                    track = obj.animation_data.nla_tracks.get(TRACK)
                    if track:
                        obj.animation_data.nla_tracks.remove(track)
                _plan = None
                _connection.send("response",label="已移除 Rigify NLA 轨道")
        except Exception as error:
            _connection.send("response",action=event,error=str(error))
    frame = scene.frame_current+scene.frame_subframe
    if frame != _frame:
        _frame = frame
        _connection.send("frame",seconds=(frame-1.)/fps)
    active = bpy.context.active_pose_bone
    node = active.name if active else ""
    if node != _bone:
        _bone = node
        _connection.send("selection",name=node,joint=next((n for n,c in FK.items() if c==node),node))
    return .12


class MB_OT_open(bpy.types.Operator):
    bl_idname = "wm.motion_bridge"
    bl_label = "Motion Bridge"

    def execute(self, context):
        global _connection
        try:
            launch()
        except OSError as error:
            self.report({"ERROR"},str(error))
            return {"CANCELLED"}
        if not _connection:
            _connection = Connection("blender",bpy.data.filepath)
            bpy.app.timers.register(pump,persistent=True)
        return {"FINISHED"}


def draw(self, context):
    self.layout.operator(MB_OT_open.bl_idname)


def register():
    bpy.utils.register_class(MB_OT_open)
    bpy.types.TOPBAR_MT_editor_menus.append(draw)


def unregister():
    global _connection
    if _connection:
        _connection.stop.set()
        _connection = None
    if bpy.app.timers.is_registered(pump):
        bpy.app.timers.unregister(pump)
    bpy.types.TOPBAR_MT_editor_menus.remove(draw)
    bpy.utils.unregister_class(MB_OT_open)
