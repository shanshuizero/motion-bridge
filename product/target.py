"""Transfer the selected V2 revision through the common motion-constraint solver."""
from fractions import Fraction

import numpy as np

from fbxpipe.core import build_skeleton_from_global
from fbxpipe.pose_calibration import report
from fbxpipe.readers import SourceClip
from fbxpipe.solver import Rig, extract, perpendicular, quaternions, unit
from rig_v2.transfer import attachment, blaze_controller_tracks, solve_clip, fit_contact_legs
from umf.core import q_from_matrix

from .blaze import FK, LIMBS, PARENTS, SLOTS, fingerprint, maya_fingerprint


def reference(calibration):
    positions = {n: np.asarray(calibration["joints"][n])[3, :3] / 100 for n in PARENTS}
    rotations = {n: q_from_matrix(np.asarray(calibration["joints"][n])[:3, :3].T) for n in PARENTS}
    return Rig(build_skeleton_from_global(list(PARENTS), PARENTS, positions, rotations), SLOTS)


def segment_modes(count, mode, requested):
    if mode not in ("fk", "ik", "switch"):
        raise ValueError("未知控制器模式")
    if mode != "switch":
        return np.full(count, 10. if mode == "ik" else 0.)
    first, last = requested if requested is not None else (count // 3, 2 * count // 3)
    if not 0 < first < last < count:
        raise ValueError("切换区间必须前后各保留至少一帧 FK")
    values = np.zeros(count)
    values[first:last] = 10.
    return values


def ik_tracks(blaze, calibration, native, blends):
    controls = calibration["controls"]
    tracks = {}
    for label, joints in LIMBS.items():
        a,b,c = [blaze.skeleton.index[n] for n in joints]
        start,knee,end = native[:, [a,b,c],3,:3].transpose(1,0,2)
        chord = unit(end-start)
        bend = perpendicular(knee-start,chord)
        bind_end = np.asarray(calibration["joints"][joints[-1]])
        ik = "IK"+label
        pole = "Pole"+label
        tracks[ik] = np.asarray(controls[ik]["world"]) @ np.linalg.inv(bind_end) @ native[:,c]
        bind_points = [np.asarray(calibration["joints"][n])[3,:3] for n in joints]
        bind_pole = np.asarray(controls[pole]["world"])[3,:3] - bind_points[1]
        fallback = bind_pole @ np.asarray(calibration["joints"][joints[0]])[:3,:3].T @ native[:,a,:3,:3]
        normal = unit(np.where(np.linalg.norm(bend,axis=-1,keepdims=True)>1e-6,bend,perpendicular(fallback,chord)))
        tracks[pole] = knee + normal * np.linalg.norm(bind_pole)
        tracks["FKIK"+label] = blends
        if label.startswith("Leg"):
            side = label[-1]
            toe = f"Toes_{side}"
            key = f"IKToes_{side}"
            bind_toe = np.asarray(calibration["joints"][toe])
            tracks[key] = np.asarray(controls[key]["world"]) @ np.linalg.inv(bind_toe) @ native[:,blaze.skeleton.index[toe]]
    return tracks


def solve_destination(base, blaze, progress):
    from .workflow import get_reference, read_json, revision_contacts
    meta = read_json(base/"preview.json")
    spec, v2 = get_reference(meta.get("standard_version","builtin"))
    with np.load(base/"pose.npz",allow_pickle=False) as packet:
        v2_world, src, clock = [packet[key] for key in ("world","source","clock")]
        valid = packet["valid"].astype(bool) if "valid" in packet else None
    held=set(meta["held"])
    for point,marker in spec["markers"].items():
        if marker["parent"] not in held:
            held.discard(point)
    source = Rig(v2.skeleton, {node: slot for node,slot in v2.mapping.items()
                              if node not in held or slot == "motion_root"})
    source.palm_frames = {k:v for k,v in v2.palm_frames.items() if k in source.ids}
    for slot in source.foot_frames:
        if slot in v2.foot_frames:
            source.foot_frames[slot] = v2.foot_frames[slot]
            source.foot_methods[slot] = v2.foot_methods[slot]
    clip = SourceClip(meta["take"],source.skeleton,clock,v2_world[...,:3,3],
                      quaternions(v2_world[...,:3,:3]),Fraction(meta["fps"]),valid_mask=valid)
    progress(.2,"从当前 V2 修订提取运动证据并求解目标")
    controls = extract(clip,source,motion_direct=True)
    events = revision_contacts(base,meta,v2)
    if events is not None:
        controls["inherited_contacts"] = events
    (world, plan), seed = solve_clip(source,blaze,clip,controls)
    if events is not None:
        world = fit_contact_legs(blaze,world,plan,clock,seed["valid_mask"])
    _,_,error = attachment(blaze,world)
    metrics,_ = report(blaze,plan,world[...,:3,3],clock,world[...,:3,:3])
    metrics["contact_origin"] = "v2_revision" if events is not None else "legacy_redetection"
    metrics["requested_contacts"] = events
    return meta,v2,src,clock,v2_world,world,seed["valid_mask"],source.ids,error,metrics


def target(data, output, progress):
    from .workflow import save_preview, topology, write_json
    from pathlib import Path
    from shutil import copyfile

    base = Path(data["base"])
    rig = data["rig"]
    contract = rig["contract"]
    expected = rig.get("binding")
    native = maya_fingerprint(contract) if rig["host"] == "maya" else fingerprint(contract)
    if expected != native and (rig["host"] != "maya" or expected != fingerprint(contract)):
        raise ValueError("目标绑定校准指纹不符")
    if rig["host"] in {"blender","max"}:
        return body_target(data,output,progress)
    if rig["host"] != "maya":
        raise ValueError("未知 DCC 目标")
    calibration = rig["reference"]
    blaze = reference(calibration)
    meta,v2,src,clock,v2_world,world,support,source_ids,error,metrics = solve_destination(base,blaze,progress)
    native = world.swapaxes(-1,-2).copy()
    native[...,3,:3] *= 100
    progress(.75,"生成 FK、IK、极向量与切换轨道")
    fk = blaze_controller_tracks(blaze,calibration,native,support)
    mode = data["mode"]
    blend = segment_modes(len(clock),mode,data.get("switch_frames"))
    requested_ik = [label for label,nodes in LIMBS.items()
                    if all(SLOTS[n] in source_ids for n in nodes)]
    ik = ik_tracks(blaze,calibration,native,blend)
    for label in LIMBS:
        if label not in requested_ik:
            ik["FKIK"+label] = np.zeros_like(blend)
    np.savez_compressed(output/"bake-plan.npz",time=clock,expected_cm=native,
                        deform_names=blaze.skeleton.names,**fk,**ik)
    bake = {"schema":"motion-bridge.bake-plan@1","host":"maya","binding":rig["binding"],
            "scene":rig["scene"],"session":rig.get("session"),"mode":mode,"ik_limbs":requested_ik,
            "take":meta["take"],"frames":len(clock),"frame_times":"source_seconds",
            "storage":"bake-plan.npz","fk_controls":fk["names"].tolist(),"target_slots":blaze.slots}
    write_json(output/"bake-plan.json",bake)
    write_json(output/"quality.json",{"target_solve":metrics,"attachment_max_m":error,
                                     "physical_grade":"requires_review","writeback":"pending"})
    copyfile(base/"profile.json",output/"profile.json")
    return save_preview(output,{**meta,"target_topology":topology(blaze.skeleton),"bake_plan":bake},
                        src,v2_world,clock,v2,target=world)


def body_target(data, output, progress):
    from .workflow import save_preview, topology, write_json
    from pathlib import Path
    from shutil import copyfile

    base = Path(data["base"])
    rig = data["rig"]
    ref = rig["reference"]
    names = list(ref["parents"])
    transforms = {n:np.asarray(ref["rest_m"][n]) for n in names}
    skeleton = build_skeleton_from_global(names,ref["parents"],
        {n:transforms[n][:3,3] for n in names},{n:q_from_matrix(transforms[n][:3,:3]) for n in names})
    dest = Rig(skeleton,ref["mapping"])
    meta,v2,src,clock,v2_world,world,support,source_ids,error,metrics = solve_destination(base,dest,progress)
    blend = segment_modes(len(clock),data["mode"],data.get("switch_frames"))
    if not data["mode"] in rig["contract"]["modes"]:
        raise ValueError("目标档案未开放所选控制模式")
    from fbxpipe.solver import CHAINS
    valid_limbs = [label for label,chain in CHAINS.items()
                   if all(s in source_ids and s in dest.ids for s in chain)]
    plants = np.zeros((len(clock),2),bool)
    for window in metrics["contact_windows"]:
        plants[window["start"]:window["end"]+1,"LR".index(window["foot"])] = True
    np.savez_compressed(output/"bake-plan.npz",time=clock,names=dest.skeleton.names,
                        world_m=world,support=support,blend=blend,plants=plants)
    bake = {"schema":"motion-bridge.bake-plan@1","host":rig["host"],"binding":rig["binding"],
            "scene":rig["scene"],"session":rig.get("session"),"mode":data["mode"],"ik_limbs":valid_limbs,
            "object":rig["contract"]["object"],"target_slots":dest.slots,"take":meta["take"],"frames":len(clock)}
    write_json(output/"bake-plan.json",bake)
    write_json(output/"quality.json",{"target_solve":metrics,"attachment_max_m":error,"writeback":"pending"})
    copyfile(base/"profile.json",output/"profile.json")
    return save_preview(output,{**meta,"target_topology":topology(dest.skeleton),"bake_plan":bake},
                        src,v2_world,clock,v2,target=world)


def fbx_target(data, output, progress):
    from pathlib import Path
    from fbxpipe.core import FbxFile, fbx, time_from_ticks
    from fbxpipe.writer_full import native_tracks, add_pose_take, export_scene, set_time_mode
    from fbxpipe.skinning import skin_snapshot, compare_skin
    from .workflow import fingerprint as skeleton_hash, select_fbx_branch, validate_mapping, write_json
    base, path = Path(data["base"]),Path(data["source"]).resolve(strict=True)
    profile = data["profile"]
    with FbxFile(path) as file:
        skel,_,_ = select_fbx_branch(file.canonical_rest_skeleton(),profile.get("root"))
        if not profile.get("confirmed") or skel is None or skeleton_hash(skel)!=profile["fingerprint"]:
            raise ValueError("请选择与目标 FBX 匹配的已确认映射")
        validate_mapping(skel,profile["mapping"])
        rig = Rig(skel,profile["mapping"],single_toe_heading=True)
        meta,_,_,clock,_,world,support,_,error,metrics = solve_destination(base,rig,progress)
        with np.load(base/"pose.npz",allow_pickle=False) as packet:
            ticks = packet["ticks"].tolist()
        stack = "MB_"+meta["take"]
        existing = {s.GetName() for s in file.stacks}
        take = stack
        suffix = 1
        while take in existing:
            suffix+=1
            take=f"{stack}_{suffix}"
        before = skin_snapshot(file)
        set_time_mode(file.scene,fbx().FbxTime.EMode(meta["time_mode"]),float(Fraction(meta["fps"])))
        tracks = native_tracks(file,skel,world,skel.names)
        carrier = skel.names[rig.root]
        if rig.ids.get("motion_root")==rig.root and [i for i,p in enumerate(rig.parents) if p==rig.root]==[rig.ids["Hips"]]:
            world[:,rig.root] = rig.bind[rig.root]
            carrier = rig.slots["Hips"]
            tracks = native_tracks(file,skel,world,skel.names)
        driven = {n:v for n,v in tracks.items() if support[:,skel.index[n]].any() or n==carrier}
        stack = add_pose_take(file.scene,take,ticks,driven,translation_nodes={carrier})
        for old in file.stacks:
            file.scene.RemoveMember(old)
            file.scene.AddMember(old)
        file.scene.SetCurrentAnimationStack(stack)
        file.scene.ActiveAnimStackName.Set(take)
        progress(.8,"回读目标节点、蒙皮权重与绑定矩阵")
        if existing:
            library_file = output/"target.all-takes.fbx"
            export_scene(file.manager,file.ios,file.scene,library_file,[(take,ticks,tracks)])
            with FbxFile(library_file) as archive:
                if existing|{take}!={s.GetName() for s in archive.stacks}:
                    raise ValueError("目标 FBX 动作栈未完整保留")
                compare_skin(before,skin_snapshot(archive))
            for name in existing:
                if not file.scene.RemoveAnimStack(name):
                    raise ValueError("无法准备 Maya 单动作导入副本")
            file.scene.SetCurrentAnimationStack(stack)
            file.scene.ActiveAnimStackName.Set(take)
        path_out = output/"target.fbx"
        checks = export_scene(file.manager,file.ios,file.scene,path_out,[(take,ticks,tracks)])
        with FbxFile(path_out) as loaded:
            skin = compare_skin(before,skin_snapshot(loaded))
            if [s.GetName() for s in loaded.stacks]!=[take]:
                raise ValueError("默认导入副本应只含所求解的 take")
            loaded.set_stack(loaded.take(take))
            readback_feet = []
            reference_frames = []
            for i in sorted({0,len(clock)//4,len(clock)//2,len(clock)-1}):
                t = time_from_ticks(ticks[i])
                positions = {slot:{"node":rig.slots[slot],"meters":(loaded.axis_to_canonical() @
                    np.array(tuple(loaded.bone_by_name[rig.slots[slot]].node.EvaluateGlobalTransform(t).GetT())[:3])
                    *loaded.meters_per_unit).tolist()} for slot in ("Hips","Head","Hand_L","Hand_R","Foot_L","Foot_R") if slot in rig.ids}
                reference_frames.append({"seconds":float(clock[i]),"joints":positions})
            for event in metrics["contact_windows"]:
                side = event["foot"]
                joints = [s+"_"+side for s in ("Foot","Ball","Toe","Heel") if s+"_"+side in rig.ids]
                for slot in joints:
                    node = loaded.bone_by_name[rig.slots[slot]].node
                    start,stop = event["start"],event["end"]+1
                    p = np.asarray([tuple(node.EvaluateGlobalTransform(time_from_ticks(t)).GetT())[:3]
                                   for t in ticks[start:stop]]) @ loaded.axis_to_canonical().T * loaded.meters_per_unit
                    speed = np.linalg.norm(np.diff(p[:,[0,2]],axis=0),axis=1)/np.diff(clock[start:stop])
                    readback_feet.append({"id":event.get("id"),"start":start,"stop":stop,"slot":slot,
                        "constrained":slot==event["slot"],"tangential_rms_mps":float(np.sqrt(np.mean(speed**2))) if len(speed) else None,
                        "min_y_m":float(p[:,1].min()),"vertical_range_m":float(np.ptp(p[:,1]))})
        result = {"take":take,"frames":len(clock),"readback":checks,"skin":skin,
                  "attachment_error_m":error,"metrics":metrics,"source":str(path),
                  "support_readback":readback_feet,"sdk_reference_frames":reference_frames,
                  "locomotion_carrier":carrier,"all_takes_file":"target.all-takes.fbx" if existing else None,
                  "standard_version":meta.get("standard_version","builtin"),"target_profile":profile["fingerprint"]}
        write_json(output/"quality.json",result)
        return result
