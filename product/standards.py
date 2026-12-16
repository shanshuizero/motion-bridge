"""Reviewed, immutable standard packages. Stable joint keys are independent of FBX names."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from fbxpipe.core import FbxFile, fbx, fbx_matrix_np
from fbxpipe.writer_full import export_scene
from rig_v2.cli import make_scene, null
from rig_v2.solve import Pose
from rig_v2.spec import hash_definition
from rig_v2.standard_asset import FOLDER as CURRENT, FILES, standard_version
from rig_v2.transfer import authored_nodes, default_slots, v2_target, file_hash

LEGACY_FILES = {"m":"unified_biped_reference.fbx","cm":"unified_biped_reference_maya_cm.fbx"}
GROUPS = ("joints","markers","chains","controls","proxy_meshes","ik_planes","semantic_slots")


def reference_files(folder):
    # Historical review packages retain their published artifact names and hashes.
    return FILES if folder == CURRENT or (folder / FILES["m"]).is_file() else LEGACY_FILES


def static_ik_reference(file):
    return file.stack_names() == ["MB_Reference"] and not file.scene.GetSrcObjectCount(
        fbx().FbxCriteria.ObjectType(fbx().FbxAnimCurve.ClassId))


def store():
    from .service import default_project
    return Path(os.environ.get("MB_STANDARD_STORE", default_project()/"projects"/"standards"))


def package(version):
    from .workflow import LEGACY_STANDARD
    if version is None or version == standard_version():
        return CURRENT
    if version == "builtin":
        return LEGACY_STANDARD
    if not isinstance(version,str) or not re.fullmatch("[0-9a-f]{64}",version):
        raise ValueError("无效的标准版本")
    path = store()/version
    if not (path/"rig.json").is_file():
        raise ValueError("找不到已发布的标准版本")
    return path


def database():
    path = store()
    path.mkdir(parents=True,exist_ok=True)
    db = sqlite3.connect(path/"history.sqlite",timeout=15)
    db.execute("CREATE TABLE IF NOT EXISTS history (version TEXT, reviewer TEXT, at TEXT)")
    return db


def active(db):
    row = db.execute("SELECT version FROM history ORDER BY rowid DESC LIMIT 1").fetchone()
    return row[0] if row else standard_version()


def load(version):
    spec = json.loads((package(version)/"rig.json").read_text(encoding="utf-8-sig"))
    spec.setdefault("semantic_slots",default_slots())
    return spec


def differences(base,spec):
    return [{"group":g,"id":k,"before":base[g].get(k),"after":spec[g].get(k)}
            for g in GROUPS for k in dict.fromkeys([*base[g],*spec[g]]) if base[g].get(k)!=spec[g].get(k)]


def ordered(nodes, parent_key, existing=()):
    result, seen = {}, set(existing)
    while len(result)<len(nodes):
        ready = [k for k,v in nodes.items() if k not in result and
                 (v.get(parent_key) is None or v[parent_key] in seen)]
        if not ready:
            raise ValueError("父级不存在或构成环：" + ", ".join(k for k in nodes if k not in result))
        result.update((k,nodes[k]) for k in ready)
        seen.update(ready)
    return result


def transform(position, axes, label):
    p,r = np.asarray(position,dtype=float),np.asarray(axes,dtype=float)
    if (p.shape!=(3,) or not np.isfinite(p).all() or r.shape!=(3,3) or
            not np.allclose(r.T@r,np.eye(3),atol=1e-6,rtol=0) or not np.isclose(np.linalg.det(r),1,atol=1e-6)):
        raise ValueError(f"{label} 的位置或右手正交参考轴无效")


def validate(spec):
    if spec["world"]!={"handedness":"right","up":"+Y","forward":"+Z","character_left":"+X"}:
        raise ValueError("参考定义必须使用右手 Y-up、+Z 向前、+X 向角色左侧")
    joints = spec["joints"] = ordered(spec["joints"],"parent")
    markers = spec["markers"] = ordered(spec["markers"],"fbx_parent",joints)
    ids = set(joints)|set(markers)
    if len(ids)!=len(joints)+len(markers):
        raise ValueError("关节与标记 ID 重复")
    names = [v.get("fbx_name",k) for k,v in joints.items()]
    if len(set(names))!=len(names) or any(not re.fullmatch(r"[\w.-]+",n) or n.startswith(("mark_","geo_","plane_","guide_")) for n in names):
        raise ValueError("实体关节 FBX 名称重复或包含保留字符")
    slots = spec["semantic_slots"]
    if set(slots.values())!=set(default_slots().values()) or len(slots)!=len(set(slots.values())) or not set(slots)<=ids:
        raise ValueError("标准求解语义需各关联一个存在的关节或标记")
    if slots.get("motion_root")!="motion_root" or slots.get("pelvis")!="Hips":
        raise ValueError("当前求解契约需要 motion_root 和 pelvis")
    if [k for k,v in joints.items() if v["parent"] is None]!=["motion_root"] or [k for k,v in joints.items() if v["parent"]=="motion_root"]!=["pelvis"]:
        raise ValueError("标准运动根需以 pelvis 为唯一实体子骨")
    for k,v in joints.items():
        transform(v["reference_position_m"],v["reference_axes"],k)
    pose = Pose(spec)
    if not np.allclose(pose.rest["motion_root"],np.eye(4),atol=1e-8):
        raise ValueError("运动根的参考矩阵必须为单位矩阵")
    for k,v in markers.items():
        if v["parent"] not in joints or v.get("fbx_parent",v["parent"]) not in ids:
            raise ValueError(f"定位标记 {k} 的挂接无效")
        transform(v["local_position_m"],v["local_axes"],k)
    if abs(pose.frame("head_top")[0][1,3]-spec["reference"]["ground_y_m"]-1.70)>.001:
        raise ValueError("标准头顶到地面须为 1.70 米，容差 1 毫米")
    for k,v in spec["proxy_meshes"].items():
        if v["parent"] not in joints or not np.all(np.asarray(v["radii_m"])>0):
            raise ValueError(f"代理网格 {k} 的挂接或尺寸无效")
        transform(v["local_center_m"],v["local_axes"],k)
        if np.asarray(v["radii_m"]).shape!=(3,) or not np.isfinite(v["radii_m"]).all():
            raise ValueError(f"代理网格 {k} 的半径无效")
    for k,v in spec["chains"].items():
        if not v["points"] or set(v["points"])-ids or v["reference_frame"] not in ids|{"world"}:
            raise ValueError(f"关节链 {k} 引用了无效骨点")
        if v["operator"]=="two_bone":
            a,b,c = v["points"]
            if joints[b]["parent"]!=a or joints[c]["parent"]!=b:
                raise ValueError(f"双骨 IK 链 {k} 需要连续父子关节")
            lengths = np.linalg.norm(np.diff([pose.rest[i][:3,3] for i in (a,b,c)],axis=0),axis=1)
            if min(lengths)<1e-6:
                raise ValueError(f"IK 链 {k} 存在零长骨")
            v["segment_lengths_m"] = lengths.tolist()
    for k,v in spec["controls"].items():
        if v["drives"] not in ids or v["space"] not in ids|{"world"} or ("chain" in v and v["chain"] not in spec["chains"]):
            raise ValueError(f"控件 {k} 的驱动、空间或链无效")
    for k,v in spec["ik_planes"].items():
        chain = spec["chains"][v["chain"]]
        pole = spec["controls"][v["pole_control"]]
        if spec["controls"][v["goal_control"]]["drives"]!=chain["points"][-1] or pole["drives"]!=chain["points"][1]:
            raise ValueError(f"IK 平面 {k} 的控件与链不匹配")
        a,b,c = [pose.rest[n][:3,3] for n in chain["points"]]
        chord = (c-a)/np.linalg.norm(c-a)
        bend = b-a-chord*((b-a)@chord)
        if bend@np.asarray(pole["reference_direction_world"])<=1e-7:
            raise ValueError(f"IK 平面 {k} 的极向量与预弯方向不一致")
        v["length_m"] = sum(chain["segment_lengths_m"])
    v2_target(spec)


def tag(node,key,value):
    sdk = fbx()
    prop = sdk.FbxProperty.Create(node,sdk.FbxStringDT,key)
    prop.ModifyFlag(sdk.FbxPropertyFlags.EFlags.eUserDefined,True)
    sdk.FbxPropertyString(prop).Set(value)


def check_reference(path, spec, rig, unit):
    with FbxFile(path) as loaded:
        nodes = authored_nodes(loaded,spec,rig)
        measured = {n.GetName():n for n in loaded.nodes}
        pose = Pose(spec)
        errors = []
        for k in spec["markers"]:
            mat = fbx_matrix_np(measured["mark_"+k].EvaluateGlobalTransform())
            mat[:3,3] *= loaded.meters_per_unit
            errors.append(np.abs(mat-pose.frame(k)[0]).max())
        error = float(max(errors,default=0.))
        if error>1e-6 or loaded.meters_per_unit!={"m":1.,"cm":.01}[unit]:
            raise ValueError("双单位定位标记 SDK 回读失败")
        return {"joints":len(nodes),"marker_matrix_error":error}


def build(spec, folder, base):
    sdk = fbx()
    rig = v2_target(spec)
    summary = {}
    for unit,filename in FILES.items():
        if hash_definition(spec) == base == standard_version():
            shutil.copyfile(CURRENT / FILES[unit], folder / filename)
            summary[unit] = check_reference(folder/filename,spec,rig,unit)
            continue
        manager = sdk.FbxManager.Create()
        try:
            ios = sdk.FbxIOSettings.Create(manager,sdk.IOSROOT)
            manager.SetIOSettings(ios)
            scene,joints = make_scene(manager,spec,hide_locators=not bool(spec.get("native_ik")))
            if spec.get("native_ik"):
                from rig_v2.digits import connect_ik
                stack=sdk.FbxAnimStack.Create(scene,"MB_Reference")
                stack.AddMember(sdk.FbxAnimLayer.Create(scene,"BaseLayer"))
                scene.SetCurrentAnimationStack(stack)
                for link in spec["native_ik"]:
                    end=joints[link["end"]]
                    handle=null(scene,scene.GetRootNode(),link["handle"])
                    handle.LclTranslation.Set(sdk.FbxDouble3(*tuple(end.EvaluateGlobalTransform().GetT())[:3]))
                    connect_ik(scene,joints[link["first"]],end,handle,
                               scene.FindNodeByName(link["pole"]),scene.FindNodeByName(link["goal"]))
                ios.SetBoolProp(sdk.EXP_FBX_CONSTRAINT,True)
            for k,node in joints.items():
                tag(node,"MBRigId",k)
                node.SetName(spec["joints"][k].get("fbx_name",k))
            for i in range(scene.GetNodeCount()):
                node = scene.GetNode(i)
                if node.GetName().startswith("mark_"):
                    tag(node,"MBRigId",node.GetName()[5:])
                if unit=="cm":
                    node.LclTranslation.Set(sdk.FbxDouble3(*(100*x for x in node.LclTranslation.Get())))
                    mesh = node.GetMesh()
                    if mesh:
                        for j in range(mesh.GetControlPointsCount()):
                            v = mesh.GetControlPointAt(j)
                            mesh.SetControlPointAt(sdk.FbxVector4(*(100*v[k] for k in range(3))),j)
            tag(joints["motion_root"],"MBRigBase",base)
            tag(joints["motion_root"],"MBRigVersion",hash_definition(spec))
            if unit=="cm":
                scene.GetGlobalSettings().SetSystemUnit(sdk.FbxSystemUnit.cm)
            export_scene(manager,ios,scene,folder/filename)
        finally:
            manager.Destroy()
        summary[unit] = check_reference(folder/filename,spec,rig,unit)
    return summary


def read_dcc(path, spec, base, choices):
    sdk = fbx()
    result = deepcopy(spec)
    joints,markers = result["joints"],result["markers"]
    with FbxFile(path) as file:
        if file.stacks and not static_ik_reference(file) and any(a<b for a,b in map(file.take_ticks,file.stacks)):
            raise ValueError("请回导静态参考 FBX")
        sdk.FbxAxisSystem.MayaYUp.ConvertScene(file.scene)
        def prop(node,key):
            p = node.FindProperty(key)
            return str(sdk.FbxPropertyString(p).Get()) if p.IsValid() else ""
        names = {j.get("fbx_name",k):k for k,j in joints.items()}
        known = set(joints)|set(markers)
        nodes = [n for n in file.nodes if n.GetName().startswith("mark_") or n.GetName() in file.bone_by_name]
        resolved,pending = {},{}
        for n in nodes:
            name = n.GetName()
            old = prop(n,"MBRigBase")
            if old and old!=base and prop(n,"MBRigVersion")!=base:
                raise ValueError("参考 FBX 基线版本不同，请从同一版本重新比较")
            k = choices.get(name) or prop(n,"MBRigId") or names.get(name)
            if not k and name.startswith("mark_") and name[5:] in markers:
                k = name[5:]
            if not k:
                pos = fbx_matrix_np(n.EvaluateGlobalTransform())[:3,3]*file.meters_per_unit
                ranked = sorted(joints,key=lambda j:np.linalg.norm(pos-joints[j]["reference_position_m"]))
                pending[name] = ranked[:3]
                continue
            if k=="@new":
                k = name
                if k in known or not re.fullmatch(r"[\w.-]+", k):
                    raise ValueError("新增节点需要唯一且有效的名称")
            elif k not in known:
                raise ValueError(f"未知的节点 ID {k}")
            if k in resolved.values():
                raise ValueError(f"多个 DCC 节点引用同一 ID {k}")
            resolved[name] = k
        if pending:
            return spec,pending
        world = {}
        for n in nodes:
            key = resolved[n.GetName()]
            mat = fbx_matrix_np(n.EvaluateGlobalTransform())
            mat[:3,3] *= file.meters_per_unit
            transform(mat[:3,3],mat[:3,:3],key)
            world[key] = mat
        for n in nodes:
            name = n.GetName()
            k = resolved[name]
            p = n.GetParent()
            while p and p.GetName() not in resolved:
                p=p.GetParent()
            parent = resolved[p.GetName()] if p else None
            mat = world[k]
            if k in markers:
                marker = markers[k]
                mount = parent
                while mount in markers:
                    mount_node = next(i for i in nodes if resolved[i.GetName()]==mount)
                    mount = resolved.get(mount_node.GetParent().GetName())
                if mount not in world:
                    raise ValueError(f"标记 {k} 缺少实体挂接")
                marker.update(parent=mount)
                if marker.get("fbx_joint"):
                    marker["fbx_parent"]=parent
                local = np.linalg.solve(world[mount],mat)
                marker.update(local_position_m=local[:3,3].tolist(),local_axes=local[:3,:3].tolist())
            else:
                joint = joints.setdefault(k,{"family":"body","reference_rotation_budget_deg":90,"constraint_profile":"rotation"})
                joint.update(parent=parent,reference_position_m=mat[:3,3].tolist(),reference_axes=mat[:3,:3].tolist())
                if k!=name or "fbx_name" in joint:
                    joint["fbx_name"]=name
        for group in (joints,markers):
            for k in set(group)-world.keys():
                del group[k]
        # Ignore sub-micron SDK serialization noise in the change review.
        for group in ("joints","markers"):
            for k,v in result[group].items():
                for field in ("reference_axes","reference_position_m","local_axes","local_position_m"):
                    old = spec[group].get(k,{}).get(field)
                    if old is not None and np.allclose(v[field],old,atol=1e-8,rtol=0):
                        v[field]=old
    return result,{}


def standard_job(data, output, progress):
    from .workflow import read_json,write_json
    action = data.get("command","open")
    db = database()
    try:
        current = active(db)
        base = data.get("base_version",current)
        baseline = load(base)
        if action=="open":
            history = list(db.execute("SELECT version,reviewer,at FROM history ORDER BY rowid DESC"))
            return {"base_version":base,"active":current,"default_standard":standard_version(),"spec":baseline,"history":history}
        if action in ("publish","activate"):
            reviewer = data.get("reviewer","").strip()
            if not reviewer:
                raise ValueError("请填写确认人")
            version = data["version"]
            db.execute("BEGIN IMMEDIATE")
            if active(db)!=base or data.get("generation")!=db.execute("SELECT count(*) FROM history").fetchone()[0]:
                raise ValueError("标准版本已更新，请重新比较差异")
            if action=="publish":
                reviewed = Path(data["reviewed"])
                review = read_json(reviewed/"review.json")
                if (base,version)!=(review["base_version"],review["version"]) or version!=hash_definition(read_json(reviewed/"rig.json")):
                    raise ValueError("确认指纹与预演版本不一致")
                filenames = reference_files(reviewed).values()
                if any(file_hash(reviewed/name)!=review["artifacts"][name] for name in filenames):
                    raise ValueError("参考 FBX 的指纹已改变，请重新预演")
                dest = store()/version
                if not dest.exists():
                    with TemporaryDirectory(dir=store()) as tmp:
                        stage = Path(tmp)/"package"
                        stage.mkdir()
                        for name in ("rig.json","review.json",*filenames):
                            shutil.copyfile(reviewed/name,stage/name)
                        stage.rename(dest)
            else:
                package(version)
            db.execute("INSERT INTO history VALUES (?,?,?)",(version,reviewer,datetime.now(timezone.utc).isoformat()))
            db.commit()
            return {"active":version,"reviewer":reviewer}
        spec = deepcopy(data.get("spec",baseline))
        if action=="rebase":
            old = load(data["previous"])
            rows = differences(old,spec)
            return {"changes":[{**d,"previous":d["before"],"before":baseline[d["group"]].get(d["id"])}
                    for d in rows if baseline[d["group"]].get(d["id"])!=d["after"]]}
        if action=="import":
            spec,pending = read_dcc(Path(data["source"]),spec,base,data.get("choices",{}))
            return {"spec":spec,"pending":pending,"changes":differences(data.get("spec",baseline),spec)}
        if action!="preview":
            raise ValueError("未知标准操作")
        validate(spec)
        progress(.4,"构建双单位参考并用 SDK 独立回读")
        checks = build(spec,output,base)
        version = hash_definition(spec)
        review = {"version":version,"base_version":base,"checks":checks,"changes":differences(baseline,spec),
                  "artifacts":{name:file_hash(output/name) for name in FILES.values()}}
        write_json(output/"rig.json",spec)
        write_json(output/"review.json",review)
        from rig_v2.authored import check_job
        from rig_v2.cli import run_frame
        motion = []
        for i,frame in enumerate(check_job(spec)["takes"][0]["frames"]):
            phase = np.sin(2*np.pi*i/72)
            frame["fk_deg"]={n:[0,0,float(a*phase)] for n,a in (("chest",4.),("neck_base",5.),("head",8.)) if n in spec["joints"]}
            pose,quality = run_frame(spec,frame)
            if quality["max_non_root_local_offset_error_m"]>1e-7:
                raise ValueError("动态预演中骨长变化")
            motion.append([pose.world[n][:3,3].tolist() for n in spec["joints"]])
        return {**review,"spec":spec,"motion":motion}
    finally:
        db.close()
