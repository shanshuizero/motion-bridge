"""FBX inspection, V2 solving and edit revisions for the desktop workbench."""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import numpy as np

from fbxpipe.alignment import two_bone_ik
from fbxpipe.core import FbxFile, fbx, ticks_per_second
from fbxpipe.readers import read_bvh, read_fbx
from fbxpipe.solver import CHAINS, Rig, perpendicular, swing, unit
from fbxpipe.writer_full import add_pose_take, export_scene, set_time_mode
from rig_v2.mapping import ROLES, SCHEMA, infer, profile_match
from rig_v2.fk_intent import RECIPE as FK_INTENT_RECIPE, extension_limit
from rig_v2.orientation import load_policy
from rig_v2.transfer import LOCOMOTION_POLICY, authored_nodes, file_hash, process_take, v2_target
from rig_v2.standard_asset import FOLDER as STANDARDS, FILES as STANDARD_FILES
from umf.core import IDENTITY_Q, Skeleton, q_axis_angle, q_mul, q_slerp, q_to_matrix
from umf.cranial import cranial_landmarks, facial_role
from umf.semantic import BODY, resolve
from . import standards, tpose

PACKAGE = Path(__file__).resolve().parents[1]
WORKSPACE = PACKAGE.parent
ASSETS = PACKAGE / "product-assets"
LEGACY_STANDARD = ASSETS if (ASSETS / "rig.json").is_file() else WORKSPACE / "base_joint/unified_biped_v2"
MODELS = ASSETS if (ASSETS / "joint-ranker-quality-v2.npz").is_file() else WORKSPACE / "retarget_anims"
REFERENCE = {unit: STANDARDS / filename for unit,filename in STANDARD_FILES.items()}
SCHEMA_VERSION = "motion-bridge.workbench@1"


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def publish_directory(stage, destination):
    # Windows indexers can briefly hold a generated FBX or directory open.
    for attempt in range(5):
        try:
            stage.replace(destination)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.12*(attempt+1))


def topology(skeleton):
    return {"names": skeleton.names, "parents": [skeleton.index.get(j.parent, -1) for j in skeleton.joints]}


def fingerprint(skeleton):
    return sha256(json.dumps(skeleton.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def head_mapping_error(skeleton,slots):
    if slots.get("Head") in skeleton.index and any(facial_role(n) for n in skeleton.chain(slots["Head"])):
        return f'面部骨点不能映射为头骨 Head：{slots["Head"]}'
    for role in ("Eye_L","Eye_R","Jaw"):
        if slots.get("Head") and slots.get(role) in skeleton.index and slots["Head"] not in skeleton.chain(slots[role])[:-1]:
            return f'面部骨点不在头骨分支下：{slots[role]}'
    if "HeadEnd" in slots and slots["HeadEnd"] != cranial_landmarks(skeleton,slots,confirmed_crown=slots["HeadEnd"])["crown"]:
        return f'头顶映射缺少中轴末端证据：{slots["HeadEnd"]}。请重新确认 HeadEnd 或将它留空。'


def validate_mapping(skeleton, mapping):
    if not isinstance(mapping, dict) or any(n not in skeleton.index for n in mapping):
        raise ValueError("映射引用了所选骨架之外的节点")
    from fbxpipe.solver import SLOTS
    if any(s not in SLOTS for s in mapping.values()) or len(set(mapping.values())) != len(mapping):
        raise ValueError("映射包含未知槽位或重复槽位")
    slots = {s:n for n,s in mapping.items()}
    if "Hips" not in slots:
        raise ValueError("请先确认骨盆 Hips")
    issue = head_mapping_error(skeleton,slots)
    if issue:
        raise ValueError(issue)
    carrier = skeleton.by_name[slots["Hips"]].parent
    for label, chain in CHAINS.items():
        known = [slots[s] for s in chain if s in slots]
        if any(a not in skeleton.chain(b)[:-1] for a,b in zip(known, known[1:])):
            raise ValueError(f"映射的关节链顺序无效：{label}")
        if known and slots["Hips"] not in skeleton.chain(known[0]):
            if not label.startswith("leg") or carrier not in skeleton.chain(known[0]):
                raise ValueError(f"映射的关节链与骨盆挂接冲突：{label}")
    if "motion_root" in slots and slots["motion_root"] not in skeleton.chain(slots["Hips"])[:-1]:
        raise ValueError("运动根必须是实际骨盆的祖先")
    return slots


def unit_rotation(values):
    if not isinstance(values, (list, tuple)) or len(values) != 4 or any(
            type(value) not in (float, int) or not np.isfinite(value) for value in values):
        raise ValueError("旋转必须是有限的 xyzw 单位四元数")
    norm = np.linalg.norm(values)
    if not np.isclose(norm, 1., atol=1.e-5, rtol=0.):
        raise ValueError("旋转必须是有限的 xyzw 单位四元数")
    return (np.asarray(values, dtype=float)/norm).tolist()


def reference_rotations(skeleton, values):
    if not isinstance(values, dict) or any(node not in skeleton.index for node in values):
        raise ValueError("参考姿势旋转引用了所选骨架之外的节点")
    return {node:unit_rotation(q) for node,q in values.items()}


def calibrated_reference(skeleton, rotations):
    if not rotations:
        return skeleton
    joints = [replace(j, rest_q=q_mul(j.rest_q,rotations[j.name])) if j.name in rotations else j
              for j in skeleton.joints]
    return Skeleton(joints,skeleton.template_id,skeleton.world)


def source_path(data):
    path = Path(data["source"]).expanduser().resolve(strict=True)
    if path.suffix.lower() not in {".fbx",".bvh",".glb",".gltf"} or not path.is_file():
        raise ValueError("请选择 FBX、GLB/glTF 或 BVH 动作文件")
    return path


def external_clips(path, data, take=None):
    if path.suffix.lower() == ".bvh":
        if "unit_m" not in data:
            raise ValueError("请指定 BVH 每单位对应的米数及其上轴")
        clip = read_bvh(path,float(data["unit_m"]),bool(data.get("z_up",False)))
        if take is None or take == clip.name:
            yield clip
    else:
        from fbxpipe.gltf import read_gltf
        yield from read_gltf(path,take=take,skeleton=data.get("root"),fps=int(data.get("fps",30)))


def get_reference(version=None):
    folder = standards.package(version)
    spec = read_json(folder / "rig.json")
    rig = v2_target(spec)
    rig.standard_dir = folder
    rig.standard_spec = spec
    return spec, rig


def read_reviewed_profile(directory, skeleton, target):
    if directory is None or not directory.is_dir():
        return None
    candidates = [stored for file in directory.glob("*.json") if (stored := read_json(file)).get("confirmed")
                  and (stored["fingerprint"]==fingerprint(skeleton) or stored.get("tpose_calibration",{}).get("native_local_xyzw"))
                  and tpose.reusable(stored.get("tpose_calibration"),skeleton,stored["mapping"],target)]
    if candidates and all(p["mapping"] == candidates[0]["mapping"] for p in candidates):
        return max(candidates,key=lambda p:p.get("tpose_saved_at",0))


def select_fbx_branch(skeleton, requested):
    roots = [j.name for j in skeleton.joints if j.parent is None]
    if not roots:
        raise ValueError("此 FBX 没有可用的骨架")
    if requested and requested not in roots:
        raise ValueError("所选节点不是源骨架的根")
    branches = {name:[] for name in roots}
    for joint in skeleton.joints:
        branches[skeleton.chain(joint.name)[0]].append(joint)
    candidates = [{"name":name,"joints":len(joints)} for name,joints in branches.items()]
    root,method = requested,"manual"
    if not root and len(roots)==1:
        root,method = roots[0],"single_branch"
    if not root:
        # FBX exports can label mesh wrappers as skeleton nodes. Keep the
        # choice explicit when two branches could both contain substantial rigs.
        substantial = [n for n,joints in branches.items() if len(joints)>5]
        if len(substantial)==1:
            name = substantial[0]
            candidate = Skeleton(branches[name],skeleton.template_id,skeleton.world)
            mapping,_ = resolve(candidate,allow_partial=True)
            if BODY <= set(mapping.values()):
                root,method = name,"unique_humanoid_branch"
    branch = Skeleton(branches[root],skeleton.template_id,skeleton.world) if root else None
    return branch,root,{"roots":roots,"root_candidates":candidates,"root_selection":method if root else "requires_choice"}


def inspect(data, output, progress):
    path = source_path(data)
    progress(.12, "读取源骨架和时间轴")
    root = data.get("root")
    options = {k:data[k] for k in ("unit_m","z_up","fps") if k in data}
    semantics = {}
    branch_info = {}
    if path.suffix.lower() == ".fbx":
        with FbxFile(path, motion_only=True) as file:
            skeleton = file.canonical_rest_skeleton()
            takes = [] if standards.static_ik_reference(file) else [
                {"name":st.GetName(),"ticks":list(file.take_ticks(st))} for st in file.stacks]
            takes = [t for t in takes if t["ticks"][1]>t["ticks"][0]]
            if len(set(t["name"] for t in takes)) != len(takes):
                raise ValueError("存在同名动画 take")
            skeleton,root,branch_info = select_fbx_branch(skeleton,root)
            roots = branch_info["roots"]
            if not root:
                return {"source":str(path),**branch_info,"takes":takes,"requires_root":True}
    else:
        roots,takes = [],[]
        skeleton = None
        if path.suffix.lower() in {".gltf",".glb"} and root is None:
            from pygltflib import GLTF2
            skins = GLTF2().load(str(path)).skins or []
            if len({frozenset(skin.joints) for skin in skins}) > 1:
                return {"source":str(path),"roots":[str(i) for i in range(len(skins))],
                        "takes":[],"requires_root":True}
        for clip in external_clips(path,data):
            if len(clip.time) < 2:
                continue
            skeleton,semantics = clip.skeleton,clip.semantics
            takes.append({"name":clip.name,"time":[float(clip.time[0]),float(clip.time[-1])]})
        if skeleton is None:
            raise ValueError("源文件没有有效动画 take")
    if not np.isfinite(skeleton.fk()[1]).all():
        raise ValueError("参考姿态含非有限节点，请修复源文件或选择可用骨架")
    progress(.48, "比较拓扑与关节候选")
    model = MODELS / "joint-ranker-quality-v2.npz"
    if model.is_file():
        with np.load(model, allow_pickle=False) as weights:
            if str(weights["schema"]) != SCHEMA or tuple(weights["roles"]) != ROLES:
                raise ValueError("骨架模型格式不兼容")
            mapping = profile_match(skeleton, weights)
            if mapping is None:
                mapping, trace = infer(skeleton, weights["all_families"], allow_partial=True)
            else:
                trace = {"mapping_method":"reviewed_anonymous_topology"}
    else:
        mapping, trace = resolve(skeleton, allow_partial=True)
    version = data.get("standard_version")
    if version is None:
        db = standards.database()
        try:
            version = standards.active(db)
        finally:
            db.close()
    _,target = get_reference(version)
    if semantics:
        vrm = {"hips":"Hips","spine":"Spine1","chest":"Spine2","upperChest":"Spine3",
               "neck":"Neck","head":"Head"}
        for prefix,side in (("left","L"),("right","R")):
            for tag,slot in (("Shoulder","Clavicle"),("UpperArm","UpperArm"),("LowerArm","LowerArm"),
                             ("Hand","Hand"),("UpperLeg","Thigh"),("LowerLeg","Calf"),("Foot","Foot"),("Toes","Ball")):
                vrm[prefix+tag] = f"{slot}_{side}"
        explicit = {node:vrm[name] for name,node in semantics.items() if name in vrm}
        mapping = {**{n:s for n,s in mapping.items() if s not in explicit.values()},**explicit}
        trace["explicit_vrm_slots"] = list(explicit.values())
    profile = {"schema":SCHEMA_VERSION,"fingerprint":fingerprint(skeleton),"mapping":mapping,"reference_rotations":{},
               "source":str(path),"root":root,"read_options":options,"confirmed":False,"standard_version":version}
    cache = Path(data["profile_cache"]) if "profile_cache" in data else None
    known = cache/profile["fingerprint"]/"latest.json" if cache else None
    manual = Path(data["saved_profile"]) if data.get("saved_profile") else known
    stored = None
    origin = "motion"
    if manual is not None and manual.is_file():
        candidate = read_json(manual)
        if candidate.get("confirmed") and candidate.get("fingerprint") == profile["fingerprint"]:
            stored = candidate
            origin = "confirmed_exact"
    if stored is None and cache:
        stored = read_reviewed_profile(cache/"tpose"/tpose.layout_id(skeleton),skeleton,target)
        if stored:
            origin = "confirmed_compatible"
    if stored and (issue := head_mapping_error(skeleton,{s:n for n,s in stored["mapping"].items()})):
        trace["cached_mapping_requires_review"] = issue
        stored = None
        origin = "motion"
    if stored:
        validate_mapping(skeleton,stored["mapping"])
        reuse = (stored.get("standard_version","builtin")==version and
                 tpose.reusable(stored.get("tpose_calibration"),skeleton,stored["mapping"],target))
        rotations = reference_rotations(skeleton,stored.get("reference_rotations",{})) if reuse else {}
        profile.update(mapping=stored["mapping"],reference_rotations=rotations,confirmed=reuse)
        trace["mapping_method"] = "confirmed_profile"
    elif cache:
        folder = cache/"tpose"/tpose.layout_id(skeleton)
        prior = [read_json(p) for p in folder.glob("*.json")]
        if (prior and all(p.get("confirmed") and p["mapping"]==prior[0]["mapping"] for p in prior)
                and not head_mapping_error(skeleton,{s:n for n,s in prior[0]["mapping"].items()})):
            validate_mapping(skeleton,prior[0]["mapping"])
            profile["mapping"]=prior[0]["mapping"]
            trace["mapping_method"]="confirmed_topology_recalibrate_reference"
    if "suggest_mapping" in data:
        validate_mapping(skeleton,data["suggest_mapping"])
        rotations = reference_rotations(skeleton,data.get("reference_rotations",profile["reference_rotations"]))
        profile.update(mapping=data["suggest_mapping"],reference_rotations=rotations,confirmed=False)
    if "confirm_mapping" in data:
        validate_mapping(skeleton,data["confirm_mapping"])
        rotations = reference_rotations(skeleton,data.get("reference_rotations",profile["reference_rotations"]))
        profile.update(mapping=data["confirm_mapping"],reference_rotations=rotations,confirmed=True)
        trace["mapping_method"] = "manual_confirmation"
    basis = np.eye(3)
    posed = skeleton
    comparison = None
    if "Hips" in profile["mapping"].values():
        progress(.67,"校准源 T-pose 与掌足坐标系")
        native = Rig(skeleton,profile["mapping"],single_toe_heading=True)
        basis = target.basis @ native.basis.T
        record = stored.get("tpose_calibration") if stored else None
        take = data.get("take") or (takes[0]["name"] if takes else "reference")
        if takes and take not in {t["name"] for t in takes}:
            raise ValueError("T-pose 校准所选 take 不存在")
        if data.get("recalibrate") or not tpose.reusable(record,skeleton,profile["mapping"],target):
            if takes:
                source_clips = read_fbx(path,take,skeleton_root=root) if path.suffix.lower() == ".fbx" else external_clips(path,data,take)
                with closing(source_clips) as clips:
                    motion = next(clips,None)
            else:
                from fbxpipe.readers import SourceClip
                from fbxpipe.solver import quaternions
                rest, pos = skeleton.fk()
                motion = SourceClip("reference",skeleton,np.array([0.]),pos[None],quaternions(rest[None,...,:3,:3]),1)
            if motion is None or fingerprint(motion.skeleton) != profile["fingerprint"]:
                raise ValueError("T-pose 校准 take 与映射骨架不一致")
            static = (len(motion.time)==1 or
                      (np.max(np.abs(motion.positions-motion.positions[:1]))<1e-7 and
                       np.min(np.abs((motion.rotations*motion.rotations[:1]).sum(axis=-1)))>1.-1e-10))
            observed = replace(motion,time=motion.time[:1],positions=motion.positions[:1],rotations=motion.rotations[:1]) if static else motion
            record = tpose.calibrate(native,target,observed,path,file_hash(path))
            record["reference_evidence"]="static_reference" if static else "motion"
            origin = ("recomputed" if data.get("recalibrate") else "motion") if takes else "static_reference"
            if static:
                origin = "static_reference"
        auto = tpose.reference(native,record)
        posed = auto.skeleton
        if stored and "tpose_calibration" not in stored and "reference_rotations" not in data:
            # Existing manual deltas were relative to native rest. Preserve those absolute local poses.
            profile["reference_rotations"] = {n:q_mul(q_mul(np.r_[-posed.by_name[n].rest_q[:3],posed.by_name[n].rest_q[3]],
                  skeleton.by_name[n].rest_q),q).tolist() for n,q in profile["reference_rotations"].items()}
        profile["tpose_calibration"] = record
        final = Rig(calibrated_reference(posed,profile["reference_rotations"]),profile["mapping"],
                    single_toe_heading=True,terminal_reference=record["terminals"])
        comparison = {**tpose.compare(native,final,target),"method":origin,
                      "take":record["take"],"sample_count":record["sample_count"],
                      "source":record["source"],"terminals":record["terminals"]}
        write_json(output/"tpose.json",comparison)
    slots={s:n for n,s in profile["mapping"].items()}
    profile["cranial_landmarks"] = cranial_landmarks(skeleton,slots,confirmed_crown=slots.get("HeadEnd"))
    trace["cranial_landmarks"] = profile["cranial_landmarks"]
    write_json(output / "profile.json", profile)

    def view(pose):
        world,positions = pose.fk()
        return {**topology(pose),"positions":(positions @ basis.T).tolist(),
                "axes":(basis @ world[:,:3,:3]).tolist()}

    return {"source":str(path),"roots":roots,**branch_info,"root":root,"takes":takes,"profile":profile,"diagnostics":trace,
            "source_skeleton":view(posed),"native_skeleton":view(skeleton),"tpose":comparison,
            "canonical_skeleton":{**topology(target.skeleton),"positions":target.rest.tolist(),
                                  "axes":target.bind[:,:3,:3].tolist()},"canonical_mapping":target.slots,
            "slots":[s for s in target.slots if s not in {"Heel_L","Heel_R"}]}


def export_pose(output, rig, world, clock, take, time_mode, fps, held, windows=None, edit_tracks=None, units=None,
                review_warnings=None):
    from fbxpipe.core import fbx
    from rig_v2 import contact_bake, ground_bake
    sdk = fbx()
    checks = {}
    ticks = [int(t) for t in clock]
    spec = rig.standard_spec
    bake = contact_bake.interpolate(rig,world,ticks,windows,spec) if windows is not None else None
    margin=None
    for key,name in standards.reference_files(rig.standard_dir).items():
        if units is not None and key not in units:
            continue
        reference = rig.standard_dir/name
        if edit_tracks:
            base,affected,first,last=edit_tracks
            reference=base/f"motion.{key}.fbx"
        with FbxFile(reference) as target:
            nodes = authored_nodes(target,spec,rig,for_bake=not edit_tracks,baked_take=take if edit_tracks else None)
            for node in target.nodes:
                if node.GetName().startswith(("mark_","plane_","guide_","authored_")):
                    node.Visibility.Set(0.)
                    node.Show.Set(False)
            set_time_mode(target.scene,sdk.FbxTime.EMode(time_mode),fps)
            native = world.copy()
            native[...,:3,3] /= target.meters_per_unit
            tracks = {node.GetName():(node,native[:,rig.skeleton.index[name]]) for name,node in nodes.items()}
            driven = {nodes[n].GetName() for n in nodes if n not in held and n!="motion_root"}
            if edit_tracks:
                from fbxpipe.writer_full import write_pose_tracks
                stack=target.take(take)
                target.set_stack(stack)
                revised={nodes[n].GetName():(nodes[n],native[first:last,rig.skeleton.index[n]]) for n in affected}
                write_pose_tracks(target.scene,stack.GetMember(0),ticks[first:last],revised,
                                  translation_nodes=set(),replace_interval=True)
            else:
                stack = add_pose_take(target.scene,take,ticks,{n:x for n,x in tracks.items() if n in driven},
                              translation_nodes={nodes["pelvis"].GetName()})
                contact_bake.write_native(target.scene,stack,bake,rig,nodes,driven,target.meters_per_unit)
                if bake is not None and spec.get("proxy_meshes"):
                    try:
                        margin=ground_bake.apply(target,stack,nodes["pelvis"],ticks,
                            mesh_names=["geo_"+n for n in spec["proxy_meshes"]],envelope=margin)
                    except ValueError as exc:
                        if review_warnings is None or not str(exc).startswith("Residual floor collision needs IK review"):
                            raise
                        review_warnings.append(str(exc))
            # Check authored locator joints as endpoints even when only their
            # parents have animation curves. Both units must reproduce them.
            for slot in ("Heel_L","Toe_L","Heel_R","Toe_R","HeadEnd"):
                name = rig.slots.get(slot)
                actual = "mark_"+name if name in spec["markers"] else None
                if actual in target.bone_by_name:
                    tracks[actual] = (target.bone_by_name[actual].node,native[:,rig.skeleton.index[name]])
            checks[key] = export_scene(target.manager,target.ios,target.scene,output / f"motion.{key}.fbx",[(take,ticks,tracks)])
            if margin is not None:
                checks[key][0]["interpolation_clearance_m"]=margin.tolist()
    return checks


def support_events(quality, rig):
    return [{"id":f"{w['foot']}-{i}", "foot":w["foot"],"start":w["start"],"stop":w["end"]+1,
             "slot":rig.mapping[w["joint"]],"evidence":w.get("source","solver")}
            for i,w in enumerate(quality["pose"]["contact_windows"])]


def revision_contacts(base, meta, rig):
    if "support_events" in meta:
        return meta["support_events"]
    path = base/"quality.json"
    if path.exists():
        report = read_json(path)
        if "fit" in report:
            return support_events(report["fit"],rig)
    # Old edit revisions may only retain a link to their original solve.
    parent = meta.get("parent","")
    if len(parent)==32 and all(c in "0123456789abcdef" for c in parent):
        ancestor = base.parents[1]/parent/"result"
        if ancestor!=base and (ancestor/"preview.json").exists():
            return revision_contacts(ancestor,read_json(ancestor/"preview.json"),rig)
    return None


def edit_contacts(events,patch):
    side = patch.get("release_support")
    if not side:
        return events
    if side not in ("L","R"):
        raise ValueError("请选择解除接触的脚")
    result = []
    for e in events:
        a,b = max(e["start"],patch["first"]),min(e["stop"],patch["last"])
        if e["foot"]!=side or a>=b:
            result.append(e)
            continue
        for first,stop,disabled in ((e["start"],a,False),(a,b,True),(b,e["stop"],False)):
            if first<stop:
                result.append({**e,"start":first,"stop":stop,"disabled":e.get("disabled",False) or disabled})
    return result


def save_preview(output, metadata, source, world, clock, rig, target=None):
    # Uncompressed little-endian float blocks are read straight into Three.js buffers.
    views = {"source":source, "v2":world[..., :3,3]}
    if target is not None:
        views["target"] = target[...,:3,3]
        np.ascontiguousarray(target[...,:3,:3],dtype="<f4").tofile(output/"target-axes.f32")
    for key,points in views.items():
        np.ascontiguousarray(points,dtype="<f4").tofile(output / f"{key}.f32")
    np.ascontiguousarray(clock,dtype="<f8").tofile(output / "times.f64")
    np.ascontiguousarray(world[...,:3,:3],dtype="<f4").tofile(output/"v2-axes.f32")
    shapes = {"source":metadata["source_topology"],"v2":topology(rig.skeleton)}
    if target is not None:
        shapes["target"] = metadata["target_topology"]
    result = {**metadata,"views":shapes,"frames":len(world),"canonical_slots":rig.slots,
              "v2_reference_local_xyzw":[j.rest_q.tolist() for j in rig.skeleton.joints],
              "axes":["v2",*(["target"] if target is not None else [])]}
    write_json(output / "preview.json",result)
    return result


def solve(data, output, progress, *, export_units=("m","cm"), export_review_candidate=False):
    path = source_path(data)
    version = data["profile"].get("standard_version","builtin")
    spec,target = get_reference(version)
    take = data["take"]
    profile = data["profile"]
    progress(.08, "采样源 take")
    fbx_input = path.suffix.lower() == ".fbx"
    source_clips = read_fbx(path,take,skeleton_root=profile.get("root")) if fbx_input else external_clips(
        path,{**profile.get("read_options",{}),"root":profile.get("root")},take)
    with closing(source_clips) as clips:
        clip = next(clips,None)
    if clip is None or len(clip.time) < 2:
        raise ValueError("源 take 不存在或少于两帧")
    if not profile.get("confirmed") or profile.get("fingerprint") != fingerprint(clip.skeleton):
        raise ValueError("请确认与源骨架指纹匹配的映射")
    mapping = profile["mapping"]
    slots=validate_mapping(clip.skeleton,mapping)
    if not (np.isfinite(clip.positions).all() and np.isfinite(clip.rotations).all()):
        raise ValueError("源 take 含非有限的关节变换")
    rotations = reference_rotations(clip.skeleton,profile.get("reference_rotations",{}))
    profile = {**profile,"reference_rotations":rotations,
               "cranial_landmarks":cranial_landmarks(clip.skeleton,slots,confirmed_crown=slots.get("HeadEnd"))}
    record = profile.get("tpose_calibration")
    native = Rig(clip.skeleton,mapping,single_toe_heading=True)
    if record and not tpose.reusable(record,clip.skeleton,mapping,target):
        raise ValueError("T-pose 记录与当前骨架、映射或 V2 标准版本不一致，请重新校准")
    neutral = tpose.reference(native,record)
    source = Rig(calibrated_reference(neutral.skeleton,rotations),mapping,single_toe_heading=True,
                 terminal_reference=neutral.terminal_reference)
    if record:
        write_json(output/"tpose.json",{**tpose.compare(native,source,target),"recipe":tpose.RECIPE,
                   "source":record["source"],"take":record["take"],"terminals":record["terminals"]})
    policy_file = MODELS / "orientation-policy-quality-v2.npz"
    ranker_file = MODELS / "joint-ranker-quality-v2.npz"
    models = {p.name:file_hash(p) for p in (policy_file,ranker_file) if p.is_file()}
    options = {"orientation_policy":{**load_policy(policy_file),"compatible_support":True}} if policy_file.is_file() else {}
    progress(.27, "提取运动证据并求解 V2")
    spine_ancestors = source.skeleton.chain(source.slots["Neck"]) if "Neck" in source.ids else []
    world,quality = process_take(output/"take.umf",spec,target,source,clip,
        manual_spine_reference=bool(set(rotations).intersection(spine_ancestors)),**options)
    if fbx_input:
        with FbxFile(path,motion_only=True) as file:
            ticks = file.sample_ticks(file.take(take))
            mode = file.time_mode().value
        if not np.array_equal(clip.time,np.asarray(ticks)/ticks_per_second()):
            raise ValueError("源 take 的 SDK 时钟已变化")
    else:
        ticks = np.rint(clip.time*ticks_per_second()).astype(np.int64)
        mode = fbx().FbxTime.EMode.eCustom.value
    progress(.66, "导出并回读目标 FBX")
    if not export_units or any(u not in ("m", "cm") for u in export_units):
        raise ValueError("请选择有效的 FBX 导出单位")
    warnings = [] if export_review_candidate else None
    checked = export_pose(output,target,world,ticks,take,mode,float(clip.fps),set(quality["fk_intent"]["held"]),
                          quality["pose"]["contact_windows"],units=export_units,review_warnings=warnings)
    if warnings:
        quality["review_flags"].extend(warnings)
    src = clip.positions @ (source.basis @ target.basis.T) * quality["root_scale_by_leg"]
    h = source.ids["Hips"]
    src[..., [0,2]] += target.rest[target.ids["Hips"],[0,2]]-src[0,h,[0,2]]
    if quality["fk_intent"]["source_proxy_floor_target_units_m"] is not None:
        src[...,1] -= quality["fk_intent"]["source_proxy_floor_target_units_m"]
    with np.load(output/"take.umf"/"v2.npz",allow_pickle=False) as recorded_pose:
        validity = np.zeros(world.shape[:2],dtype=bool)
        for j,n in enumerate(recorded_pose["names"].tolist()):
            validity[:,target.skeleton.index[n]]=recorded_pose["support"][:,j]
    for n in spec["markers"]:
        if n in target.skeleton.index:
            validity[:,target.skeleton.index[n]]=validity[:,target.skeleton.index[spec["markers"][n]["parent"]]]
    np.savez_compressed(output/"pose.npz",source=src,world=world,ticks=ticks,clock=clip.time,valid=validity)
    if data.get("clean_kneeling_source") and fbx_input:
        from rig_v2.source_contact import export_kneeling_source
        cleaned=export_kneeling_source(path,output/"cleaned-source.fbx",output/"take.umf",mapping,target,
                                       source.basis,src,quality)
        write_json(output/"cleaned-source-readback.json",cleaned)
    write_json(output/"source-rig.json",{**source.record(),"cranial_landmarks":profile["cranial_landmarks"]})
    write_json(output/"profile.json",profile)
    write_json(output/"quality.json",{"fit":quality,"fbx_readback":checked,
               "root_lock_contacts":quality["root_lock_contacts"]})
    write_json(output/"take.umf"/"manifest.json",{"schema":"motion-bridge.motion-package@1",
        "source":str(path),"source_sha256":file_hash(path),"take":take,"fps":str(clip.fps),
        "clock":"native.npz:time","evidence":"solver.npz","normalized_pose":"../pose.npz",
        "v2_pose":"v2.npz","locomotion_policy":LOCOMOTION_POLICY,"solver_recipe":FK_INTENT_RECIPE,"profile":"../profile.json",
        **({"tpose_calibration":"../tpose.json","mapping_reference_recipe":tpose.RECIPE} if record else {}),
        "standard_version":version,"reference_rig_sha256":file_hash(target.standard_dir/"rig.json"),
        "models":models,"rotation":"xyzw","units":"meters"})
    progress(.95, "保存工作台预览")
    return save_preview(output,{"schema":SCHEMA_VERSION,"source":str(path),"source_sha256":file_hash(path),
        "source_topology":topology(source.skeleton),"take":take,"fps":str(clip.fps),"time_mode":mode,
        "held":quality["fk_intent"]["held"],"source_start_s":float(clip.time[0]),"locomotion_policy":LOCOMOTION_POLICY,
        "standard_version":version,"support_events":support_events(quality,target),
        "protected":"motion_root","references":{k:file_hash(target.standard_dir/v) for k,v in standards.reference_files(target.standard_dir).items()},
        "models":models},
        src,world,clip.time,target)


def edit_pose(rig, world, patch):
    first,last = patch["first"],patch["last"]
    if type(first) is not int or type(last) is not int or not 0 <= first < last <= len(world):
        raise ValueError("编辑应使用有效的零基半开帧段 [start,end)")
    out = world.copy()
    original = world[first:last]
    local,offsets = rig.localize(original[...,:3,:3],original[...,:3,3])
    weights = np.ones(last-first)
    fade = min(int(patch.get("fade",0)),len(weights)//2)
    if fade < 0:
        raise ValueError("过渡帧数不能为负")
    if fade:
        ramp = np.arange(1,fade+1)/(fade+1)
        ramp = ramp*ramp*(3.-2.*ramp)
        weights[:fade],weights[-fade:] = ramp,ramp[::-1]
    mode = patch["mode"]
    if mode == "fk":
        node = rig.skeleton.index[patch["joint"]]
        if node == rig.root or patch["joint"] not in rig.slots.values():
            raise ValueError("请选择可驱动的非根语义关节")
        space = patch["space"]
        if space not in ("local","parent","world"):
            raise ValueError("旋转轴、角度或空间无效")
        if "rotation_xyzw" in patch:
            rotation = unit_rotation(patch["rotation_xyzw"])
            delta = np.stack([q_to_matrix(q_slerp(IDENTITY_Q,rotation,w)) for w in weights])
        else:
            axis, degrees = patch["axis"],float(patch["degrees"])
            if axis not in ("X","Y","Z") or not np.isfinite(degrees):
                raise ValueError("旋转轴、角度或空间无效")
            if degrees == 0.:
                return out
            delta = np.stack([q_to_matrix(q_axis_angle(axis,np.radians(degrees*w))) for w in weights])
        if space == "local":
            local[:,node] = local[:,node] @ delta
        else:
            if space == "world":
                parent = original[:,rig.parents[node],:3,:3]
                delta = parent.transpose(0,2,1) @ delta @ parent
            local[:,node] = delta @ local[:,node]
    elif mode == "ik":
        a,b,c = [rig.ids[x] for x in CHAINS[patch["chain"]]]
        translation = np.asarray(patch["offset_m"],float)
        pole_delta = np.asarray(patch["pole_m"],float)
        if translation.shape != (3,) or pole_delta.shape != (3,) or not np.isfinite([translation,pole_delta]).all():
            raise ValueError("末端与极向量偏移应为有限的三个米制分量")
        if not np.any(translation) and not np.any(pole_delta):
            return out
        start,middle,end = original[:,[a,b,c],:3,3].transpose(1,0,2)
        lengths = [np.linalg.norm(rig.rest[b]-rig.rest[a]),np.linalg.norm(rig.rest[c]-rig.rest[b])]
        edge = end+weights[:,None]*translation-start
        span = np.linalg.norm(edge,axis=1)
        goal = start+edge*np.minimum(1.,extension_limit(rig,patch["chain"],lengths)/np.maximum(span,1.e-12))[:,None]
        chord = unit(goal-start)
        pole = perpendicular(middle-start+weights[:,None]*pole_delta,chord)
        neutral = perpendicular(original[:,a,:3,:3] @ rig.calibration[CHAINS[patch["chain"]][0]][:,1],chord)
        pole = unit(np.where(np.linalg.norm(pole,axis=1,keepdims=True)>1.e-8,pole,neutral))
        elbow,wrist = two_bone_ik(start,goal,lengths,pole)
        for node,child,point in ((a,b,elbow),(b,c,wrist)):
            posed = rig.fk(local,offsets)
            center = posed[:,node,:3,3]
            rotations = np.stack([swing(u,v) @ q for u,v,q in zip(posed[:,child,:3,3]-center,point-center,posed[:,node,:3,:3])])
            local[:,node] = posed[:,rig.parents[node],:3,:3].transpose(0,2,1) @ rotations
    else:
        raise ValueError("请选择 FK 或 IK")
    out[first:last] = rig.fk(local,offsets)
    return out


def edit(data, output, progress):
    base = Path(data["base"])
    meta = read_json(base/"preview.json")
    _,target = get_reference(meta.get("standard_version","builtin"))
    if meta["references"] != {key:file_hash(target.standard_dir/value) for key,value in standards.reference_files(target.standard_dir).items()}:
        raise ValueError("V2 参考资产已改变，请重新求解")
    patch = data["patch"]
    affected = [patch["joint"]] if patch["mode"]=="fk" else [target.slots[s] for s in CHAINS[patch["chain"]][:2]]
    if set(affected).intersection(meta["held"]):
        raise ValueError("编辑涉及参考姿态保留的关节，请先完成对应肢体映射")
    progress(.25, "在指定帧段求解姿势修正")
    with np.load(base/"pose.npz",allow_pickle=False) as packet:
        original = packet["world"]
        world = edit_pose(target,original,patch)
        src,ticks,clock = [packet[k] for k in ("source","ticks","clock")]
        evidence = {"valid":packet["valid"]} if "valid" in packet else {}
    first,last = patch["first"],patch["last"]
    old_local,old_offsets = target.localize(original[...,:3,:3],original[...,:3,3])
    new_local,new_offsets = target.localize(world[...,:3,:3],world[...,:3,3])
    selected = [target.skeleton.index[n] for n in affected]
    unselected = [i for i in range(len(target.parents)) if i not in selected]
    interval_error = float(max(np.max(np.abs(world[:first]-original[:first]),initial=0.),
                               np.max(np.abs(world[last:]-original[last:]),initial=0.)))
    channel_error = float(np.max(np.abs(new_local[:,unselected]-old_local[:,unselected])))
    offset_error = float(np.max(np.abs(new_offsets-old_offsets)))
    if max(interval_error,channel_error,offset_error)>1e-8:
        raise RuntimeError("局部编辑改变了受保护的通道或骨架挂接")
    progress(.58, "生成并校验修正版 FBX")
    from fractions import Fraction
    baked_base=all((base/f"motion.{key}.fbx").is_file() for key in standards.reference_files(target.standard_dir))
    changed=affected if not np.array_equal(world,original) else []
    edit_tracks=(base,changed,first,last) if baked_base else None
    checked = export_pose(output,target,world,ticks,meta["take"],meta["time_mode"],float(Fraction(meta["fps"])),
                          set(meta["held"]),edit_tracks=edit_tracks)
    np.savez_compressed(output/"pose.npz",source=src,world=world,ticks=ticks,clock=clock,**evidence)
    write_json(output/"patch.json",{"base":base.parent.name,**patch})
    write_json(output/"quality.json",{"fbx_readback":checked,"patch":patch,"preservation":{
        "outside_range_world_max":interval_error,"outside_mask_local_rotation_max":channel_error,
        "local_offset_max_m":offset_error}})
    shutil.copyfile(base/"profile.json",output/"profile.json")
    events = revision_contacts(base,meta,target)
    if events is not None:
        meta["support_events"] = edit_contacts(events,patch)
    return save_preview(output,{**meta,"parent":base.parent.name},src,world,clock,target)


from .target import target as target_job, fbx_target
from .evaluation import evaluate
from .native_repair import repair_job

OPERATIONS = {"inspect":inspect,"profile":inspect,"solve":solve,"edit":edit,"target":target_job,"evaluate":evaluate,
              "standard":standards.standard_job,"target_fbx":fbx_target,"native_repair":repair_job}
