"""Transfer a sampled FBX to V2 and preserve reusable observations for target rigs."""
from __future__ import annotations

import json
from contextlib import ExitStack, closing
from fractions import Fraction
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from fbxpipe.core import FbxFile, build_skeleton_from_global, fbx, ticks_per_second
from fbxpipe.library import file_hash
from fbxpipe.motion_analysis import compare, describe
from fbxpipe.pose_calibration import polish, report
from fbxpipe.readers import SourceClip, read_fbx
from fbxpipe.solver import BODY_GUIDES, CHAINS, GRAPH_HASH, Rig, derivatives, extract, matrices, quaternions, solve, verify_replay
from fbxpipe.writer_full import add_pose_take, export_scene, set_time_mode
from umf.core import Skeleton, q_from_matrix, q_to_matrix
from umf.cranial import cranial_landmarks

from .cli import make_scene, write_json
from .fk_intent import RECIPE as FK_INTENT_RECIPE, solve_v2
from .leg_intent import LegIntent
from .orientation import DEFAULT_POLICY, load_policy
from .mapping import ROLES, SCHEMA, family, infer, profile_match
from .solve import Pose
from .spec import definition, hash_definition
from .standard_asset import FILES as STANDARD_FILES, FOLDER as STANDARD_FOLDER, standard_version

PIPELINE = "motion-bridge.v2-library@13"
LOCOMOTION_POLICY = "fixed_root_pelvis_xyz@1"

def default_slots():
    mapping = dict(zip(("motion_root","pelvis","lumbar_lower","lumbar_upper","chest","neck_base","head","head_top"),
                       ("motion_root","Hips","Spine1","Spine2","Spine3","Neck","Head","HeadEnd")))
    for side in "lr":
        for name, slot in zip(("clavicle","upper_arm","forearm","wrist","thigh","shin","ankle","ball","toe_tip","heel"),
                              ("Clavicle","UpperArm","LowerArm","Hand","Thigh","Calf","Foot","Ball","Toe","Heel")):
            mapping[f"{name}_{side}"] = f"{slot}_{side.upper()}"
    return mapping


def v2_target(spec):
    mapping = spec.get("semantic_slots", default_slots())
    pose = Pose(spec)
    parents = pose.parents.copy()
    world = pose.world.copy()
    for name in (name for name in mapping if name not in world):
        world[name] = pose.frame(name)[0]
        parents[name] = spec["markers"][name]["parent"]
    skel = build_skeleton_from_global(list(world), parents, {n:m[:3,3] for n,m in world.items()},
                                      {n:q_from_matrix(m[:3,:3]) for n,m in world.items()})
    target = Rig(skel,mapping)
    target.palm_frames = {
        "Hand_"+side.upper():np.asarray(spec["markers"][f"palm_frame_{side}"]["local_axes"])
        for side in "lr" if f"palm_frame_{side}" in spec["markers"]
    }
    for side in "lr":
        slot = f"Foot_{side.upper()}"
        target.foot_frames[slot] = np.asarray(spec["markers"][f"sole_frame_{side}"]["local_axes"])
        target.foot_methods[slot] = "v2_authored_sole"
    return target


def length(rig):
    values = [np.linalg.norm(np.diff(rig.rest[[rig.ids[s] for s in slots]],axis=0),axis=1).sum()
              for tag,slots in CHAINS.items() if tag.startswith("leg") and all(s in rig.ids for s in slots)]
    return float(np.mean(values) if values else max(np.ptp(rig.rest[:,1]),1e-6))


def attachment(rig, world):
    local, offsets = rig.localize(world[..., :3,:3],world[..., :3,3])
    others = [i for i in range(len(rig.parents)) if i != rig.root]
    error = float(np.linalg.norm(offsets[:,others] - rig.offsets[others],axis=-1).max())
    if not np.isfinite(world).all() or error > 1e-8:
        raise RuntimeError(f"Invalid target pose or attachment error {error} m")
    return local, offsets, error


def lock_v2_root(rig, world):
    """Rebase the pelvis to a fixed root, preserving the solved body in world space."""
    root, pelvis = rig.root, rig.ids["Hips"]
    if [i for i, parent in enumerate(rig.parents) if parent == root] != [pelvis]:
        raise ValueError("V2 requires pelvis as the sole child of motion_root")
    if not np.allclose(rig.bind[root], np.eye(4), rtol=0, atol=1e-8) or not np.allclose(
            world[:,root,:3,:3], np.eye(3), rtol=0, atol=1e-8):
        raise ValueError("V2 motion_root must have an identity rest transform and fixed orientation")
    out = world.copy()
    # All descendants already contain the complete solved world motion. Once
    # root is identity, the unchanged world pelvis matrix is its local track.
    out[:,root] = np.eye(4)
    return out


def root_lock_contacts(rig, before, after, clock, windows):
    reports = []
    for window in windows:
        first,last = window["start"],window["end"]+1
        joint = rig.skeleton.index[window["joint"]]
        elapsed = np.diff(clock[first:last])

        def rms(world):
            points = world[first:last,joint][:,[0,2],3]
            speed = np.linalg.norm(np.diff(points,axis=0),axis=-1)/elapsed
            return float(np.sqrt(np.mean(speed**2))) if len(speed) else None

        reports.append({**window,"before_root_lock_rms_mps":rms(before),"after_root_lock_rms_mps":rms(after),
                        "window_source":"solver_requested","independent_annotation":False})
    return reports


def solve_clip(source, target, clip, controls, *, initial_root_height_offset_m=0.):
    policy = LegIntent(source,target,clip,controls)
    seed = solve(target,controls,"full_body_ik",body_only=True,limb_goal_policy=policy.goals)
    if not seed["solver"]["full_body"]["converged"]:
        raise RuntimeError("Full body initializer failed to converge")
    seed["world"][:, :, 1, 3] += initial_root_height_offset_m
    fitted_controls = {**controls,"foot_inferred_plant":policy.plants}
    world, plan = polish(source,target,clip,fitted_controls,seed["world"],support=seed["valid_mask"],leg_policy=policy)
    plan["leg_intent"], plan["leg_curves"] = policy.quality(world)
    return (world,plan), seed


def fit_contact_legs(rig, world, plan, clock, support):
    """Enforce inherited end goals after the whole-body pose and orientation pass."""
    from .fk_intent import extension_limit, refit_leg
    from fbxpipe.foot_orientation import plant_envelope
    local,offsets = rig.localize(world[...,:3,:3],world[...,:3,3])
    positions = world[...,:3,3]
    ids = plan["physics_ids"]
    floor = min((rig.rest[i,1] for i in ids),default=0.)
    requests = []
    lower = np.zeros(len(world))
    for side in "LR":
        label = "leg_"+side
        if not all(s in rig.ids for s in CHAINS[label]):
            continue
        h,k,a = [rig.ids[s] for s in CHAINS[label]]
        if rig.parents[k]!=h or rig.parents[a]!=k:
            continue
        use = support[:,[h,k,a]].all(axis=1)
        soles = [rig.ids[s+"_"+side] for s in ("Heel","Toe","Ball") if s+"_"+side in rig.ids] or [a]
        ankle = positions[:,a]
        goal = ankle.copy()
        strength = np.zeros(len(clock))
        for e in plan["windows"]:
            if e["foot"]!=side:
                continue
            first,last = e["start"],e["end"]+1
            joint = rig.ids[e["slot"]]
            col = plan["contacts"].index(joint)
            anchor = plan["contact_goals"][first,col]
            blend = plant_envelope(clock,first,last)
            blend[first:last]=1.
            mask = (blend>0)&(blend>=strength)
            offset = positions[:,joint]-ankle
            goal[mask] = ankle[mask]+blend[mask,None]*(anchor-offset[mask]-ankle[mask])
            strength[mask]=blend[mask]
        gap = positions[:,soles,1].min(axis=1)-ankle[:,1]
        goal[:,1] = np.maximum(goal[:,1],floor-gap)
        need = use & ((strength>0)|(np.linalg.norm(goal-ankle,axis=1)>1e-8))
        lengths = np.linalg.norm(np.diff(rig.rest[[h,k,a]],axis=0),axis=1)
        reach = extension_limit(rig,label,lengths)
        edge = positions[:,h]-goal
        vertical = np.sqrt(np.maximum(reach**2-np.sum(edge[:,[0,2]]**2,axis=1),0.))
        lower = np.maximum(lower,np.where(need,np.maximum(0.,edge[:,1]-vertical),0.))
        requests.append((label,(h,k,a),goal,need,use,lengths,reach))
    offsets[:,rig.root,1] -= lower
    adjusted = rig.fk(local,offsets)
    for label,chain,goal,need,use,lengths,reach in requests:
        h,_,a = chain
        need = use & (need | (lower>0))
        if not need.any():
            continue
        start = adjusted[need,h,:3,3]
        edge = goal[need]-start
        distance = np.linalg.norm(edge,axis=1)
        end = start + edge * np.minimum(1.,reach/np.maximum(distance,1e-10))[:,None]
        refit_leg(rig,adjusted,local,label,chain,lengths,need,start,end,world[need,a,:3,:3])
    return rig.fk(local,offsets)


def motion_views(source, target, clip, controls, world, support, plan):
    plants = plan["leg_curves"]["refined_inferred_stance"].copy()
    for win in plan["windows"]:
        plants[win["start"]:win["end"]+1,"LR".index(win["foot"])] = True
    subsets = []
    positions, rotations = world[..., :3,3], world[..., :3,:3]
    for rig, pos, valid, sole, orient in (
            (source,clip.positions,np.ones(clip.positions.shape[:2],bool) if clip.valid_mask is None else clip.valid_mask,
             matrices(controls["foot_orientation_xyzw"]),
             matrices(clip.rotations)),
            (target,positions,support.astype(bool),
             np.stack([target.basis.T @ rotations[:,target.ids[slot]] @ target.foot_frames[slot]
                       for slot in ("Foot_L","Foot_R")],axis=1),rotations)):
        n, count = len(clip.time), len(BODY_GUIDES)
        p = np.zeros((n,count,3))
        r = np.broadcast_to(np.eye(3),(n,count,3,3)).copy()
        seen = np.zeros((n,count),bool)
        for j, slot in enumerate(BODY_GUIDES):
            if slot in rig.ids:
                i = rig.ids[slot]
                p[:,j] = pos[:,i] @ rig.basis
                r[:,j] = rig.basis.T @ orient[:,i] @ rig.basis
                seen[:,j] = valid[:,i] if i != rig.root else True
                # Virtual points exist where the actual driver was solved.
                if rig is target and slot.startswith(("Toe_", "Heel_", "Ball_")):
                    seen[:,j] |= valid[:,rig.ids[f"Foot_{slot[-1]}"]]
                if rig is target and slot == "HeadEnd":
                    seen[:,j] |= valid[:,rig.ids["Head"]]
        sole_valid = controls["foot_orientation_valid"].astype(bool).copy()
        if rig is target:
            sole_valid &= support[:,[target.ids[s] for s in ("Foot_L","Foot_R")]]
        labels, curves = describe(p,seen,clip.time,sole,sole_valid,
                                  length(rig),rotations=r,plants=plants)
        subsets.append((labels,curves))
    (before,a),(after,b) = subsets
    summary = compare(before,after,a,b)
    # Both arrays use the same event clock. The target support mask describes the
    # applied task windows; motion.py/pose quality independently measures slip.
    for slot,(index,axes,measured,_) in plan.get("palms",{}).items():
        a[f"{slot}_palm_frame_xyzw"] = quaternions(measured)
        b[f"{slot}_palm_frame_xyzw"] = quaternions(target.basis.T @ rotations[:,index] @ axes)
        a[f"{slot}_palm_frame_valid"] = np.ones(len(world),bool) if clip.valid_mask is None else clip.valid_mask[:,source.ids[slot]]
        b[f"{slot}_palm_frame_valid"] = support[:,index]
    return summary, {**{"source_"+k:v for k,v in a.items()},**{"v2_"+k:v for k,v in b.items()}}


def chain_views(spec, target, source, clip, world, support):
    # Each point is stored once. Named chain views index these columns.
    names = list(spec["joints"]) + list(spec["markers"])
    target_pos = np.zeros((len(clip.time),len(names),3))
    source_pos = np.full_like(target_pos,np.nan)
    valid = np.zeros(source_pos.shape[:2],bool)
    slot_of = {n:s for s,n in target.slots.items()}
    v2_valid = np.zeros_like(valid)
    for j,n in enumerate(names):
        if n in spec["joints"]:
            i = target.skeleton.index[n]
            target_pos[:,j] = world[:,i,:3,3]
            v2_valid[:,j] = support[:,i]
        else:
            marker = spec["markers"][n]
            i = target.skeleton.index[marker["parent"]]
            target_pos[:,j] = world[:,i,:3,3] + world[:,i,:3,:3] @ marker["local_position_m"]
            v2_valid[:,j] = support[:,i]
        slot = slot_of.get(n)
        if slot in source.ids:
            source_pos[:,j] = clip.positions[:,source.ids[slot]]
            valid[:,j] = True if clip.valid_mask is None else clip.valid_mask[:,source.ids[slot]]
    return {"point_ids":np.asarray(names),"source_m":source_pos,"source_valid":valid,"v2_m":target_pos,
            "v2_solved_or_driver_valid":v2_valid,"timestamps_s":clip.time,
            **{"source_"+k:v for k,v in derivatives(source_pos,clip.time).items()},
            **{"v2_"+k:v for k,v in derivatives(target_pos,clip.time).items()}}


def process_take(out, spec, target, source, clip, *, orientation_policy=DEFAULT_POLICY, manual_spine_reference=False):
    controls = extract(clip,source,motion_direct=True)
    replay, _ = verify_replay(clip,source,controls)
    if not replay["verified"]:
        raise RuntimeError(f"Source replay did not meet 1 mm / 1 degree for {clip.name}")
    (world,plan), seed = solve_v2(source,target,clip,controls,orientation_policy=orientation_policy,spec=spec,
                                  manual_spine_reference=manual_spine_reference)
    local, _, fixed_error = attachment(target,world)
    held_error = float(np.max(np.abs((local-target.rest_local)[~seed["valid_mask"]]),initial=0.))
    if held_error > 1e-8:
        raise RuntimeError(f"Unmatched target rotations were changed by {held_error}")
    fit, pose_arrays = report(target,plan,world[..., :3,3],clip.time,world[..., :3,:3])
    from rig_v2.contact_fit import support_metrics
    fit["surface_support"]=support_metrics(target,spec,world,clip.time,fit["contact_windows"])
    fit["recipe"] = FK_INTENT_RECIPE
    pose_arrays["contact_nodes"] = np.asarray([target.skeleton.names[i] for i in plan["contacts"]],dtype=str)
    solved_root = world[:,target.root,:3,3]
    locked = lock_v2_root(target,world)
    contacts = root_lock_contacts(target,world,locked,clip.time,plan["windows"])
    world = locked
    pelvis = world[:,target.ids["Hips"],:3,3]
    motion, motion_arrays = motion_views(source,target,clip,controls,world,seed["valid_mask"],plan)
    out.mkdir()
    np.savez_compressed(out/"solver.npz",**controls)
    np.savez_compressed(out/"native.npz",time=clip.time,names=clip.skeleton.names,
                        positions_m=clip.positions,rotation_xyzw=clip.rotations)
    n = len(spec["joints"])
    # The target rig keeps native V2 order followed by solver-only landmarks.
    assert list(spec["joints"]) == target.skeleton.names[:n]
    np.savez_compressed(out/"v2.npz",time=clip.time,names=target.skeleton.names[:n],
                        local_rotation_xyzw=quaternions(target.rest_local[:n].transpose(0,2,1) @ local[:,:n]),
                        root_translation_m=world[:,target.root,:3,3],pelvis_translation_m=pelvis,
                        solved_root_translation_m=solved_root,world_m=world[:,:n],
                        support=seed["valid_mask"][:,:n])
    np.savez_compressed(out/"chains.npz",**chain_views(spec,target,source,clip,world,seed["valid_mask"]))
    np.savez_compressed(out/"pose.npz",**pose_arrays)
    np.savez_compressed(out/"leg-intent.npz",**plan["leg_curves"])
    np.savez_compressed(out/"fk-ik-stages.npz",**plan["stages"])
    np.savez_compressed(out/"motion.npz",**motion_arrays)
    write_json(out/"motion.json",motion)
    timing = {}
    for key in ("arm_L_flexion","arm_R_flexion","leg_L_flexion","leg_R_flexion","torso_lean","wrist_span"):
        a,b = motion_arrays["source_"+key],motion_arrays["v2_"+key]
        use = np.isfinite(a)&np.isfinite(b)
        a,b = a[use],b[use]
        timing[key] = {"samples":len(a),"mae":motion[key]["mae"],
                       "time_aligned_correlation":float(np.corrcoef(a,b)[0,1])
                       if len(a)>2 and min(np.std(a),np.std(b))>1e-6 else None}
    contact = fit["contact_after"]
    contact_mask = plan["contact_weights"]>0.
    contact_error = np.linalg.norm(world[..., :3,3][:,plan["contacts"]]-plan["contact_goals"],axis=-1)[contact_mask]
    fit["contact_anchor_error"] = {"samples":int(contact_mask.sum()),
                                    "max_m":float(contact_error.max(initial=0.)),
                                    "p95_m":float(np.percentile(contact_error,95.)) if contact_error.size else None}
    flags = []
    spine_quality = plan["fk_intent"]["spine_chain"]
    if spine_quality["valid_frames"] < len(clip.time):
        flags.append("spine_chain_observations_incomplete")
    if spine_quality.get("reach_limited_frames", 0):
        flags.append("spine_chain_lower_direction_unreachable")
    if contact["max_ground_penetration_m"] > .06:
        flags.append("nominal_ground_penetration_over_6cm")
    if (contact["plant_sliding_rms_mps"] or 0) > .20:
        flags.append("support_sliding_over_20cm_per_second")
    if fit["after_rms_m"] > .20:
        flags.append("whole_pose_fit_rms_over_20cm")
    result = {"take":clip.name,"frames":len(clip.time),"start_s":float(clip.time[0]),"end_s":float(clip.time[-1]),
              "fps":str(clip.fps),"verified":replay["verified"],
              "source_replay":{key:{k:v for k,v in row.items() if k!="constraints"}
                               for key,row in replay.items() if isinstance(row,dict)},
              "max_attachment_error_m":fixed_error,"max_unmatched_local_rotation_matrix_error":held_error,
              "pose":fit,"root_scale_by_leg":plan["fk_intent"]["length_scale"],
              "source_leg_length_m":length(source),"v2_leg_length_m":length(target),
              "foot_evidence":controls["foot_orientation_method"].tolist(),"intent_record":"motion.json",
              "locomotion":{"policy":LOCOMOTION_POLICY,"carrier":"pelvis","fixed_node":"motion_root",
                            "pelvis_displacement_m":(pelvis[-1]-pelvis[0]).tolist()},
              "root_lock_contacts":contacts,
              "timing":timing,"leg_intent":plan["leg_intent"],"fk_intent":plan["fk_intent"],"review_flags":flags}
    write_json(out/"quality.json",result)
    return world, result


def authored_nodes(reference, spec, target, *, for_bake=False, baked_take=None):
    """Check the solver graph against the authored FBX in meters."""
    unit = reference.meters_per_unit
    # Maya instantiates FBX constraints only when the file has an animation stack.
    # This carrier contains no keys. A baked animation must own the take and the joints.
    live_reference = bool(spec.get("native_ik")) and reference.stack_names()==["MB_Reference"]
    if live_reference and any(reference.scene.GetSrcObject(i).GetClassId().GetName()=="FbxAnimCurve"
                              for i in range(reference.scene.GetSrcObjectCount())):
        raise ValueError("The live IK reference contains animation keys")
    prior_bake = baked_take is not None and reference.stack_names()==[baked_take]
    if (reference.stacks and not (live_reference or prior_bake)) or not np.isfinite(unit) or unit <= 0. or not np.array_equal(
            reference.axis_to_canonical(), np.eye(3)):
        raise ValueError("Expected an unanimated Maya Y-up reference with a valid scene unit")
    rest = reference.canonical_rest_world()
    nodes = {}
    for i, name in enumerate(target.skeleton.names):
        actual = spec["joints"][name].get("fbx_name",name) if name in spec["joints"] else "mark_" + name
        position, rotation = rest[actual]
        node = reference.bone_by_name[actual].node
        if not np.allclose(position, target.rest[i], atol=1e-8, rtol=0) or not np.allclose(
                q_to_matrix(rotation), target.bind[i, :3, :3], atol=1e-8, rtol=0):
            raise ValueError(f"Reference solver rest disagrees with FBX at {actual}")
        if name in spec["joints"]:
            parent = spec["joints"][name]["parent"]
            parent_name = spec["joints"][parent].get("fbx_name",parent) if parent else None
            if reference.bone_by_name[actual].parent != parent_name:
                raise ValueError(f"Reference solver parent disagrees with FBX at {actual}")
            nodes[name] = node
    if for_bake and live_reference:
        reference.scene.SetCurrentAnimationStack(None)
        for stack in reference.stacks:
            stack.Destroy()
        for i in reversed(range(reference.scene.GetSrcObjectCount())):
            obj=reference.scene.GetSrcObject(i)
            if "Constraint" in obj.GetClassId().GetName():
                obj.Destroy()
    return nodes


def transfer(path, destination, model, *, take=None, family_holdout=False,
             reference_fbx=STANDARD_FOLDER / STANDARD_FILES["m"], orientation_model=None):
    spec = (json.loads(reference_fbx.with_name("rig.json").read_text(encoding="utf-8"))
            if reference_fbx else definition())
    target = v2_target(spec)
    policy = {**load_policy(orientation_model),"compatible_support":True} if orientation_model else DEFAULT_POLICY
    path = path.resolve()
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with FbxFile(path) as file:
        time_mode, fps = file.time_mode(), file.fps
        clock = {s.GetName():file.sample_ticks(s) for s in file.stacks if take is None or s.GetName()==take}
        if not clock or not all(len(t)>1 for t in clock.values()):
            raise ValueError("Each selected take must contain more than one frame")
    sha = file_hash(path)
    sdk = fbx()
    manager = sdk.FbxManager.Create()
    try:
        ios = sdk.FbxIOSettings.Create(manager,sdk.IOSROOT)
        manager.SetIOSettings(ios)
        with ExitStack() as resources:
            temporary = resources.enter_context(TemporaryDirectory(prefix=".v2-",dir=destination.parent))
            folder = Path(temporary)/"case"
            folder.mkdir()
            if reference_fbx:
                authored = resources.enter_context(FbxFile(reference_fbx))
                scene = authored.scene
                reference_rest = authored.canonical_rest_world()
                reference_rotate = {b.name:np.array(list(b.node.LclRotation.Get())) for b in authored.bones}
                nodes = authored_nodes(authored, spec, target, for_bake=True)
                for node in authored.nodes:
                    if node.GetName().startswith(("mark_", "plane_", "guide_", "authored_")):
                        node.Visibility.Set(0.)
                        node.Show.Set(False)
            else:
                scene,nodes = make_scene(manager,spec,hide_locators=True)
            set_time_mode(scene,time_mode,fps)
            publishes, validation = [], []
            with closing(read_fbx(path,take)) as clips:
                for index,clip in enumerate(clips):
                    if index == 0:
                        group = family(clip.skeleton)
                        with np.load(model,allow_pickle=False) as m:
                            key = f"excluded_{group}" if family_holdout and f"excluded_{group}" in m else "all_families"
                            if str(m["schema"]) != SCHEMA or tuple(m["roles"]) != ROLES:
                                raise ValueError("Invalid V2 model")
                            mapping = None if family_holdout else profile_match(clip.skeleton,m)
                            if mapping is not None:
                                group,key = "incredi_67","profile_signature_and_trained_relative_lengths"
                                trace = {"mapping_method":"reviewed_anonymous_topology",
                                         "sources":{slot:"reviewed_profile" for slot in mapping.values()}}
                            else:
                                mapping, trace = infer(clip.skeleton,m[key],allow_partial=True)
                        if trace.get("error"):
                            raise ValueError(json.dumps(trace,ensure_ascii=False))
                        source = Rig(clip.skeleton,mapping,single_toe_heading=True)
                        write_json(folder/"source-rig.json",{**source.record(),
                                   "cranial_landmarks":cranial_landmarks(clip.skeleton,source.slots)})
                        write_json(folder/"mapping.json",{"model":key,"map":mapping,**trace})
                    out = folder/f"{index:03d}.umf"
                    world, fit = process_take(out,spec,target,source,clip,orientation_policy=policy)
                    ticks = clock[clip.name]
                    if not np.array_equal(np.asarray(ticks)/ticks_per_second(),clip.time):
                        raise RuntimeError("Decoded source clock differs from FBX ticks")
                    poses = world if reference_fbx is None else world.copy()
                    if reference_fbx:
                        poses[..., :3, 3] /= authored.meters_per_unit
                    tracks = {node.GetName():(node,poses[:,target.skeleton.index[name]]) for name,node in nodes.items()}
                    held = set(fit["fk_intent"]["held"])
                    animated = {nodes[n].GetName() for n in nodes if n not in held and n!="motion_root"}
                    from rig_v2 import contact_bake
                    stack = add_pose_take(scene,clip.name,ticks,{n:v for n,v in tracks.items() if n in animated},
                                  translation_nodes={nodes["pelvis"].GetName()})
                    windows = fit["pose"]["contact_windows"]
                    bake = contact_bake.interpolate(target,world,ticks,windows,spec)
                    contact_bake.write_native(scene,stack,bake,target,nodes,animated,
                                              authored.meters_per_unit if reference_fbx else 1.)
                    if reference_fbx and bake is not None and spec.get("proxy_meshes"):
                        from rig_v2 import ground_bake
                        margin=ground_bake.apply(authored,stack,nodes["pelvis"],ticks,
                                                 mesh_names=["geo_"+n for n in spec["proxy_meshes"]])
                        fit["interpolation_clearance_m"]=margin.tolist()
                    publishes.append((clip.name,ticks,tracks))
                    validation.append({"asset":out.name,**fit})
                    write_json(out/"manifest.json",{"schema":"motion-bridge.v2-intent@1","v2_rig_hash":hash_definition(spec),
                            "graph_hash":GRAPH_HASH,"source_take":clip.name,"source_file":str(path),
                            "source_sha256":sha,
                            "source_rig_hash":source.rig_hash,"fps":str(clip.fps),"clock":"absolute source seconds",
                            "native_source":"native.npz","reusable_observations":"solver.npz","v2_pose":"v2.npz",
                            "locomotion_policy":LOCOMOTION_POLICY,
                            "leg_intent":{"recipe":FK_INTENT_RECIPE,"file":"leg-intent.npz"},
                            "fk_ik_stages":"fk-ik-stages.npz",
                            "point_tracks":"chains.npz","chain_members":{k:v["points"] for k,v in spec["chains"].items()}})
            checked = export_scene(authored.manager if reference_fbx else manager,
                                   authored.ios if reference_fbx else ios,scene,folder/"v2.fbx",publishes)
            with FbxFile(folder/"v2.fbx") as check:
                if set(clock)!=set(check.stack_names()) or any(
                        clock[name]!=check.sample_ticks(check.take(name)) for name in clock):
                    raise RuntimeError("V2 take name or sample times differ from source")
                locators = [n for n in check.nodes if n.GetName().startswith(("mark_","guide_"))
                            or n.GetName()=="V2_CONTROL_GUIDES"]
                meshes = [n for n in check.nodes if n.GetMesh() is not None]
                if not reference_fbx and (len(locators)!=len(spec["markers"])+len(spec["controls"])+1 or
                        any(n.Visibility.Get()>.001 or n.Show.Get() for n in locators)):
                    raise RuntimeError("V2 locator visibility changed during FBX export")
                visible = [n for n in meshes if n.Visibility.Get() >= .999 and n.Show.Get()]
                if not reference_fbx and (len(meshes)!=len(spec["proxy_meshes"]) or len(visible)!=len(meshes)):
                    raise RuntimeError("V2 display meshes must remain visible")
                display = {"hidden_locators":sum(not n.Show.Get() for n in locators),
                           "visible_proxy_meshes":len(visible)}
                reference_check = None
                if reference_fbx:
                    before = reference_rest
                    after = check.canonical_rest_world()
                    if before.keys() != after.keys() or check.meters_per_unit != authored.meters_per_unit:
                        raise RuntimeError("Authored FBX topology or units changed")
                    rest_error = max(float(np.linalg.norm(before[n][0]-after[n][0])) for n in before)
                    rotation_error = max(float(np.max(np.abs(q_to_matrix(before[n][1])-q_to_matrix(after[n][1]))))
                                         for n in before)
                    max_scale_error = max(abs(value-1.) for b in check.bones for value in b.node.LclScaling.Get())
                    max_rest_channel = max(abs(value) for b in check.bones for value in b.node.LclRotation.Get())
                    channel_delta = max(np.max(np.abs(np.array(list(b.node.LclRotation.Get()))-reference_rotate[b.name]))
                                        for b in check.bones)
                    if max(rest_error, rotation_error, max_scale_error, channel_delta) > 1e-8:
                        raise RuntimeError("Authored FBX rest channels changed")
                    reference_check = {"path":str(reference_fbx.resolve()),"sha256":file_hash(reference_fbx),
                                       "meters_per_unit":check.meters_per_unit,"skeleton_nodes":len(after),
                                       "rest_error_m":rest_error,"rest_rotation_matrix_error":rotation_error,
                                       "max_local_scale_error":max_scale_error,"max_rest_rotate_deg":max_rest_channel,
                                       "max_rest_rotate_change_deg":float(channel_delta),
                                       "head_top_y_m":float(after["mark_head_top"][0][1]),
                                       "hidden_planes":sum(n.GetName().startswith("plane_") and not n.Show.Get()
                                                           for n in meshes)}
            copyfile(path,folder/"source.fbx")
            if file_hash(folder/"source.fbx") != sha:
                raise RuntimeError("Source copy hash mismatch")
            row = {"pipeline":PIPELINE,"source":str(path),"source_sha256":sha,"v2_rig_hash":hash_definition(spec),"model_sha256":file_hash(model),
                   "family":group,"model":key,"model_resolved_body_slots":sum(v=="learned_rank_and_path"
                          for k,v in trace["sources"].items() if k not in ("Head","Neck")),
                   "source_joints":len(source.skeleton.joints),"v2_joints":len(nodes),
                   "display":display,
                   "frames":sum(t["frames"] for t in validation),"seconds":sum(t["end_s"]-t["start_s"] for t in validation),
                   "takes":validation,"sdk_readback":checked}
            if orientation_model is not None:
                row["orientation_model_sha256"] = file_hash(orientation_model)
            if reference_check is not None:
                row["reference_fbx"] = reference_check
            write_json(folder/"quality.json",row)
            folder.rename(destination)
            return row
    finally:
        manager.Destroy()


def rig_record(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["graph_hash"] != GRAPH_HASH:
        raise ValueError("Archive graph does not match the solver")
    skel = Skeleton.from_dict(data["native_skeleton"])
    mode = any(f["method"]=="single_toe_heading" for f in data["foot_orientation"].values())
    rig = Rig(skel,{v["node"]:k for k,v in data["joints"].items()},single_toe_heading=mode,
              terminal_reference=data.get("terminal_reference"))
    if rig.rig_hash != data["rig_hash"]:
        raise ValueError("Decoded Rig archive has a different identity")
    return rig


def blaze_controller_tracks(blaze, calibration, world, support):
    """Apply the existing Blaze FK adapter formula in its measured rest space."""
    names, joints, orders, relative = [], [], [], []
    rest = {n:np.asarray(m) for n,m in calibration["joints"].items()}
    for i,n in enumerate(blaze.skeleton.names):
        parent = blaze.skeleton.joints[i].parent
        solve_rest = blaze.bind[i].T.copy()
        solve_rest[3,:3] *= 100
        if not np.allclose(solve_rest,rest[n],atol=1e-6,rtol=0):
            raise ValueError(f"Blaze controller calibration and joint reference disagree at {n}")
        ctrl = "RootX_M" if parent is None else "FK"+n
        if ctrl not in calibration["controls"]:
            continue
        if parent is not None and not support[:,i].any():
            continue
        bind = calibration["controls"][ctrl]
        controller_world = np.asarray(bind["world"]) @ np.linalg.inv(rest[n]) @ world[:,i]
        parent_world = np.asarray(bind["parent_world"])
        if parent is not None:
            parent_world = parent_world @ np.linalg.inv(rest[parent]) @ world[:,blaze.skeleton.index[parent]]
        local = controller_world @ np.linalg.inv(parent_world)
        joint_rebuilt = rest[n] @ np.linalg.inv(bind["world"]) @ local @ parent_world
        if not np.allclose(joint_rebuilt,world[:,i],atol=1e-7,rtol=0):
            raise RuntimeError(f"Blaze FK adapter failed offline round trip at {ctrl}")
        if parent is not None and not np.allclose(local[:,3,:3],np.asarray(bind["local"]).reshape(4,4)[3,:3],
                                                 atol=1e-5,rtol=0):
            raise RuntimeError(f"Blaze controller {ctrl} would require translation keys")
        names.append(ctrl)
        joints.append(n)
        orders.append(bind["rotation_order"])
        relative.append(local)
    return {"names":np.asarray(names),"joints":np.asarray(joints),"rotation_order":np.asarray(orders),
            "local_cm":np.stack(relative,axis=1),"write_translation":np.asarray(names)=="RootX_M"}


def prepare_blaze(case, blaze_reference, out):
    """Use the V2 package observations to solve Blaze matrices without invoking Maya."""
    source = rig_record(case/"source-rig.json")
    blaze = rig_record(blaze_reference)
    control_path = blaze_reference.with_name("blaze_reference.json")
    calibration = json.loads(control_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True,exist_ok=True)
    results = []
    for folder in sorted(case.glob("*.umf")):
        manifest = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
        if manifest["v2_rig_hash"] not in (standard_version(),hash_definition(definition())):
            raise ValueError("V2 reference differs from the package")
        with np.load(folder/"solver.npz",allow_pickle=False) as a:
            controls = dict(a)
        if str(controls["rig_hash"])!=source.rig_hash:
            raise ValueError("V2 package has different source rig")
        with np.load(folder/"native.npz",allow_pickle=False) as a:
            if source.skeleton.names!=list(a["names"]) or not np.array_equal(a["time"],controls["timestamps"]):
                raise ValueError("V2 native and solver archives disagree")
            clip = SourceClip(manifest["source_take"],source.skeleton,a["time"],a["positions_m"],
                              a["rotation_xyzw"],Fraction(manifest["fps"]))
        (world,plan), seed = solve_clip(source,blaze,clip,controls)
        _, _, error = attachment(blaze,world)
        fit, _ = report(blaze,plan,world[..., :3,3],clip.time,world[..., :3,:3])
        matrices_cm = world.swapaxes(-1,-2).copy()
        matrices_cm[...,3,:3] *= 100
        filename = folder.stem + ".npz"
        np.savez_compressed(out/filename,names=blaze.skeleton.names,time=clip.time,
                            world=matrices_cm,support=seed["valid_mask"].astype(bool))
        tracks = blaze_controller_tracks(blaze,calibration,matrices_cm,seed["valid_mask"])
        ctrl_file = folder.stem + ".controllers.npz"
        np.savez_compressed(out/ctrl_file,time=clip.time,**tracks)
        original = json.loads((folder/"quality.json").read_text(encoding="utf-8"))
        results.append({"take":clip.name,"frames":len(clip.time),"file":filename,"max_attachment_error_m":error,
                        "pose":fit,"leg_intent":plan["leg_intent"],"root_scale_by_leg":length(blaze)/length(source),
                        "controller_file":ctrl_file,"controllers":tracks["names"].tolist(),
                        "v2_review_flags":original.get("review_flags",[])})
    if not results:
        raise ValueError(f"No V2 takes in {case}")
    write_json(out/"blaze.json",{"source_case":str(case.resolve()),"blaze_rig_sha256":blaze.rig_hash,
                  "world":"Maya row-major matrices, translation in cm","input":"V2 package observations",
                  "controller_contract":"existing Blaze FK baker consumes names/time/world/support",
                  "target_reference":str(blaze_reference.resolve()),"controller_reference":str(control_path.resolve()),
                  "controller_reference_sha256":file_hash(control_path),"takes":results})
    return results
