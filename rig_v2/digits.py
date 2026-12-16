"""Extend the artist's centimeter V2 scene in place in memory, retaining its hierarchy."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fbxpipe.core import FbxFile, fbx, fbx_matrix_np, ticks_per_second
from fbxpipe.writer_full import add_pose_take, export_scene, set_time_mode
from product.standards import LEGACY_FILES as FILES, validate
from rig_v2.cli import set_transform, write_json
from rig_v2.solve import Pose
from rig_v2.spec import hash_definition
from rig_v2.transfer import authored_nodes, default_slots, file_hash, v2_target


def unit(v):
    length = np.linalg.norm(v)
    if length < 1e-8:
        raise ValueError("Degenerate anatomical direction")
    return v / length


def axes(forward, flex):
    x = unit(forward)
    z = unit(np.cross(x, flex))
    return np.column_stack((x, np.cross(z, x), z))


def nodes(scene):
    return {scene.GetNode(i).GetName():scene.GetNode(i) for i in range(scene.GetNodeCount())}


def matrix(node):
    return fbx_matrix_np(node.EvaluateGlobalTransform())


def digit_layout(pos, side):
    wrist = pos("wrist")
    palm = pos("mark_palm_center")
    forward = unit(pos("mark_hand_tip")-wrist)
    down = unit(pos("mark_palm_normal_ref")-palm)
    radial = unit(np.cross(forward, down)) * (-1 if side=="l" else 1)
    span = np.linalg.norm(pos("mark_hand_tip")-wrist)
    # Fractions of authored wrist-to-tip span. Four fingers flex in parallel planes.
    for name, knuckle, reach, spread in (
        ("index", .54,.43,.145), ("middle",.56,.44,.044),
        ("ring",.53,.41,-.058), ("pinky",.48,.34,-.155)):
        start = wrist + span*(knuckle*forward+spread*radial)
        base = wrist + span*(.15*forward+.57*spread*radial)
        points = [base, *(start+span*reach*k*forward for k in (0.,.44,.76,1.))]
        yield name, "wrist", ("metacarpal","01","02","03","end"), points, down
    # CMC, MCP, IP and tip share an oblique opposition plane.
    opposition = unit(down-.85*radial)
    ray = unit(.88*forward+.47*radial+.05*down)
    base = wrist+span*(.13*forward+.12*radial+.025*down)
    thumb = [base+span*(a*ray+b*opposition) for a,b in
             ((0.,0.),(.22,.006),(.39,.018),(.52,.040))]
    yield "thumb","wrist",("01","02","03","end"),thumb,opposition

    ball = pos("ball")
    across = pos("mark_ball_lateral")-pos("mark_ball_medial")
    outward = unit(across)
    toe_chord = pos("mark_toe_tip")-ball
    front = unit(toe_chord-outward*np.dot(toe_chord,outward))
    sole_down = -axes(front,outward)[:,2]
    if sole_down[1]>0:
        sole_down=-sole_down
    for name, spread, root, length, splits in (
        ("bigtoe",-.36,.035,.965,(0.,.56,1.)),
        ("indextoe",-.15,.042,.945,(0.,.43,.73,1.)),
        ("middletoe",.045,.023,.87,(0.,.43,.73,1.)),
        ("ringtoe",.23,-.012,.79,(0.,.43,.73,1.)),
        ("littletoe",.40,-.055,.69,(0.,.43,.73,1.))):
        start=ball+spread*across+root*np.linalg.norm(toe_chord)*front
        pts=[start+length*np.linalg.norm(toe_chord)*k*front for k in splits]
        labels=("01","02","end") if name=="bigtoe" else ("01","02","03","end")
        yield name,"ball",labels,pts,sole_down


def sync_reference(spec, original):
    for name,joint in spec["joints"].items():
        m=matrix(original[name])
        joint.update(reference_position_m=(m[:3,3]*.01).tolist(),reference_axes=m[:3,:3].tolist())
    for name,mark in spec["markers"].items():
        node = original["mark_"+name]
        if mark["kind"] == "pole_reference" and mark.get("fbx_joint"):
            parent = node.GetParent().GetName()
            if parent not in spec["joints"]:
                raise ValueError(f"Unexpected parent for {name}: {parent}")
            mark.update(parent=parent, fbx_parent=parent)
        local=np.linalg.solve(matrix(original[mark["parent"]]),matrix(node))
        mark.update(local_position_m=(local[:3,3]*.01).tolist(),local_axes=local[:3,:3].tolist())
    for name,mesh in spec["proxy_meshes"].items():
        local=np.linalg.solve(matrix(original[mesh["parent"]]),matrix(original["geo_"+name]))
        mesh.update(local_center_m=(local[:3,3]*.01).tolist(),local_axes=local[:3,:3].tolist())
    for name,c in spec["controls"].items():
        if c["type"]=="pole_point":
            delta=matrix(original["guide_"+name])[:3,3]-matrix(original[c["drives"]])[:3,3]
            c.update(reference_direction_world=unit(delta).tolist(),display_distance_m=float(np.linalg.norm(delta)*.01))


def extend(file,spec):
    sdk=fbx()
    original=nodes(file.scene)
    sync_reference(spec,original)
    generated=[]
    for side in "lr":
        def pos(n):
            return matrix(original[n+"_"+side])[:3,3]
        for digit,mount,labels,points,flex in digit_layout(pos,side):
            parent=original[mount+"_"+side]
            names=[]
            for i,label in enumerate(labels):
                name=f"{digit}_{label}_{side}"
                if name in original:
                    raise ValueError("Digit already present: "+name)
                direction=points[min(i+1,len(points)-1)]-points[i if i<len(points)-1 else i-1]
                desired=np.eye(4)
                desired[:3,:3]=axes(direction,flex)
                desired[:3,3]=points[i]
                local=np.linalg.solve(matrix(parent),desired)
                node=sdk.FbxNode.Create(file.scene,name)
                attr=sdk.FbxSkeleton.Create(file.scene,name)
                attr.SetSkeletonType(sdk.FbxSkeleton.EType.eLimbNode)
                attr.Size.Set(.36 if mount=="wrist" else .25)
                node.SetNodeAttribute(attr)
                parent.AddChild(node)
                set_transform(node,local[:3,3],local[:3,:3],pre_rotation=True)
                spec["joints"][name]={"parent":parent.GetName(),"reference_position_m":(points[i]*.01).tolist(),
                    "reference_axes":desired[:3,:3].tolist(),"family":"finger" if mount=="wrist" else "toe",
                    "constraint_profile":"digit_fk","reference_rotation_budget_deg":0 if label=="end" else 90}
                names.append(name)
                generated.append(name)
                parent=node
            spec["chains"][digit+"_"+side]={"points":names,"reference_frame":mount+"_"+side,
                "operator":"fk_arc","constraints":["fixed_lengths","local_flexion_plane"],
                "missing_evidence":"hold_reference_local_rotation"}
    return generated


def connect_ik(scene, first, end, handle, pole, goal):
    sdk=fbx()
    ik=sdk.FbxConstraintSingleChainIK.Create(scene,"RP_"+end.GetName())
    ik.SetFirstJointObject(first)
    ik.SetEndJointObject(end)
    ik.SetEffectorObject(handle)
    ik.AddPoleVectorObject(pole,100.)
    sdk.FbxPropertyEnum(ik.SolverType).Set(0)
    sdk.FbxPropertyEnum(ik.PoleVectorType).Set(1)
    ik.Active.Set(True)
    pin=sdk.FbxConstraintPosition.Create(scene,"Pin_"+end.GetName())
    pin.SetConstrainedObject(handle)
    pin.AddConstraintSource(goal,100.)
    pin.Active.Set(True)


def native_ik(file):
    sdk=fbx()
    ns=nodes(file.scene)
    links=[]
    handles = {name for name, node in ns.items() if name.startswith("ikHandle")
               and node.GetNull() is not None}
    for side,start,end,goal,pole in (
        ("l","thigh","ankle","foot_ik","knee_pole"),("r","thigh","ankle","foot_ik","knee_pole"),
        ("l","upper_arm","wrist","hand_ik","elbow_pole"),("r","upper_arm","wrist","hand_ik","elbow_pole")):
        first,last,guide,pv=[s+"_"+side for s in (start,end,"guide_"+goal,"guide_"+pole)]
        endpoint = matrix(ns[last])[:3, 3]
        matches = [name for name in handles
                   if np.linalg.norm(matrix(ns[name])[:3, 3] - endpoint) * file.meters_per_unit <= .001]
        if len(matches) != 1:
            raise ValueError(f"Expected one IK handle within 1 mm of {last}, found {sorted(matches)}")
        handle = matches[0]
        handles.remove(handle)
        connect_ik(file.scene,ns[first],ns[last],ns[handle],ns[pv],ns[guide])
        links.append(dict(first=first,end=last,handle=handle,goal=guide,pole=pv))
    file.ios.SetBoolProp(sdk.EXP_FBX_CONSTRAINT,True)
    return links


def centimeters_to_meters(file):
    # This asset is a static reference with rigid proxy geometry and no skin clusters.
    # Convert numerical distances instead of putting a 0.01 scale on the root.
    sdk=fbx()
    if any(file.scene.GetSrcObject(i).GetClassId().GetName() in ("FbxAnimCurve","FbxSkin","FbxPose")
           for i in range(file.scene.GetSrcObjectCount())):
        raise ValueError("A keyed or skinned reference requires conversion of its curves and bind matrices")
    for node in nodes(file.scene).values():
        translation = [x*.01 for x in node.LclTranslation.Get()]
        node.LclTranslation.Set(sdk.FbxDouble3(*translation))
        # Maya imports keyless T curve-node defaults in preference to the static property.
        for i in range(node.LclTranslation.GetSrcObjectCount()):
            channels = node.LclTranslation.GetSrcObject(i)
            if isinstance(channels, sdk.FbxAnimCurveNode):
                for axis,value in zip("XYZ",translation):
                    channels.SetChannelValue(axis,value)
        for pivot in (sdk.FbxNode.EPivotSet.eSourcePivot,sdk.FbxNode.EPivotSet.eDestinationPivot):
            for prop in ("RotationOffset","RotationPivot","ScalingOffset","ScalingPivot","GeometricTranslation"):
                value=getattr(node,"Get"+prop)(pivot)
                getattr(node,"Set"+prop)(pivot,sdk.FbxVector4(*(np.array(list(value)[:3])*.01)))
        attr=node.GetNodeAttribute()
        if attr and hasattr(attr,"Size"):
            attr.Size.Set(attr.Size.Get()*.01)
        mesh=node.GetMesh()
        if mesh:
            for i in range(mesh.GetControlPointsCount()):
                v=mesh.GetControlPointAt(i)
                mesh.SetControlPointAt(sdk.FbxVector4(v[0]*.01,v[1]*.01,v[2]*.01,v[3]),i)
    file.scene.GetGlobalSettings().SetSystemUnit(sdk.FbxSystemUnit.m)
    file.scene.GetAnimationEvaluator().Reset()


def inspect_export(path,original,spec,added,links):
    with FbxFile(path) as out:
        ns=nodes(out.scene)
        if set(ns)!=set(original)|set(added):
            raise ValueError("Lost or unexpected scene nodes")
        pe,re=0.,0.
        for name,(parent,cls,base,vertices) in original.items():
            node=ns[name]
            par=node.GetParent(); attr=node.GetNodeAttribute()
            assert (par.GetName() if par else None,attr.GetClassId().GetName() if attr else None)==(parent,cls)
            m=matrix(node)
            pe=max(pe,float(np.linalg.norm(m[:3,3]*out.meters_per_unit-base[:3,3]*.01)))
            re=max(re,float(np.max(np.abs(m[:3,:3]-base[:3,:3]))))
            if vertices is not None:
                assert np.allclose(mesh_points(node)*out.meters_per_unit,vertices*.01,atol=1e-8,rtol=0)
        assert pe<1e-6 and re<1e-6,(pe,re)
        authored_nodes(out,spec,v2_target(spec))
        aim_error=mirror_error=toe_plane_error=thumb_plane_error=0.
        minimum_toe=float("inf")
        for n in added:
            node=ns[n]
            assert n in out.bone_by_name and np.allclose(list(node.LclRotation.Get()),0,atol=1e-8)
            assert np.allclose(list(node.LclScaling.Get()),1,atol=1e-8)
            m=matrix(node)
            if node.GetChildCount():
                direction=unit(matrix(node.GetChild(0))[:3,3]-m[:3,3])
                error=float(np.degrees(np.arccos(np.clip(direction@m[:3,0],-1,1))))
                aim_error=max(aim_error,error)
            if n.endswith("_l"):
                other=matrix(ns[n[:-1]+"r"])[:3,3]
                mirror_error=max(mirror_error,float(np.linalg.norm(m[:3,3]*[-1,1,1]-other)*out.meters_per_unit))
            if "toe_" in n:
                minimum_toe=min(minimum_toe,float(m[1,3]*out.meters_per_unit))
                root=n.split("_")[0]+"_01_"+n[-1]
                toe_plane_error=max(toe_plane_error,abs(float(m[0,3]-matrix(ns[root])[0,3]))*out.meters_per_unit)
        for side in "lr":
            toe_x=[matrix(ns[d+"_01_"+side])[0,3] for d in ("bigtoe","indextoe","middletoe","ringtoe","littletoe")]
            assert np.min(np.diff(toe_x)*(1 if side=="l" else -1)*out.meters_per_unit)>.005
            thumb=np.array([matrix(ns["thumb_"+j+"_"+side])[:3,3] for j in ("01","02","03","end")])
            thumb_plane_error=max(thumb_plane_error,np.linalg.svd((thumb-thumb.mean(axis=0))*out.meters_per_unit,
                                                                   compute_uv=False)[-1])
        assert aim_error<.001 and mirror_error<.001 and toe_plane_error<.0001 and thumb_plane_error<1e-7 and minimum_toe>=0
        objects={o.GetName():o for o in (out.scene.GetSrcObject(i) for i in range(out.scene.GetSrcObjectCount()))
                 if "Constraint" in o.GetClassId().GetName()}
        for link in links:
            c=objects["RP_"+link["end"]]; pin=objects["Pin_"+link["end"]]
            assert c.Active.Get() and pin.Active.Get()
            assert [c.GetFirstJointObject().GetName(),c.GetEndJointObject().GetName(),c.GetEffectorObject().GetName(),
                    c.GetPoleVectorObject(0).GetName()]==[link[k] for k in ("first","end","handle","pole")]
            assert pin.GetConstrainedObject().GetName()==link["handle"] and pin.GetConstraintSource(0).GetName()==link["goal"]
        return dict(sha256=file_hash(path),meters_per_unit=out.meters_per_unit,joints=len(out.bones),
                    constraints=len(objects),original_position_error_m=pe,original_basis_max_abs=re,
                    proxy_meshes=sum(v[3] is not None for v in original.values()),
                    digit_aim_error_deg=aim_error,digit_mirror_error_m=mirror_error,
                    toe_lateral_drift_m=toe_plane_error,thumb_plane_residual_m=thumb_plane_error,
                    lowest_toe_joint_m=minimum_toe)


def mesh_points(node):
    mesh=node.GetMesh()
    return np.array([list(mesh.GetControlPointAt(i))[:3] for i in range(mesh.GetControlPointsCount())])


def digit_demo(folder,spec,added):
    active=[n for n in added if "_end_" not in n and "_metacarpal_" not in n]
    poses=[]
    for frame in range(73):
        strength=np.sin(np.pi*frame/72.)**2
        fk={name:[0.,0.,strength*(-16. if "toe_" in name else 32. if name.startswith("thumb") else 48.)]
            for name in active}
        poses.append(Pose(spec,fk))
    ticks=[round(i*ticks_per_second()/30) for i in range(len(poses))]
    with FbxFile(folder/FILES["cm"]) as reference:
        skeleton=authored_nodes(reference,spec,v2_target(spec),for_bake=True)
        set_time_mode(reference.scene,fbx().FbxTime.EMode.eFrames30,30)
        tracks={}
        for name,node in skeleton.items():
            world=np.stack([p.world[name] for p in poses])
            world[:,:3,3]/=reference.meters_per_unit
            tracks[name]=(node,world)
        for node in nodes(reference.scene).values():
            if node.GetName().startswith(("geo_hand_surface_","geo_forefoot_")):
                node.Visibility.Set(0.)
                node.Show.Set(False)
        take="Finger_Curl_Toe_Lift"
        add_pose_take(reference.scene,take,ticks,{n:tracks[n] for n in active},translation_nodes=set())
        return export_scene(reference.manager,reference.ios,reference.scene,folder/"digits_fk_check_maya_cm.fbx",
                            [(take,ticks,tracks)])


def build(source, output):
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent,prefix=".digits-") as tmp:
        folder=Path(tmp)/"pack"
        folder.mkdir()
        spec=json.loads(source.with_name("rig.json").read_text(encoding="utf-8"))
        spec["semantic_slots"]=default_slots()
        spec["provenance"]["digit_reference_sha256"]=file_hash(source)
        spec["terminal_plane_policy"]={"mode":"authored_limb_plane","jump_deg":64.,"max_glitch_seconds":.12}
        with FbxFile(source) as f:
            if f.meters_per_unit!=.01 or not np.allclose(f.axis_to_canonical(),np.eye(3)):
                raise ValueError("Expected Maya centimeters and the authored Y-up basis")
            classes=[f.scene.GetSrcObject(i).GetClassId().GetName() for i in range(f.scene.GetSrcObjectCount())]
            if "FbxAnimCurve" in classes or any("Constraint" in n for n in classes):
                raise ValueError("Source contains key curves or constraints; review before rebuilding its IK graph")
            empty_takes=f.stack_names()
            f.scene.SetCurrentAnimationStack(None)
            for stack in f.stacks:
                stack.Destroy()
            carrier=fbx().FbxAnimStack.Create(f.scene,"MB_Reference")
            carrier.AddMember(fbx().FbxAnimLayer.Create(f.scene,"BaseLayer"))
            f.scene.SetCurrentAnimationStack(carrier)
            original={n:(v.GetParent().GetName() if v.GetParent() else None,
                         v.GetNodeAttribute().GetClassId().GetName() if v.GetNodeAttribute() else None,matrix(v),
                         mesh_points(v) if v.GetMesh() else None) for n,v in nodes(f.scene).items()}
            added=extend(f,spec)
            links=native_ik(f)
            spec["native_ik"]=links
            validate(spec)
            export_scene(f.manager,f.ios,f.scene,folder/FILES["cm"])
            centimeters_to_meters(f)
            export_scene(f.manager,f.ios,f.scene,folder/FILES["m"])
        report={unit:inspect_export(folder/name,original,spec,added,links) for unit,name in FILES.items()}
        demonstration=digit_demo(folder,spec,added)
        write_json(folder/"rig.json",spec)
        write_json(folder/"quality.json",dict(source=str(source.resolve()),source_sha256=file_hash(source),
            original_constraints=0,omitted_empty_takes=empty_takes,original_skeleton_nodes=sum(v[1]=="FbxSkeleton" for v in original.values()),
            added=added,ik=links,rig_hash=hash_definition(spec),readback=report,fk_demo=demonstration))
        folder.rename(output)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    print(build(a.source,a.output))
