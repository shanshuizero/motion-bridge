"""Bake a separate source-rig FBX for confirmed, sustained bilateral kneeling."""
from pathlib import Path

import numpy as np

from fbxpipe.core import FbxFile
from fbxpipe.solver import Rig, matrices, unit
from fbxpipe.writer_full import _rotation, export_scene, native_tracks, write_pose_tracks
from rig_v2 import contact_bake, ground_bake, kneeling


def fit_native_hinges(file,rig,poses,indices,*,chains=(("Thigh","Calf","Foot"),),binding=None):
    """Match segment directions while respecting authored single-axis knee channels."""
    sdk=file.fbx
    pivot=sdk.FbxNode.EPivotSet.eSourcePivot
    basis=(binding or file).axis_to_canonical()
    for proximal,middle,distal in chains:
        for side in "LR":
            order=[rig.ids[p+"_"+side] for p in (proximal,middle,distal)]
            if not all(j in indices for j in order):continue
            h,k,a=[indices.index(j) for j in order]
            node=(binding or file).bone_by_name[rig.slots[middle+"_"+side]].node
            locked=[getattr(node,"RotationMin"+s).Get() and getattr(node,"RotationMax"+s).Get() and
                    node.RotationMin.Get()[i]==node.RotationMax.Get()[i]==0. for i,s in enumerate("XYZ")]
            if not node.GetRotationActive() or sum(locked)!=2:continue
            pre=basis@_rotation(tuple(node.GetPreRotation(pivot))[:3])
            neutral=pre@_rotation(tuple(node.GetPostRotation(pivot))[:3]).T@basis.T
            axis=pre[:,locked.index(False)]
            u,v=(unit(poses[:,j,:3,3]-poses[:,i,:3,3]) for i,j in ((h,k),(k,a)))
            hip=poses[:,h,:3,:3];shin=poses[:,k,:3,:3]
            local_u=(hip.transpose(0,2,1)@u[...,None])[...,0]
            local_v=(shin.transpose(0,2,1)@v[...,None])[...,0]
            rest=local_v@neutral.T
            parallel=(rest@axis)[:,None]*axis
            c=(local_u*(rest-parallel)).sum(axis=1)
            s=(local_u*np.cross(axis,rest)).sum(axis=1)
            rhs=(u*v-local_u*parallel).sum(axis=1)
            phase=np.arctan2(s,c)
            turn=np.arccos(np.clip(rhs/np.maximum(np.hypot(c,s),1.e-10),-1.,1.))
            options=[]
            for theta in (phase+turn,phase-turn):
                q=np.column_stack((np.sin(theta[:,None]/2)*axis,np.cos(theta/2)))
                options.append(matrices(q)@neutral)
            current=hip.transpose(0,2,1)@shin
            better=np.linalg.norm(options[1]-current,axis=(1,2))<np.linalg.norm(options[0]-current,axis=(1,2))
            legal=np.where(better[:,None,None],options[1],options[0])
            local_frame=kneeling.hinge_frame(local_u,(legal@local_v[...,None])[...,0])
            frame=kneeling.hinge_frame(u,v)@local_frame.transpose(0,2,1)
            use=np.linalg.det(frame)>.99
            poses[use,h,:3,:3]=frame[use]
            poses[use,k,:3,:3]=frame[use]@legal[use]


def export_kneeling_source(path,destination,package,mapping,target,source_basis,normalized,fit):
    with np.load(package/"leg-intent.npz",allow_pickle=False) as data:
        weights=data.get("kneeling_contact_weight")
    if weights is None or not np.any(weights>=1.-1e-8):
        return {"status":"no_stationary_kneeling"}
    with np.load(package/"native.npz",allow_pickle=False) as data:
        names=data["names"].tolist()
        rotations=matrices(data["rotation_xyzw"])
        positions=data["positions_m"]
        seconds=data["time"]
    to_target=target.basis@np.asarray(source_basis).T
    scale=fit["root_scale_by_leg"]
    offset=normalized[0,0]-scale*to_target@positions[0,0]
    offset[1]=0.
    with FbxFile(path) as file:
        stack=file.take(fit["take"])
        if stack.GetMemberCount()!=1:
            return {"status":"needs_layer_selection","take":fit["take"]}
        file.set_stack(stack)
        skeleton=file.canonical_rest_skeleton()
        if skeleton.names!=names:
            return {"status":"needs_source_subtree","take":fit["take"]}
        rig=Rig(skeleton,mapping,single_toe_heading=True)
        world=np.broadcast_to(np.eye(4),(*normalized.shape[:2],4,4)).copy()
        world[...,:3,3]=normalized
        world[...,:3,:3]=to_target@rotations
        points=kneeling.observations(rig,normalized)
        fronts=[normalized[:,j]-normalized[:,rig.ids[s]] for s in ("Foot_L","Foot_R")
                for j in rig.foot_toes.get(s,[])[:1]]
        cuts=fit["fk_intent"].get("source_discontinuity_frames",[])
        islands=kneeling.stationary_islands(points,seconds,np.ones((len(seconds),2),bool),cuts,0.,fronts)
        fixed,diag=kneeling.reconstruct(rig,world,points,seconds,islands,0.,{},np.ones(normalized.shape[:2],bool),cuts)
        actual=diag["kneeling_contact_weight"]
        if not np.allclose(actual,weights):
            return {"status":"source_support_requires_review","take":fit["take"]}
        fit_native_hinges(file,rig,fixed,list(range(len(names))))
        def restore(poses):
            out=poses.copy()
            out[...,:3,3]=(poses[...,:3,3]-offset)@to_target/scale
            out[...,:3,:3]=to_target.T@poses[...,:3,:3]
            return out
        ticks=file.sample_ticks(stack)
        tracks=native_tracks(file,skeleton,restore(fixed),names)
        layer=stack.GetMember(0)
        write_pose_tracks(file.scene,layer,ticks,tracks,replace_interval=True)
        windows=[dict(foot=side,start=a,end=b-1,source="stationary_bilateral_kneel")
                 for a,b in kneeling.runs(actual>=1.-1e-8) for side in "LR"]
        bake=contact_bake.interpolate(rig,fixed,ticks,windows,{})
        if bake is not None:
            dense,indices,poses=bake
            fit_native_hinges(file,rig,poses,indices)
            basis=file.axis_to_canonical()
            local=restore(poses)
            local[...,:3,3]=local[...,:3,3]@basis/file.meters_per_unit
            local[...,:3,:3]=basis.T@local[...,:3,:3]@basis
            subset={names[j]:(file.bone_by_name[names[j]].node,local[:,i]) for i,j in enumerate(indices)}
            write_pose_tracks(file.scene,layer,dense,subset,replace_interval=True)
        foot_points=[rig.slots[k+"_"+s] for s in "LR" for k in ("Calf","Foot","Ball","Toe","Heel") if k+"_"+s in rig.slots]
        margin=ground_bake.apply(file,stack,file.bone_by_name[names[rig.root]].node,ticks,
                                 landmarks=foot_points,unit_scale=scale)
        checked=export_scene(file.manager,file.ios,file.scene,destination,[(fit["take"],ticks,tracks)])
    return {"status":"exported","file":Path(destination).name,"take":fit["take"],"floor":"source_joint_landmarks",
            "scale_to_target":scale,"interpolation_clearance_m":margin.tolist(),"readback":checked}
