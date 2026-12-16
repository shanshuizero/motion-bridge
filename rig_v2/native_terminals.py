"""Repair isolated wrist or foot axis reversals in their actual FBX parent frame."""
import numpy as np
from fbxpipe.core import FbxFile, time_from_ticks
from fbxpipe.solver import angle, swing, unit
from fbxpipe.writer_full import write_pose_tracks, export_scene
from rig_v2.native_cleanup import sample, untouched_take_digest, channel_signatures
from rig_v2.native_evidence import measure
from types import SimpleNamespace


def correct(source, destination, take, mapping, findings):
    with FbxFile(source) as file:
        stack=file.take(take)
        if stack.GetMemberCount()!=1:
            raise ValueError("Terminal repair requires one writable animation layer")
        layer=stack.GetMember(0)
        if any(s.GetName()!=take and any(s.GetMember(i).GetUniqueID()==layer.GetUniqueID()
               for i in range(s.GetMemberCount())) for s in file.stacks):
            raise ValueError("Terminal channels share their animation layer with another take")
        other=untouched_take_digest(file,take)
        before=channel_signatures(file,stack)
        sk=file.canonical_rest_skeleton()
        data=measure(file,stack,sk,mapping)
        slots={s:n for n,s in mapping.items()}
        ticks=data["ticks"]
        basis=file.axis_to_canonical()
        tracks={}
        actions=[]
        for row in findings:
            if row.get("evidence")!="forward":
                continue
            name,side=row["chain"].split("_")
            frame=row["frame"]
            idx="LR".index(side)
            slot=("Foot" if name=="foot" else "Hand")+"_"+side
            n=slots[slot]
            if n not in tracks:
                subset=SimpleNamespace(skeleton=SimpleNamespace(names=[n]))
                poses=sample(file,stack,subset,ticks)[:,0]
                poses[:,:3,:3]=basis.T@poses[:,:3,:3]@basis
                poses[:,:3,3]=poses[:,:3,3]@basis/file.meters_per_unit
                tracks[n]=(file.bone_by_name[n].node,poses)
            node,poses=tracks[n]
            # Remove actual animated parent motion before deciding if this is a local spike.
            parent=node.GetParent()
            from fbxpipe.core import q_from_fbx_matrix
            from fbxpipe.solver import matrices
            r=matrices([q_from_fbx_matrix(parent.EvaluateGlobalTransform(time_from_ticks(int(t))))
                        for t in ticks[frame-1:frame+2]])
            heading=data["forward"][frame-1:frame+2,idx,0 if name=="foot" else 1]@basis
            local=(r.transpose(0,2,1)@heading[...,None])[...,0]
            if angle(local[0],local[2])>25 or min(angle(local[0],local[1]),angle(local[1],local[2]))<110:
                continue
            duration=ticks[frame+1]-ticks[frame-1]
            fraction=(ticks[frame]-ticks[frame-1])/duration
            expected=unit((1-fraction)*local[0]+fraction*local[2])
            # Restore only measured forward swing. Keep authored twist around this axis.
            poses[frame,:3,:3]=r[1]@swing(local[1],expected)@r[1].T@poses[frame,:3,:3]
            span=slice(frame-1,frame+2)
            write_pose_tracks(file.scene,layer,ticks[span],{n:(node,poses[span].copy())},
                              respect_limits=True,translation_nodes=set(),replace_interval=True)
            actions.append(dict(node=n,frame=frame,source=row["chain"],swing_deg=float(angle(local[1],expected))))
        if not actions:
            raise ValueError("No independently observable local terminal reversal")
        checks=export_scene(file.manager,file.ios,file.scene,destination,[(take,ticks,tracks)])
        with FbxFile(destination) as replay:
            if (replay.stack_names()!=file.stack_names() or replay.sample_ticks(replay.take(take))!=ticks.tolist()
                    or untouched_take_digest(replay,take)!=other):
                raise ValueError("Terminal correction changed source timing or other takes")
            tree=lambda f:[(n.GetName(),n.GetParent().GetName()) for n in f.nodes if n.GetParent()]
            if tree(replay)!=tree(file):
                raise ValueError("Terminal correction changed node hierarchy")
            out=channel_signatures(replay,replay.take(take))
            protected=[k for k in before if not (k[1]=="LclRotation" and k[0][-1] in tracks)]
            if before.keys()!=out.keys() or any(before[k]!=out[k] for k in protected):
                raise ValueError("Terminal correction changed protected local channels")
        return dict(actions=actions,fbx_readback=checks,protected_local_properties=len(protected))

