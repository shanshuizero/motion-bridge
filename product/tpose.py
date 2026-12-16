"""Build and reuse a length-preserving mapping reference for the workbench."""
from dataclasses import replace

import numpy as np

from fbxpipe.alignment import body_basis
from fbxpipe.foot_orientation import FOOT_SLOTS, plant_windows
from fbxpipe.solver import CHAINS, Rig, angle, digest, matrices, perpendicular, swing, unit
from rig_v2.fk_intent import match_joints, track_scale
from rig_v2.orientation import anatomical_palm
from fbxpipe.trajectory import rotation_error
from umf.core import Skeleton, q_from_matrix, q_to_matrix


RECIPE = "motion-bridge.mapping-tpose@1"
ENDS = (*FOOT_SLOTS, "Hand_L", "Hand_R")


def layout_id(skeleton):
    return digest(sorted((j.name,j.parent or "") for j in skeleton.joints))


def target_id(rig):
    return digest({"rig":rig.rig_hash,"terminal_axes":{slot:axes.tolist()
                   for slot,axes in (rig.foot_frames | rig.palm_frames).items()}})


def offsets(skeleton, pelvis):
    # The pelvis attachment may contain animated vertical displacement.
    return {j.name:j.rest_t.tolist() for j in skeleton.joints if j.parent is not None and j.name != pelvis}


def reusable(record, skeleton, mapping, target):
    if not isinstance(record,dict) or (record.get("recipe"),record.get("target_rig"),record.get("layout"),
            record.get("mapping")) != (RECIPE,target_id(target),layout_id(skeleton),mapping):
        return False
    current = offsets(skeleton,next((n for n,s in mapping.items() if s == "Hips"),None))
    prior = record.get("offsets_m",{})
    axes = record.get("native_local_xyzw")
    if axes is not None and any(j.name not in axes or abs(np.dot(j.rest_q,axes[j.name])) < np.cos(np.radians(.1)/2)
                                for j in skeleton.joints):
        return False
    return current.keys() == prior.keys() and all(
        np.linalg.norm(np.asarray(v)-prior[n]) <= .00025 + .002*np.linalg.norm(v) for n,v in current.items())


def reference(native, record):
    if not record:
        return native
    rotations = record["local_xyzw"]
    joints = [replace(j,rest_q=(q_from_matrix(native.basis @ q_to_matrix(rotations[j.name]))
                               if j.parent is None else np.asarray(rotations[j.name]))) for j in native.skeleton.joints]
    return Rig(Skeleton(joints,native.skeleton.template_id,native.skeleton.world), native.mapping,
               single_toe_heading=True, terminal_reference=record["terminals"])


def terminal_evidence(native, target, clip):
    if not (np.isfinite(clip.positions).all() and np.isfinite(clip.rotations).all()):
        raise ValueError("T-pose 校准 take 含有非有限的关节变换")
    evidence = {}
    rotations = matrices(clip.rotations)
    for slot in ENDS:
        if slot not in native.ids or slot not in target.ids:
            continue
        tip = native.ids[slot]
        side = slot[-1]
        if slot.startswith("Hand"):
            palm = anatomical_palm(native,slot)
            if palm is None:
                continue
            _,nodes = palm
            indices = [native.skeleton.index[n] for n in nodes]
        else:
            indices = native.foot_toes[slot].copy()
            ball = native.ids.get(f"Ball_{side}",native.ids.get(f"Toe_{side}"))
            if not indices and ball is not None:
                indices = [ball]
            if not indices:
                continue
        if clip.valid_mask is not None:
            usable = clip.valid_mask[:, [tip,*indices]].astype(bool).all(axis=1)
        else:
            usable = np.ones(len(clip.time),bool)
        if not usable.any():
            continue
        points = clip.positions[:,indices]
        ankle = rotations[:,tip]
        local = (points-clip.positions[:,tip:tip+1]) @ ankle
        seeds = np.median(local[usable],axis=0)
        center = unit(seeds.mean(axis=0))
        if np.linalg.norm(center) < .5:
            continue
        rows = {"nodes":[native.skeleton.names[i] for i in indices],"samples":int(usable.sum())}
        if slot.startswith("Hand"):
            order = np.argsort(seeds @ palm[0][:,2])
            across = perpendicular(seeds[order[0]]-seeds[order[-1]],center)
            if np.linalg.norm(across) < .001:
                continue
            normal = unit(np.cross(center,across))
            if normal @ palm[0][:,1] < 0.:
                normal = -normal
            axes = np.column_stack((center,normal,np.cross(center,normal)))
            rows["method"] = "motion_knuckles"
        else:
            chain = native.reference_planes.get(f"leg_{side}")
            if chain is None:
                continue
            length = np.linalg.norm(np.diff(chain["points_m"],axis=0),axis=1).sum()
            front = points.mean(axis=1)
            up = ankle[:,1,:]
            side_axis = np.linalg.svd(seeds-seeds.mean(axis=0),full_matrices=False)[2][0] if len(seeds) >= 2 else None
            speed = np.linalg.norm(np.gradient(front,clip.time,axis=0),axis=1)
            level = np.percentile(front[usable,1],5)
            stable = usable & (front[:,1] < level+.06*length) & (speed < .40*length)
            if side_axis is not None:
                stable &= abs(up @ side_axis) < .22
            for first,stop in plant_windows(stable):
                if clip.time[stop-1]-clip.time[first] < .08:
                    stable[first:stop] = False
            median_up = unit(np.median(up[stable],axis=0)) if stable.any() else np.zeros(3)
            dispersion = float(np.percentile(angle(up[stable],median_up),90)) if stable.any() else None
            if dispersion is not None and dispersion <= 15.:
                normal = median_up if side_axis is None else unit(perpendicular(median_up,side_axis))
                forward = unit(perpendicular(center,normal)) if side_axis is None else unit(np.cross(side_axis,normal))
                confidence = "motion_stance"
            elif side_axis is not None:
                # The authored ankle-to-ball slope resolves pitch when ground evidence is weak.
                t = target.ids[slot]
                ball = target.ids[f"Ball_{side}"]
                edge = unit(target.bind[t,:3,:3].T @ (target.rest[ball]-target.rest[t]))
                local_edge = target.foot_frames[slot].T @ edge
                geometric = unit(perpendicular(center,side_axis))
                up_hint = perpendicular(native.foot_frames[slot][:,1],geometric)
                up_hint = unit(perpendicular(up_hint,side_axis))
                lean = np.arctan2(-local_edge[1],local_edge[2])
                forward = np.cos(lean)*geometric + np.sin(lean)*up_hint
                normal = np.cos(lean)*up_hint - np.sin(lean)*geometric
                confidence = "toe_width_reference_pitch"
            else:
                continue
            if forward @ center < 0.:
                forward = -forward
            axes = np.column_stack((np.cross(normal,forward),normal,forward))
            if not np.allclose(axes.T @ axes,np.eye(3),atol=1e-6):
                continue
            rows.update(method=confidence,stance_samples=int(stable.sum()), stance_up_p90_deg=dispersion,
                        prior_axis_shift_deg=float(rotation_error(native.foot_frames[slot],axes)))
        evidence[slot] = {**rows,"local_axes":axes.tolist()}
    return evidence


def calibrate(native, target, clip, source, source_sha256):
    common = match_joints(native,target)
    basis = native.basis @ target.basis.T
    evidence = terminal_evidence(native,target,clip) if len(clip.time)>1 else {}
    goals = {a:(b,np.asarray(evidence[s]["local_axes"]), local)
             for s,(a,b) in common.items() if s in evidence
             for local in [target.foot_frames[s] if s in FOOT_SLOTS else target.palm_frames.get(s)]
             if local is not None}
    axial = [s for s in ("Hips","Spine1","Spine2","Spine3","Neck","Head","HeadEnd") if s in common]
    pairs = [*zip(axial,axial[1:]),*((a,b) for c in CHAINS.values() for a,b in zip(c,c[1:])),
             *((f"Clavicle_{s}",f"UpperArm_{s}") for s in "LR")]
    guides = {}
    for a,b in pairs:
        if a in common and b in common:
            i,j = common[a]
            child,tip = common[b]
            guides[i] = child, basis @ (target.rest[tip]-target.rest[j])
    local = native.rest_local.copy()
    world = native.bind[:,:3,:3].copy()
    for i in native.skeleton._order:
        p = native.parents[i]
        parent = world[p] if p >= 0 else np.eye(3)
        rotation = parent @ local[i]
        if i in guides:
            child, desired = guides[i]
            current = rotation @ native.bind[i,:3,:3].T @ (native.rest[child]-native.rest[i])
            if min(np.linalg.norm(current),np.linalg.norm(desired)) > 1e-8:
                rotation = swing(current,desired) @ rotation
        if i in goals:
            j,own,standard = goals[i]
            rotation = basis @ target.bind[j,:3,:3] @ standard @ own.T
        local[i] = parent.T @ rotation
        world[i] = rotation
    for i in native.skeleton._order:
        if native.parents[i] < 0:
            local[i] = native.basis.T @ local[i]
    return {"recipe":RECIPE,"target_rig":target_id(target),"layout":layout_id(native.skeleton),"mapping":native.mapping,
            "source":str(source),"source_sha256":source_sha256,"take":clip.name,"sample_count":len(clip.time),
            "offsets_m":offsets(native.skeleton,native.slots["Hips"]),"terminals":evidence,
            "native_local_xyzw":{j.name:j.rest_q.tolist() for j in native.skeleton.joints},
            "local_xyzw":{j.name:q_from_matrix(local[i]).tolist() for i,j in enumerate(native.skeleton.joints)}}


def compare(native, posed, target):
    common = match_joints(native,target)
    # Keep a common scale for both source poses, based on bone lengths.
    scale = track_scale(native,target,common)
    h,t = common["Hips"]
    frame = target.basis @ native.basis.T
    result = {}
    for key,rig in (("native",native),("calibrated",posed)):
        positions = rig.rest @ frame.T * scale
        positions[:,[0,2]] += target.rest[t,[0,2]]-positions[h,[0,2]]
        positions[:,1] += target.rest[:,1].min()-positions[:,1].min()
        for slot,(i,j) in common.items():
            row = result.setdefault(slot,{"source":native.slots[slot],"target":target.slots[slot],
                                           "target_m":target.rest[j].tolist()})
            row[f"{key}_m"] = positions[i].tolist()
            row[f"{key}_offset_m"] = float(np.linalg.norm(positions[i]-target.rest[j]))
            if slot in rig.foot_frames and slot in target.foot_frames:
                a, b = rig.foot_frames[slot], target.foot_frames[slot]
            elif slot in target.palm_frames and (palm := anatomical_palm(rig,slot)) is not None:
                a, b = palm[0],target.palm_frames[slot]
            else:
                continue
            row[f"{key}_axis_deg"] = float(rotation_error(frame @ rig.bind[i,:3,:3] @ a,target.bind[j,:3,:3] @ b))
    return {"scale":scale,"joints":result}
