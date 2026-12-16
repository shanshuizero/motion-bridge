"""Fit thorax-relative neck and shoulder angles using observable cranial landmarks."""
import numpy as np

from fbxpipe.solver import angle, unit
from .spine_intent import rotation_fraction, swings


def frame(up, across):
    y = unit(up)
    x = across-(across*y).sum(axis=-1, keepdims=True)*y
    valid = (np.linalg.norm(up,axis=-1)>1e-7) & (np.linalg.norm(x,axis=-1)>.2*np.linalg.norm(across,axis=-1)+1e-8)
    x = unit(x)
    return np.stack((x,y,np.cross(x,y)),axis=-1), valid


def torso(points, ids):
    return frame(points[:,ids["Neck"]]-points[:,ids["Hips"]],
                 points[:,ids["Clavicle_L"]]-points[:,ids["Clavicle_R"]])


def fit(source,target,clip,world,common,support,beats,cuts,smooth,manual,spec=None):
    slots=("Hips","Spine3","Neck","Head","Clavicle_L","Clavicle_R","UpperArm_L","UpperArm_R")
    report={"valid_frames":0}
    if manual or any(s not in common for s in slots):
        return world,{**report,"reason":"manual_reference_or_incomplete_upper_body"},{}
    src,dst=source.ids,target.ids
    def landmarks(rig):
        head=rig.slots["Head"]
        out=[]
        for side in "LR":
            name=rig.slots.get("Eye_"+side,"eye_"+side.lower())
            if name not in rig.skeleton.index or head not in rig.skeleton.chain(name)[:-1]:
                break
            out.append(rig.skeleton.index[name])
        return out
    se,te=landmarks(source),landmarks(target)
    paired=len(se)==len(te)==2
    if not paired:
        if "HeadEnd" not in src or "HeadEnd" not in dst:
            return world,{**report,"reason":"no_common_cranial_landmark"},{}
        se,te=[src["HeadEnd"]],[dst["HeadEnd"]]
    observed=clip.positions
    points=world[..., :3,3]
    sf,sok=torso(observed,src)
    tf,tok=torso(points,dst)
    srest,srest_ok=torso(source.rest[None],src)
    trest,trest_ok=torso(target.rest[None],dst)
    valid=sok & tok & srest_ok & trest_ok & support[:,[dst[s] for s in slots]].all(axis=1)
    if clip.valid_mask is not None:
        valid &= clip.valid_mask[:,[*(src[s] for s in slots),*se]].all(axis=1)
    sn,tn=src["Neck"],dst["Neck"]
    source_ray=observed[:,se].mean(axis=1)-observed[:,sn]
    target_ray=points[:,te].mean(axis=1)-points[:,tn]
    valid &= (np.linalg.norm(source_ray,axis=1)>1e-7)&(np.linalg.norm(target_ray,axis=1)>1e-7)
    # Smooth unit directions, bounded to a two-degree chord at the original sample times.
    edges=np.unique(np.r_[cuts,np.flatnonzero(np.diff(valid))+1]).astype(int)
    ray=smooth(unit(source_ray)[:,None],clip.time,valid[:,None],beats,edges,cap_m=2*np.sin(np.deg2rad(1.)))[:,0]
    carry=tf@sf.transpose(0,2,1)
    if paired:
        source_face,good_s=frame(ray,observed[:,se[0]]-observed[:,se[1]])
        target_face,good_t=frame(target_ray,points[:,te[0]]-points[:,te[1]])
        valid &= good_s & good_t
        desired_face=carry@source_face
        # Align rest-relative facial frames when their forward landmarks are compatible.
        # Some estimated T-poses put the eyes behind the neck. Use measured
        # neck-to-eyes angles in the moving thorax frame in that case.
        sr,sv=frame(source.rest[se].mean(axis=0)-source.rest[sn],source.rest[se[0]]-source.rest[se[1]])
        tr,tv=frame(target.rest[te].mean(axis=0)-target.rest[tn],target.rest[te[0]]-target.rest[te[1]])
        s0=srest[0].T@sr
        t0=trest[0].T@tr
        compatible=bool(sv and tv and angle(s0[:,1],t0[:,1])<30. and s0[2,1]*t0[2,1]>=0.)
        if compatible:
            desired_face=desired_face@s0.T@t0
        goal=desired_face[:,:,1]
        correction=desired_face@target_face.transpose(0,2,1)
        reference="rest_relative_eye_frame" if compatible else "observed_thorax_eye_frame"
    else:
        source_zero=unit((source.rest[se[0]]-source.rest[sn])@srest[0])
        target_zero=unit((target.rest[te[0]]-target.rest[tn])@trest[0])
        source_live=np.einsum("fi,fij->fj",ray,sf)
        goal=(tf@(swings(source_zero,unit(source_live))@target_zero)[...,None])[...,0]
        correction=swings(target_ray,goal)
        reference="rest_relative_crown"
    if not valid.any():
        return world,{**report,"reason":"degenerate_or_missing_observations"},{}
    if not paired:
        # A single crown cannot establish a complete head frame. Reject a
        # neutral calibration that would worsen the observable neck-to-crown line.
        observed_world=ray@(source.basis@target.basis.T)
        raw_before=float(np.percentile(angle(target_ray,observed_world)[valid],95))
        raw_goal=float(np.percentile(angle(goal,observed_world)[valid],95))
        report.update(observed_crown_prior_p95_deg=raw_before,observed_crown_goal_p95_deg=raw_goal)
        if raw_goal>raw_before+2.:
            return world,{**report,"reason":"crown_reference_conflicts_with_observed_posture"},{}
    local,offsets=target.localize(world[..., :3,:3],points)
    def bounded_local(joint, candidate, previous):
        limits=(spec or {}).get("joints",{}).get(target.skeleton.names[joint],{})
        if "reference_rotation_budget_deg" not in limits:
            return candidate
        rest=np.broadcast_to(target.rest_local[joint],candidate.shape)
        def deviation(rot):
            cosine=(np.sum(rest*rot,axis=(1,2))-1.)*.5
            return np.degrees(np.arccos(np.clip(cosine,-1.,1.)))
        limit=np.maximum(deviation(previous),limits["reference_rotation_budget_deg"])
        gain=np.minimum(1.,limit/np.maximum(deviation(candidate),1e-6))
        return rotation_fraction(rest,candidate,gain)
    neck_change=correction[valid]
    identity=np.broadcast_to(np.eye(3),neck_change.shape)
    size=np.degrees(np.arccos(np.clip((np.trace(neck_change,axis1=1,axis2=2)-1)*.5,-1.,1.)))
    gain=np.clip((size-3.)/12.,0.,1.)
    neck_change=rotation_fraction(identity,neck_change,gain*np.minimum(1.,85./np.maximum(size,1e-8)))
    parent=world[valid,target.parents[tn],:3,:3]
    local[valid,tn]=bounded_local(tn,parent.transpose(0,2,1)@neck_change@world[valid,tn,:3,:3],local[valid,tn])
    # Transfer changes of the neck-to-shoulder angle in thorax space. Intersect
    # the resulting ray with the TARGET clavicle sphere to retain the authored attachment.
    shoulder_residual={}
    for side in "LR":
        arm,mount,sa=dst["UpperArm_"+side],dst["Clavicle_"+side],src["UpperArm_"+side]
        if target.parents[arm]!=mount:
            continue
        source_zero=unit((source.rest[sa]-source.rest[sn])@srest[0])
        target_zero=unit((target.rest[arm]-target.rest[tn])@trest[0])
        measured=np.einsum("fi,fij->fj",observed[:,sa]-observed[:,sn],sf)
        observed_dir=unit(measured)
        wanted=swings(source_zero,observed_dir)@target_zero
        # Preserve the side of the shoulder plane while the source remains
        # below its neck. Different clavicle mounts have different neutral elevations.
        if source_zero[1]<-1e-5 and target_zero[1]<0.:
            ceiling=target_zero[1]*np.clip(observed_dir[:,1]/source_zero[1],0.,1.)
            below=(observed_dir[:,1]<0.) & (wanted[:,1]>ceiling)
            if below.any():
                wanted[below,1]=ceiling[below]
                flat=wanted[below][:,[0,2]]
                fallback=np.broadcast_to(target_zero[[0,2]],flat.shape)
                flat=np.where(np.linalg.norm(flat,axis=1,keepdims=True)>1e-8,flat,fallback)
                wanted[np.ix_(below,[0,2])]=unit(flat)*np.sqrt(1.-ceiling[below,None]**2)
        direction=(tf@wanted[...,None])[...,0]
        center=points[:,mount]-points[:,tn]
        prior=points[:,arm]-points[:,mount]
        projection=np.sum(center*direction,axis=1)
        discriminant=np.sum(prior*prior,axis=1)-np.sum(center*center,axis=1)+projection**2
        reach=projection+np.sqrt(np.maximum(discriminant,0.))
        desired=direction*reach[:,None]-center
        use=valid & (reach>1e-7) & (np.linalg.norm(measured,axis=1)>1e-7) & (np.linalg.norm(desired,axis=1)>1e-7)
        if use.any():
            turn=swings(prior[use],desired[use])
            mismatch=angle(points[:,arm]-points[:,tn],direction)
            strength=np.clip((mismatch[use]-3.)/12.,0.,1.)
            rotation=rotation_fraction(np.broadcast_to(np.eye(3),turn.shape),turn,strength)@world[use,mount,:3,:3]
            parent=world[use,target.parents[mount],:3,:3]
            local[use,mount]=bounded_local(mount,parent.transpose(0,2,1)@rotation,local[use,mount])
            actual=parent@local[use,mount]
            local[use,arm]=actual.transpose(0,2,1)@world[use,arm,:3,:3]
            after=center[use]+(actual@offsets[use,arm,:,None])[...,0]
            shoulder_residual[side]={"before_deg":float(np.percentile(mismatch[use],95)),
                                     "after_deg":float(np.percentile(angle(after,direction[use]),95))}
    solved=target.fk(local,offsets)
    solved[~valid]=world[~valid]
    final_ray=solved[...,:3,3][:,te].mean(axis=1)-solved[:,tn,:3,3]
    label="eye_midpoint" if paired else "observed_crown"
    before,after=angle(target_ray,goal),angle(final_ray,goal)
    report.update(landmark=label,reference=reference,valid_frames=int(valid.sum()),shoulder_angle_p95=shoulder_residual,
                  prior_ray_p95_deg=float(np.percentile(before[valid],95)),solved_ray_p95_deg=float(np.percentile(after[valid],95)))
    return solved,report,{"cervical_pose_valid":valid,"cervical_pose_goal_direction":unit(goal),
                         "cervical_pose_before_deg":before,"cervical_pose_after_deg":after}
