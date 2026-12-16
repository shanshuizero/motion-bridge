"""Audit V2 leg geometry, separately reporting foot evidence and actual SDK toe directions."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fbxpipe.core import FbxFile, fbx_matrix_np, q_from_fbx_matrix, time_from_ticks, ticks_per_second
from fbxpipe.solver import angle, matrices, perpendicular, unit
from umf.core import q_to_matrix
from .cli import write_json
from .spec import definition
from .transfer import rig_record, v2_target

UP = np.array([0., 1., 0.])


def sdk_tracks(path, take, names, indices):
    with FbxFile(path) as scene:
        stack = scene.take(take)
        scene.set_stack(stack)
        ticks = np.asarray(scene.sample_ticks(stack))[indices]
        clock = [time_from_ticks(tick) for tick in ticks]
        basis = scene.axis_to_canonical()
        table = {node.GetName():node for node in scene.nodes}
        tracks = {}
        for name in sorted(set(names)):
            raw = [fbx_matrix_np(table[name].EvaluateGlobalTransform(time)) for time in clock]
            p = np.stack(raw)[:,:3,3] @ basis.T * scene.meters_per_unit
            r = np.stack([q_to_matrix(q_from_fbx_matrix(table[name].EvaluateGlobalTransform(time))) for time in clock])
            tracks[name] = p, basis @ r @ basis.T
        return ticks, tracks


def yaw(a,b):
    a,b = unit(perpendicular(a,UP)),unit(perpendicular(b,UP))
    return np.degrees(np.arctan2(np.cross(a,b)@UP,np.sum(a*b,axis=-1)))


def leg(hip,knee,ankle):
    chord = unit(ankle-hip)
    bend = perpendicular(knee-hip,chord)
    pole = unit(bend)
    normal = unit(np.cross(chord,pole))
    ground_direction = unit(np.cross(normal,UP))
    orient = np.sum(ground_direction*pole,axis=-1)
    ground_direction = np.where(orient[:,None]<0.,-ground_direction,ground_direction)
    flexion = angle(knee-hip,ankle-knee)
    valid = (flexion>=7.) & (np.linalg.norm(ground_direction,axis=-1)>.5) & (np.abs(orient)>.1)
    return flexion,pole,normal,ground_direction,valid


def axis_metrics(prefix, forward, normal, knee_heading, valid):
    f = unit(forward)
    seen = valid & (np.linalg.norm(perpendicular(f,UP),axis=-1)>.12)
    values = {
        f"{prefix}_knee_ground_yaw_deg":yaw(knee_heading,f),
        f"{prefix}_knee_plane_deviation_deg":np.degrees(np.arcsin(np.clip(np.sum(f*normal,axis=-1),-1,1))),
    }
    return {key:np.where(seen,value,np.nan) for key,value in values.items()}


def stats(values):
    good = np.isfinite(values)
    if not good.any():
        return {"samples":0}
    d = values[good]
    return {"samples":int(good.sum()),"mean":float(d.mean()),"min":float(d.min()),"max":float(d.max()),
            "abs_p95":float(np.percentile(np.abs(d),95)),"abs_max":float(np.abs(d).max()),
            "abs_peak_sample":int(np.argmax(np.where(good,np.abs(values),-1.)))}


def audit(case, out, first, last):
    out.mkdir(parents=True,exist_ok=True)
    meta = json.loads((case/"quality.json").read_text(encoding="utf-8"))
    job = meta["takes"][0]
    folder = case/job["asset"]
    if first<0 or last<first or last>=job["frames"]:
        raise ValueError("Invalid zero-based inclusive frame range")
    take = job["take"]
    indices = np.arange(first,last+1)
    source_rig = rig_record(case/"source-rig.json")
    target = v2_target(definition())
    raw_nodes = ["Hips", *(s+"_"+side for side in "LR" for s in ("Thigh","Calf","Foot"))]
    raw_names = [source_rig.slots[s] for s in raw_nodes]
    dst_names = [target.slots[s] for s in raw_nodes]
    markers = [n+side.lower() for side in "LR" for n in ("mark_heel_","mark_toe_tip_","ball_")]
    a, raw = sdk_tracks(case/"source.fbx",take,raw_names,indices)
    b, dst = sdk_tracks(case/"v2.fbx",take,dst_names+markers,indices)
    if not np.array_equal(a,b):
        raise ValueError("Source and V2 SDK ticks differ")
    t = a/ticks_per_second()
    with np.load(folder/"solver.npz",allow_pickle=False) as archive:
        latest = {k:archive[k] for k in ("foot_orientation_xyzw","foot_orientation_method","foot_toe_root_count",
                  "foot_toe_fit_confidence","foot_inferred_plant","foot_orientation_valid")}
    with np.load(folder/"leg-intent.npz",allow_pickle=False) as archive:
        planted = archive["refined_inferred_stance"][indices]
        root_y = archive["root_correction_m"][indices,1]
    windows = [w for w in job["pose"]["contact_windows"] if w["start"]<=last and w["end"]>=first]
    points = {"frame_0":indices,"source_time_s":t,"video_time_s":indices/30.,"root_height_correction_m":root_y}
    summary = {"case":str(case.resolve()),"take":take,"frame_range_0_based_inclusive":[first,last],
               "source_time_range_s":[float(t[0]),float(t[-1])],"source_to_v2_leg_scale":job["root_scale_by_leg"],
               "stance_windows":windows,"legs":{}}
    for j,side in enumerate("LR"):
        semantic = [s+"_"+side for s in ("Thigh","Calf","Foot")]
        src = [raw[source_rig.slots[s]] for s in semantic]
        tgt = [dst[target.slots[s]] for s in semantic]
        source_flex,_,source_normal,source_knee,c0 = leg(*(m[0] for m in src))
        target_flex,_,target_normal,target_knee,c1 = leg(*(m[0] for m in tgt))
        stance = planted[:,j]
        strong = latest["foot_orientation_valid"][indices,j].astype(bool)
        est = (source_rig.basis @ matrices(latest["foot_orientation_xyzw"][indices,j]))[:,:,2]
        tracked_proxy = src[2][1] @ source_rig.foot_frames[semantic[-1]][:,2]
        measured = tgt[2][1] @ target.foot_frames[semantic[-1]][:,2]
        heel, toe, ball = (dst[n+side.lower()][0] for n in ("mark_heel_","mark_toe_tip_","ball_"))
        native_local = src[1][1].swapaxes(-1,-2) @ src[2][1]
        native_first = np.broadcast_to(native_local[0],native_local.shape)
        delta = native_first.swapaxes(-1,-2) @ native_local
        native_span = np.degrees(np.arccos(np.clip((np.trace(delta,axis1=-2,axis2=-1)-1.)/2.,-1.,1.)))
        raw_hip = raw[source_rig.slots["Hips"]][0]
        new_hip = dst[target.slots["Hips"]][0]
        norm_scale = job["root_scale_by_leg"]
        seed_turn = target.basis @ matrices(latest["foot_orientation_xyzw"][indices,j])
        target_frame = tgt[2][1] @ target.foot_frames[semantic[-1]]
        q = seed_turn.swapaxes(-1,-2) @ target_frame
        matching = np.degrees(np.arccos(np.clip((np.trace(q,axis1=-2,axis2=-1)-1.)/2.,-1.,1.)))
        signals = {
            "source_knee_flex_deg":source_flex,"v2_knee_flex_deg":target_flex,"knee_flex_delta_deg":target_flex-source_flex,
            "source_kneeplane_valid":c0,"v2_kneeplane_valid":c1,"refined_stance":stance,
            "source_native_ankle_local_change_deg":native_span,"v2_sole_cmd_residual_deg":matching,
            "source_knee_ground_yaw_deg":np.where(c0,yaw(source_rig.basis[:,2],source_knee),np.nan),
            "source_inferred_foot_yaw_deg":yaw(source_rig.basis[:,2],est),
            "v2_knee_ground_yaw_deg":np.where(c1,yaw(target.basis[:,2],target_knee),np.nan),
            "v2_sole_world_yaw_deg":yaw(target.basis[:,2],measured),
            "v2_toe_world_yaw_deg":yaw(target.basis[:,2],toe-heel),
            "source_ankle_height_rel_hips_on_v2_scale_m":(src[2][0][:,1]-raw_hip[:,1])*norm_scale,
            "v2_ankle_height_rel_hips_m":tgt[2][0][:,1]-new_hip[:,1],
            "source_ankle_world_speed_on_v2_scale_mps":np.linalg.norm(np.gradient(src[2][0],t,axis=0),axis=-1)*norm_scale,
            "v2_sole_min_height_m":np.min(np.stack((heel[:,1],toe[:,1],ball[:,1])),axis=0),
            **axis_metrics("source_inferred_sole",est,source_normal,source_knee,c0&strong),
            **axis_metrics("source_uncalibrated_ankle_proxy",tracked_proxy,source_normal,source_knee,c0),
            **axis_metrics("v2_sole",measured,target_normal,target_knee,c1),
            **axis_metrics("v2_toe",toe-heel,target_normal,target_knee,c1),
        }
        for key,value in signals.items():
            points[side+"_"+key] = value
        summary["legs"][side] = {"foot_method":str(latest["foot_orientation_method"][j]),
                                "source_toe_landmark_count":int(latest["foot_toe_root_count"][j]),
                                "actual_source_toe_yaw_observable":bool(latest["foot_toe_root_count"][j]>0),
                                "source_toe_fit_confidence_max":float(latest["foot_toe_fit_confidence"][indices,j].max()),
                                "provisional_plant_frames":int(stance.sum()),
                                "signal_stats":{key:stats(value) for key,value in signals.items() if value.dtype.kind!="b"}}
    for entry in summary["legs"].values():
        for detail in entry["signal_stats"].values():
            if "abs_peak_sample" in detail:
                detail["abs_peak_frame_0"] = first+detail.pop("abs_peak_sample")
    with (out/"frames.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(points)
        writer.writerows(zip(*points.values()))
    np.savez_compressed(out/"angles.npz",**points)
    write_json(out/"measurements.json",summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--first",type=int,default=790)
    parser.add_argument("--last",type=int,default=850)
    opts = parser.parse_args()
    print(json.dumps(audit(opts.case,opts.output,opts.first,opts.last),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
