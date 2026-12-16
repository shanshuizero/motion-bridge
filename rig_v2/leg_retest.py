"""Compare SDK-read lower-body motion against the same source clip and clock."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fbxpipe.alignment import CHAINS
from fbxpipe.core import FbxFile, fbx_matrix_np, time_from_ticks, ticks_per_second
from fbxpipe.library import file_hash
from fbxpipe.solver import angle, perpendicular, unit
from .cli import write_json
from .leg_intent import FORWARD, bend_measure, pelvis_axes
from .spec import definition
from .transfer import rig_record, v2_target


def sample(fbx, take, rig):
    hip = rig.ids["Hips"]
    required = {hip, *(rig.ids[s] for key,chain in CHAINS.items() if key.startswith("leg") for s in chain)}
    with FbxFile(fbx) as file:
        stack = file.take(take)
        clock = file.sample_ticks(stack)
        file.set_stack(stack)
        result = {}
        for index in sorted(required):
            node = file.bone_by_name[rig.skeleton.names[index]].node
            result[index] = np.stack([fbx_matrix_np(node.EvaluateGlobalTransform(time_from_ticks(t))) for t in clock])
        return np.array(clock,dtype=np.int64), result


def measure(rig, data, reference_flex, timestamps):
    mount = pelvis_axes(rig,data[rig.ids["Hips"]][:,:3,:3])
    results, arrays = {}, {}
    for key,chain in CHAINS.items():
        if not key.startswith("leg"):
            continue
        ids = [rig.ids[s] for s in chain]
        transforms = [data[i] for i in ids]
        pts = np.stack([m[:,:3,3] for m in transforms],axis=1)
        rest = rig.rest[ids]
        chord = unit(rest[2]-rest[0]) @ rig.basis
        pole = unit(perpendicular(FORWARD,chord))
        _,directions,yaw,flex = bend_measure(pts,mount,chord,pole)
        flex, yaw = np.degrees(flex),np.degrees(yaw)
        jumps = angle(directions[1:],directions[:-1])
        stable = flex >= 7.
        pairs = stable[1:] & stable[:-1]
        flex_src = reference_flex[key]
        amplitudes = lambda seq: float(np.ptp(np.percentile(seq,[5,95])))
        shin = transforms[0][:,:3,:3].swapaxes(-1,-2) @ transforms[1][:,:3,:3]
        change = shin[:-1].swapaxes(-1,-2) @ shin[1:]
        shin_steps = np.degrees(np.arccos(np.clip((np.trace(change,axis1=-2,axis2=-1)-1.)/2.,-1.,1.)))
        edge = np.linalg.norm(np.diff(pts,axis=1),axis=-1)
        step_max = np.argmax(np.where(pairs,jumps,-1.)) + 1 if pairs.any() else None
        results[key] = {
            "bent_pairs":int(pairs.sum()),
            "max_pole_step_deg_on_bent_pairs":float(jumps[pairs].max(initial=0.)),
            "max_pole_step_frame":int(step_max) if step_max is not None else None,
            "max_pole_step_time_s":float(timestamps[step_max]) if step_max is not None else None,
            "pole_steps_gt_30_deg":int(np.sum(pairs&(jumps>30.))),
            "pole_steps_gt_60_deg":int(np.sum(pairs&(jumps>60.))),
            "rear_facing_knee_frames":int(np.sum(stable&(np.abs(yaw)>90.))),
            "max_abs_pole_yaw_deg":float(np.max(np.abs(yaw))),
            "knee_flexion_mae_deg":float(np.mean(np.abs(flex_src-flex))),
            "knee_flexion_p95_error_deg":float(np.percentile(np.abs(flex_src-flex),95)),
            "knee_flexion_time_correlation":float(np.corrcoef(flex_src,flex)[0,1]),
            "knee_flexion_range_deg":[float(flex.min()),float(flex.max())],
            "knee_flexion_central_90pct_amplitude_deg":{"source":amplitudes(flex_src),"target":amplitudes(flex)},
            "max_knee_local_rotation_step_deg":float(np.max(shin_steps)),
            "max_segment_length_error_m":float(np.abs(edge-np.linalg.norm(np.diff(rest,axis=0),axis=1)).max()),
        }
        arrays.update({f"{key}_yaw_deg":yaw,f"{key}_flexion_deg":flex,f"{key}_pole_step_deg":np.r_[0.,jumps],
                       f"{key}_shin_step_deg":np.r_[0.,shin_steps],f"{key}_bent":stable})
    return results, arrays


def check(before, after):
    baseline = json.loads((before/"quality.json").read_text(encoding="utf-8"))
    revised = json.loads((after/"quality.json").read_text(encoding="utf-8"))
    if baseline["source_sha256"] != revised["source_sha256"] or file_hash(after/"source.fbx") != revised["source_sha256"]:
        raise ValueError("Source files differ")
    if len(revised["takes"]) != 1 or len(baseline["takes"]) != 1:
        raise ValueError("The comparison requires matching single-take files")
    first, second = baseline["takes"][0], revised["takes"][0]
    if first["take"] != second["take"]:
        raise ValueError("Take names differ")
    name = second["take"]
    rig = v2_target(definition())
    ref, a = sample(before/"v2.fbx",name,rig)
    clock, b = sample(after/"v2.fbx",name,rig)
    source_rig = rig_record(after/"source-rig.json")
    original, source = sample(after/"source.fbx",name,source_rig)
    if not np.array_equal(ref,clock) or not np.array_equal(original,clock):
        raise ValueError("Sample clock changed")
    t = clock/ticks_per_second()
    source_flex = {}
    for key,chain in CHAINS.items():
        if key.startswith("leg"):
            a_pos,b_pos,c_pos = (source[source_rig.ids[slot]][:,:3,3] for slot in chain)
            source_flex[key] = angle(b_pos-a_pos,c_pos-b_pos)
    old, oa = measure(rig,a,source_flex,t)
    new, na = measure(rig,b,source_flex,t)
    for leg, actual in new.items():
        assert actual["pole_steps_gt_30_deg"] == actual["rear_facing_knee_frames"] == 0, leg
        assert actual["max_segment_length_error_m"] < 2e-5, leg
        assert actual["knee_flexion_mae_deg"] < old[leg]["knee_flexion_mae_deg"], leg
    fit = lambda row:{k:row["pose"][k] for k in ("after_rms_m","contact_after")}
    result = {"take":name,"frames":len(clock),"duration_s":float(t[-1]-t[0]),
              "source_sha256":revised["source_sha256"],"coordinate_system":"moving target pelvis",
              "bend_confidence_threshold_deg":7.,
              "baseline":old,"revised":new,"baseline_fit":fit(first),"revised_fit":fit(second),
              "sdk_readback":revised["sdk_readback"]}
    write_json(after/"leg-retest.json",result)
    np.savez_compressed(after/"leg-retest.npz",time_s=t, **{"source_"+k+"_flexion_deg":v for k,v in source_flex.items()},
                        **{"before_"+k:v for k,v in oa.items()}, **{"after_"+k:v for k,v in na.items()})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before",type=Path)
    p.add_argument("after",type=Path)
    args = p.parse_args()
    print(json.dumps(check(args.before,args.after),ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
