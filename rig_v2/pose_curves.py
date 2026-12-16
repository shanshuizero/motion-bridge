"""Decompose whole-body pose and movement arcs on the common SDK sample clock."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fbxpipe.solver import angle, derivatives, matrices
from .angle_audit import yaw
from .cli import write_json
from .spec import definition
from .transfer import rig_record

EDGES = (("Head","Neck"),("Neck","Chest"),("Chest","Hips"),
         *((a+"_"+s,b+"_"+s) for s in "LR" for a,b in (
             ("Clavicle","UpperArm"),("UpperArm","LowerArm"),("LowerArm","Hand"),
             ("Thigh","Calf"),("Calf","Foot"))),
         *((b,a+"_"+s) for s in "LR" for b,a in (("Chest","Clavicle"),("Hips","Thigh"))))


def extract(case, out, first=790, last=850):
    rig = rig_record(case/"source-rig.json")
    folder = case/"000.umf"
    quality = json.loads((folder/"quality.json").read_text(encoding="utf-8"))
    scale = quality["root_scale_by_leg"]
    with np.load(folder/"native.npz",allow_pickle=False) as x:
        times, source_names, source = x["time"], x["names"].tolist(), x["positions_m"]
        src_rot = matrices(x["rotation_xyzw"][:,rig.ids["Hips"]])
    with np.load(folder/"v2.npz",allow_pickle=False) as x:
        v2_names, world = x["names"].tolist(), x["world_m"]
        if not np.array_equal(times,x["time"]):
            raise ValueError("Unmatched source/V2 clocks")
    if not 0<=first<last<len(times):
        raise ValueError("Invalid inclusive pose window")
    with np.load(folder/"leg-intent.npz",allow_pickle=False) as x:
        plants = x["refined_inferred_stance"]
    src_map = dict(rig.slots)
    src_map["Chest"] = next(src_map[k] for k in ("Spine3","Spine2","Spine1") if k in src_map)
    dst_map = {"Hips":"pelvis","Chest":"chest","Neck":"neck_base","Head":"head"}
    for s in "LR":
        for name,bone in zip(("Clavicle","UpperArm","LowerArm","Hand","Thigh","Calf","Foot"),
                             ("clavicle","upper_arm","forearm","wrist","thigh","shin","ankle")):
            dst_map[f"{name}_{s}"] = f"{bone}_{s.lower()}"
    marker_names, marker_points = [], []
    for n,marker in definition()["markers"].items():
        driver = world[:,v2_names.index(marker["parent"])]
        marker_names.append(n)
        marker_points.append(driver[:,:3,3]+driver[:,:3,:3]@marker["local_position_m"])
    target = np.concatenate((world[...,:3,3],np.stack(marker_points,axis=1)),axis=1)
    names = list(dst_map)
    id0 = [source_names.index(src_map[n]) for n in names]
    id1 = [v2_names.index(dst_map[n]) for n in names]
    source_axis = src_rot@rig.bind[rig.ids["Hips"],:3,:3].T@rig.basis
    t_hips = id1[names.index("Hips")]
    target_axis = world[:,t_hips,:3,:3] @ np.asarray(definition()["joints"]["pelvis"]["reference_axes"]).T
    fields = {"time_s":times,"frame_0":np.arange(len(times)),"pose_roles":np.asarray(names),"contact_candidate_lr":plants}
    joint_info = {"names":names,"source_nodes":src_map,"target_nodes":dst_map,"edges":EDGES,
                  "source_to_target_scale":scale,"window_inclusive":[first,last],
                  "kinematic_data":"SDK sampled source and SDK validated V2 FK"}
    metrics = {}
    chosen = slice(first,last+1)
    for which,node_names,data,index,moving,hips,axes in (
            ("source",source_names,source*scale,id0,source_axis,rig.ids["Hips"],rig.basis),
            ("v2",v2_names+marker_names,target,id1,target_axis,t_hips,np.eye(3))):
        ref = (data-data[:,hips:hips+1])@moving
        body = data[:,index]
        mult = {n:body[:,i] for i,n in enumerate(names)}
        fields[f"{which}_point_ids"] = np.asarray(node_names)
        fields[f"{which}_pelvis_relative_points_m"] = ref.astype(np.float32)
        rates = derivatives(ref,times)
        for key,value in rates.items():
            fields[f"{which}_pelvis_frame_{key}"] = value.astype(np.float32)
        velocity, acceleration = rates["velocity_mps"], rates["acceleration_mps2"]
        speed = np.linalg.norm(velocity,axis=-1)
        curvature = np.divide(np.linalg.norm(np.cross(velocity,acceleration),axis=-1),speed**3,
                              out=np.full_like(speed,np.nan),where=speed>.01)
        fields[f"{which}_pelvis_frame_curvature_inv_m"] = curvature.astype(np.float32)
        fields[f"{which}_compare_pose_m"] = ((body-body[:,:1])@axes).astype(np.float32)
        lean = (mult["Head"]-mult["Hips"])@axes
        vals = {"body_line_front_deg":np.degrees(np.arctan2(lean[:,0],lean[:,1])),
                "body_line_side_deg":np.degrees(np.arctan2(lean[:,2],lean[:,1])),
                "shoulder_vs_pelvis_yaw_deg":yaw(mult["Thigh_L"]-mult["Thigh_R"],
                                                 mult["UpperArm_L"]-mult["UpperArm_R"]),
                "head_neck_chest_flex_deg":angle(mult["Neck"]-mult["Chest"],mult["Head"]-mult["Neck"]),
                "ankle_L_above_R_m":mult["Foot_L"][:,1]-mult["Foot_R"][:,1]}
        for side in "LR":
            h,j,w = (mult[k+"_"+side] for k in ("UpperArm","LowerArm","Hand"))
            th,kn,an = (mult[k+"_"+side] for k in ("Thigh","Calf","Foot"))
            vals[f"elbow_{side}_flex_deg"] = angle(j-h,w-j)
            vals[f"knee_{side}_flex_deg"] = angle(kn-th,an-kn)
            vals[f"wrist_{side}_relative_speed_mps"] = np.linalg.norm(np.gradient(ref[:,index[names.index("Hand_"+side)]],times,axis=0),axis=-1)
            vals[f"ankle_{side}_relative_speed_mps"] = np.linalg.norm(np.gradient(ref[:,index[names.index("Foot_"+side)]],times,axis=0),axis=-1)
        metrics[which] = {}
        for key,value in vals.items():
            fields[f"{which}_{key}"] = value
            change = value[chosen]
            metrics[which][key] = {"min":float(change.min()),"max":float(change.max()),
                                   "peak_frame_0":int(np.argmax(change))+first}
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"full-body-curves.npz",**fields)
    with (out/"pose-curves-790-850.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        rows = {key:value[chosen] for key,value in fields.items()
                if value.ndim==1 and value.shape==(len(times),) and value.dtype.kind in "fiu"}
        writer = csv.writer(handle)
        writer.writerow(rows)
        writer.writerows(zip(*rows.values()))
    write_json(out/"pose-curve-index.json",{**joint_info,"frames":len(times),"focus_window_metrics":metrics})
    return len(times)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--first",type=int,default=790)
    p.add_argument("--last",type=int,default=850)
    a = p.parse_args()
    print(extract(a.case,a.out,a.first,a.last))


if __name__=="__main__":
    main()
