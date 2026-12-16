"""Repeatable SDK regression on supplied assets. Candidate mappings are local test inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import traceback

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from product.target import fbx_target
from product.workflow import inspect, solve, WORKSPACE, read_json, write_json, file_hash


def quiet(*_):
    pass


def different_proportions(output):
    from product import standards
    from product.workflow import fingerprint
    from fbxpipe.core import FbxFile
    from rig_v2.solve import Pose
    spec=standards.load("builtin")
    pose=Pose(spec)
    for n in pose.parents:
        factor = 1.30 if n.startswith(("forearm_","wrist_")) else .80 if n.startswith(("shin_","ankle_")) else 1.
        pose.local[n][:3,3]*=factor
    pose.evaluate()
    shift=pose.world["ball_l"][1,3]-pose.rest["ball_l"][1,3]
    for n,j in spec["joints"].items():
        p=pose.world[n][:3,3].copy()
        if n!="motion_root":
            p[1]-=shift
        j["reference_position_m"]=p.tolist()
    directory=output/"long_arms_short_legs"
    directory.mkdir(parents=True,exist_ok=True)
    standards.build(spec,directory,"builtin")
    path=directory/standards.FILES["m"]
    with FbxFile(path) as file:
        skeleton=file.canonical_rest_skeleton()
        mapping={n:s for n,s in spec["semantic_slots"].items() if n in skeleton.index}
    profile={"mapping":mapping,"confirmed":True,"fingerprint":fingerprint(skeleton),"root":"motion_root",
             "confirmation_scope":"known_generated_fixture"}
    return fbx_target({"base":output/"running_run_stop/v2","source":path,"profile":profile},directory,quiet)


def run_case(args):
    path,out,mode,baseline = args
    out.mkdir(parents=True,exist_ok=True)
    sha = file_hash(path)
    row = {"source":str(path),"sha256":sha,"fixture":"technical_regression","mode":mode}
    try:
        result = inspect({"source":str(path),"standard_version":"builtin"},out,quiet)
        row.update(takes=result["takes"],joints=len(result["source_skeleton"]["names"]),
                   mapping=result["profile"]["mapping"],diagnostics=result["diagnostics"])
        if mode=="target":
            profile = dict(result["profile"],confirmed=True,confirmation_scope="regression_fixture")
            target = fbx_target({"base":baseline,"source":path,"profile":profile},out,quiet)
            metrics = target["metrics"]
            row.update(readback=target["readback"],attachment_error_m=target["attachment_error_m"],skin=target["skin"],
                       contact=metrics["contact_after"],requested=metrics["requested_contacts"],
                       applied=metrics["contact_windows"],rejected=metrics["rejected_contacts"])
        else:
            dest = out/"v2"
            if not (dest/"preview.json").exists():
                dest.mkdir(exist_ok=True)
                # Exercise the same solve entry point without admitting test guesses to the user's profile cache.
                profile = dict(result["profile"],confirmed=True,confirmation_scope="regression_fixture")
                solve({"source":str(path),"take":result["takes"][0]["name"],"profile":profile},dest,quiet)
            quality = read_json(dest/"quality.json")
            preview = read_json(dest/"preview.json")
            row.update(frames=preview["frames"],held=preview["held"],readback=quality["fbx_readback"],
                       contact=quality["fit"]["pose"]["contact_after"],timing=quality["fit"]["timing"],
                       attachment_error_m=quality["fit"]["max_attachment_error_m"],events=preview["support_events"])
            first,last = {"backwards_walk":(245,260),"walking_shopng_dep_store_long":(790,850)}.get(path.stem,(0,0))
            if last:
                with np.load(dest/"take.umf/motion.npz",allow_pickle=False) as z:
                    spans = {}
                    for side in "LR":
                        key="leg_"+side+"_flexion"
                        for who in ("source","v2"):
                            v=z[who+"_"+key][first:last+1]
                            spans[who+"_"+side] = {"samples":int(np.isfinite(v).sum()),
                                "range_deg":[float(np.nanmin(v)),float(np.nanmax(v))]}
                    row["focus_frames"] = {"first":first,"last_inclusive":last,"knee_flexion":spans}
        row["status"]="verified"
    except Exception:
        row.update(status="failed",error=traceback.format_exc())
    write_json(out/"case.json",row)
    print(row["status"],path,flush=True)
    return row["status"]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("group",choices=["mixamo","fixed","q3","proportions"])
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--repeat",action="store_true",help="Repeat target readbacks or refresh case metrics")
    opts=parser.parse_args()
    output=opts.output.resolve()
    if opts.group=="proportions":
        print(different_proportions(output)["readback"])
        sys.exit(0)
    library=WORKSPACE/"new_animation_lib"
    baseline=output/"running_run_stop"/"v2"
    if opts.group=="mixamo":
        files=sorted((WORKSPACE/"base_joint/mixamo").glob("*.fbx"))
    else:
        rows=read_json(WORKSPACE/"retarget_anims/motion-quality-v2-comparison.json")["paired"]
        files=([library/r["source"] for r in rows] if opts.group=="q3" else
               [library/n for n in ("running/run_stop.fbx","walking_2/backwards_walk.fbx",
                                    "walking_1/walking_shopng_dep_store_long.fbx","07_transitions/ntsc_walk_to_run.fbx",
                                    "ballet/ballet_reference_1_0.fbx")])
    tasks=[]
    for p in files:
        folder=output/(p.parent.name+"_"+p.stem)
        if not opts.repeat and (folder/"case.json").exists() and read_json(folder/"case.json")["status"]=="verified":
            continue
        tasks.append((p,folder,"target" if opts.group=="mixamo" else "source",baseline))
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        statuses=list(pool.map(run_case,tasks))
    sys.exit(int("failed" in statuses))
