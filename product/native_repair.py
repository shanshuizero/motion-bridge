"""Offline source-skeleton repair. Both the workbench and the batch CLI use repair_job."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from fbxpipe.core import FbxFile
from rig_v2 import native_cleanup as native
from rig_v2.native_evidence import measure
from rig_v2.mapping import infer, profile_match
from rig_v2.transfer import file_hash


def review(output, record, reason):
    from .workflow import write_json
    record.update(decision="review", reason=reason)
    write_json(output/"quality.json",record)
    return record


def rejected_repair(output, record, reason):
    """Publish a byte-identical reference when a generic write fails validation."""
    source = Path(record["source"])
    relative = "rule-candidate/review-candidate.fbx"
    dest = output/relative
    dest.parent.mkdir(exist_ok=True)
    shutil.copyfile(source,dest)
    if file_hash(dest)!=record["source_sha256"]:
        raise OSError("源动画参考件校验失败")
    message = f"修复校验未通过，保留源动画。{reason}"
    record.update(candidate_file=relative,output_sha256=record["source_sha256"],
                  warnings=[message],outcome="fallback",export_stage="source")
    record["candidates"].append(dict(method="source_reference",accepted=False,reason=message,candidate_file=relative))
    return review(output,record,message)


def inspect_mapping(file, sk, data):
    from .workflow import MODELS, fingerprint, validate_mapping
    profile = data.get("profile")
    if profile:
        if not profile.get("confirmed") or profile.get("fingerprint") != fingerprint(sk):
            raise ValueError("The confirmed profile must match the source reference skeleton")
        mapping = profile["mapping"]
        trace = {"method":"confirmed_profile"}
    else:
        with np.load(MODELS/"joint-ranker-quality-v2.npz",allow_pickle=False) as weights:
            mapping = profile_match(sk, weights)
            trace = {"method":"reviewed_topology"}
            if mapping is None:
                mapping, trace = infer(sk, weights["all_families"], allow_partial=True)
    result = dict(mapping=mapping,trace=trace,fingerprint=fingerprint(sk),confirmed=bool(profile))
    try:
        validate_mapping(sk,mapping)
    except ValueError as exc:
        result["issue"] = str(exc)
    return result


def diagnose_frames(data):
    from fbxpipe.solver import angle
    from rig_v2.kneeling import runs
    findings = []
    for key, valid_key, names in (("poles","pole_valid",("knee","elbow")),
                                  ("forward","axis_valid",("foot","palm"))):
        for s, side in enumerate("LR"):
            for j,name in enumerate(names):
                vectors = data[key][:,s,j]
                mask = (data[valid_key][:,s,j] if key=="poles" else
                        np.full(len(vectors),data[valid_key][s,j,0]))
                # Only isolated out-and-back turns count as this specific defect.
                large = angle(vectors[:-1],vectors[1:]) > 110
                nearby = angle(vectors[:-2],vectors[2:]) < 25
                valid = mask[:-2] & mask[1:-1] & mask[2:]
                for frame in np.flatnonzero(large[:-1]&large[1:]&nearby&valid)+1:
                    findings.append(dict(frame=int(frame),chain=name+"_"+side,
                                         reason="isolated_direction_reversal",evidence=key))
    clock=data["timestamps"]
    scale=float(data.get("feature_scale_m",0.))
    if scale<=0 or len(clock)<7:
        return findings
    # Require a repeated high-frequency reversal on a local chain in addition to large derivatives.
    for col,side in enumerate("LR"):
        for node in ("Calf","LowerArm","Foot","Hand"):
            j=list(data["points"]).index(node)
            if not data["point_valid"][col,j]:
                continue
            velocity=np.diff(data["relative_m"][:,col,j],axis=0)/np.diff(clock)[:,None]/scale
            speed=np.linalg.norm(velocity,axis=1)
            accel=data["acceleration"][:,col,j]-data["acceleration"][:,col,0]
            jerk=data["jerk"][:,col,j]-data["jerk"][:,col,0]
            score=np.linalg.norm(jerk,axis=1)/scale
            reversals=(angle(velocity[:-1],velocity[1:])>115)&(np.minimum(speed[:-1],speed[1:])>.08)
            for a,b in runs(reversals):
                if b-a<3 or clock[b+1]-clock[a]>.25:
                    continue
                band=slice(a+1,b+1)
                if np.max(score[band]) < max(30.,4*np.median(score)) or np.max(np.linalg.norm(accel[band],axis=1))/scale<3:
                    continue
                findings.append(dict(start=a,end=b+2,frame=int(a+1+np.argmax(score[band])),chain=node+"_"+side,
                                     evidence="repeated_reversal",reason="high_frequency_oscillation"))
    return findings


def confirmed_support(annotation, record, rig, world):
    if annotation.get("sha256")!=record["source_sha256"] or annotation.get("take")!=record["take"]:
        raise ValueError("支撑窗的源指纹或 take 不匹配")
    if not annotation.get("reviewer") or annotation.get("status")!="confirmed":
        raise ValueError("支撑窗需要审定者及确认状态")
    intervals=[]
    used=np.zeros((len(world),2),bool)
    for item in annotation["intervals"]:
        values=item["values"]
        if values.get("phase") not in ("flat","forefoot","heel") or values.get("allow_sliding")!=0:
            continue
        a,b=item["start"],item["end"]
        if type(a)!=int or type(b)!=int or not 0<=a<b<=len(world):
            raise ValueError("支撑窗必须是源时钟上的半开区间")
        if b-a<2:
            continue
        if item["side"] not in ("both","L","R"):
            raise ValueError("支撑窗缺少侧别")
        for side in ("LR" if item["side"]=="both" else item["side"]):
            span=used[a:b,"LR".index(side)]
            if span.any():
                raise ValueError("同侧确认支撑窗重叠")
            span[:]=True
            role="Foot" if values["phase"]=="heel" else "Ball"
            j=rig.ids[role+"_"+side]
            intervals.append((side,a,b,j,world[a,j,:3,3].copy(),"confirmed_"+values["phase"]))
    return intervals


def check_protected(source,candidate,take,annotation,mapping):
    """Compare native local matrices on animator-protected samples, including partial chains."""
    from fbxpipe.core import time_from_ticks, q_from_fbx_matrix
    requests=[i for i in annotation["intervals"] if i["values"].get("protected_event")==1
              or i["values"].get("allow_sliding")==1 or i["values"].get("clean")==1]
    measured=0
    with FbxFile(source,motion_only=True) as a,FbxFile(candidate,motion_only=True) as b:
        a.set_stack(a.take(take))
        b.set_stack(b.take(take))
        ticks=a.sample_ticks()
        for item in requests:
            start,end=item["start"],item["end"]
            if not 0<=start<end<=len(ticks) or item["side"] not in ("L","R","both"):
                raise ValueError("Invalid protection range")
            for name,slot in mapping.items():
                if item["side"]!="both" and not slot.endswith("_"+item["side"]):
                    continue
                for frame in range(start,end):
                    t=time_from_ticks(ticks[frame])
                    ma=a.bone_by_name[name].node.EvaluateLocalTransform(t)
                    mb=b.bone_by_name[name].node.EvaluateLocalTransform(t)
                    position=np.linalg.norm(np.array(tuple(ma.GetT())[:3])-tuple(mb.GetT())[:3])*a.meters_per_unit
                    degrees=np.rad2deg(2*np.arccos(np.clip(abs(q_from_fbx_matrix(ma)@q_from_fbx_matrix(mb)),0,1)))
                    if position>.00001 or degrees>.01:
                        raise ValueError(f"Protected local pose changed at {name}, frame {frame}")
                    measured+=1
    return measured


def _rule_job(data, output, progress):
    from .workflow import write_json
    source = Path(data["source"]).resolve(strict=True)
    if source.suffix.lower() != ".fbx":
        raise ValueError("Native cleanup expects an FBX")
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    record = dict(schema="motion-bridge.native-repair@1",source=str(source),source_sha256=file_hash(source),
                  ground_y_m=data.get("ground_y_m"), observations=[], candidates=[])
    scope=data.get("scope","full")
    if scope not in ("full","palms"):
        raise ValueError("Unknown native repair scope")
    record["scope"]=scope
    write_json(output/"job.json",data)
    progress(.05,"读取源 FBX 和动画时钟")
    with FbxFile(source,motion_only=True) as file:
        if len(file.bones) != len(file.bone_by_name):
            return review(output,record,"源骨架含同名关节，需要选择骨架分支")
        animated = [s for s in file.stacks if file.take_ticks(s)[1] > file.take_ticks(s)[0]]
        if not animated or (len(animated)>1 and not data.get("take")):
            return review(output,record,"请选择有效的源 take")
        stack = file.take(data["take"]) if data.get("take") else animated[0]
        if len(file.sample_ticks(stack))<2:
            return review(output,record,"所选 take 没有连续动画采样")
        from .workflow import select_fbx_branch
        sk, _, branches = select_fbx_branch(file.canonical_rest_skeleton(), (data.get("profile") or {}).get("root"))
        if sk is None:
            record["branches"] = branches
            return review(output,record,"请选择源骨架分支")
        profile = inspect_mapping(file,sk,data)
        write_json(output/"profile.json",profile)
        record.update(take=stack.GetName(),fps=str(file.fps_fraction))
        if profile.get("issue"):
            return review(output,record,profile["issue"])
        progress(.2,"测量源骨架关节轨迹、角度和掌足轴")
        evidence = measure(file,stack,sk,profile["mapping"])
        np.savez_compressed(output/"evidence.npz",**evidence,source_sha256=record["source_sha256"])
        from .workflow import ASSETS,WORKSPACE
        from rig_v2.native_forecast import infer_motion
        model_dir=Path(data["forecast"]) if data.get("forecast") else ASSETS/"motion-forecast"
        if data.get("forecast") and not (model_dir/"forecast-report.json").is_file():
            raise FileNotFoundError(model_dir/"forecast-report.json")
        if (model_dir/"forecast-report.json").is_file():
            runtime=ASSETS/"ort-runtime"
            if not runtime.is_dir():
                runtime=WORKSPACE/"work/native-repair-ort310"
            if evidence["feature_scale_m"]>1e-6:
                record["forecast"]=infer_motion(evidence,model_dir,output/"forecast.npz",runtime if runtime.is_dir() else None)
        record.update(frames=len(evidence["ticks"]),axis_sources=evidence["axis_sources"].tolist(),
                      leg_length_m=evidence["leg_length_m"],observations=diagnose_frames(evidence))
        if scope=="palms":
            if not evidence["axis_valid"][:,1,0].all():
                return review(output,record,"双侧掌面缺少独立的指根方向证据")
            observations=[r for r in record["observations"] if r.get("evidence")=="forward" and r["chain"].startswith("palm_")]
            if observations:
                from rig_v2.native_terminals import correct
                with TemporaryDirectory(dir=output) as tmp:
                    stage=Path(tmp)/"palms.fbx"
                    try:
                        quality=correct(source,stage,record["take"],profile["mapping"],observations)
                        with FbxFile(stage,motion_only=True) as replay:
                            new=measure(replay,replay.take(record["take"]),sk,profile["mapping"])
                            for r in diagnose_frames(new):
                                if r.get("evidence")=="forward" and r["chain"].startswith("palm_"):
                                    raise ValueError(f"Unresolved palm reversal at sample {r['frame']}")
                        if data.get("annotation"):
                            annotation=data["annotation"]
                            if (annotation.get("sha256"),annotation.get("take"),annotation.get("status"))!=(record["source_sha256"],record["take"],"confirmed"):
                                raise ValueError("Protection intervals do not identify this source and take")
                            quality["protected_joint_samples"]=check_protected(source,stage,record["take"],annotation,profile["mapping"])
                    except (ValueError,RuntimeError) as exc:
                        return rejected_repair(output,record,str(exc))
                    stage.replace(output/"repaired.fbx")
                record["candidates"].append(dict(method="parent_space_palm_swing",accepted=True,quality=quality))
                record["decision"]="repaired"
            else:
                shutil.copyfile(source,output/"repaired.fbx")
                record.update(decision="unchanged",reason="可测的双侧手掌未发现孤立的前向反转")
            record["output_sha256"]=file_hash(output/"repaired.fbx")
            write_json(output/"quality.json",record)
            return record
        if not .15 <= record["leg_length_m"] <= 2.3 and not data.get("scale_confirmed"):
            return review(output,record,"源文件单位下的腿长超出常见人体范围，请确认角色尺寸后应用米制接触容差")
        if stack.GetMemberCount()!=1:
            return review(output,record,"已记录当前 take 的运动证据。写回需要选择独立动画层。")
        try:
            if data.get("reference") and not data.get("profile"):
                try:
                    rig = native.source_rig(file)
                    write_mapping = None
                except ValueError:
                    rig = native.mapped_source_rig(file,sk,profile["mapping"])
                    write_mapping = profile["mapping"]
            else:
                rig = native.mapped_source_rig(file,sk,profile["mapping"])
                write_mapping = profile["mapping"]
        except ValueError as exc:
            return review(output,record,str(exc))
        if record["ground_y_m"] is None:
            return review(output,record,"需要确认水平支撑面的世界 Y 高度（米）")
        if not np.isfinite(float(record["ground_y_m"])):
            raise ValueError("Nonfinite ground height")
        rig.ground_y_m=float(record["ground_y_m"])
        if (data.get("reference") and write_mapping is None and rig.ground_y_m==0
                and len(file.stacks)==1 and not any(n.GetMesh() for n in file.nodes)
                and not any(data.get(key) for key in ("annotation","allow_sliding","candidate_model","verified_report"))
                and not any(r.get("reason") for r in record["observations"])):
            return _stable_biped_job(source,output,data["reference"],record,progress)
        ticks = evidence["ticks"]
        w = native.sample(file,stack,rig,ticks)
        spec = native.foot_shapes(rig,w)
        shoes,_ = native.bind_profile(data.get("reference"),rig)
        if shoes:
            spec["proxy_meshes"] = shoes
        geo = native.geometry(spec,rig)
        annotation=data.get("annotation")
        fixed=confirmed_support(annotation,record,rig,w) if annotation is not None else None
        use_fixed=fixed is not None and not data.get("candidate_model")
        windows=fixed if use_fixed else native.low_motion_windows(w,rig,geo,evidence["timestamps"])
        record["support_source"] = "human_confirmed" if use_fixed else "rule_estimate"
        previous=data.get("verified_report")
        if previous is not None and annotation is None:
            from .workflow import read_json
            prior=read_json(Path(previous))
            if isinstance(prior,dict):
                prior=[c["quality"] for c in prior.get("candidates",[]) if c.get("accepted")]
            matches=[p for p in prior if p.get("output_sha256")==record["source_sha256"] and
                     p.get("take")==record["take"] and p.get("frames")==len(w) and
                     p.get("ground")==f"Y={rig.ground_y_m:g}"]
            if len(matches)!=1:
                raise ValueError("Prior readback report does not identify this source, ground and take")
            windows=[]
            for prior_win in matches[0]["after"]["windows"]:
                side=prior_win["side"]
                a,b=prior_win["frames"]
                if side not in ("L","R") or not 0<=a<b<=len(w) or b-a<2:
                    raise ValueError("Invalid prior support interval")
                method=prior_win.get("method","verified_native_sole")
                j=rig.ids[("Foot_" if method=="confirmed_heel" else "Ball_")+side]
                windows.append((side,a,b,j,w[a,j,:3,3].copy(),method))
            record["support_source"]="previous_sdk_readback"
        record["surface_geometry"] = "reference_shoes" if shoes else "estimated_sole"
        penetrations = []
        for side in "LR":
            vertices = native.contact_fit.surface_vertices(w,geo[side])
            floor = vertices[...,1].min(axis=1)
            i = int(np.argmin(floor))
            penetrations.append(float(max(0,-floor[i])))
            record["observations"].append(dict(chain="foot_"+side,frame=i,deepest_penetration_m=penetrations[-1]))
        slips = []
        clearances = []
        for side,start,stop,_,_,method in windows:
            geometry = native.support_geometry(rig,geo,side,method)
            v = native.contact_fit.surface_vertices(w[start:stop],geometry)
            j = (v[1:,:,1]+v[:-1,:,1]).argmin(axis=1)
            dt = np.diff(evidence["timestamps"][start:stop])
            delta = np.diff(v,axis=0)[np.arange(len(j)),j]
            rms = float(np.sqrt(np.mean(np.sum((delta[:,[0,2]]/dt[:,None])**2,axis=1))))
            slips.append(rms)
            clearance=float(v[:,:,1].min(axis=1).max())
            if method.startswith("confirmed_"):
                clearances.append(clearance)
            record["observations"].append(dict(chain="foot_"+side,start=start,end=stop,method=method,
                                               max_clearance_m=clearance,support_rms_mps=rms))
        flips = any(x.get("reason") for x in record["observations"])
        if not windows and not flips and max(penetrations)<.001 and annotation is None:
            return review(output,record,"没有可验证的支撑窗，请确认腾空或提供接触标注")
        if previous and record["support_source"]=="previous_sdk_readback":
            certified=native.metrics(file,stack,rig,geo,windows,ticks,w,64)
            record["source_readback"]=certified
            slips=[row["rms_mps"] for row in certified["windows"]]
            clearances=[row["max_clearance_mm"]*.001 for row in certified["windows"] if row["method"].startswith("confirmed_")]
            penetrations=[-certified[s]["min_proxy_mm"]*.001 for s in "LR"]
        if not flips and max(penetrations)<.001 and max(slips,default=0.)<=.05 and max(clearances,default=0.)<=.005:
            shutil.copyfile(source,output/"repaired.fbx")
            record.update(decision="unchanged",reason="当前可测项均在阈值内",output_sha256=file_hash(output/"repaired.fbx"))
            if record["output_sha256"] != record["source_sha256"]:
                raise OSError("FBX copy hash mismatch")
            write_json(output/"quality.json",record)
            return record
    if data.get("allow_sliding"):
        return review(output,record,"此动作允许主动滑行，请标注需要保护的帧段")
    progress(.5,"在源层级计算修复候选并逐帧回读")
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)/source.name
        try:
            result = native.render(source,stage,data.get("reference"),mapping=write_mapping,take=record["take"],
                                   support=windows if record["support_source"]!="rule_estimate" else None,ground_y_m=rig.ground_y_m)
            with FbxFile(stage,motion_only=True) as replay:
                after = measure(replay,replay.take(record["take"]),replay.canonical_rest_skeleton(),profile["mapping"])
                remaining = diagnose_frames(after)
            if any(r.get("evidence")=="forward" for r in remaining):
                from rig_v2.native_terminals import correct
                corrected = Path(tmp)/"terminal-correction.fbx"
                result["terminal_correction"] = correct(stage,corrected,record["take"],profile["mapping"],remaining)
                with FbxFile(corrected,motion_only=True) as replay:
                    st = replay.take(record["take"])
                    after = measure(replay,st,replay.canonical_rest_skeleton(),profile["mapping"])
                    remaining = diagnose_frames(after)
                    updated = native.sample(replay,st,rig,ticks)
                    qc = native.metrics(replay,st,rig,geo,windows,ticks,updated,64)
                    if min(qc[s]["min_proxy_mm"] for s in "LR")<0 or any(r["rms_mps"]>.05 or
                            r["method"].startswith("confirmed_") and r["max_clearance_mm"]>5. for r in qc["windows"]):
                        raise ValueError("Terminal correction violates the solved contact")
                    result["after"] = qc
                corrected.replace(stage)
                result["output_sha256"] = file_hash(stage)
            if remaining:
                record["remaining"]=remaining
                raise ValueError("掌足或膝肘仍有孤立反转")
            if annotation:
                result["protected_joint_samples"]=check_protected(source,stage,record["take"],annotation,profile["mapping"])
        except (ValueError,RuntimeError) as exc:
            return rejected_repair(output,record,str(exc))
        stage.replace(output/"repaired.fbx")
    record["candidates"].append(dict(method="rule",accepted=True,quality=result))
    record.update(decision="repaired",output_sha256=result["output_sha256"])
    write_json(output/"quality.json",record)
    return record


def _stable_biped_job(source,output,reference,record,progress,legpad=False):
    from rig_v2.native_stable import stable_repair
    from .workflow import write_json
    record.update(reference=str(reference),reference_sha256=file_hash(Path(reference)))
    progress(.5,"读取参考蒙皮，校验换重、单脚支撑与腾空")
    with TemporaryDirectory(dir=output) as tmp:
        stage=Path(tmp)/"candidate.fbx"
        quality=stable_repair(source,stage,reference,legpad=legpad)
        status=quality["status"]
        decision=status if status in ("unchanged","repaired") else "review"
        path=output/("repaired.fbx" if decision!="review" else "rule-candidate/review-candidate.fbx")
        path.parent.mkdir(exist_ok=True)
        stage.replace(path)
    relative=path.relative_to(output).as_posix()
    quality.update(output=relative,source_sha256=record["source_sha256"],output_sha256=file_hash(path),ground="Y=0")
    for name,key in (("before","source_rms_mps"),("after","fit_rms_mps")):
        quality[name]=dict(windows=[dict(side=w["side"],frames=[w["start"],w["end"]+1],
                                        method="observed_native_sole",rms_mps=w.get(key,w["source_rms_mps"]))
                                    for w in quality.get("windows",[])])
        jerk=quality.get("knee_jerk_mps3")
        quality[name]["knee_jerk_p95_mps3"]=max(jerk["source_p95" if name=="before" else "fit_p95"][:2]) if jerk and jerk["measurable"] else None
    candidate=dict(method="source_rotation_stable_biped",accepted=decision!="review",quality=quality,candidate_file=relative)
    record.update(decision=decision,reason=quality["reason"],take=quality["take"],frames=quality["frames"],
                  outcome=quality["outcome"],export_stage=quality["export_stage"],warnings=quality["warnings"],
                  fps=quality["fps"],output_sha256=quality["output_sha256"],candidate_file=relative,
                  support_source="rule_estimate",ground_y_m=0.,candidates=[candidate])
    write_json(output/"quality.json",record)
    return record


def validate_options(data):
    if data.get("legpad_sources") is not None:
        ids=data["legpad_sources"]
        if not data.get("stable_biped") or not isinstance(ids,list) or not all(
                isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x) for x in ids):
            raise ValueError("--legpad-sources requires --stable-biped and a JSON array of source SHA-256 values")
    if data.get("reference"):
        reference=Path(data["reference"]).resolve(strict=True)
        if reference.suffix.lower()!=".fbx" or not reference.is_file():
            raise ValueError("参考蒙皮需要 FBX 文件")
        data={**data,"reference":str(reference)}
    if data.get("stable_biped"):
        if not data.get("reference") or data.get("ground_y_m") not in (None,0.0):
            raise ValueError("Stable Biped contact repair requires reference shoes and a Y=0 ground plane")
        if (data.get("scope","full")!="full" or any(data.get(k) for k in
                ("profile","annotation","take","allow_sliding","candidate_model","verified_report","forecast"))):
            raise ValueError("This mode analyzes a single native Biped take with automatic support windows")
    return data


def repair_job(data, output, progress):
    data = validate_options(data)
    if data.get("stable_biped"):
        from .workflow import write_json
        source=Path(data["source"]).resolve(strict=True)
        output=Path(output)
        output.mkdir(parents=True,exist_ok=True)
        write_json(output/"job.json",data)
        record=dict(schema="motion-bridge.native-repair@1",source=str(source),source_sha256=file_hash(source),observations=[])
        return _stable_biped_job(source,output,data["reference"],record,progress,
                                 record["source_sha256"] in (data.get("legpad_sources") or []))
    result=_rule_job(data,output,progress)
    if data.get("candidate_model"):
        from .native_candidate import trial
        from .workflow import write_json
        output=Path(output)
        try:
            if (data.get("scope","full")!="full" or not result.get("support_source")
                    or data.get("verified_report") or data.get("allow_sliding")):
                raise ValueError("Candidate comparison requires a full mapped take with eligible support geometry")
            candidate=trial(data,output,result)
        except (ValueError, RuntimeError, OSError) as exc:
            candidate=dict(decision="review",reason=str(exc),usage="shadow_contact_trial")
        result["supervised_candidate"]=candidate
        write_json(output/"quality.json",result)
    return result


def main():
    from .native_batch import add_options, run_batch
    parser = argparse.ArgumentParser(description=__doc__, epilog=
        "目录自动批处理。退出码 0 全部通过，1 有待复核，2 失败或未完成，130 用户中断。")
    parser.add_argument("sources",nargs="+",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--profile",type=Path)
    parser.add_argument("--annotation",type=Path,help="Confirmed source-specific support intervals")
    parser.add_argument("--forecast",type=Path,help="Verified ONNX dynamics model folder")
    parser.add_argument("--candidate-model",type=Path,help="Compare a supervised contact candidate on fixed human support windows")
    parser.add_argument("--verified-report",type=Path,help="Re-evaluate the previously verified support intervals by FBX hash")
    parser.add_argument("--take")
    parser.add_argument("--scope",choices=("full","palms"),default="full")
    parser.add_argument("--ground-y-m",type=float)
    parser.add_argument("--reference","--skin-reference",type=Path,help="Skinned FBX with matching foot and toe joints")
    parser.add_argument("--stable-biped",action="store_true",
                        help="Biped COM and bend-plane preserving stance correction with a skinned reference")
    parser.add_argument("--allow-sliding",action="store_true")
    parser.add_argument("--legpad-sources",type=Path,help="JSON list of source SHA-256 hashes wearing the reference Legpad")
    parser.add_argument("--scale-confirmed",action="store_true",help="Use the FBX physical scale for contact tolerances")
    batch_options = add_options(parser)
    args = parser.parse_args()
    from .workflow import read_json
    try:
        data = validate_options(dict(
            legpad_sources=read_json(args.legpad_sources) if args.legpad_sources else None,
            take=args.take,scope=args.scope,ground_y_m=args.ground_y_m,stable_biped=args.stable_biped,
            reference=str(args.reference) if args.reference else None,
            profile=read_json(args.profile) if args.profile else None,allow_sliding=args.allow_sliding,
            scale_confirmed=args.scale_confirmed,annotation=read_json(args.annotation) if args.annotation else None,
            candidate_model=str(args.candidate_model.resolve()) if args.candidate_model else None,
            forecast=str(args.forecast.resolve()) if args.forecast else None,
            verified_report=str(args.verified_report.resolve()) if args.verified_report else None))
        if any(p.is_dir() for p in args.sources) or any(getattr(args,k) is not None for k in batch_options):
            return run_batch(args,data)
    except (OSError,ValueError) as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True,exist_ok=True)
    bad = False
    for source in args.sources:
        src = source.resolve(strict=True)
        dst = args.output/(source.stem+"-"+file_hash(src)[:12])
        if dst.exists():
            raise FileExistsError(f"Output job already exists: {dst}")
        with TemporaryDirectory(dir=args.output) as tmp:
            stage = Path(tmp)/"result"
            result = repair_job(dict(data,source=str(src)),stage,lambda f,s:print(s,flush=True))
            stage.replace(dst)
            bad |= result["decision"]=="review"
            print(result["decision"],dst,flush=True)
    return int(bad)


if __name__=="__main__":
    raise SystemExit(main())

