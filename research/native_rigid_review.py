"""Independent CPU MuJoCo tracking for exported Biped takes. Does not write to FBX."""
import argparse
from types import SimpleNamespace
import json
import math
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation

from product.workflow import read_json,write_json,file_hash
from rig_v2 import native_stable as stable, native_intent
from rig_v2 import native_cleanup as native

BONES = [("Hips",None),("Spine1","Hips"),("SpineB","Spine1"),("SpineC","SpineB"),("Neck","SpineC"),("Head","Neck")]
for side in "LR":
    for child,parent in (("Clavicle","SpineC"),("UpperArm","Clavicle"),("LowerArm","UpperArm"),("Hand","LowerArm"),
                         ("Thigh","Hips"),("Calf","Thigh"),("Foot","Calf")):
        BONES.append((child+"_"+side,parent+("_"+side if parent not in ("Hips","SpineC") else "")))
KEYS = [k for k,_ in BONES]+["Ball_L","Ball_R"]
def vector(x):
    return " ".join(str(float(a)) for a in x)


def make_model(rig,profile,plane,kg,first,ref):
    xml=Element("mujoco",model="motion_bridge_probe")
    SubElement(xml,"compiler",angle="radian")
    SubElement(xml,"option",gravity="0 -9.81 0",timestep=str(1/240),integrator="implicitfast",iterations="30")
    scene=SubElement(xml,"worldbody")
    SubElement(scene,"geom",type="plane",quat="0.70710678 -0.70710678 0 0",size="10 10 .1",
               pos=vector([0,plane,0]),friction=".75 .005 .001",contype="1",conaffinity="2")
    with stable.FbxFile(ref) as f:
        bind=native.source_rig(f)
        rest,xyz=bind.skeleton.fk()
    pos={k:first[rig.ids[k],:3,3] for k in KEYS}
    axes={k:first[rig.ids[k],:3,:3] for k in KEYS}
    nodes={}
    mass=profile["mass"]
    for key,parent in BONES:
        rel=axes[parent].T@(pos[key]-pos[parent]) if parent else np.zeros(3)
        node=SubElement(nodes[parent] if parent else scene,"body",name=key,pos=vector(rel))
        nodes[key]=node
        if parent:
            SubElement(node,"joint",name=key,type="ball",damping="1",armature=".025")
        else:
            SubElement(node,"freejoint",name=key)
        limb=key.split("_")[0]
        fraction={"Hips":.32*mass["torso"],"Spine1":.18*mass["torso"],
                  "SpineB":.20*mass["torso"],"SpineC":.24*mass["torso"],
                  "Clavicle_L":.03*mass["torso"],"Clavicle_R":.03*mass["torso"],
                  "Neck":.15*mass["head"],"Head":.85*mass["head"]}.get(key,mass.get(key))
        attr=dict(mass=str(kg*fraction),contype="2",conaffinity="1",friction=".75 .005 .001")
        end={"Spine1":"SpineB","SpineB":"SpineC","SpineC":"Neck","Clavicle":"UpperArm","Neck":"Head","UpperArm":"LowerArm","LowerArm":"Hand","Thigh":"Calf","Calf":"Foot"}.get(limb)
        if end:
            end+=key[-2:] if "_" in key else ""
            radius=profile["sections"].get(key,{}).get("radius_m",.115 if key.startswith("Spine") else .047)
            SubElement(node,"geom",type="capsule",size=str(radius),
                       fromto=vector([0,0,0,*(axes[key].T@(pos[end]-pos[key]))]),**attr)
        elif limb=="Foot":
            j=bind.ids[key]
            v=xyz[bind.ids["Ball"+key[-2:]]]-xyz[j]
            v[1]=0
            heel=-.32*v
            toe=1.18*v
            heel[1]=toe[1]=.038-xyz[j,1]
            local=rest[j,:3,:3].T
            SubElement(node,"geom",type="capsule",size=".038",fromto=vector([*(local@heel),*(local@toe)]),**attr)
        else:
            SubElement(node,"geom",type="sphere",size=str({"Hips":.107,"Head":.092,"Hand":.043}[limb]),**attr)
    return mj.MjModel.from_xml_string(tostring(xml,encoding="unicode"))


def targets(model,rig,w):
    q=np.zeros((len(w),model.nq))
    q[:,:3]=w[:,rig.ids['Hips'],:3,3]
    for key,parent in BONES:
        rotation=w[:,rig.ids[key],:3,:3]
        if parent:
            rotation=w[:,rig.ids[parent],:3,:3].transpose(0,2,1)@rotation
        address=int(model.joint(key).qposadr[0]) if parent else 3
        q[:,address:address+4]=Rotation.from_matrix(rotation).as_quat()[:,[3,0,1,2]]
    return q


def track(model,rig,w,t,controller=None):
    # Root is unactuated. Compare to the kinematic twin to separate servo
    # tracking drift from the geometric approximation of the articulated proxy.
    data=mj.MjData(model)
    idx=[model.body(k).id for k,_ in BONES]
    joints=[rig.ids[k] for k,_ in BONES]
    poses=targets(model,rig,w)
    v=np.zeros((len(w),model.nv))
    kinematic=[]
    for i,q in enumerate(poses):
        data.qpos[:]=q
        mj.mj_kinematics(model,data)
        kinematic.append(data.xpos[idx].copy())
        if i+1<len(w):
            mj.mj_differentiatePos(model,v[i],float(t[i+1]-t[i]),q,poses[i+1])
    kinematic=np.asarray(kinematic)
    geometry=np.linalg.norm(kinematic-w[:,joints][:,:,:3,3],axis=2)
    kp=np.zeros(model.nv)
    for key,parent in BONES[1:]:
        a=model.joint(key).dofadr[0]
        kp[a:a+3]={"Spine1":500,"SpineB":500,"SpineC":500,"Clavicle":150,"Neck":90,"Head":65,"Thigh":440,"Calf":280,
                     "Foot":120,"UpperArm":135,"LowerArm":90,"Hand":30}[key.split("_")[0]]
    kd=kp*.056
    bounds=kp*.45
    if controller is not None:
        controller.prepare(model,poses,t,kp,kd)
    diff=np.zeros(model.nv)
    goal=np.empty(model.nq)
    err=[]
    root=[]
    depths=[]
    frames=[]
    reset=0
    for i,dt in enumerate(np.diff(t)):
        if i==0 or t[i]-t[reset]>=.25-1e-7:
            reset=i
            mj.mj_resetData(model,data)
            data.qpos[:]=poses[i]
            data.qvel[:]=v[i]
            mj.mj_forward(model,data)
            if controller is not None:
                controller.initialize(model,data,i)
        steps=max(1,int(math.ceil(dt*240-1e-5)))
        model.opt.timestep=dt/steps
        for s in range(steps):
            goal[:]=poses[i]
            mj.mj_integratePos(model,goal,v[i],s*dt/steps)
            mj.mj_differentiatePos(model,diff,1.,data.qpos,goal)
            torque=kp*diff+kd*(v[i]-data.qvel)+data.qfrc_bias
            if controller is not None:
                torque=controller.command(model,data,i,s/steps,torque)
            data.qfrc_applied[6:]=np.clip(torque[6:],-bounds[6:],bounds[6:])
            mj.mj_step(model,data)
            if data.ncon:
                depths.append(max(0.,-float(data.contact.dist.min())))
        mj.mj_kinematics(model,data)
        d=np.linalg.norm(data.xpos[idx]-kinematic[i+1],axis=1)
        err.append(float(np.mean(d)*1000))
        root.append(float(d[0]*1000))
        frames.append(i+1)
        if not np.all(np.isfinite(d)) or any(x.number for x in data.warning):
            raise ValueError("MuJoCo integration warning")
    return dict(p95=float(np.percentile(err,95)),mean=float(np.mean(err)),root=float(np.percentile(root,95)),
                geometric_mm=float(np.mean(geometry)*1000),depth_mm=max(depths,default=0.)*1000,
                peak_frame=frames[int(np.argmax(err))],series=np.round(err,2).tolist())


def inspect(path,prior,ref,kg,controller=None):
    q=read_json(path)
    name=Path(q['source']).stem
    row=q['candidates'][0]['quality']
    old=prior/"qa"/path.parent.name/"quality.json"
    sources={'src':(q['source'],q['source_sha256'])}
    if old.exists():
        base=read_json(old)
        assert base["source_sha256"]==q["source_sha256"] and base["reference_sha256"]==q["reference_sha256"]
        sources['v7']=(base['output'],base['output_sha256'])
    sources['v8']=(q['output'],q['output_sha256'])
    intent=row['contact_intent']
    density=row['samples_per_frame']
    events=[dict(e,start=e['start']/density,stop=(e['stop']-1)/density) for e in intent['events']]
    mass,pads=native_intent.profile(ref)
    if mass['mass']!=row['character']['mass']:
        raise ValueError("Character profile mismatch")
    # Do not infer level changes from either repaired candidate.
    elevations=[e['value']/1000 for e in events if e['kind']=='lower_unknown']
    plane=float(np.median(elevations)) if elevations and not any(e['kind']=='level' for e in events) else 0.
    result=dict(name=name,source=q['source'],sha256=q['source_sha256'],take=q['take'],frames=q['frames'],fps=q['fps'],
                stage=q['export_stage'],outcome=q['outcome'],events=events,plane=plane,reason=q["reason"],versions={})
    stat=ref.stat()
    shapes=stable.reference_profile(str(ref),stat.st_size,stat.st_mtime_ns)[0]
    for label,(fbx,sha) in sources.items():
        assert file_hash(Path(fbx))==sha
        with stable.FbxFile(Path(fbx)) as f:
            if label=='src':
                rig=native.source_rig(f)
                ticks=np.asarray(f.sample_ticks(),dtype=np.int64)
                t=(ticks-ticks[0])/stable.ticks_per_second()
                geo=native.geometry({"proxy_meshes":shapes},rig)
                names=list(rig.skeleton.names)+[rig.slots["Spine1"]+suffix for suffix in ("1","2")]
                rig=SimpleNamespace(skeleton=SimpleNamespace(names=names),ids=dict(rig.ids,SpineB=len(names)-2,SpineC=len(names)-1))
            assert np.array_equal(f.sample_ticks(),ticks) and f.stack.GetName()==q['take']
            w=native.sample(f,f.stack,rig,ticks)
        if label=='src':
            model=make_model(rig,mass,plane,kg,w[0],ref)
        rigid=track(model,rig,w,t,controller)
        if controller is not None:
            rigid['legacy_p95']=track(model,rig,w,t)['p95']
            if label!='src':
                rigid['same_initial_p95']=track(model,rig,w,t,controller.without_preview())['p95']
        feet={s:stable.surface_vertices(w,g) for s,g in geo.items()}
        if label=='src':
            frozen=base['candidates'][0]['quality'] if 'v7' in sources else row
            windows=[(v['side'],v['start'],v['end']+1) for v in frozen.get('windows_before_height',frozen.get('windows',[])) if v['end']>v['start']]
            result['windows']=windows
            world=w
        slip=stable.window_metrics({s:stable.contact_steps(v) for s,v in feet.items()},t,windows)
        jerk=stable.jerk_statistics(stable.knee_curves(w,rig,1),t)
        original=stable.jerk_statistics(stable.knee_curves(world,rig,1),t)
        extra=0
        for side in "LR":
            ids=[rig.ids[j+"_"+side] for j in ("Thigh","Calf","Foot")]
            _,a,u=native.bend_plane(world[:,ids][:,:,:3,3])
            _,b,v=native.bend_plane(w[:,ids][:,:,:3,3])
            good=u&v
            extra+=int(np.sum(good[1:]&good[:-1]&(native.angle(a[1:],a[:-1])<30)&(native.angle(b[1:],b[:-1])>60)))
        measurements=[]
        for event in events:
            side=event['side']
            sel=slice(math.ceil(event['start']),math.floor(event['stop'])+1)
            kind=event['kind']
            if kind=='slide':
                x=w[sel,rig.ids['Hips'],:3,3][:,[0,2]]
                value=np.linalg.norm(x[-1]-x[0])*1000
            elif kind=='roll':
                axis=w[sel,rig.ids['Ball_'+side],:3,3]-w[sel,rig.ids['Foot_'+side],:3,3]
                pitch=np.rad2deg(np.arctan2(axis[:,1],np.linalg.norm(axis[:,[0,2]],axis=1)))
                value=pitch[-1]-pitch[0]
            elif kind=='pad':
                value=np.median(native_intent.pad_height(w[sel],rig,pads,side))*1000
            else:
                value=np.median(feet[side][sel,:,1].min(1))*1000
            measurements.append(round(float(value),3))
        result["versions"][label]=dict(path=str(fbx),sha=sha,rigid=rigid,slip=max(slip,default=None),measurements=measurements,slips=slip,
            jerk_ok=bool(stable.within_jerk_budget(jerk,original+.02)),extra=extra,jerk=float(jerk[0].max()),
            xyz=np.round(w[:,[rig.ids[k] for k in KEYS]][:,:,:3,3]*1000).astype(int).tolist(),
            soles={s:np.round(v[:,:,1].min(1)*1000,2).tolist() for s,v in feet.items()})
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("--kg",type=float,default=75.)
    p.add_argument("--jobs",type=int,default=4)
    args=p.parse_args()
    from concurrent.futures import ProcessPoolExecutor,as_completed
    paths=sorted((args.out/"qa").glob("*/quality.json"))
    first=read_json(paths[0])
    ref=Path(first["reference"])
    assert file_hash(ref)==first["reference_sha256"]
    folder=args.out/"rigid"
    folder.mkdir(exist_ok=True)
    write_json(folder/"profile.json",dict(engine=mj.__version__,mass_kg=args.kg,keys=KEYS,edges=BONES[1:]+[("Ball_"+s,"Foot_"+s) for s in "LR"],
                                      reference=str(ref),**native_intent.profile(ref)[0]))
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        tasks={executor.submit(inspect,path,args.prior,ref,args.kg):path for path in paths}
        for index,future in enumerate(as_completed(tasks),1):
            result=future.result()
            write_json(folder/(result['name']+'.json'),result)
            if index%20==0 or index==len(paths):
                print(index,len(paths),flush=True)


if __name__=="__main__":
    main()

