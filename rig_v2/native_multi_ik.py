"""Coupled contact IK for native Biped. All distances in metres; time in seconds."""
from pathlib import Path
import numpy as np
from fbxpipe.core import FbxFile,ticks_per_second
from fbxpipe.writer_full import export_scene,write_pose_tracks
from . import native_stable as stable
from . import native_cleanup as native
from .native_contacts import pad_floor
from .native_stance import flight_weight,ease
from .leg_intent import transported


def norm(x):
    return np.linalg.norm(x,axis=-1)


def skew(v):
    x,y,z=v.T
    zero=np.zeros(len(v))
    return np.stack([zero,-z,y,z,zero,-x,-y,x,zero],1).reshape(-1,3,3)


def rotation(v):
    k=skew(v)
    a=norm(v)[:,None,None]/np.pi
    return np.eye(3)+np.sinc(a)*k+.5*np.sinc(.5*a)**2*(k@k)


def limb(p,q,r):
    """Eliminate the knee using two fixed radii and minimal pole transport."""
    axis=native.unit(r-p)
    along=((q-p)*axis).sum(1)
    offset=q-p-axis*along[:,None]
    length=norm(r-p)
    height=norm(offset)
    pole=native.unit(offset)
    u2=norm(q-p)**2
    v2=norm(q-r)**2
    def knee(change):
        ray=r-p+change
        d=np.maximum(norm(ray),1e-8)
        x=(u2-v2+d*d)/(2*d)
        y=np.sqrt(np.maximum(0,u2-x*x))
        direction=ray/d[:,None]
        return p+x[:,None]*direction+y[:,None]*transported(direction,axis,pole)
    h=1e-5
    derivative=np.stack([(knee(e)-knee(-e))/(2*h) for e in h*np.eye(3)],axis=2)
    return knee,derivative,height,length


def contact_tasks(row,soles,t,d,gear):
    """Freeze evidence once, before optimization. Protect authored rolls and slides."""
    n=len(t)
    locked=np.zeros(n,bool)
    for a,b in row.get("airborne_samples",[]):locked[a:b]=True
    if not gear:
        for a,b in row.get("low_support_samples",[]):locked[a:b]=True
    rolls={s:np.zeros(n,bool) for s in "LR"}
    for e in row["contact_intent"]["events"]:
        a,b=e["start"],e["stop"]
        if e["kind"]=="roll":rolls[e["side"]][a:b]=True
        elif e["kind"]!="pad":locked[a:b]=True
    for e in row.get("single_support",{}).get("windows",[]):
        locked[round(d*e["start"]):round(d*e["end"])+1]=True
    windows=[(v["side"],d*v["start"],d*v["end"]+1) for v in row["windows"] if v["end"]>v["start"]]
    tasks={}
    dt=np.median(np.diff(t))
    for s in "LR":
        mask=np.zeros(n,bool)
        for side,a,b in windows:
            if s==side:mask[a:b]=True
        h=soles[s][:,:,1].min(1)
        steps=stable.contact_steps(soles[s])
        speed=norm(steps)/np.diff(t)
        speed=stable.smooth(np.r_[speed[0],speed][:,None],.025/dt)[:,0]
        near=mask&~locked&~rolls[s]&(h>=-.002)&(h<(.036 if gear else .025))&(speed<.44)
        path=np.vstack((np.zeros(2),steps.cumsum(0)))
        target=np.zeros((n,3))
        active=np.zeros(n,bool)
        for a,b in native.runs(near):
            if t[b-1]-t[a]<.072:continue
            active[a:b]=True
            target[a:b,1]=np.clip(.0008-h[a:b],-.028,.001)
            # Local material-point drift. No ankle pivot or yaw is prescribed.
            drift=path[a:b]
            goal=drift.mean(0)-drift
            target[a:b,::2]=stable.trim_vectors(goal,.033)
        tasks[s]=(active,target,h)
    return tasks,windows,locked,rolls


def coupled(old,rig,t,tasks,locked,rolls,pads,mass,vertical=False):
    """12 unknowns per sample: carrier, two ankle offsets, spinal rotation.
    Each contact contributes a Jacobian to the same damped normal equations.
    """
    n=len(t)
    pos=lambda k:old[:,rig.ids[k],:3,3]
    eye=np.broadcast_to(np.eye(12),(n,12,12))
    root=eye[:,:3]
    spine=eye[:,9:]
    prior=np.broadcast_to(.05*np.eye(12),(n,12,12)).copy()
    rhs=np.zeros((n,12))
    def add(J,w,y=None):
        nonlocal prior,rhs
        jt=J.transpose(0,2,1)*np.broadcast_to(w,(n,))[:,None,None]
        prior+=jt@J
        if y is not None:rhs+=(jt@y[:,:,None])[:,:,0]
    add(root,1.)
    add(spine,.65)
    base=pos("Spine1")
    def upper(key):
        return root-skew(pos(key)-base)@spine
    for key in ("Neck","Head","Hand_L","Hand_R"):
        add(upper(key),np.where(pos(key)[:,1]<.15,28.,.45))
    com=mass["torso"]*(.52*root+.48*upper("Neck"))+mass["head"]*upper("Head")
    gate=flight_weight(t,locked,.085)
    chains={}
    pad_rows=[]
    for i,s in enumerate("LR"):
        h,k,f=[pos(name+"_"+s) for name in ("Thigh","Calf","Foot")]
        calc,j,height,length=limb(h,k,f)
        chains[s]=(h,k,f,calc,height,length)
        gate*=ease((height-.017)/.036)*ease((length-.09)/.1)
        end=eye[:,3+i*3:6+i*3]
        relative=end-root
        knee=root+j@relative
        active,target,low=tasks[s]
        add(knee-root,1.1)
        add(relative,.65)
        add(end,np.where(active,45.,np.where(rolls[s],150.,5.)),target)
        if vertical:
            add(end[:,::2],1.e6)
        add(end[:,1:2],np.where(active,65.,16.),target[:,1:2])
        for a,b in (("UpperArm","LowerArm"),("LowerArm","Hand"),("Hand","Hand")):
            com=com+mass[a+"_"+s]*(.56*upper(a+"_"+s)+.44*upper(b+"_"+s))
        com=com+mass["Thigh_"+s]*(.56*root+.44*knee)+mass["Calf_"+s]*(.56*knee+.44*end)+mass["Foot_"+s]*end
        if s in pads:
            # Derivative of the lowest skinned vertex, including blend weights.
            jac=np.zeros((n,1,12))
            for name,anchor,J,ray,D in (("Thigh",h,root,k-h,knee-root),
                                         ("Calf",k,knee,f-k,end-knee),("Foot",f,end,None,None)):
                part=pads[s]["links"].get(name)
                if part is None:continue
                weight=part[:,3,None,None]
                jac+=weight*J[:,1:2]
                if ray is not None:
                    omega=(skew(ray)@D)/np.maximum(norm(ray)[:,None,None]**2,1e-8)
                    arm=part[:,:3]-anchor*part[:,3,None]
                    jac-=(skew(arm)@omega)[:,1:2]
            y=pads[s]["height"]
            add(jac,np.where(y<.009,620.,0.),np.clip(.00095-y,-.001,.001)[:,None])
            pad_rows.append((jac[:,0],y))
    add(com,1.7)
    x=np.linalg.solve(prior,rhs[:,:,None])[:,:,0]
    dt=np.median(np.diff(t))
    x=stable.smooth(x,(.060 if vertical else .032)/dt)*gate[:,None]
    if vertical:
        x[:,[3,5,6,8]]=0.
    for i,s in enumerate("LR"):
        x[:,3+3*i:6+3*i]*=flight_weight(t,rolls[s],.06)[:,None]
    # Projection after filtering keeps the active contact from moving through the plane.
    for _ in range(3):
        for i,s in enumerate("LR"):
            j=4+3*i
            low=tasks[s][2]
            x[:,j]=np.maximum(x[:,j],np.minimum(0.,.00045-low))
        for jac,y in pad_rows:
            # Adjust the carrier first, leaving the separate shoe targets intact.
            need=np.maximum(np.minimum(0.,.00045-y)-np.sum(jac*x,1),0.)
            scale=np.maximum(np.sum(jac[:,:3]**2,1),.01)
            x[:,:3]+=jac[:,:3]*(need/scale)[:,None]
    return x,chains


def articulate(old,rig,chains,x):
    out=old.copy()
    move=x[:,:3]
    rot=rotation(x[:,9:])
    base=old[:,rig.ids["Spine1"],:3,3]
    for key,j in rig.ids.items():
        if key=="Hips":
            out[:,j,:3,3]+=move
        elif not key.startswith(("Thigh_","Calf_","Foot_","Ball_","Toe_")):
            out[:,j,:3,:3]=rot@old[:,j,:3,:3]
            out[:,j,:3,3]=base+move+np.einsum("nij,nj->ni",rot,old[:,j,:3,3]-base)
    for i,s in enumerate("LR"):
        h,k,f,calc,height,length=chains[s]
        off=x[:,3+3*i:6+3*i]
        b=calc(off-move)+move
        still=norm(off-move)<1e-9
        b[still]=(k+move)[still]
        a,c=h+move,f+off
        if np.any(norm(c-a)>np.maximum(length,norm(h-k)+norm(f-k)-.003)+1e-7):
            raise ValueError("腿部伸展余量不足")
        hi,ki=[rig.ids[v+"_"+s] for v in ("Thigh","Calf")]
        out[:,hi,:3,3]=a
        out[:,ki,:3,3]=b
        out[:,hi,:3,:3]=native.fk_intent.aim(k-h,b-a,old[:,hi,:3,:3])
        out[:,ki,:3,:3]=native.fk_intent.aim(f-k,c-b,old[:,ki,:3,:3])
        for role in ("Foot","Ball","Toe"):
            idx=rig.ids.get(role+"_"+s)
            if idx is not None:out[:,idx,:3,3]+=off
    return out

def contact_metrics(soles,t,tasks):
    result={}
    for s,(active,_,_) in tasks.items():
        y=soles[s][:,:,1].min(1)
        use=active[:-1]&active[1:]
        if not use.any():continue
        v=norm(stable.contact_steps(soles[s]))/np.diff(t)
        result[s]=dict(count=int(use.sum()),rms=float(np.sqrt(np.mean(v[use]**2))),
                       height_mm=float(np.mean(abs(y[active]))*1000),
                       max_mm=float(np.max(abs(y[active]))*1000))
    return result


def validate(old,new,rig,t,d,budget,locked):
    jerk=stable.jerk_statistics(stable.knee_curves(new,rig,d),t[::d])
    if not stable.within_jerk_budget(jerk,budget+.02):raise ValueError("膝关节 jerk 超限")
    diff=norm(new[:,:,:3,3]-old[:,:,:3,3])
    if diff[locked].max(initial=0.)>.0001:raise ValueError("影响受保护接触段")
    upper=diff[:,[rig.ids[k] for k in ("Hips","Neck","Head","Hand_L","Hand_R")]]
    if upper.max()>.016:raise ValueError("上身偏移超过 16 mm")
    peak=0.
    for s in "LR":
        ids=[rig.ids[k+"_"+s] for k in ("Thigh","Calf","Foot")]
        a,b=old[:,ids][:,:,:3,3],new[:,ids][:,:,:3,3]
        if abs(norm(np.diff(a,axis=1))-norm(np.diff(b,axis=1))).max()>.0001:
            raise ValueError("骨长变化")
        chord,pole,u=native.bend_plane(a)
        ray,bend,v=native.bend_plane(b)
        if (u&~v).any():raise ValueError("膝平面可测性下降")
        if np.max(native.angle(transported(ray,chord,pole)[u],bend[u]),initial=0.)>.25:
            raise ValueError("膝平面方向变化")
        delta=np.einsum("...ij,...ij->...",old[:,ids,:3,:3],new[:,ids,:3,:3])
        offset=np.degrees(np.arccos(np.clip((delta-1.)/2,-1.,1.)))
        peak=max(peak,float(offset.max()))
        if peak>5. or offset[:,2].max()>.02:raise ValueError("腿部旋转变化超限")
    return jerk,float(upper.max()*1000),peak


def shoe_regions(skin):
    regions={}
    for side in "LR":
        parts=[]
        for groups,total in skin:
            selected=[g for g in groups if "_"+side+"_" in g[1]]
            if not selected:continue
            weights=np.zeros_like(total)
            for _,_,indices,local,_ in selected:
                weights[indices]+=local[:,3]
            parts.append((selected,weights))
        if not parts:
            raise ValueError("缺少独立鞋底蒙皮信息")
        regions[side]=parts
    return regions


def shoe_guard(old,new):
    for s in "LR":
        if not np.isfinite(new[s]).all() or np.any(new[s]<np.minimum(-.0005,old[s]-.00005)):
            raise ValueError(s+" 脚局部蒙皮穿透增加")


def joint_pass(path,dest,ref,row,gear):
    if not row.get("windows") or "knee_jerk_mps3" not in row:
        return dict(applied=False,reason="缺少可验证的原始支撑窗")
    if any(e["kind"] in ("lower_unknown","level") for e in row["contact_intent"]["events"]):
        return dict(applied=False,reason="支撑面高度待校准")
    stat=ref.stat()
    shapes,_,skin=stable.reference_profile(str(ref),stat.st_size,stat.st_mtime_ns)
    with FbxFile(path) as f:
        rig=native.source_rig(f)
        frames=np.asarray(f.sample_ticks(),dtype=np.int64)
        d=row["samples_per_frame"]
        ticks=np.r_[(frames[:-1,None]+np.diff(frames)[:,None]*np.arange(d)//d).ravel(),frames[-1]]
        t=(ticks-ticks[0])/ticks_per_second()
        geo=native.geometry({"proxy_meshes":shapes},rig)
        old=native.sample(f,f.stack,rig,ticks)
        def feet(w):return {s:stable.surface_vertices(w,g) for s,g in geo.items()}
        soles=feet(old)
        tasks,windows,locked,rolls=contact_tasks(row,soles,t,d,gear)
        before=contact_metrics(soles,t,tasks)
        if not before:return dict(applied=False,reason="无独立近地支撑证据")
        spans=[dict(side=s,start=int(a),stop=int(b)) for s,(active,*_) in tasks.items()
               for a,b in native.runs(active)]
        pads={}
        if gear:pad_floor(f,ref,ticks,pads)
        budget=np.array([row["knee_jerk_mps3"]["source_"+k] for k in ("p95","peak")])
        def slips(v,stride):
            ws=[(s,a//stride,(b-1)//stride+1) for s,a,b in windows]
            return np.array(stable.window_metrics({s:stable.contact_steps(q[::stride]) for s,q in v.items()},t[::stride],ws))
        initial={i:slips(soles,i) for i in (1,d)}
        regions=shoe_regions(skin)
        reference_y={s:stable.skin_floor(f,rig,old,ticks,g) for s,g in regions.items()}
        def score(v):
            for step,base in initial.items():
                if np.any(slips(v,step)>base+1e-5):raise ValueError("原窗滑移增加")
            result=contact_metrics(v,t,tasks)
            gain=0.
            for s in result:
                y=v[s][:,:,1].min(1)
                if np.any(y<np.minimum(-.00045,tasks[s][2]-.00005)):raise ValueError("鞋底穿透增加")
                new,prior=result[s],before[s]
                if new["rms"]>prior["rms"]+.0001 or new["height_mm"]>prior["height_mm"]+.08:
                    raise ValueError("单侧承重误差增加")
                gain+=prior["height_mm"]-new["height_mm"]+100*(prior["rms"]-new["rms"])
            if gain<.15:raise ValueError("综合收益不足")
            return result
        errors=[]
        best=None
        for vertical in (False,True):
            x,chains=coupled(old,rig,t,tasks,locked,rolls,pads,row["character"]["mass"],vertical)
            # Keep correction above the measured per-foot envelope, including
            # clips where a different frame is far below the nominal floor.
            for i,s in enumerate("LR"):
                j=4+3*i
                x[:,j]=np.maximum(x[:,j],np.minimum(0.,.00035-reference_y[s]))
            for alpha in (1.,.72,.48,.3,.16,.08,.04):
                try:
                    target=articulate(old,rig,chains,x*alpha)
                    validate(old,target,rig,t,d,budget,locked)
                    metrics=score(feet(target))
                    loss=sum(v["height_mm"]+100*v["rms"] for v in metrics.values())
                    if best is None or loss<best[0]:
                        best=loss,x,alpha,target,vertical
                    break
                except ValueError as exc:
                    errors.append(str(exc))
            if best and best[2]>=.72:
                break
        if best is None:
            return dict(applied=False,reason="、".join(dict.fromkeys(errors)),before=before,spans=spans)
        _,x,alpha,target,vertical=best
        basis=f.axis_to_canonical()
        stable.write_center(f,rig,ticks,alpha*x[:,:3])
        tracks={}
        for role in ["Spine1"]+[k+"_"+s for s in "LR" for k in ("Thigh","Calf","Foot")]:
            name=rig.slots[role]
            pose=target[:,rig.ids[role]].copy()
            pose[:,:3,:3]=basis.T@pose[:,:3,:3]@basis
            pose[:,:3,3]=pose[:,:3,3]@basis/f.meters_per_unit
            tracks[name]=(f.bone_by_name[name].node,pose)
        write_pose_tracks(f.scene,f.stack.GetMember(0),ticks,tracks,translation_nodes=set(),replace_interval=True)
        export_scene(f.manager,f.ios,f.scene,dest)
        with FbxFile(dest) as b:
            stable.check_clock(f,b)
            new=native.sample(b,b.stack,rig,ticks)
            if not np.isfinite(new).all() or np.max(abs(new-target))>.00015:
                raise ValueError("联合求解与 SDK 回读姿势不符")
            jerk,upper,angle=validate(old,new,rig,t,d,budget,locked)
            verts=feet(new)
            after=score(verts)
            pad_mm=None
            if gear:
                actual=pad_floor(b,ref,ticks)[0]
                previous=np.minimum(pads["L"]["height"],pads["R"]["height"])
                pad_mm=float(1000*actual.min())
                if pad_mm<-.5 or np.max(actual[previous<=.003],initial=0.)>.005:
                    raise ValueError("护具回读穿地或丢失支撑")
            actual_y={s:stable.skin_floor(b,rig,new,ticks,g) for s,g in regions.items()}
            shoe_guard(reference_y,actual_y)
            skinned=np.minimum(actual_y["L"],actual_y["R"])
            if skinned.min()*1000<min(-.5,row["skin_min_after_mm"]-.1):
                raise ValueError("鞋底蒙皮穿透增加")
            updated=[]
            for w,(s,a,z),rms in zip(row["windows"],windows,slips(verts,1)):
                h=verts[s][a:z,:,1].min(1)*1000
                updated.append(dict(w,fit_rms_mps=float(rms),clearance_p50_mm=float(np.median(h)),clearance_max_mm=float(h.max())))
            row.update(windows=updated,skin_min_after_mm=float(skinned.min()*1000),
                       min_after_mm=float(1000*min(v[:,:,1].min() for v in verts.values())))
            row["knee_jerk_mps3"].update(fit_p95=jerk[0].tolist(),fit_peak=jerk[1].tolist())
            return dict(applied=True,spans=spans,before=before,after=after,strength=alpha,pad_mm=pad_mm,vertical=vertical,
                        max_upper_mm=upper,max_leg_deg=angle,rejected=errors,
                        pelvis_mm=float(norm(alpha*x[:,:3]).max()*1000),spine_deg=float(np.rad2deg(norm(alpha*x[:,9:]).max())))

