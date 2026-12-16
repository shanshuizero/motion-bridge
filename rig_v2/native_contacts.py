"""Explicit equipment and phase-local COM corrections for a native Biped take."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from fbxpipe.core import FbxFile, time_from_ticks, fbx_matrix_np, ticks_per_second
from fbxpipe.skinning import skinned_meshes
from fbxpipe.writer_full import export_scene
from . import native_cleanup as native
from .native_skin import skin_drivers
from .native_stance import flight_weight


@lru_cache(maxsize=2)
def pad_mesh(path,size,mtime):
    with FbxFile(path) as f:
        found=[(n,m,s) for n,m,s in skinned_meshes(f)
               if "legpad" in n.GetName().lower() and n.GetName().lower().endswith("lod0")]
        if len(found)!=1:
            raise ValueError("需要唯一的 Legpad LOD0 蒙皮")
        n,m,skins=found[0]
        pivot=f.fbx.FbxNode.EPivotSet.eSourcePivot
        geom=f.fbx.FbxAMatrix(n.GetGeometricTranslation(pivot),n.GetGeometricRotation(pivot),n.GetGeometricScaling(pivot))
        points=np.array([tuple(m.GetControlPointAt(i))[:3]+(1.,) for i in range(m.GetControlPointsCount())])
        points=points@fbx_matrix_np(geom).T
        parents={b.name:b.parent for b in f.bones}
        total=np.zeros(len(points))
        groups=[]
        for j in range(skins[0].GetClusterCount()):
            c=skins[0].GetCluster(j)
            idx=np.array(c.GetControlPointIndices(),dtype=int)
            weights=np.array(c.GetControlPointWeights())
            link,bind=f.fbx.FbxAMatrix(),f.fbx.FbxAMatrix()
            c.GetTransformLinkMatrix(link)
            c.GetTransformMatrix(bind)
            local=points[idx]@np.linalg.solve(fbx_matrix_np(link),fbx_matrix_np(bind)).T
            total[idx]+=weights
            groups.append((c.GetLink().GetName(),idx,local*weights[:,None]))
        if np.any(total<=1e-8):
            raise ValueError("存在未蒙皮的护具顶点")
        return groups,total,parents,f.rest_global_matrices(),f.meters_per_unit,f.axis_to_canonical()


def pad_floor(f,reference,ticks,contacts=None):
    ref=Path(reference)
    st=ref.stat()
    groups,total,parents,rest,scale,basis=pad_mesh(str(ref),st.st_size,st.st_mtime_ns)
    if not np.allclose(basis,f.axis_to_canonical()):
        raise ValueError("护具参考轴与源轴不一致")
    drivers,decisions=skin_drivers(f,[k for k,_,_ in groups],rest,parents,scale)
    tracks=[]
    witnesses=[]
    side_ids={s:np.zeros(len(total),bool) for s in "LR"}
    for k,idx,local in groups:
        node,offset=drivers[k]
        chain=f.bone_by_name[node.GetName()]
        if not any(part in node.GetName() for part in ("Twist","Calf","Foot","Thigh")):
            raise ValueError("未找到护具腿部驱动")
        while chain.parent and not chain.name.endswith(("_L_Thigh","_R_Thigh")):
            chain=f.bone_by_name[chain.parent]
        expected="L" if "_L" in k else "R"
        if not chain.name.endswith("_"+expected+"_Thigh"):
            raise ValueError("护具驱动挂接异常 "+k)
        mat=np.stack([fbx_matrix_np(node.EvaluateGlobalTransform(time_from_ticks(int(t)))) for t in ticks])
        tracks.append((idx,local,(basis[1]@mat[:,:3,:]@offset)*scale))
        if contacts is not None:
            side_ids[expected][idx]=True
            role="Thigh" if "Thigh" in k else "Calf" if "Calf" in k else "Foot"
            lookup=np.zeros((len(total),4))
            lookup[idx]=local/total[idx,None]
            witnesses.append((expected,role,lookup,(basis@mat[:,:3,:]@offset)*scale))
        decisions.setdefault(k,dict(driver=node.GetName(),method="direct" if k==node.GetName() else "reference_local"))
    floor=np.empty(len(ticks))
    for a in range(0,len(ticks),48):
        b=min(a+48,len(ticks))
        y=np.zeros((b-a,len(total)))
        for idx,local,track in tracks:
            y[:,idx]+=track[a:b]@local.T
        floor[a:b]=(y/total).min(axis=1)
        if contacts is not None:
            for side,mask in side_ids.items():
                ids=np.flatnonzero(mask)
                if not len(ids):
                    raise ValueError("护具缺少单侧蒙皮")
                heights=y[:,ids]/total[ids]
                vertex=ids[heights.argmin(1)]
                data=contacts.setdefault(side,dict(height=np.empty(len(ticks)),links={}))
                data["height"][a:b]=heights.min(1)
                for s,role,lookup,track in witnesses:
                    if s!=side:continue
                    part=data["links"].setdefault(role,np.zeros((len(ticks),4)))
                    part[a:b,:3]+=np.einsum("nij,nj->ni",track[a:b],lookup[vertex])
                    part[a:b,3]+=lookup[vertex,3]
    return floor,dict(vertices=len(total),drivers=decisions)

def solve_offsets(t,steps,windows,locked,pad,admissible):
    """Resolve vertical clearance first. Keep edits local to each support interval."""
    from .native_stable import window_metrics
    move=np.zeros((len(t),3))
    if pad is not None and pad.min()<0:
        depth=np.maximum(.0006-pad,0.)
        if depth.max()>.09:
            raise ValueError("护具深度超过 90 mm，需校准绑定与支撑面")
        # Smooth only the penetration, then add the clearance residual locally.
        # Widen the kernel only when the original knee jerk budget requires it.
        for width in (1/120,1.75/120,2.5/120,3.5/120,.045,.070,.1,.14,.2,.28):
            from .native_stable import smooth
            dt=np.median(np.diff(t))
            base=smooth(depth[:,None],width/dt)[:,0]
            radius=max(1,round(.025/dt))
            residual=np.maximum(0.,depth-base)
            env=np.lib.stride_tricks.sliding_window_view(np.pad(residual,radius,mode="edge"),2*radius+1).max(axis=1)
            y=np.maximum(depth,base+smooth(env[:,None],.015/dt)[:,0])
            move[:,1]=y
            if y.max()<.09 and admissible(move):
                break
        else:
            move[:,1]=0.
    limits=np.array(window_metrics(steps,t,windows))
    gate=flight_weight(t,locked,.105)
    best=limits
    # Evaluate entire overlapping windows, not only the free part being edited.
    for j in np.argsort(-limits):
        side,a,b=windows[j]
        if best[j]<.05 or b-a<4:
            continue
        # A fixed fade can leak a tiny correction into the next stationary
        # window and veto an otherwise independent support. Try the actual gap.
        gap=min([.18]+[t[a]-t[hi-1] for _,lo,hi in windows if hi<=a]
                +[t[lo]-t[b-1] for _,lo,hi in windows if lo>=b])
        fades=(.25,.18,gap) if .075<=gap<.18 else (.25,.18)
        for seconds in fades:
            distance=np.maximum(t[a]-t,t-t[b-1])
            u=np.clip(1-distance/seconds,0.,1.)
            blend=u**3*(10-15*u+6*u**2)*gate
            need=-(steps[side][a:b-1].sum(0)+move[b-1,[0,2]]-move[a,[0,2]])/(t[b-1]-t[a])
            if np.linalg.norm(need)<.025:
                continue
            span=.087*np.tanh((t-(t[b-1]+t[a])*.5)/.087)*blend
            delta=span[:,None]*need
            delta*=min(1.,.045/max(1e-9,np.linalg.norm(delta,axis=1).max()))
            for strength in (1.,.66,.33,.15):
                trial=move.copy()
                trial[:,[0,2]]+=strength*delta
                if np.linalg.norm(trial[:,[0,2]],axis=1).max()>.055:
                    continue
                rms=np.array(window_metrics({s:d+np.diff(trial[:,[0,2]],axis=0) for s,d in steps.items()},t,windows))
                if rms[j]<best[j]-.001 and (rms<=best+1e-9).all() and admissible(trial):
                    best,move=rms,trial
                    break
            if best[j]<limits[j]-.001:
                break
    return move


def refine(path,destination,reference,row,gear):
    from . import native_stable as stable
    events=row.get("contact_intent",{}).get("events",[])
    slide=any(e["kind"]=="slide" for e in events)
    if not gear and not slide:
        return None
    if not row.get("knee_jerk_mps3"):
        return None
    with FbxFile(path) as f:
        rig=native.source_rig(f)
        frames=np.asarray(f.sample_ticks(),dtype=np.int64)
        density=row["samples_per_frame"]
        ticks=np.r_[(frames[:-1,None]+np.diff(frames)[:,None]*np.arange(density)//density).ravel(),frames[-1]]
        t=(ticks-ticks[0])/ticks_per_second()
        locked=np.zeros(len(t),bool)
        for a,b in row["low_support_samples"]+row["airborne_samples"]:
            locked[a:b]=True
        fixed=np.zeros(len(t),bool)
        for w in row.get("single_support",{}).get("windows",[]):
            fixed[round(w["start"]*density):round(w["end"]*density)+1]=True
        locked|=fixed
        for e in events:
            if e["kind"]=="roll":
                locked[e["start"]:e["stop"]]=True
        profile=Path(reference)
        st=profile.stat()
        shoes,_,skin=stable.reference_profile(str(profile),st.st_size,st.st_mtime_ns)
        geo=native.geometry({"proxy_meshes":shoes},rig)
        old=native.sample(f,f.stack,rig,ticks)
        knees=stable.knee_curves(old,rig,density)
        budget=np.array([row["knee_jerk_mps3"]["source_"+k] for k in ("p95","peak")])
        windows=[(w["side"],w["start"]*density,w["end"]*density+1) for w in row["windows"]]
        soles={s:stable.surface_vertices(old,g) for s,g in geo.items()}
        steps={s:stable.contact_steps(v) for s,v in soles.items()}
        pad,info=pad_floor(f,reference,ticks) if gear else (None,{})
        if gear and row.get("surface_assumption"):
            raise ValueError("护具低面未知，不强制使用零面")
        original_windows=[(s,a//density,(b-1)//density+1) for s,a,b in windows]
        frame_steps={s:stable.contact_steps(v[::density]) for s,v in soles.items()}
        base=np.array(stable.window_metrics(frame_steps,t[::density],original_windows))
        def admissible(change):
            if np.any(abs(change[fixed,1])>.001):
                return False
            delta=np.diff(change[::density][:,[0,2]],axis=0)
            if np.any(stable.window_metrics({s:d+delta for s,d in frame_steps.items()},
                                            t[::density],original_windows)>base+1e-8):
                return False
            updated=knees.copy()
            updated[:,:2]+=change[::density,None]
            return stable.within_jerk_budget(stable.jerk_statistics(updated,t[::density]),budget)
        move=solve_offsets(t,steps,windows if slide else [],locked,pad,admissible)
        report=dict(applied=False,legpad=gear,slide=slide,**info)
        if gear:
            report["pad_min_before_mm"]=float(pad.min()*1000)
        if not np.any(move):
            return report
        stable.write_center(f,rig,ticks,move)
        export_scene(f.manager,f.ios,f.scene,destination)
        with FbxFile(destination) as b:
            stable.check_clock(f,b)
            new=native.sample(b,b.stack,rig,ticks)
            if np.max(abs(new[:,:,:3,3]-old[:,:,:3,3]-move[:,None]))>.0001 or np.max(abs(new[:,:,:3,:3]-old[:,:,:3,:3]))>1.e-5:
                raise ValueError("中心位移与回读不符")
            jerk=stable.jerk_statistics(stable.knee_curves(new,rig,density),t[::density])
            if not stable.within_jerk_budget(jerk,budget+.02):
                raise ValueError("护具或滑行过渡超出膝关节预算")
            if gear:
                report["pad_min_after_mm"]=float(pad_floor(b,reference,ticks)[0].min()*1000)
            vertices={s:stable.surface_vertices(new,g) for s,g in geo.items()}
            updated=[]
            for step in (1,density):
                ws=[(s,a//step,(b-1)//step+1) for s,a,b in windows]
                def rms(data):
                    return np.array(stable.window_metrics({s:stable.contact_steps(v[::step]) for s,v in data.items()},t[::step],ws))
                if np.any(rms(vertices)>rms(soles)+1e-5):
                    raise ValueError("支撑窗滑移增加")
            for w,(s,a,z),value in zip(row["windows"],windows,rms_quarter(vertices,t,windows)):
                y=vertices[s][a:z,:,1].min(1)*1000
                updated.append(dict(w,fit_rms_mps=value,clearance_p50_mm=float(np.median(y)),clearance_max_mm=float(y.max())))
            row.update(windows=updated,min_after_mm=float(1000*min(v[:,:,1].min() for v in vertices.values())),
                       skin_min_after_mm=float(1000*stable.skin_floor(b,rig,new,ticks,skin).min()))
            row["knee_jerk_mps3"].update(fit_p95=jerk[0].tolist(),fit_peak=jerk[1].tolist())
            return dict(report,applied=True,lift_mm=float(move[:,1].max()*1000),
                        horizontal_mm=float(np.linalg.norm(move[:,[0,2]],axis=1).max()*1000))


def rms_quarter(vertices,t,windows):
    from .native_stable import contact_steps,window_metrics
    return window_metrics({s:contact_steps(v) for s,v in vertices.items()},t,windows)


