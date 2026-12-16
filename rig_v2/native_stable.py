"""Conservative Biped contact repair on source curves using the measured shoe hulls.

A shared COM correction leaves the source limb rotations and bend planes intact.
Conflicting support demands are reported on the original support windows.
"""
from functools import lru_cache
from contextlib import nullcontext
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from fbxpipe.core import FbxFile, fbx_matrix_np, ticks_per_second, time_from_ticks
from fbxpipe.writer_full import export_scene, write_curves
from rig_v2 import native_cleanup as native
from rig_v2.contact_fit import surface_vertices
from rig_v2.native_clearance import bind_profile, foot_meshes
from rig_v2.native_stance import airborne, flight_weight, low_support, stance_pass


@lru_cache(maxsize=2)
def reference_profile(path, size, mtime):
    with FbxFile(path) as ref:
        rig = native.source_rig(ref)
        names = [rig.slots[k+"_"+s] for s in "LR" for k in ("Calf", "Foot", "Ball")]
        rest = {n: rig.skeleton.by_name[n].rest_t.copy() for n in names}
        bind_world = ref.rest_global_matrices()
        basis = ref.axis_to_canonical()
        skin = []
        for node,mesh,skins,region in foot_meshes(ref,rig):
            pivot=ref.fbx.FbxNode.EPivotSet.eSourcePivot
            geom=ref.fbx.FbxAMatrix(node.GetGeometricTranslation(pivot),node.GetGeometricRotation(pivot),
                                    node.GetGeometricScaling(pivot))
            pts=np.asarray([tuple(mesh.GetControlPointAt(i))[:3]+(1.,) for i in range(mesh.GetControlPointsCount())])
            pts=pts@fbx_matrix_np(geom).T
            groups=[]
            total=np.zeros(len(pts))
            for i in range(skins[0].GetClusterCount()):
                cluster=skins[0].GetCluster(i)
                ids=np.array(cluster.GetControlPointIndices(),dtype=int)
                keep=region[ids]
                if not keep.any():continue
                ids=ids[keep]
                weights=np.array(cluster.GetControlPointWeights())[keep]
                bone=cluster.GetLink().GetName()
                joint=bone
                while joint not in rig.skeleton.index:
                    joint=ref.bone_by_name[joint].parent
                    if joint is None:raise ValueError("Unresolved shoe influence "+bone)
                link,mesh_bind=ref.fbx.FbxAMatrix(),ref.fbx.FbxAMatrix()
                cluster.GetTransformLinkMatrix(link)
                cluster.GetTransformMatrix(mesh_bind)
                local=pts[ids]@np.linalg.solve(fbx_matrix_np(link),fbx_matrix_np(mesh_bind)).T
                to_parent=np.linalg.solve(bind_world[joint],bind_world[bone])
                def weighted(p):
                    xyz=p[:,:3]@basis.T*ref.meters_per_unit
                    return np.column_stack([xyz,np.ones(len(xyz))])*weights[:,None]
                groups.append((bone,joint,ids,weighted(local),weighted(local@to_parent.T)))
                total[ids]+=weights
            skin.append((groups,total))
    shoes, _ = bind_profile(path, rig)
    return shoes, rest, skin


def skin_floor(file,rig,world,ticks,skin):
    """Read the lowest LBS shoe vertex, including calf/forefoot blend weights."""
    result=np.full(len(ticks),np.inf)
    for groups,total in skin:
        tracks=[]
        for name,ancestor,ids,direct,fallback in groups:
            if name in rig.skeleton.index or name not in file.bone_by_name:
                track=world[:,rig.skeleton.index[ancestor],1,:]
                points=direct if name==ancestor else fallback
            else:
                node=file.bone_by_name[name].node
                basis=file.axis_to_canonical()
                m=np.array([fbx_matrix_np(node.EvaluateGlobalTransform(time_from_ticks(int(t)))) for t in ticks])
                track=np.column_stack([(basis@m[:,:3,:3]@basis.T)[:,1],(m[:,:3,3]@basis.T)[:,1]*file.meters_per_unit])
                points=direct
            tracks.append((ids,points,track))
        used=total>1.e-8
        for a in range(0,len(ticks),96):
            b=min(a+96,len(ticks))
            height=np.zeros((b-a,len(total)))
            for ids,p,tr in tracks:height[:,ids]+=tr[a:b]@p.T
            result[a:b]=np.minimum(result[a:b],(height[:,used]/total[used]).min(axis=1))
    if not np.isfinite(result).all():raise ValueError("Missing reference shoe deformation")
    return result


def smooth(points, sigma):
    radius = max(1, int(np.ceil(3*sigma)))
    kernel = np.exp(-.5*(np.arange(-radius, radius+1)/sigma)**2)
    kernel /= kernel.sum()
    return np.column_stack([np.convolve(np.pad(c, radius, mode="edge"), kernel, "valid") for c in points.T])


def contact_steps(vertices):
    # Track the same material point on both sides of each interval, even during foot roll.
    ids = (vertices[1:, :, 1]+vertices[:-1, :, 1]).argmin(axis=1)
    frames = np.arange(len(ids))
    return (vertices[frames+1, ids]-vertices[frames, ids])[:, [0, 2]]


def window_metrics(steps, clock, windows):
    values = []
    for s, a, b, *_ in windows:
        speed = steps[s][a:b-1]/np.diff(clock[a:b])[:, None]
        values.append(float(np.sqrt(np.mean(np.sum(speed**2, axis=1)))))
    return values


def jerk_statistics(points,clock):
    """P95 and peak in m/s^3 using original, possibly nonuniform FBX sample times."""
    if len(clock)<4:return np.zeros((2,points.shape[1]))
    for _ in range(3):
        points=np.diff(points,axis=0)/np.diff(clock)[:,None,None]
        clock=(clock[:-1]+clock[1:])*.5
    norm=np.linalg.norm(points,axis=-1)
    return np.stack((np.percentile(norm,95,axis=0),norm.max(axis=0)))


def knee_curves(world,rig,density):
    hips=[rig.ids["Thigh_"+s] for s in "LR"]
    knees=[rig.ids["Calf_"+s] for s in "LR"]
    pos=world[::density,...,:3,3]
    return np.concatenate((pos[:,knees],pos[:,knees]-pos[:,hips]),axis=1)


def jerk_limit(source):
    return source*np.array([[1.05],[1.08]])+np.array([[.5],[2.]])


def within_jerk_budget(measured,source):
    return np.all(measured <= jerk_limit(source))


def jerk_warning(measured,source):
    limit = jerk_limit(source)
    issues = []
    for i,j in np.argwhere(measured > limit):
        name = ("左膝","右膝","左膝相对髋","右膝相对髋")[j]
        metric = ("P95","峰值")[i]
        issues.append(f"{name}{metric} {measured[i,j]:.3f} > {limit[i,j]:.3f} m/s³")
    return "膝部三阶导数超限 " + "，".join(issues)


def slip_warnings(windows):
    # Numerical slack is for FBX float round-trip only, not a new contact threshold.
    return [f"{w['side']}脚 {w['start']}–{w['end']} 帧滑移增加 "
            f"{w['source_rms_mps']:.6f} → {w['fit_rms_mps']:.6f} m/s"
            for w in windows if w.get("fit_rms_mps",0.) > w["source_rms_mps"]+1e-5]


def fit_translation(vertices, windows, clock):
    rate = 1/np.median(np.diff(clock))
    steps = {s: contact_steps(v) for s,v in vertices.items()}
    low = np.minimum.reduce([v[:,:,1].min(axis=1) for v in vertices.values()])
    # Integrate observed common support drift. During double support, minimize both residuals.
    step = np.zeros((len(clock)-1, 2))
    count = np.zeros(len(step))
    height = np.full((len(clock),2),np.nan)
    for s,a,b,*_ in windows:
        step[a:b-1] -= steps[s][a:b-1]
        count[a:b-1] += 1
        height[a:b,"LR".index(s)] = vertices[s][a:b,:,1].min(axis=1)
    active = count > 0
    step /= np.maximum(1, count[:,None])
    shift = np.zeros((len(clock),3))
    for a,b in native.runs(active):
        drift = np.vstack([np.zeros(2),np.cumsum(step[a:b],axis=0)])
        drift -= drift.mean(axis=0)
        shift[a:b+1,0] = drift[:,0]
        shift[a:b+1,2] = drift[:,1]
    knots = np.r_[active,False] | np.r_[False,active]
    if knots.any():
        for j in (0,2):
            shift[:,j] = np.interp(clock,clock[knots],shift[knots,j])
        # Dampen sub-frame capture chatter and cap root-path edits in long takes.
        shift[:,[0,2]] = smooth(shift[:,[0,2]],max(.5,.075*rate))
        dist = np.linalg.norm(shift[:,[0,2]],axis=1)
        shift[:,[0,2]] *= np.minimum(1,.075/np.maximum(dist,1e-10))[:,None]
        planted = np.isfinite(height).any(axis=1)
        ground = np.interp(clock,clock[planted], np.nanmin(height[planted],axis=1))
        shift[:,1] = np.clip(-smooth(ground[:,None],max(1,.065*rate))[:,0],-.055,.075)
    # No forced lock or descent during flight. Reject implausible ground planes upstream.
    shift[:,1] = np.maximum(shift[:,1], -low+.0004)
    if not windows:
        if clock[-1]-clock[0] <= .25:
            shift[:,1] = max(0.,float(shift[:,1].max()))
        else:
            radius = max(1,round(.045*rate))
            pad = np.pad(shift[:,1],radius,mode="edge")
            peak = np.maximum.reduce([pad[i:i+len(clock)] for i in range(2*radius+1)])
            shift[:,1] = np.maximum(shift[:,1], smooth(peak[:,None],max(.5,radius/3))[:,0])
    return shift, steps, low


def protect_horizontal(offset,steps,clock,windows,limits,weight):
    """Flatten only the correction over conflicting windows, including double support."""
    xz = offset*weight[:,None]
    if not windows:
        return xz
    # Prefer a smaller shared translation over freezing an otherwise useful window.
    for strength in (1.,.75,.5,.25,.125):
        delta = np.diff(xz,axis=0)*strength
        if np.all(window_metrics({s:d+delta for s,d in steps.items()},clock,windows)<=limits):
            return xz
    # Expanding the protected set ensures an overlap cannot re-introduce a previous drift.
    protected = np.zeros(len(clock),bool)
    for _ in range(len(windows)+1):
        delta = np.diff(xz,axis=0)
        rms = window_metrics({s:d+delta for s,d in steps.items()},clock,windows)
        bad = np.flatnonzero(np.asarray(rms)>limits)
        if not len(bad):
            return xz
        for index in bad:
            _,a,b,*_ = windows[index]
            protected[a:b] = True
        # Constant displacement leaves the original material-point velocities intact.
        xz = offset*weight[:,None]
        for a,b in native.runs(protected):
            distance = np.maximum(clock[a]-clock,clock-clock[b-1])
            u = np.clip(distance/.12,0.,1.)
            influence = (1-u*u*(3.-2.*u))[:,None]
            fixed = np.mean(xz[a:b],axis=0) if np.all(weight[influence[:,0]>0]==1.) else 0.
            xz += influence*(fixed-xz)
        for a,b in native.runs(protected):
            xz[a:b] = np.mean(xz[a:b],axis=0) if np.all(weight[a:b]==1.) else 0.
    return np.zeros_like(xz)


def clearance_envelope(required, free, clock, knees, density, budget, fallback, support):
    """Bound short penetration peaks without lifting the whole take by the worst depth."""
    best = fallback
    # Rank feasible lifts on actual support height. A small global translation
    # can leave the stance foot higher when the pelvis already sits too high.
    def cost(offset):
        return np.mean((offset[support]-required[support])**2) if support.any() else np.mean(offset**2)
    loss = cost(fallback)
    for seconds in (.055,.09,.14,.20,.28):
        radius = max(1,round(seconds/np.median(np.diff(clock))))
        padded = np.pad(np.maximum(required,0.),radius,mode="edge")
        envelope = np.lib.stride_tricks.sliding_window_view(padded,2*radius+1).max(axis=1)
        base = smooth(envelope[:,None],max(.5,radius/2))[:,0]*free
        # If landing demands a lift immediately after flight, preserve the airborne
        # trajectory with the smallest feasible constant offset, never a foot lock.
        biases = np.linspace(0.,max(0.,required.max()),17) if np.any(free<1) else (0.,)
        for bias in biases:
            proposal = np.maximum(required,base+bias*(1-free))
            if cost(proposal) >= loss:
                break
            trial = knees.copy()
            trial[:,:2,1] += proposal[::density,None]
            if within_jerk_budget(jerk_statistics(trial,clock[::density]),budget):
                best,loss = proposal,cost(proposal)
                break
    return best


def write_center(file, rig, ticks, shift):
    driver = file.bone_by_name[rig.native_com].node
    parent = driver.GetParent()
    times = [time_from_ticks(int(t)) for t in ticks]
    local = np.array([tuple(driver.EvaluateLocalTranslation(t))[:3] for t in times])
    transforms = np.array([fbx_matrix_np(parent.EvaluateGlobalTransform(t))[:3,:3] for t in times])
    delta = shift @ file.axis_to_canonical() / file.meters_per_unit
    local += np.linalg.solve(transforms,delta[...,None])[...,0]
    layer = file.stack.GetMember(0)
    for axis in "XYZ":
        curve = driver.LclTranslation.GetCurve(layer,axis)
        if curve:
            curve.KeyModifyBegin()
            for i in reversed(range(curve.KeyGetCount())):
                if ticks[0] <= curve.KeyGetTime(i).Get() <= ticks[-1]:
                    curve.KeyRemove(i)
            curve.KeyModifyEnd()
    write_curves(layer,driver.LclTranslation,times,local)


def trim_vectors(values, limit):
    norm = np.linalg.norm(values,axis=1,keepdims=True)
    return values*np.minimum(1,limit/np.maximum(norm,1e-12))


def fit_stance_swing(file,rig,world,vertices,windows,shift,ticks):
    """Damped horizontal contact IK on the source thigh channels, with zero knee twist edits."""
    clock = ticks/ticks_per_second()
    rate = 1/np.median(np.diff(clock))
    times = [time_from_ticks(int(t)) for t in ticks]
    basis = file.axis_to_canonical()
    touched = {}
    for s,sole in vertices.items():
        j = rig.ids["Thigh_"+s]
        node = file.bone_by_name[rig.slots["Thigh_"+s]].node
        # Other rotation stacks can still use the shared center correction.
        if node.GetRotationActive(): continue
        steps = contact_steps(sole) + np.diff(shift[:,[0,2]],axis=0)
        target = np.zeros((len(ticks),2))
        for side,a,b,*_ in windows:
            if side!=s: continue
            slip = steps[a:b-1]
            speed = np.linalg.norm(slip/np.diff(clock[a:b])[:,None],axis=1)
            if np.sqrt(np.mean(speed**2))<=.045: continue
            drift = np.vstack((np.zeros(2), -np.cumsum(slip,axis=0)))
            target[a:b] = drift - .5*(np.max(drift,axis=0)+np.min(drift,axis=0))
        if not np.any(target): continue
        target = smooth(target,max(.7,.075*rate))
        values = np.array([tuple(node.EvaluateLocalRotation(t))[:3] for t in times])
        x,y = np.deg2rad(values[:,:2]).T
        zero,one = np.zeros(len(x)),np.ones(len(x))
        # Body-frame derivatives of Rz(z) Ry(y) Rx(x), the inactive FBX XYZ stack.
        axes = (np.stack((one,zero,zero),axis=1),
                np.stack((zero,np.cos(x),-np.sin(x)),axis=1),
                np.stack((-np.sin(y),np.sin(x)*np.cos(y),np.cos(x)*np.cos(y)),axis=1))
        body = world[:,j,:3,:3]@basis
        foot = sole[np.arange(len(sole)),sole[:,:,1].argmin(axis=1)]
        lever = foot-world[:,j,:3,3]
        cols = []
        for axial in axes:
            world_axis = (body@axial[...,None])[...,0]*np.linalg.det(basis)
            cols.append(np.cross(world_axis,lever)[:,[0,2]])
        jac = np.stack(cols,axis=2)
        jt = jac.transpose(0,2,1)
        delta = (jt@np.linalg.solve(jac@jt+.012*np.eye(2),target[...,None]))[...,0]
        # Limit both angular offset and angular velocity, including the stance boundaries.
        delta = trim_vectors(np.rad2deg(delta),2.4)
        limit = 28/rate
        for order in (range(1,len(delta)),range(len(delta)-2,-1,-1)):
            neighbor = -order.step
            for i in order:
                gap = delta[i]-delta[i+neighbor]
                delta[i] = delta[i+neighbor]+gap*min(1,limit/max(np.linalg.norm(gap),1e-10))
        delta = smooth(delta,max(.7,.045*rate))
        use = np.linalg.norm(delta,axis=1)>.004
        if not use.any(): continue
        # Surround edits with the original sampled angles. Other frames retain original keys.
        use = use | np.r_[False,use[:-1]] | np.r_[use[1:],False]
        ii = np.flatnonzero(use)
        write_curves(file.stack.GetMember(0),node.LclRotation,[times[i] for i in ii],(values+delta)[ii])
        touched[s] = int(len(ii))
    return touched



def check_clock(a,b):
    tree = lambda f: [(n.GetName(),n.GetParent().GetName()) for n in f.nodes if n.GetParent()]
    if (a.stack_names()!=b.stack_names() or tree(a)!=tree(b) or a.fps_fraction!=b.fps_fraction
        or a.sample_ticks()!=b.sample_ticks() or a.time_mode()!=b.time_mode()
        or a.meters_per_unit!=b.meters_per_unit or any(n.GetMesh() for n in b.nodes)):
        raise ValueError("Skeleton, clock or take changed on readback")


def _stable_pass(source, output, reference):
    source, output, reference = map(Path,(source,output,reference))
    if source.resolve()==output.resolve():
        raise ValueError("Destination must differ from source")
    output.parent.mkdir(parents=True,exist_ok=True)
    with FbxFile(source) as f, TemporaryDirectory(dir=output.parent) as tmp:
        if len(f.stacks)!=1 or f.stack.GetMemberCount()!=1 or any(n.GetMesh() for n in f.nodes):
            raise ValueError("Requires a skeleton-only single-layer Biped take")
        rig = native.source_rig(f)
        ticks = np.asarray(f.sample_ticks(),dtype=np.int64)
        density = 4
        clock_ticks = np.r_[(ticks[:-1,None]+np.diff(ticks)[:,None]*np.arange(density)//density).ravel(),ticks[-1]]
        clock = clock_ticks/ticks_per_second()
        out = Path(tmp)/output.name
        stat = reference.stat()
        shoes,rest,skin = reference_profile(str(reference),stat.st_size,stat.st_mtime_ns)
        if any(n not in rig.skeleton.by_name or np.linalg.norm(rig.skeleton.by_name[n].rest_t-p)>.008 for n,p in rest.items()):
            reason = "参考小腿或足部绑定不一致"
        elif len(ticks)<2:
            reason = "单帧姿势"
        else:
            reason = None
        row = dict(source=str(source),output=str(output),frames=len(ticks),fps=str(f.fps_fraction),take=f.stack.GetName())
        unknown_surface = False
        if reason is None:
            geo = native.geometry({"proxy_meshes":shoes},rig)
            joints = {j for geom in geo.values() for j in geom}
            joints.update(rig.ids[k+"_"+s] for k in ("Thigh","Calf","UpperArm","LowerArm","Hand") for s in "LR")
            joints.update((rig.ids["Hips"],rig.ids["Neck"]))
            w = native.sample(f,f.stack,rig,clock_ticks,joints)
            vertices = {s:surface_vertices(w,geom) for s,geom in geo.items()}
            src_skin = skin_floor(f,rig,w,clock_ticks,skin)
            lowest = np.minimum(src_skin,np.minimum.reduce([v[:,:,1].min(1) for v in vertices.values()]))
            low_pose = low_support(w,rig,clock)
            from .native_intent import profile,infer
            morphology,pads = profile(reference)
            intent,protected = infer(w,rig,vertices,clock,pads)
            row.update(character=morphology,contact_intent=intent)
            low_pose |= protected
            elevated = airborne(lowest,w[:,rig.ids["Hips"],1,3],clock)
            flight = elevated & ~low_pose
            row["low_support_samples"] = [[int(a),int(b)] for a,b in native.runs(low_pose)]
            blocked = flight | low_pose
            windows = native.low_motion_windows(w[::density],rig,geo,clock[::density])
            windows = [(s,density*a,density*(b-1)+1,*rest) for s,a,b,*rest in windows]
            # Do not integrate horizontal sliding into neighbouring stance targets.
            # Retain the uncut windows for all non-regression checks.
            keep=np.ones(len(clock),bool)
            for event in intent["events"]:
                if event["kind"]=="slide":
                    keep[event["start"]:event["stop"]]=False
            targets=windows if keep.all() else [
                (s,a+i,a+j) for s,a,b,*_ in windows for i,j in native.runs(keep[a:b]) if j-i>=density+1]
            shift,steps,low = fit_translation(vertices,targets,clock)
            if not keep.all():
                row["slide_split_windows"]=[list(map(int,(a,b)))+[s] for s,a,b in targets]
            row["airborne_samples"] = [[int(a),int(b)] for a,b in native.runs(flight)]
            # A grounded shin precludes a foot anchor but may still need a gradual
            # vertical clearance correction. Only fade that component on elevated spans.
            free = flight_weight(clock,elevated)
            unknown_surface = lowest.min()<-.12 or any(e["kind"] in ("level","lower_unknown") for e in intent["events"])
            before = window_metrics(steps,clock,windows)
            row.update(samples_per_frame=density,windows=[dict(side=s,start=a//density,end=(b-1)//density,source_rms_mps=r) for (s,a,b,*_),r in zip(windows,before)],
                       min_before_mm=float(low.min()*1000),skin_min_before_mm=float(src_skin.min()*1000))
            if unknown_surface and not windows:reason="支撑面高度未知且缺少可验证的支撑窗"
            elif not windows and lowest.min()>=-.0005: reason="缺少可验证的足部支撑窗"
            elif windows and lowest.min()>=-.0005 and max(before,default=0)<=.05 and abs(lowest.min())<.005:
                reason="源动作满足支撑阈值"
            if unknown_surface:
                # A pitching mound or a lower landing surface can put a supported foot below Y=0.
                # Retain its height and articulation; correct only measurable horizontal drift.
                shift[:,1]=0.
                row["surface_assumption"]="保留源高度，支撑面待校准"
            elif not windows and clock[-1]-clock[0]<=.25:
                shift[:,1]=max(float(shift[:,1].max()),.0004-float(src_skin.min()))
            else:
                shift[:,1]=np.maximum(shift[:,1],.0004-src_skin)
        if reason:
            copyfile(source,out)
            with FbxFile(out) as b: check_clock(f,b)
            if "windows" in row:
                original = jerk_statistics(knee_curves(w,rig,density),clock[::density])
                row.update(skin_min_after_mm=row["skin_min_before_mm"],min_after_mm=row["min_before_mm"],
                           knee_jerk_mps3=dict(curves=["world_L","world_R","relative_L","relative_R"],
                           source_p95=original[0].tolist(),source_peak=original[1].tolist(),
                           fit_p95=original[0].tolist(),fit_peak=original[1].tolist(),measurable=len(ticks)>=4))
                for window in row["windows"]:
                    window["fit_rms_mps"] = window["source_rms_mps"]
            row.update(status="unchanged" if reason=="源动作满足支撑阈值" else "reference_review",reason=reason)
        else:
            touched = {} if unknown_surface or blocked.any() else fit_stance_swing(f,rig,w,vertices,windows,shift,clock_ticks)
            posed = native.sample(f,f.stack,rig,clock_ticks,joints) if touched else w
            def orientation_delta(x,y):
                return np.rad2deg(np.arccos(np.clip((np.einsum("...ij,...ij->...",x,y)-1)/2,-1,1)))
            idx = sorted(joints)
            rot0,rot1 = w[:,idx,:3,:3],posed[:,idx,:3,:3]
            corr = rot1@rot0.transpose(0,1,3,2)
            deviation = float(orientation_delta(rot0,rot1).max())
            extra = float(orientation_delta(corr[1:],corr[:-1]).max())
            sole1 = {s:surface_vertices(posed,geom) for s,geom in geo.items()}
            base_rms = window_metrics({s:contact_steps(v)+np.diff(shift[:,[0,2]],axis=0) for s,v in vertices.items()},clock,windows)
            opt_rms = window_metrics({s:contact_steps(v)+np.diff(shift[:,[0,2]],axis=0) for s,v in sole1.items()},clock,windows)
            regression_limit = np.asarray(before)+1.e-7
            source_curves = knee_curves(w,rig,density)
            frame_clock = clock[::density]
            source_jerk = jerk_statistics(source_curves,frame_clock)
            posed_curves = knee_curves(posed,rig,density)
            reject_swing = bool(touched) and (deviation>4 or extra>1.25 or
                not within_jerk_budget(jerk_statistics(posed_curves,frame_clock),source_jerk) or
                np.any(np.asarray(opt_rms)>regression_limit) or max(opt_rms)>max(base_rms)+.002 or
                np.mean(np.square(opt_rms))>=np.mean(np.square(base_rms)))
            if reject_swing:
                posed,posed_curves,sole1,touched = w,source_curves,vertices,{}
                deviation=extra=0.
            floor1 = np.minimum.reduce([v[:,:,1].min(axis=1) for v in sole1.values()])
            constant = np.zeros(3)
            if not unknown_surface:
                skinned=skin_floor(f,rig,posed,clock_ticks,skin) if touched else src_skin
                required=.0004-np.minimum(floor1,skinned)
                if low_pose.any():
                    knee_y = np.minimum(posed[:,rig.ids["Calf_L"],1,3],posed[:,rig.ids["Calf_R"],1,3])
                    required[low_pose] = np.maximum(required[low_pose],np.minimum(0.,.06-knee_y[low_pose]))
                constant[1]=required.max()
                # Smooth the correction in time while its lower bound keeps the shoe above ground.
                radius=max(1,round(.075/np.median(np.diff(clock))))
                raw=np.maximum(shift[:,1],required)
                pad=np.pad(raw,radius,mode="edge")
                upper=np.maximum.reduce([pad[i:i+len(raw)] for i in range(2*radius+1)])
                shift[:,1]=np.maximum(required,smooth(upper[:,None],max(.6,radius/3))[:,0])
            sole_steps={s:contact_steps(v) for s,v in sole1.items()}
            if not touched:
                shift[:,[0,2]] = protect_horizontal(shift[:,[0,2]],sole_steps,clock,windows,
                                                    regression_limit,flight_weight(clock,blocked))
            for strength in (1.,.75,.5,.25,.125,0.):
                trial=constant+strength*(shift-constant)
                if blocked.any():
                    trial[:,1] *= free
                    if not unknown_surface:
                        trial[:,1] = np.maximum(trial[:,1],required)
                curves=posed_curves.copy()
                curves[:,:2]+=trial[::density,None]
                slips=window_metrics({s:d+np.diff(trial[:,[0,2]],axis=0) for s,d in sole_steps.items()},clock,windows)
                if within_jerk_budget(jerk_statistics(curves,frame_clock),source_jerk) and np.all(slips<=regression_limit):
                    break
            else:
                # Even a stationary center cannot reconcile the two support directions.
                reject_swing=True
                posed,touched=w,{}
                deviation=extra=0.
                trial=np.zeros_like(shift)
                trial[:,1]=0. if unknown_surface else .0004-lowest.min()
                if elevated.any() and not unknown_surface:
                    # Deep penetration on the last planted frame may make an
                    # immediate return to zero unsafe. Find the smallest uniform
                    # flight offset that preserves the arc and the knee budget.
                    for bias in np.linspace(0.,max(0.,.0004-lowest.min()),33):
                        offset=np.maximum(shift[:,1]*free+bias*(1.-free),.0004-lowest)
                        curves=source_curves.copy()
                        curves[:,:2,1]+=offset[::density,None]
                        if within_jerk_budget(jerk_statistics(curves,frame_clock),source_jerk):
                            trial[:,1]=offset
                            break
                strength=0.
            if not unknown_surface and not touched and strength==0. and low_pose.any():
                support = np.zeros(len(clock),bool)
                for _,a,b,*_ in windows:
                    support[a:b] = True
                trial[:,1] = clearance_envelope(required,free,clock,source_curves,density,
                                                source_jerk,trial[:,1],support & ~blocked)
            if flight.any():
                row["flight_offset_max_mm"] = float(1000*np.max(np.abs(trial[flight,1])))
            shift=trial
            with (FbxFile(source) if reject_swing else nullcontext(f)) as writer:
                write_center(writer,rig,clock_ticks,shift)
                export_scene(writer.manager,writer.ios,writer.scene,out)
            row.update(stance_swing=touched,max_limb_offset_deg=deviation,max_correction_step_deg=extra,
                       center_motion_weight=strength)
            with FbxFile(out) as b:
                check_clock(f,b)
                after_world = native.sample(b,b.stack,rig,clock_ticks,joints)
                after_jerk=jerk_statistics(knee_curves(after_world,rig,density),frame_clock)
                if not within_jerk_budget(after_jerk,source_jerk+.02):
                    raise ValueError(jerk_warning(after_jerk,source_jerk+.02))
                row["knee_jerk_mps3"]=dict(curves=["world_L","world_R","relative_L","relative_R"],
                    source_p95=source_jerk[0].tolist(),fit_p95=after_jerk[0].tolist(),
                    source_peak=source_jerk[1].tolist(),fit_peak=after_jerk[1].tolist(),measurable=len(ticks)>=4)
                limb_quality = {}
                for s in "LR":
                    for chain,roles in (("leg",("Thigh","Calf","Foot")),("arm",("UpperArm","LowerArm","Hand"))):
                        ids = [rig.ids[k+"_"+s] for k in roles]
                        a0,a1 = w[:,ids],after_world[:,ids]
                        _,p0,v0 = native.bend_plane(a0[...,:3,3])
                        _,p1,v1 = native.bend_plane(a1[...,:3,3])
                        valid = v0 & v1
                        source_turn = native.angle(p0[1:],p0[:-1])
                        fit_turn = native.angle(p1[1:],p1[:-1])
                        new_jump = valid[1:] & valid[:-1] & (source_turn<30) & (fit_turn>60)
                        delta = orientation_delta(a0[...,:3,:3],a1[...,:3,:3])
                        limb_quality[chain+"_"+s] = dict(max_orientation_delta_deg=float(delta.max()),
                            max_pole_delta_deg=float(native.angle(p0[valid],p1[valid]).max()) if valid.any() else None,
                            common_valid_samples=int(valid.sum()),extra_pole_jumps=int(new_jump.sum()))
                        if new_jump.any() or delta.max()>(.01 if chain=="arm" else 4.01):
                            raise ValueError(f"New {s} {chain} rotation or pole regression")
                row["limbs"] = limb_quality
                idx=sorted(joints)
                pos_error=np.max(np.linalg.norm((after_world[:,idx][:,:,:3,3]-posed[:,idx][:,:,:3,3])-shift[:,None],axis=-1))
                axes_error=np.max(np.abs(posed[:,idx,:3,:3]-after_world[:,idx,:3,:3]))
                if pos_error>.0001 or axes_error>1e-5:
                    raise ValueError(f"Unexpected foot transform on readback {pos_error:g}, {axes_error:g}")
                after_vertices={s:surface_vertices(after_world,geom) for s,geom in geo.items()}
                mesh_low=float(skin_floor(b,rig,after_world,clock_ticks,skin).min())
                row["skin_min_after_mm"]=1000*mesh_low
                if not unknown_surface and mesh_low<-.0005:
                    raise ValueError(f"Skinned shoe penetrates on readback: {mesh_low:g}")
                after=window_metrics({s:contact_steps(v) for s,v in after_vertices.items()},clock,windows)
                floor=min(float(v[:,:,1].min()) for v in after_vertices.values())
                floating=False
                for r,value,(s,a,z,*_) in zip(row["windows"],after,windows):
                    heights=after_vertices[s][a:z,:,1].min(axis=1)
                    r.update(fit_rms_mps=value,clearance_p50_mm=float(np.median(heights)*1000),
                             clearance_max_mm=float(heights.max()*1000))
                    floating |= r["clearance_p50_mm"]>10 or r["clearance_max_mm"]>25
                if slip_warnings(row["windows"]):
                    raise ValueError("，".join(slip_warnings(row["windows"])))
                row.update(min_after_mm=1000*floor,max_center_mm=float(np.linalg.norm(shift,axis=1).max()*1000),
                           readback_position_error_mm=float(pos_error*1000),foot_basis_error=float(axes_error))
                row.update(status="repaired" if max(after,default=0)<=.05 and floor>=-.0005 else "partial_review",
                           reason="支撑窗回读通过" if max(after,default=0)<=.05 and floor>=-.0005 else "支撑窗仍有相对滑动或穿地")
                if floating:
                    row.update(status="partial_review",reason="需复核支撑脚离地高度及该窗实际接触阶段")
                if not windows:
                    row.update(status="ground_only_review",reason="已校正穿地。缺少可验证支撑窗，保留水平运动")
                if unknown_surface:
                    row.update(status="surface_review",reason="已按支撑证据评估水平漂移，保留源高度，需校准地面或投手丘")
        out.replace(output)
    return row


def _height_stats(y):
    return dict(rms_mm=float(1000*np.sqrt(np.mean(y*y))),
                range_mm=float(1000*np.ptp(y)), min_mm=float(1000*y.min()),
                max_mm=float(1000*y.max()), p95_mm=float(1000*np.percentile(abs(y),95)))


def _support_height(low, active, clock, knees, density, uncertain, min_shift=None):
    """Fit one vertical COM trajectory. The lower shoe carries the shared support.
    Interpolate corrections across short transfers and fade them out during flight.
    """
    frame_clock = clock[::density]
    before = jerk_statistics(knees, frame_clock)
    dt = np.median(np.diff(clock))
    # Fast travel across a step or a mound is not a measurement of the stance plane.
    known = active & (low >= -.12) & (low <= .12)
    if not known.any():
        return None, known
    y = low[known]
    if np.ptp(y) < .003 and np.max(abs(y)) < .005:
        return None, known
    # An unknown lower surface must not push the COM up during takeoff or landing.
    # Zero correction is safe outside the observed level. Never deepen a low landing.
    required = .0004 - low
    lower = np.where(known, required, -np.inf) if uncertain else required
    knots = known.copy()
    target = np.where(known, required, 0.)
    fade = max(1, round(.14/dt))
    for a,b in native.runs(~known):
        start = a+fade if a else 0
        end = b-fade if b<len(clock) else b
        if start < end:
            knots[start:end] = True
    target = np.interp(clock, clock[knots], target[knots])
    # Use successively wider time kernels only when the faster fit excites the knees.
    # Line search scales the vertical correction independently of the horizontal pass.
    best = None
    loss = np.mean(y*y)
    for seconds in (.022, .040, .070, .105, .055, .09, .145):
        spread = seconds in (.055, .09, .145)
        if spread and best is not None and loss <= .005**2:
            break
        curve = smooth(target[:,None], max(.6,seconds/dt))[:,0]
        if spread:
            # A pointwise lower bound can introduce a sharp corner. Distribute
            # the required lift to neighboring samples before projecting again.
            radius = max(1,round(seconds/dt))
            deficit = np.maximum(0.,lower-curve)
            pad = np.pad(deficit,radius,mode="edge")
            envelope = np.maximum.reduce([pad[j:j+len(curve)] for j in range(2*radius+1)])
            curve += smooth(envelope[:,None],max(.6,radius/2))[:,0]
        curve = np.maximum(curve, lower)
        gains = (1., .75, .5, .25, .125, .0625, .03125) if spread else (1., .75, .5, .25, .125)
        for gain in gains:
            change = gain*curve
            if min_shift is not None:
                change = np.maximum(change,min_shift)
            residual = y+change[known]
            error = np.mean(residual**2)
            if error >= loss or np.ptp(residual) > np.ptp(y)+.0005:
                continue
            trial = knees.copy()
            trial[:,:2,1] += change[::density,None]
            if within_jerk_budget(jerk_statistics(trial,frame_clock),before):
                best,loss = change,error
                break
        if loss <= .0008**2:
            break
    return best, known


def _protect_support_windows(change, soles, mask):
    """Limit shared vertical motion when it increases the other foot's excursion.

    For a given window the range of (height + gain * change) is convex in gain.
    Every smaller gain down to zero is feasible once a gain passes the test.
    """
    gain = 1.
    for i,s in enumerate("LR"):
        for a,z in native.runs(mask[i]):
            height = soles[s][a:z]
            offset = change[a:z]
            limit = np.ptp(height)+.00495
            if np.ptp(height+gain*offset) <= limit:
                continue
            lo,hi = 0.,gain
            for _ in range(14):
                mid = (lo+hi)/2
                if np.ptp(height+mid*offset) <= limit:
                    lo = mid
                else:
                    hi = mid
            gain = lo
    return gain


def select_height(change, bearing, valid, soles, mask, clock, protected, knees, density, baseline):
    """Test the actual weighted curve against both knees and both planted feet."""
    times = clock[::density]
    budget = jerk_statistics(knees,times)
    original = baseline.get("knee_jerk_mps3")
    if original:
        budget = np.minimum(budget,np.array([original["source_p95"],original["source_peak"]]))
    best = None
    loss = np.mean(bearing[valid]**2)
    attempts = []
    # At least three source samples to ease into a lift. Try wider ramps for fast changes.
    widths = (.10, max(.14,3*np.median(np.diff(times))), .20, .28) if protected.any() else (.10,)
    for width in dict.fromkeys(widths):
        proposal = change * flight_weight(clock,protected,width)
        cap = _protect_support_windows(proposal,soles,mask)
        for gain in (1.,.75,.5,.25,.125,.0625,.03125,.015625):
            offset = proposal*(gain*cap)
            score = np.mean((bearing[valid]+offset[valid])**2)
            if score >= loss:
                continue
            trial = knees.copy()
            trial[:,:2,1] += offset[::density,None]
            measured = jerk_statistics(trial,times)
            if not within_jerk_budget(measured,budget):
                if gain == 1.:
                    attempts.append(dict(seconds=float(width),reason=jerk_warning(measured,budget)))
                continue
            loss = score
            best = offset,dict(support_gain=float(gain*cap),transition_seconds=float(width))
        if best and best[1]["support_gain"]==1. and not attempts:
            break
    return best, attempts


def refine_support_height(source, output, reference, baseline):
    """Second pass for a previously stabilized skeleton. Only the pelvis carrier moves."""
    source, output, reference = map(Path,(source,output,reference))
    if source.resolve()==output.resolve():
        raise ValueError("Destination must differ from source")
    result = dict(applied=False, reason="没有可验证的支撑段")
    if baseline.get("frames",0)<4 or "绑定不一致" in baseline.get("reason",""):
        result["reason"]="片长不足或参考鞋底绑定不一致"
        return result
    density = 4
    stat = reference.stat()
    shoes, rest, skin = reference_profile(str(reference),stat.st_size,stat.st_mtime_ns)
    with FbxFile(source) as f:
        if len(f.stacks)!=1 or f.stack.GetMemberCount()!=1 or any(n.GetMesh() for n in f.nodes):
            raise ValueError("Requires a skeleton-only single-layer Biped take")
        rig = native.source_rig(f)
        if any(n not in rig.skeleton.by_name or np.linalg.norm(rig.skeleton.by_name[n].rest_t-p)>.008
               for n,p in rest.items()):
            result["reason"]="参考鞋底绑定不一致"
            return result
        frames = np.asarray(f.sample_ticks(),dtype=np.int64)
        if len(frames)!=baseline["frames"] or f.stack.GetName()!=baseline["take"] or str(f.fps_fraction)!=baseline["fps"]:
            raise ValueError("Baseline does not match take and clock")
        ticks = np.r_[(frames[:-1,None]+np.diff(frames)[:,None]*np.arange(density)//density).ravel(),frames[-1]]
        clock = (ticks-ticks[0])/ticks_per_second()
        geo = native.geometry({"proxy_meshes":shoes},rig)
        ids = sorted({rig.ids["Hips"]} | {rig.ids[k+"_"+s] for s in "LR" for k in ("Thigh","Calf","Foot","Ball")})
        old = native.sample(f,f.stack,rig,ticks,ids)
        soles = {s:surface_vertices(old,g)[:,:,1].min(axis=1) for s,g in geo.items()}
        windows = [(v["side"],v["start"],v["end"]+1) for v in baseline.get("windows",[])]
        # Recheck contact on the actual input, including clips that lacked a source window.
        extra = native.low_motion_windows(old[::density],rig,geo,clock[::density])
        windows.extend((s,a,b) for s,a,b,*_ in extra)
        knee_y = np.minimum(old[:,rig.ids["Calf_L"],1,3],old[:,rig.ids["Calf_R"],1,3])
        # A whole take may be above the nominal 55 mm contact band. A low knee
        # can be the actual support in a catcher's kneeling pose.
        if not windows:
            for s,g in geo.items():
                vertices = surface_vertices(old[::density],g)
                y = soles[s][::density]
                dt = np.diff(clock[::density])
                quiet = ((np.linalg.norm(contact_steps(vertices),axis=1)<.35*dt) &
                         (abs(np.diff(y))<.25*dt) & (np.maximum(y[1:],y[:-1])<.12))
                for a,z in native.runs(quiet):
                    if clock[z*density]-clock[a*density] < .0999:
                        continue
                    span = slice(a*density,z*density+1)
                    if np.min(knee_y[span]-soles[s][span]) < .06:
                        result["reason"]="低位屈膝，可能由膝或护具承重"
                        continue
                    windows.append((s,a,z+1))
            result["elevated_support"] = bool(windows)
        mask = np.zeros((2,len(clock)),bool)
        for s,a,b in windows:
            mask["LR".index(s),a*density:(b-1)*density+1] = True
        flight = np.zeros(len(clock),bool)
        for a,b in baseline.get("airborne_samples",[])+baseline.get("low_support_samples",[]):
            flight[a:b] = True
        mask[:,flight] = False
        if not mask.any():
            return result
        low = np.minimum(np.minimum(soles["L"],soles["R"]),skin_floor(f,rig,old,ticks,skin))
        uncertain = bool(low.min()<-.12 or baseline.get("status")=="surface_review" or
                         any(e["kind"] in ("level","lower_unknown") for e in baseline.get("contact_intent",{}).get("events",[])))
        knees = knee_curves(old,rig,density)
        planted = mask.any(axis=0)
        # A fast swing foot may pass below the other foot when stepping off a mound.
        # The lower level must not displace the supporting foot on the upper plane.
        support = np.where(mask, np.stack([soles["L"],soles["R"]]),np.inf).min(axis=0)
        off_level = uncertain & planted & (support-low > .003)
        bearing = np.where(off_level,support,low)
        # Takes recorded on a lower level often retain a mound-relative origin.
        # Fit the observed contact level locally instead of lifting the entire take.
        plane = np.zeros_like(low)
        result["local_planes"] = []
        if uncertain:
            for a,z in native.runs(planted):
                levels = bearing[a:z]
                if np.min(levels)<-.12 and np.min(levels)>-.4 and np.ptp(levels)>.12:
                    # Support continues across a change in elevation. Preserve the
                    # slow terrain trend and remove only its short-time residual.
                    trend = smooth(levels[:,None],.24/np.median(np.diff(clock)))[:,0]
                    plane[a:z] = trend
                    result["local_planes"].append(dict(start=a/density,end=(z-1)/density,
                        y_mm=float(trend[0]*1000),end_y_mm=float(trend[-1]*1000),mode="varying"))
                elif np.median(levels)<-.09 and np.min(levels)>-.4:
                    plane[a:z] = np.percentile(levels,15)
                    result["local_planes"].append(dict(start=a/density,end=(z-1)/density,
                                                       y_mm=float(plane[a]*1000)))
        bearing -= plane
        min_shift = low.min()-low if uncertain else None
        knee_limit = np.minimum(0.,.06-knee_y)
        if knee_limit.max()>-.12:
            min_shift = knee_limit if min_shift is None else np.maximum(min_shift,knee_limit)
        change, valid = _support_height(bearing,planted,clock,knees,density,uncertain,min_shift)
        if change is None and np.any(planted & (knee_y<.06)):
            # When standing up from a kneel, solve the weight-bearing stance
            # independently of the preceding shin or knee contact.
            standing = planted & (knee_y-low>.06)
            if not any(clock[z-1]-clock[a]>=.0999 for a,z in native.runs(standing)):
                result["reason"]="低位屈膝，可能由膝或护具承重"
                return result
            change, valid = _support_height(bearing,standing,clock,knees,density,uncertain,min_shift)
        result.update(center=rig.native_com, estimated_surface=uncertain, samples=int(valid.sum()),
                      excluded_support_samples=int((planted & ~valid).sum()))
        if not valid.any():
            result["reason"]="支撑高度超出可推定地面范围"
            return result
        result["before"] = _height_stats(bearing[valid])
        if change is None:
            result["reason"]="高度已在容差内" if np.ptp(bearing[valid])<.003 and abs(bearing[valid]).max()<.005 else "高度与膝部连续性约束冲突"
            return result
        best,attempts = select_height(change,bearing,valid,soles,mask,clock,flight,knees,density,baseline)
        result["rejected_transitions"] = attempts
        if not best:
            result["reason"] = "高度与膝部连续性约束冲突"
            return result
        change,settings = best
        result.update(settings)
        shift = np.zeros((len(ticks),3))
        shift[:,1] = change
        output.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as folder:
            candidate = Path(folder)/output.name
            write_center(f,rig,ticks,shift)
            export_scene(f.manager,f.ios,f.scene,candidate)
            with FbxFile(candidate) as b:
                check_clock(f,b)
                new = native.sample(b,b.stack,rig,ticks,ids)
                error = np.linalg.norm(new[:,ids][:,:,:3,3]-old[:,ids][:,:,:3,3]-shift[:,None],axis=-1)
                axes = np.max(abs(new[:,ids,:3,:3]-old[:,ids,:3,:3]))
                if error.max()>.0001 or axes>1.e-5:
                    raise ValueError("Pelvis motion changed limb orientation or offset")
                knee_after = np.minimum(new[:,rig.ids["Calf_L"],1,3],new[:,rig.ids["Calf_R"],1,3])
                if np.any(knee_after < np.minimum(.06,knee_y)-.0001):
                    raise ValueError("Knee clearance decreased below the protection limit")
                new_soles = {s:surface_vertices(new,g)[:,:,1].min(axis=1) for s,g in geo.items()}
                mesh_low = skin_floor(b,rig,new,ticks,skin)
                after = np.minimum(np.minimum(new_soles["L"],new_soles["R"]),mesh_low)
                if np.max(abs(after-low-change))>.0001 or after.min() < min(low.min(),0)-.0001:
                    raise ValueError("Unexpected shoe height on readback")
                new_support = np.where(mask,np.stack([new_soles["L"],new_soles["R"]]),np.inf).min(axis=0)
                result["after"] = _height_stats((np.where(off_level,new_support,after)-plane)[valid])
                if result["after"]["rms_mm"]>=result["before"]["rms_mm"]:
                    raise ValueError("No measured support improvement")
                measured = jerk_statistics(knee_curves(new,rig,density),clock[::density])
                before = jerk_statistics(knees,clock[::density])
                budget = before
                original = baseline.get("knee_jerk_mps3")
                if original:
                    budget = np.minimum(before,np.array([original["source_p95"],original["source_peak"]]))
                if not within_jerk_budget(measured,budget+.02):
                    raise ValueError(jerk_warning(measured,budget+.02))
                result.update(max_com_mm=float(1000*abs(change).max()),readback_error_mm=float(1000*error.max()),
                              knee_jerk_before=before.tolist(),knee_jerk_after=measured.tolist(),
                              skin_min_after_mm=float(mesh_low.min()*1000),
                              min_before_mm=float(low.min()*1000),min_after_mm=float(after.min()*1000))
                result["baseline_windows"] = []
                for window in baseline.get("windows",[]):
                    a,b=window["start"]*density,window["end"]*density+1
                    heights = new_soles[window["side"]][a:b]
                    v=surface_vertices(new[a:b],geo[window["side"]])
                    speed=contact_steps(v)/np.diff(clock[a:b])[:,None]
                    rms=float(np.sqrt(np.mean(np.sum(speed**2,axis=1))))
                    result["baseline_windows"].append(dict(window,fit_rms_mps=rms,clearance_p50_mm=float(np.median(heights)*1000),
                                                            clearance_max_mm=float(heights.max()*1000)))
                if slip_warnings(result["baseline_windows"]):
                    raise ValueError("，".join(slip_warnings(result["baseline_windows"])))
                result["windows"] = []
                result["legs"] = {}
                for i,s in enumerate("LR"):
                    chain = [rig.ids[k+"_"+s] for k in ("Thigh","Calf","Foot")]
                    _,p,v = native.bend_plane(old[:,chain][:,:,:3,3])
                    _,q,u = native.bend_plane(new[:,chain][:,:,:3,3])
                    common = v & u
                    delta = float(native.angle(p[common],q[common]).max()) if common.any() else None
                    jumps = (common[1:] & common[:-1] & (native.angle(p[1:],p[:-1])<30)
                             & (native.angle(q[1:],q[:-1])>60))
                    if jumps.any() or (delta is not None and delta>.1):
                        raise ValueError("New knee pole deviation")
                    result["legs"][s] = dict(max_pole_delta_deg=delta,extra_pole_jumps=int(jumps.sum()),
                                            common_samples=int(common.sum()))
                    for a,z in native.runs(mask[i]):
                        if np.ptp(new_soles[s][a:z]) > np.ptp(soles[s][a:z])+.005:
                            raise ValueError("Increased individual stance excursion")
                        result["windows"].append(dict(side=s,start=int(a//density),end=int((z-1)//density),
                            before=_height_stats(soles[s][a:z]),after=_height_stats(new_soles[s][a:z])))
            candidate.replace(output)
    result.update(applied=True,reason="已补偿骨盆高度")
    return result


def source_fallback(source, output, problem):
    """A readable unmodified source is the last checkpoint, never an accepted repair."""
    with FbxFile(source) as original:
        if len(original.stacks)!=1 or original.stack.GetMemberCount()!=1 or any(n.GetMesh() for n in original.nodes):
            raise problem
        frames = len(original.sample_ticks())
        if not frames:
            raise problem
        copyfile(source,output)
        with FbxFile(output) as replay:
            check_clock(original,replay)
        msg = f"首轮校验未通过，保留源动画。{problem}"
        return dict(source=str(source),output=str(output),status="reference_review",reason=msg,
                    warnings=[msg],export_stage="source",outcome="fallback",frames=frames,
                    fps=str(original.fps_fraction),take=original.stack.GetName(),windows=[],
                    height_pass=dict(applied=False),single_support=dict(applied=False,windows=[]))


def stable_repair(source, output, reference, legpad=False):
    """Keep the verified horizontal pass and solve support height on its baked pose."""
    output = Path(output)
    if Path(source).resolve()==output.resolve():
        raise ValueError("Destination must differ from source")
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        first = Path(folder)/"initial.fbx"
        try:
            row = _stable_pass(source,first,reference)
        except ValueError as exc:
            row = source_fallback(source,first,exc)
            first.replace(output)
            row["output"] = str(output)
            return row
        warnings = []
        fallback = False
        stage = "source" if row["status"] in ("reference_review","unchanged") else "initial"
        if row.get("low_support_samples"):
            warnings.append("检测到低位承重、滑行或跨高度支撑，已保护相应时段")
        for kind,label in (("slide","低位主动滑行"),("pad","膝部或护具接地"),("level","多层地面"),
                           ("lower_unknown","低位地面未校准"),("roll","足底滚动")):
            found = [e for e in row.get("contact_intent",{}).get("events",[]) if e["kind"]==kind]
            if found:
                warnings.append(f"{label}候选 {len(found)} 段，首段从第 {found[0]['start']/4:g} 帧开始")
        support = Path(folder)/"height.fbx"
        try:
            correction = refine_support_height(first,support,reference,row)
        except ValueError as exc:
            correction = dict(applied=False,reason=str(exc))
            warnings.append(f"高度回读未通过，撤销该步。{exc}")
            fallback = True
        attempts = correction.get("rejected_transitions",[])
        if attempts:
            warnings.append("高度过渡初选超限。"+attempts[0]["reason"])
        if not correction["applied"]:
            first.replace(support)
            if correction["reason"]=="高度与膝部连续性约束冲突":
                warnings.append("已撤销高度补偿，避免新增膝部抖动")
                fallback = True
        else:
            stage = "height"
            row["min_after_mm"] = correction["min_after_mm"]
            row["skin_min_after_mm"] = correction["skin_min_after_mm"]
            row["windows_before_height"] = row.get("windows",[])
            row["windows"] = correction["baseline_windows"]
            if "knee_jerk_mps3" in row:
                row["knee_jerk_mps3"].update(fit_p95=correction["knee_jerk_after"][0],
                                             fit_peak=correction["knee_jerk_after"][1])
            if correction["estimated_surface"]:
                row["surface_assumption"]="按确认的支撑段估计零面，跨高度落脚待校准"
            if row["status"] in ("unchanged","reference_review") or correction["estimated_surface"] or correction["after"]["p95_mm"]>5:
                row.update(status="partial_review",reason="已补偿骨盆高度，需复核支撑范围及地面")
        stance = dict(applied=False,windows=[])
        candidate = Path(folder)/"stance.fbx"
        if row["frames"]>=4 and "绑定不一致" not in row.get("reason",""):
            try:
                stance = stance_pass(support,candidate,Path(reference),row)
            except ValueError as exc:
                stance["reason"] = str(exc)
                warnings.append(f"单脚换重未通过，撤销该步。{exc}")
                fallback = True
        if stance["applied"]:
            stage = "stance"
            if "retry_reason" in stance["plan"]:
                warnings.append("首选换重方案回读超限，已复用通过校验的基准方案。"+stance["plan"]["retry_reason"])
            if stance["plan"]["first_rejected"]:
                warnings.append("换重初选超限，已重新分配骨盆与双腿运动。"+stance["plan"]["rejected_plans"][0])
            if "knee_jerk_mps3" in row:
                row["knee_jerk_mps3"].update(fit_p95=stance["knee_jerk_after"][0],fit_peak=stance["knee_jerk_after"][1])
            row["skin_min_after_mm"] = stance["skin_min_mm"]
            row["min_after_mm"] = stance["min_mm"]
            row["windows"] = stance["baseline_windows"]
            if any(w["fit_rms_mps"]>.05 for w in row["windows"]) or stance["skin_min_mm"]<-.5:
                row["status"]="partial_review"
            row["reason"] = "已校准单脚支撑与换重，其他接触段请查看回读记录"
        selected_file=candidate if stance["applied"] else support
        row["single_support"]=stance
        from .native_contacts import refine
        revision=Path(folder)/"contacts.fbx"
        try:
            contact=refine(selected_file,revision,reference,row,legpad)
        except (ValueError,KeyError,RuntimeError,np.linalg.LinAlgError) as exc:
            contact=dict(applied=False,legpad=legpad,reason=str(exc))
            fallback=True
            warnings.append("局部接触校正已回退。"+str(exc))
        if contact is not None:
            row["contact_refinement"]=contact
            if contact["applied"]:
                selected_file=revision
                stage="contacts"
                row["reason"]="已按接触阶段校准中心位移"
            if legpad:
                depth=contact.get("pad_min_after_mm",contact.get("pad_min_before_mm"))
                if depth is not None:
                    warnings.append(f"护具蒙皮最低点 {depth:.2f} mm，请核对穿戴和支撑面")
        from .native_multi_ik import joint_pass
        joint_file=Path(folder)/"joint.fbx"
        try:
            joint=joint_pass(selected_file,joint_file,Path(reference),row,legpad)
        except (ValueError,KeyError,RuntimeError,np.linalg.LinAlgError) as exc:
            joint=dict(applied=False,reason="回读或约束校验失败。"+str(exc))
            warnings.append("联合 IK 已回退。"+str(exc))
            fallback=True
        row["multi_contact_ik"]=joint
        if joint["applied"]:
            selected_file=joint_file
            stage="multi_contact_ik"
            row["reason"]="已联合校准骨盆、脊柱、双腿及接触点"
            if joint["pad_mm"] is not None:
                warnings=[v for v in warnings if not v.startswith("护具蒙皮最低点")]
                warnings.append(f"联合 IK 护具蒙皮最低点 {joint['pad_mm']:.2f} mm，请核对实际穿戴")
        for window in row.get("windows",[]):
            label = f"{window['side']}脚 {window['start']}–{window['end']} 帧"
            if window.get("fit_rms_mps",0.)>.05:
                warnings.append(f"{label}滑移 RMS {window['fit_rms_mps']:.5f} > 0.05 m/s")
            if window.get("clearance_max_mm",0.)>25 or window.get("clearance_p50_mm",0.)>10:
                warnings.append(f"{label}离地高度中位值 {window['clearance_p50_mm']:.2f} mm、最大值 "
                                f"{window['clearance_max_mm']:.2f} mm，需复核接触阶段")
        if row.get("skin_min_after_mm",0.) < -.5:
            warnings.append(f"蒙皮鞋底最低 {row['skin_min_after_mm']:.2f} mm，需确认地面")
        row.update(height_pass=correction,single_support=stance)
        from .native_plausibility import audit
        try:
            assessment = audit(source,selected_file,reference,row)
        except (OSError,ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
            assessment = dict(available=False,reason=str(exc))
        row["plausibility"] = assessment
        if assessment["available"]:
            for issue in ("轨迹折返异常","单脚踏空候选","极向量突转","过度屈曲候选","全身可达性冲突","质心模拟偏差"):
                matches = [e for e in assessment["final"]["events"] if e["issue"]==issue]
                if matches:
                    peak = max(matches,key=lambda e:e["value"])
                    warnings.append(f"{issue} {len(matches)} 段，最强 {peak['chain']} 第 {peak['worst']} 帧 "
                                    f"{peak['value']:.2f} {peak['unit']}，需复核")
        else:
            warnings.append("全身评估不可用。"+assessment["reason"])
        if warnings:
            if row["status"] in ("unchanged","repaired"):
                row["status"]="partial_review" if stage!="source" else "reference_review"
            row["reason"] += "。"+"。".join(warnings[:3])
            if len(warnings)>3:
                row["reason"] += f"。其余 {len(warnings)-3} 项见校验提示"
        outcome = ("fallback" if fallback else "original" if stage=="source" else
                   "verified" if row["status"]=="repaired" else "partial")
        row.update(warnings=warnings,export_stage=stage,outcome=outcome)
        selected_file.replace(output)
        row.update(output=str(output),height_pass=correction,single_support=stance)
    return row


