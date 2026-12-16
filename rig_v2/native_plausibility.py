"""Offline pose, contact and dynamics checks for the native Biped solver (m, s, Y-up).
All statistical and physics scores are risk indicators, not calibrated probabilities.
"""
import numpy as np

from . import native_cleanup as native

G = 9.81
FRICTION = .75
PHASES = ("unknown", "left", "right", "double", "flight", "low")
CHAINS = [(part+"_"+s, tuple(j+"_"+s for j in joints)) for s in "LR"
          for part,joints in (("arm",("UpperArm","LowerArm","Hand")),
                              ("leg",("Thigh","Calf","Foot")))]
POINTS = ("Hips","Spine1","Neck","Head")+tuple(j for _,chain in CHAINS for j in chain)
NORM = np.linalg.norm


def points(world,rig):
    return {k:world[:,rig.ids[k],:3,3] for k in POINTS+("Ball_L","Ball_R")}


def phase_map(n,row,events=()):
    phase = np.zeros(n,dtype=np.int8)
    for w in row.get("windows",[]):
        phase[w["start"]:w["end"]+1] |= 1 if w["side"]=="L" else 2
    # A measured transfer supersedes a generic low-speed window.
    for start,end,side in events:
        phase[int(np.ceil(start)):int(np.floor(end))+1] = 1 if side=="L" else 2
    for key,label in (("airborne_samples",4),("low_support_samples",5)):
        d = row.get("samples_per_frame",4)
        for a,b in row.get(key,[]):
            phase[(a+d-1)//d:(b+d-1)//d] = label
    return phase


def center_of_mass(p,masses=None):
    masses = masses or {}
    com = masses.get("torso",.50)*(.52*p["Hips"]+.48*p["Neck"])+masses.get("head",.08)*p["Head"]
    for s in "LR":
        for a,b,mass in (("Thigh","Calf",.10),("Calf","Foot",.046),("Foot","Ball",.014),
                         ("UpperArm","LowerArm",.028),("LowerArm","Hand",.016),("Hand","Hand",.006)):
            com += masses.get(a+"_"+s,mass)*(.56*p[a+"_"+s]+.44*p[b+"_"+s])
    return com


def rollout(com,support,time,phase):
    """Short free-flight / unilateral friction-limited point-mass simulations.

    Use a constant planned ground force per horizon. The ground cannot pull,
    and the line of action must pass through a capsule around the supporting feet.
    Do not bridge contact changes or infer a force from unsupported unknown phases.
    """
    n = len(time)
    residual = np.full(n,np.nan)
    horizon = np.searchsorted(time,time+.115)
    starts = np.arange(n)
    ends = np.minimum(horizon,n-1)
    runs = np.cumsum(np.r_[True,phase[1:]!=phase[:-1]])
    ok = ((phase>=1)&(phase<=4)&(runs[starts]==runs[ends])&
          (time[ends]-time>=.09)&(ends-starts>=2)&(starts>0))
    if not ok.any():
        return residual
    i,j = starts[ok],ends[ok]
    dt = (time[j]-time[i])[:,None]
    velocity = np.gradient(com,time,axis=0)[i]
    gravity = np.array([0.,-G,0.])
    desired = 2*(com[j]-com[i]-velocity*dt)/dt**2-gravity
    vertical = np.clip(desired[:,1:2],0,4*G)
    vertical[phase[i]==4] = 0.
    left,right = (support[s][i] for s in "LR")
    a = np.where((phase[i]==2)[:,None],right,left)
    b = np.where((phase[i]==1)[:,None],left,right)
    height = np.maximum(.2,com[i,1:2])
    horizontal = com[i][:,[0,2]]
    ideal = horizontal-height*desired[:,[0,2]]/np.maximum(vertical,.01)
    d = b-a
    u = np.clip(np.sum((ideal-a)*d,axis=1,keepdims=True)/
                np.maximum(np.sum(d*d,axis=1,keepdims=True),1.e-9),0.,1.)
    line = a+u*d
    gap = ideal-line
    cop = line+gap*np.minimum(1.,.075/np.maximum(NORM(gap,axis=1,keepdims=True),1.e-9))
    force = (horizontal-cop)*vertical/height
    force *= np.minimum(1.,FRICTION*vertical/np.maximum(NORM(force,axis=1,keepdims=True),1.e-9))
    accel = np.column_stack((force[:,0],vertical[:,0],force[:,1]))+gravity
    predicted = com[i]+velocity*dt+.5*accel*dt**2
    residual[i] = NORM(predicted-com[j],axis=1)*1000
    return residual


def body_ik(p,reference,phase,heights,t=None):
    """Shared 3-DOF pelvis projection for four two-link reaches with a head task.

    The upper body follows the pelvis. A damped linearized solve estimates the
    correction needed to keep wrists and head near intent and soles on the plane.
    Only the candidate ranking uses this projection. The writer keeps arm channels.
    """
    n = len(phase)
    eye = np.eye(3)
    delta = np.zeros((n,3))
    carriage = p["Hips"]-reference["Hips"]
    limb = {}
    for name,(a,b,c) in CHAINS:
        ab,bc = p[b]-p[a],p[c]-p[b]
        length = NORM(ab,axis=1)+NORM(bc,axis=1)
        rest_span = NORM(reference[c]-reference[a],axis=1)
        length -= np.clip(length-rest_span,0.,.004)
        # A free wrist follows the body. Only an observed quiet hand near the
        # floor is a possible world-space anchor, and it remains a soft task.
        goal = reference[c]+carriage
        weight = np.full(n,.35)
        if name.startswith("leg"):
            side = name[-1]
            active = (phase==(1 if side=="L" else 2))|(phase==3)
            goal = p[c].copy()
            goal[active,1] -= np.clip(heights[side][active],-.08,.08)
            weight = np.where(active,4.,.25)
        else:
            anchored = np.zeros(n,bool) if t is None else (
                (abs(reference[c][:,1])<.055)&(phase!=4)&
                (NORM(np.gradient(reference[c],t,axis=0),axis=1)<.15))
            goal[anchored] = reference[c][anchored]
            weight[anchored] = 1.
        limb[name] = (p[a],goal,length,weight,native.angle(ab,bc))
    head = reference["Head"]+carriage-p["Head"]
    for _ in range(3):
        matrix = np.broadcast_to(eye,(n,3,3)).copy()
        rhs = .25*head
        for origin,goal,length,w,_ in limb.values():
            vector = goal-origin-delta
            dist = NORM(vector,axis=1)
            direction = vector/np.maximum(dist[:,None],1.e-8)
            reach = goal-origin
            need = np.sum(direction*reach,axis=1)-length
            active = (dist>length)*w
            matrix += np.einsum("ni,nj,n->nij",direction,direction,active)
            rhs += (active*need)[:,None]*direction
        delta = np.linalg.solve(matrix,rhs[...,None])[...,0]
    return NORM(delta,axis=1)*1000,{key:x[-1] for key,x in limb.items()}


def gaussian_scores(source,observed,phase):
    """Robust Gaussian reference in log space. Fit the source only, by channel."""
    z = np.full_like(observed,np.nan,dtype=float)
    groups = {}
    for code in np.unique(phase):
        ids = phase==code
        sample = source[ids]
        pooled = len(sample)<16
        if pooled:
            sample = source
        if len(sample)<16:
            continue
        center = np.median(sample,axis=0)
        scale = np.maximum(.25,1.4826*np.median(abs(sample-center),axis=0))
        z[ids] = (observed[ids]-center)/scale
        groups[PHASES[code]] = dict(n=len(sample),pooled=pooled,mu=center.tolist(),sigma=scale.tolist())
    return z,groups


def curve_features(p,t):
    # World pelvis and pelvis-relative channels separate whole-body and local impulses.
    q = np.stack([p[j] if j=="Hips" else p[j]-p["Hips"] for j in POINTS],axis=1)
    velocity = np.diff(q,axis=0)/np.diff(t)[:,None,None]
    vtime = (t[1:]+t[:-1])*.5
    accel = np.diff(velocity,axis=0)/np.diff(vtime)[:,None,None]
    atime = (vtime[1:]+vtime[:-1])*.5
    jerk = NORM(np.diff(accel,axis=0)/np.diff(atime)[:,None,None],axis=-1)
    padded = np.pad(jerk,((2,2),(0,0)),mode="edge")
    log_jerk = np.log1p(np.maximum(padded[1:],padded[:-1]))
    v0,v1 = velocity[:-1],velocity[1:]
    speed = NORM(v0,axis=-1)*NORM(v1,axis=-1)
    reversal = np.sum(v0*v1,axis=-1)<-.45*speed
    residual = NORM(q[1:-1]-(q[2:]+q[:-2])*.5,axis=-1)
    isolated = reversal & (residual>.0025)
    return log_jerk,np.pad(isolated,((1,1),(0,0)))


def dynamics(p,t,phase,masses=None):
    from .native_stable import smooth
    com = center_of_mass(p,masses)
    filtered = smooth(com,max(.4,.025/np.median(np.diff(t))))
    support = {s:(.6*p["Foot_"+s]+.4*p["Ball_"+s])[:,[0,2]] for s in "LR"}
    return rollout(filtered,support,t,phase)


def pose_angles(p):
    def joint(a,b,c):
        return native.angle(p[a]-p[b],p[c]-p[b])
    values = dict(spine=joint("Hips","Spine1","Neck"),head=joint("Head","Neck","Spine1"))
    for s in "LR":
        values["arm_body_"+s] = joint("Hand_"+s,"UpperArm_"+s,"Hips")
        values["leg_body_"+s] = joint("Foot_"+s,"Thigh_"+s,"Neck")
        values["head_hip_ankle_"+s] = joint("Head","Hips","Foot_"+s)
        values["foot_"+s] = joint("Ball_"+s,"Foot_"+s,"Calf_"+s)
    return values


def features(p,reference,t,phase,heights,source_log,masses=None):
    log_jerk,turn = curve_features(p,t)
    z,distribution = gaussian_scores(source_log,log_jerk,phase)
    # One high derivative alone is insufficient. Look for an actual reversal
    # and either repeated oscillation or a local, non-coordinated excursion.
    repeated = turn & ((np.roll(turn,1,axis=0))|(np.roll(turn,-1,axis=0)))
    isolated = turn.sum(axis=1,keepdims=True)<=2
    jitter = turn & (z>3.5) & (isolated|repeated)
    ik,angles = body_ik(p,reference,phase,heights,t)
    physics = dynamics(p,t,phase,masses)
    return dict(jitter=jitter,z=z,distribution=distribution,ik=ik,angles=angles,physics=physics)


def p95(values):
    a = values[np.isfinite(values)]
    return float(np.percentile(a,95)) if len(a) else None


def score_plan(p,reference,t,phase,heights,source_log,active,masses=None):
    """Compare only feasible candidates, on the same time mask, in dimensionless units."""
    f = features(p,reference,t,phase,heights,source_log,masses)
    if not active.any():
        active = np.ones(len(t),bool)
    fidelity = np.stack([NORM(p[j]-reference[j],axis=1) for j in ("Head","Hand_L","Hand_R","Hips")],axis=1)
    angles,ref_angles = pose_angles(p),pose_angles(reference)
    angle_error = np.stack([abs(v-ref_angles[k]) for k,v in angles.items()],axis=1)
    derivative = np.diff(p["Hips"]-reference["Hips"],axis=0)/np.diff(t)[:,None]
    transition = NORM(np.diff(derivative,axis=0),axis=1)/((t[2:]-t[:-2])*.5)
    terms = dict(intent=float(np.mean(fidelity[active]))/.05+float(np.mean(angle_error[active]))/10.,
                 ik=(p95(f["ik"][active]) or 0.)/10.,
                 physics=(p95(f["physics"][active]) or 0.)/20.,
                 transition=(p95(transition[active[1:-1]]) or 0.)/5.,
                 reversal=float(f["jitter"][active].sum())/max(1,active.sum()))
    total = .25*terms["intent"]+.20*terms["ik"]+.25*terms["physics"]+.15*terms["transition"]+.15*terms["reversal"]
    return float(total),terms

def assess(p,reference,t,phase,heights,source_log,soles,masses=None):
    f = features(p,reference,t,phase,heights,source_log,masses)
    findings = []
    def flag(kind,chain,mask,values,unit):
        for a,b in native.runs(mask):
            index = a+int(np.argmax(values[a:b]))
            findings.append(dict(issue=kind,chain=chain,start=int(a),end=int(b-1),
                                 worst=index,value=float(values[index]),unit=unit))
    for j,key in enumerate(POINTS):
        flag("轨迹折返异常",key,f["jitter"][:,j],f["z"][:,j],"σ")
    for key,angle in f["angles"].items():
        flag("过度屈曲候选",key,angle>168.,angle,"°")
    for name,chain in CHAINS:
        _,pole,valid = native.bend_plane(np.stack([p[k] for k in chain],axis=1))
        change = np.r_[0.,native.angle(pole[1:],pole[:-1])]
        flag("极向量突转",name,np.r_[False,valid[1:]&valid[:-1]]&(change>75.),change,"°")
    for code,side in ((1,"L"),(2,"R")):
        for a,b in native.runs(phase==code):
            if t[b-1]-t[a]<.12:
                continue
            h = heights[side][a:b]
            if np.ptp(h)>.012:
                # A step into empty space requires a local drop with little synchronous body drop.
                for i in range(int(a),int(b)-1):
                    end = min(b,int(np.searchsorted(t,t[i]+.20,side="right")))
                    k = i+int(np.argmin(heights[side][i:end]))
                    drop = heights[side][i]-heights[side][k]
                    if drop>.012 and abs(p["Hips"][i,1]-p["Hips"][k,1])<drop*.55:
                        findings.append(dict(issue="单脚踏空候选",chain=side,start=i,end=k,worst=i,
                                             value=float(drop*1000),unit="mm"))
                        break
    from .native_stable import contact_steps
    windows = []
    for code,side in ((1,"L"),(2,"R")):
        step = contact_steps(soles[side])
        speed = NORM(step,axis=1)/np.diff(t)
        for a,b in native.runs((phase==code)|(phase==3)):
            if b-a<3:
                continue
            rms = float(np.sqrt(np.mean(speed[a:b-1]**2)))
            windows.append(dict(side=side,start=int(a),end=int(b-1),rms_mps=rms))
            if rms>.05:
                findings.append(dict(issue="支撑滑移候选",chain=side,start=int(a),end=int(b-1),
                                     worst=int(a+np.argmax(speed[a:b-1])),value=rms,unit="m/s"))
            y = heights[side][a:b]
            if np.median(y)>.010 or y.max()>.025:
                findings.append(dict(issue="支撑悬空候选",chain=side,start=int(a),end=int(b-1),
                                     worst=int(a+np.argmax(y)),value=float(y.max()*1000),unit="mm"))
    flag("全身可达性冲突","body",f["ik"]>15.,f["ik"],"mm")
    flag("质心模拟偏差","body",f["physics"]>35.,f["physics"],"mm")
    combined,ref_angles = pose_angles(p),pose_angles(reference)
    return dict(ik_p95_mm=p95(f["ik"]),physics_p95_mm=p95(f["physics"]),
                pose_delta_p95_deg={k:p95(abs(v-ref_angles[k])) for k,v in combined.items()},
                physics_samples=int(np.isfinite(f["physics"]).sum()),
                jitter_samples=int(f["jitter"].sum()),events=findings,contact=windows,
                flexion_range_deg={k:[float(v.min()),float(v.max())] for k,v in f["angles"].items()})


def audit(source,candidate,reference,row):
    from .native_stable import FbxFile, reference_profile, ticks_per_second, surface_vertices
    from pathlib import Path
    if row["frames"]<4 or "绑定不一致" in row["reason"]:
        return dict(available=False,reason="采样不足或参考绑定不一致")
    path = Path(reference)
    stat = path.stat()
    shapes,_,_ = reference_profile(str(path),stat.st_size,stat.st_mtime_ns)
    with FbxFile(source) as file:
        rig = native.source_rig(file)
        ticks = np.asarray(file.sample_ticks(),dtype=np.int64)
        t = (ticks-ticks[0])/ticks_per_second()
        old = native.sample(file,file.stack,rig,ticks)
    with FbxFile(candidate) as file:
        new = native.sample(file,file.stack,rig,ticks)
    geo = native.geometry({"proxy_meshes":shapes},rig)
    ref = points(old,rig)
    events = [(w["start"],w["end"],w["side"]) for w in row["single_support"]["windows"]]
    phase = phase_map(len(t),row,events)
    log,_ = curve_features(ref,t)
    _,groups = gaussian_scores(log,log,phase)
    result = dict(available=True,version=1,phase_counts={k:int(np.sum(phase==i)) for i,k in enumerate(PHASES)},
                  gaussian=dict(channels=POINTS,groups=groups),phase_ranges=[
                      [int(a),int(b-1),name] for code,name in enumerate(PHASES)
                      for a,b in native.runs(phase==code)])
    for label,world in (("source",old),("final",new)):
        soles = {k:surface_vertices(world,v) for k,v in geo.items()}
        heights = {k:v[:,:,1].min(axis=1) for k,v in soles.items()}
        result[label] = assess(points(world,rig),ref,t,phase,heights,log,soles,row.get("character",{}).get("mass"))
    return result

