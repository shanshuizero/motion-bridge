"""Anticipate weight transfer and preserve airborne beats on native Biped takes."""
import numpy as np

from fbxpipe.core import FbxFile, ticks_per_second
from fbxpipe.writer_full import export_scene, write_pose_tracks
from rig_v2 import native_cleanup as native
from rig_v2.contact_fit import surface_vertices
from rig_v2.leg_intent import transported


def ease(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3.-2.*t)


def airborne(low, pelvis, clock):
    """Require simultaneous shoe clearance and an arc of the body, not a high static pose."""
    flight = np.zeros(len(low), bool)
    for a,b in native.runs(low > .035):
        if clock[b-1]-clock[a] < .075 or low[a:b].max() < .08:
            continue
        y = pelvis[max(0,a-1):b+1]
        if y.max()-max(y[0],y[-1]) > .018 or (np.ptp(y)>.06 and (a==0 or b==len(low))):
            flight[a:b] = True
    return flight


def flight_weight(clock, flight, transition=.10):
    weight = np.ones(len(clock))
    for a,b in native.runs(flight):
        distance = np.maximum(clock[a]-clock,clock-clock[b-1])
        weight = np.minimum(weight,ease(distance/transition))
    return weight


def low_support(world, rig, clock):
    """Protect a sustained low, slow knee or shin. Joint centers only approximate pads."""
    protected = np.zeros(len(clock),bool)
    for s in "LR":
        knee,ankle = (world[:,rig.ids[k+"_"+s],:3,3] for k in ("Calf","Foot"))
        speed = np.linalg.norm(np.gradient(knee,clock,axis=0),axis=1)
        near = (knee[:,1] < .085) & (knee[:,1] > -.045)
        shin = (knee[:,1] < .13) & (abs(knee[:,1]-ankle[:,1]) < .055)
        for a,b in native.runs((near | shin) & (speed < .38)):
            if clock[b-1]-clock[a] >= .08:
                protected[a:b] = True
    return protected


def transfer_windows(heights, speed, clock, flight):
    """Track the supporting foot back through quiet double support before a lift."""
    candidates = []
    for side in "LR":
        h = heights[side]
        other = heights["R" if side=="L" else "L"]
        quiet = (h < .060) & (h > -.045) & (speed[side] < .62) & ~flight
        for start,end in native.runs(quiet):
            if clock[end-1]-clock[start] < .24:
                continue
            for x,z in native.runs(other[start:end] > .085):
                lift,stop = start+x,start+z
                if clock[stop-1]-clock[lift] < .16 or other[lift:stop].max() < .16:
                    continue
                if np.median(speed[side][lift:stop]) > .28:
                    continue
                a = max(start,int(np.searchsorted(clock,clock[lift]-.70)))
                b = min(end,int(np.searchsorted(clock,clock[stop-1]+.055,side="right")))
                candidates.append((int(a),int(b),side,int(lift)))
    chosen = []
    for a,b,s,lift in sorted(candidates,key=lambda e:e[3]):
        if chosen:
            a = max(a,chosen[-1][1])
        if a <= lift and b-lift>1:
            chosen.append((a,b,s,lift))
    return chosen


def drift(sole):
    from .native_stable import contact_steps
    return np.vstack((np.zeros(2),np.cumsum(contact_steps(sole),axis=0)))


def support_plan(soles,clock,flight,quintic=False,rolls=()):
    from .native_stable import smooth
    height = {s:v[:,:,1].min(axis=1) for s,v in soles.items()}
    path = {s:drift(v) for s,v in soles.items()}
    speed = {s:np.r_[0.,np.linalg.norm(np.diff(p,axis=0),axis=1)/np.diff(clock)] for s,p in path.items()}
    dt = np.median(np.diff(clock))
    # Average over a source frame to ignore vertex handoffs while the foot rolls.
    speed = {s:smooth(v[:,None],max(.5,.014/dt))[:,0] for s,v in speed.items()}
    spans = transfer_windows(height,speed,clock,flight)
    com = np.zeros((len(clock),3))
    goals = {s:np.zeros_like(com) for s in "LR"}
    events = []
    def blend(x):
        if not quintic:
            return ease(x)
        u = np.clip(x,0.,1.)
        return u**3*(10.+u*(-15.+6.*u))
    for a,b,s,lift in spans:
        other = "R" if s=="L" else "L"
        first,last = a,b
        a = max(0,int(np.searchsorted(clock,clock[first]-.13)))
        b = min(len(clock),int(np.searchsorted(clock,clock[last-1]+.15,side="right")))
        if events:
            a = max(a,events[-1][1])
        if a>lift:
            continue
        first = max(first,a)
        t = clock[a:b]
        weight = np.ones(len(t))
        if first:
            weight *= blend((t-t[0])/max(dt,clock[first]-t[0]))
        if last<len(clock):
            weight *= blend((t[-1]-t)/max(dt,t[-1]-clock[last-1]))
        weight *= flight_weight(clock,flight)[a:b]
        roll = np.zeros(len(clock),bool)
        for e in rolls:
            if e["side"]==s and e["kind"]=="roll":
                roll[e["start"]:e["stop"]] = True
        if roll.any():
            weight *= flight_weight(clock,roll,.075)[a:b]
        # Anchor the rolling contact, allowing the ankle to pivot around the sole.
        target = np.zeros((len(t),3))
        target[:,[0,2]] = path[s][first]-path[s][a:b]
        target[:,1] = .0007-height[s][a:b]
        # Fade a fixed offset at both boundaries. Do not follow the swing trajectory.
        target[:first-a] = target[first-a]
        target[last-a:] = target[last-1-a]
        target[:,1] = np.maximum(target[:,1],np.minimum(0.,.0004-height[s][a:b]))
        if np.linalg.norm(target[:,[0,2]],axis=1).max()>.16:
            continue
        # The pelvis follows the slow shared displacement. IK absorbs only the residual.
        center = smooth(target,max(.6,.066/dt))
        com[a:b] = center*weight[:,None]
        goals[s][a:b] = target*weight[:,None]
        # Keep the trailing foot's existing footprint until it lifts. Ease out in time.
        release = blend((t-clock[lift]+.055)/.17)
        trailing = center*release[:,None]
        trailing[:,1] = np.maximum(trailing[:,1],np.minimum(0.,.0004-height[other][a:b]))
        goals[other][a:b] = trailing*weight[:,None]
        events.append((a,b,s,lift,weight))
    return com,goals,events


def solve_legs(world,rig,com,goals,clock):
    from .native_stable import smooth
    chains = {}
    # Lower the carrier enough to retain the measured bend reserve on both sides.
    required = np.zeros(len(clock))
    for s in "LR":
        ids = [rig.ids[k+"_"+s] for k in ("Thigh","Calf","Foot")]
        hip,knee,ankle = [world[:,j,:3,3] for j in ids]
        lengths = np.stack([np.linalg.norm(knee-hip,axis=1),np.linalg.norm(ankle-knee,axis=1)],axis=1)
        span = np.linalg.norm(ankle-hip,axis=1)
        margin = np.minimum(.004,lengths.sum(axis=1)-span)
        desired = ankle+goals[s]-hip-com
        vertical = np.sqrt(np.maximum(0.,(lengths.sum(axis=1)-margin)**2-(desired[:,[0,2]]**2).sum(1)))
        required = np.maximum(required,-desired[:,1]-vertical)
        chains[s] = ids,hip,knee,ankle,lengths
    com[:,1] -= np.maximum(required,smooth(required[:,None],max(.6,.035/np.median(np.diff(clock))))[:,0])
    posed = world.copy()
    for s,(ids,hip,knee,ankle,lengths) in chains.items():
        start = hip+com
        goal = ankle+goals[s]
        chord = native.unit(goal-start)
        original,pole,valid = native.bend_plane(world[:,ids][:,:,:3,3])
        if not valid.all():
            # Transport an observed neighboring plane through near-straight samples.
            reliable = np.flatnonzero(valid)
            if not len(reliable):
                raise ValueError("No observable knee plane on "+s)
            for j in np.flatnonzero(~valid):
                ref = reliable[np.argmin(abs(reliable-j))]
                pole[j] = transported(original[j],original[ref],pole[ref])
        bend = transported(chord,original,pole)
        middle,end = native.two_bone_ik(start,goal,lengths,bend)
        if np.max(np.linalg.norm(end-goal,axis=1))>.0001:
            raise ValueError("Unreachable stance on "+s)
        # Unmodified samples retain their exact source orientation even at an IK singularity.
        active = np.linalg.norm(goals[s]-com,axis=1)>1.e-7
        middle[~active] = (knee+com)[~active]
        h,k,f = ids
        posed[:,h,:3,:3] = native.fk_intent.aim(knee-hip,middle-start,world[:,h,:3,:3])
        posed[:,k,:3,:3] = native.fk_intent.aim(ankle-knee,end-middle,world[:,k,:3,:3])
        for j,pos in zip(ids,(start,middle,end)):
            posed[:,j,:3,3] = pos
    return posed


def fit_transfer(old,rig,soles,clock,com,goals,events,protected,baseline,density,first_only=False):
    """Share weight transfer with the pelvis without stretching the other leg."""
    from .native_stable import (contact_steps,jerk_statistics,knee_curves,within_jerk_budget,
                                slip_warnings,jerk_warning,window_metrics)
    windows = baseline.get("windows",[])
    spans = [(w["side"],w["start"]*density,w["end"]*density+1) for w in windows]
    steps = {s:contact_steps(sole) for s,sole in soles.items()}
    time = clock[::density]
    budget = jerk_statistics(knee_curves(old,rig,density),time)
    original = baseline.get("knee_jerk_mps3")
    if original:
        budget = np.minimum(budget,np.array([original["source_p95"],original["source_peak"]]))
    rejected = []
    from . import native_plausibility as body
    ref = body.points(old[::density],rig)
    source_log,_ = body.curve_features(ref,time)
    active = np.zeros(len(clock),bool)
    core = []
    for a,b,s,_,weight in events:
        active[a:b] = True
        for lo,hi in native.runs(weight>.9999):
            if hi-lo>=2:
                core.append(((lo+a)/density,(hi+a-1)/density,s))
    phase = body.phase_map(len(time),baseline,core)
    best = None
    prior_worst = max((w.get("fit_rms_mps",w["source_rms_mps"]) for w in windows),default=0.)
    cubic_limit = None
    scores = []
    rolls = baseline.get("contact_intent",{}).get("events",[])
    plans = [("cubic",com,goals),("quintic",*support_plan(soles,clock,protected,quintic=True,rolls=rolls)[:2])]
    choices = ((0.,0.),(1.,0.),(.5,0.),(1.,.5),(1.,1.),(0.,1.))
    for transition,com,goals,follow,share in ((*plan,*pair) for plan in plans for pair in choices):
        center = com.copy()
        targets = {s:g.copy() for s,g in goals.items()}
        for a,b,s,*_ in events:
            other = "R" if s=="L" else "L"
            center[a:b] += share*(targets[s][a:b]-center[a:b])
            targets[other][a:b] += follow*(center[a:b]-targets[other][a:b])
        drift_steps = {s:v+np.diff(targets[s][:,[0,2]],axis=0) for s,v in steps.items()}
        estimates = window_metrics(drift_steps,clock,spans)
        worst = max(estimates,default=0.)
        if cubic_limit is None and transition=="quintic":
            cubic_limit = prior_worst
        if cubic_limit is not None and worst>cubic_limit+1.e-6:
            rejected.append(f"支撑窗最差滑移高于基准 {worst:.6f} > {cubic_limit:.6f} m/s")
            continue
        issues = slip_warnings([dict(w,fit_rms_mps=r) for w,r in zip(windows,estimates)])
        if issues:
            rejected.append(issues[0])
            continue
        try:
            posed = solve_legs(old,rig,center,targets,clock)
        except ValueError as exc:
            rejected.append(str(exc))
            continue
        if np.any(abs(center[protected])>.0001):
            rejected.append("换重影响腾空或低位支撑")
            continue
        measured = jerk_statistics(knee_curves(posed,rig,density),time)
        if not within_jerk_budget(measured,budget):
            rejected.append(jerk_warning(measured,budget))
            continue
        if cubic_limit is None:
            cubic_limit = worst
        # Predict the whole hierarchy. solve_legs writes the six IK joints only.
        projection = {k:v+center[::density] for k,v in ref.items()}
        heights = {}
        for s in "LR":
            for joint in ("Thigh","Calf","Foot"):
                key = joint+"_"+s
                projection[key] = posed[::density,rig.ids[key],:3,3]
            projection["Ball_"+s] = ref["Ball_"+s]+targets[s][::density]
            heights[s] = soles[s][::density,:,1].min(1)+targets[s][::density,1]
        score,terms = body.score_plan(projection,ref,time,phase,heights,source_log,active[::density],
                                      baseline.get("character",{}).get("mass"))
        if not np.isfinite(score):
            rejected.append("全身预测数值无效")
            continue
        info = dict(trailing_follow=follow,pelvis_share=share,transition=transition,score=score,
                    terms=terms,worst_slip_mps=worst,baseline_limit_mps=cubic_limit)
        scores.append(info)
        if best is None or score<best[0]:
            best = score,center,posed,info
        if first_only:
            break
    if best is not None:
        _,center,posed,info = best
        return center,posed,budget,dict(**info,alternatives=scores,rejected_plans=list(dict.fromkeys(rejected)),
                                        first_rejected=not any(x["transition"]=="cubic" and
                                        x["trailing_follow"]==x["pelvis_share"]==0 for x in scores))
    raise ValueError("，".join(dict.fromkeys(rejected)))


def stance_pass(source,output,reference,baseline):
    # If the best prediction fails SDK validation, re-open the unedited input
    # and retry the first feasible cubic plan once, before giving up the stage.
    selected = {}
    try:
        return _stance_pass(source,output,reference,baseline,selected)
    except ValueError as exc:
        if not selected.get("different"):
            raise
        report = _stance_pass(source,output,reference,baseline,{},first_only=True)
        report["plan"]["retry_reason"] = str(exc)
        return report


def _stance_pass(source,output,reference,baseline,selected,first_only=False):
    from .native_stable import (reference_profile, write_center, check_clock, skin_floor, contact_steps,
                                knee_curves, jerk_statistics, within_jerk_budget, jerk_warning, slip_warnings)
    stat = reference.stat()
    shapes,_,skin = reference_profile(str(reference),stat.st_size,stat.st_mtime_ns)
    with FbxFile(source) as f:
        rig = native.source_rig(f)
        geo = native.geometry({"proxy_meshes":shapes},rig)
        frames = np.array(f.sample_ticks(),dtype=np.int64)
        density = 4
        ticks = np.r_[(frames[:-1,None]+np.diff(frames)[:,None]*np.arange(density)//density).ravel(),frames[-1]]
        clock = (ticks-ticks[0])/ticks_per_second()
        ids = [rig.ids[k+"_"+s] for s in "LR" for k in ("Thigh","Calf","Foot")]
        joints = ids+[rig.ids["Hips"],rig.ids["Ball_L"],rig.ids["Ball_R"]]
        old = native.sample(f,f.stack,rig,ticks)
        soles = {s:surface_vertices(old,g) for s,g in geo.items()}
        flight = np.zeros(len(clock),bool)
        for a,b in baseline.get("airborne_samples",[])+baseline.get("low_support_samples",[]):
            flight[a:b] = True
        com,goals,events = support_plan(soles,clock,flight,rolls=baseline.get("contact_intent",{}).get("events",[]))
        if not any(np.any((e[-1]>.9999)[1:]&(e[-1]>.9999)[:-1]) for e in events):
            return dict(applied=False,windows=[])
        com,posed,budget,plan = fit_transfer(old,rig,soles,clock,com,goals,events,flight,baseline,density,first_only)
        selected["different"] = plan["score"] != plan["alternatives"][0]["score"]
        basis = f.axis_to_canonical()
        write_center(f,rig,ticks,com)
        tracks = {}
        for j in ids:
            name = rig.skeleton.names[j]
            pose = posed[:,j].copy()
            pose[:,:3,:3] = basis.T@pose[:,:3,:3]@basis
            pose[:,:3,3] = pose[:,:3,3]@basis/f.meters_per_unit
            tracks[name] = (f.bone_by_name[name].node,pose)
        write_pose_tracks(f.scene,f.stack.GetMember(0),ticks,tracks,translation_nodes=set(),replace_interval=True)
        export_scene(f.manager,f.ios,f.scene,output)
        with FbxFile(output) as read:
            check_clock(f,read)
            new = native.sample(read,read.stack,rig,ticks,joints)
            error = np.linalg.norm(new[:,ids][:,:,:3,3]-posed[:,ids][:,:,:3,3],axis=-1).max()
            if error>.0001:
                raise ValueError(f"Stance readback position error {error:g}")
            after = {s:surface_vertices(new,g) for s,g in geo.items()}
            measured = jerk_statistics(knee_curves(new,rig,density),clock[::density])
            if not within_jerk_budget(measured,budget+.02):
                raise ValueError(jerk_warning(measured,budget+.02))
            report = dict(applied=True,windows=[],legs={},plan=plan,knee_jerk_after=measured.tolist(),readback_mm=float(error*1000),
                          min_mm=float(min(v[:,:,1].min() for v in after.values())*1000),
                          skin_min_mm=float(skin_floor(read,rig,new,ticks,skin).min()*1000))
            report["baseline_windows"] = []
            for window in baseline.get("windows",[]):
                a,b=window["start"]*density,window["end"]*density+1
                v=after[window["side"]][a:b]
                y=v[:,:,1].min(1)
                speed=contact_steps(v)/np.diff(clock[a:b])[:,None]
                report["baseline_windows"].append(dict(window,fit_rms_mps=float(np.sqrt(np.mean(np.sum(speed**2,axis=1)))),
                    clearance_p50_mm=float(np.median(y)*1000),clearance_max_mm=float(y.max()*1000)))
            if slip_warnings(report["baseline_windows"]):
                raise ValueError("，".join(slip_warnings(report["baseline_windows"])))
            if max((w["fit_rms_mps"] for w in report["baseline_windows"]),default=0.)>plan["baseline_limit_mps"]+1e-5:
                raise ValueError("回读后最差支撑窗滑移超过基准")
            if report["skin_min_mm"] < min(-.5,baseline.get("skin_min_after_mm",0.)-.1):
                raise ValueError(f"换重后鞋底穿地 {report['skin_min_mm']:.2f} mm")
            for s in "LR":
                chain = [rig.ids[k+"_"+s] for k in ("Thigh","Calf","Foot")]
                p,q = [w[:,chain][:,:,:3,3] for w in (old,new)]
                c0,u,v = native.bend_plane(p)
                c1,w,z = native.bend_plane(q)
                good = v & z
                delta = native.angle(transported(c1,c0,u)[good],w[good])
                flex = native.angle(q[:,1]-q[:,0],q[:,2]-q[:,1])
                length = np.linalg.norm(np.diff(q,axis=1),axis=-1)-np.linalg.norm(np.diff(p,axis=1),axis=-1)
                if np.max(abs(length))>.0001 or np.max(delta,initial=0.)>.25:
                    raise ValueError("Knee plane or length regression on "+s)
                report["legs"][s] = dict(pole_error_deg=float(np.max(delta,initial=0.)),
                    min_bend_deg=float(flex.min()),max_length_error_mm=float(abs(length).max()*1000))
            for lo,hi,s,lift in [(int(x+a),int(z+a),s,lift) for a,b,s,lift,weight in events
                                 for x,z in native.runs(weight>.9999) if z-x>=2]:
                def metrics(v):
                    y = v[lo:hi,:,1].min(1)
                    stride = contact_steps(v[lo:hi])
                    return dict(height_max_mm=float(y.max()*1000),height_min_mm=float(y.min()*1000),
                                rms_mps=float(np.sqrt(np.mean(np.sum((stride/np.diff(clock[lo:hi])[:,None])**2,axis=1)))))
                pre,post = metrics(soles[s]),metrics(after[s])
                if post["rms_mps"]>.005 or post["height_max_mm"]>2.:
                    raise ValueError("Support contact failed on "+s)
                report["windows"].append(dict(side=s,start=lo/density,end=(hi-1)/density,
                                              lift=lift/density,before=pre,after=post))
            return report
