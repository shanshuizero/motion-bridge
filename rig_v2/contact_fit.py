"""Source-timed world-space support constraints for the authored biped."""
import numpy as np

from fbxpipe.solver import angle, matrices, quaternions, swing, unit
from rig_v2.kneeling import minimum_height, runs, surfaces, proxy_points
from umf.core import q_slerp


def mesh_points(spec,rig):
    result={}
    for name,shape in spec.get("proxy_meshes",{}).items():
        j=rig.skeleton.index[shape["parent"]]
        points=proxy_points(shape)
        result[name]=(j,points)
    return result


def surface_vertices(world,geometry):
    return np.concatenate([points@world[:,j,:3,:3].transpose(0,2,1)+world[:,j,None,:3,3]
                           for j,points in geometry.items()],axis=1)


def support_metrics(rig,spec,world,clock,windows):
    shapes=mesh_points(spec,rig)
    records=[]
    for e in windows:
        a,b=e["start"],e["end"]+1
        if b-a<2:continue
        side=e["foot"].lower()
        parts=("shin_surface",) if e["joint"]==rig.slots.get("Calf_"+side.upper()) else ("hindfoot","forefoot")
        geometry=dict(shapes[k+"_"+side] for k in parts if k+"_"+side in shapes)
        if not geometry:continue
        vertices=surface_vertices(world[a:b],geometry)
        rows=np.arange(b-a-1)
        j=((vertices[:-1,:,1]+vertices[1:,:,1])*.5).argmin(axis=1)
        step=vertices[rows+1,j]-vertices[rows,j]
        speed=np.linalg.norm(step[:,[0,2]],axis=1)/np.diff(clock[a:b])
        records.append({**e,"material_horizontal_rms_mps":float(np.sqrt(np.mean(speed**2))),
                        "maximum_surface_height_m":float(vertices[:,:,1].min(axis=1).max())})
    return {"clock":"source_samples_before_fbx_interpolation","windows":records,
            "fixed_landmark_measure":"pose.contact_anchor_error"}


def mix_rotation(a,b,t):
    u,_,v=np.linalg.svd((1.-t)*a+t*b)
    u[...,:,-1]*=np.linalg.det(u@v)[...,None]
    return u@v


def roll_offsets(world,ankle,geometry,steps,*,include_height=False):
    """Integrate ankle travel on the rotating sole, from the start of each interval."""
    joints=list(geometry)
    rot=world[...,:3,:3][:,joints]
    foot=world[:,ankle,:3,:3]
    relative=world[...,:3,3][:,joints]-world[:,ankle,None,:3,3]
    rest=relative@foot
    path=np.zeros((steps+1,len(world)-1,3))
    before=surface_vertices(world[:-1],geometry)-world[:-1,ankle,None,:3,3]
    heights=[before[:,:,1].min(axis=1)] if include_height else None
    rows=np.arange(len(before))
    for k in range(1,steps+1):
        t=k/steps
        axes=mix_rotation(rot[:-1],rot[1:],t)
        basis=mix_rotation(foot[:-1],foot[1:],t)
        centers=((1.-t)*rest[:-1]+t*rest[1:])@basis.transpose(0,2,1)
        after=np.concatenate([geometry[j]@axes[:,i].transpose(0,2,1)+centers[:,i,None,:]
                              for i,j in enumerate(joints)],axis=1)
        lowest=(before[:,:,1]+after[:,:,1]).argmin(axis=1)
        path[k]=path[k-1]+before[rows,lowest]-after[rows,lowest]
        if include_height:heights.append(after[:,:,1].min(axis=1))
        before=after
    return (path,np.stack(heights)) if include_height else path


def guard_foot_heading(rig, world, side, ray, observed, valid):
    heel, toe, foot = [rig.ids[k+"_"+side] for k in ("Heel","Toe","Foot")]
    forward = unit(world[:,toe,:3,3]-world[:,heel,:3,3])
    error = angle(forward,ray)
    # A single toe witness does not observe roll. Apply only the swing needed
    # to keep the front in the observed hemisphere, with a gradual onset.
    use = np.flatnonzero(valid & observed & (error>62.))
    if not len(use):
        return world
    local, offsets = rig.localize(world[...,:3,:3],world[...,:3,3])
    delta = quaternions(np.stack([swing(forward[i],ray[i]) for i in use]))
    rotation = matrices([q_slerp([0.,0.,0.,1.],q,(error[i]-62.)/error[i]) for i,q in zip(use,delta)])
    parent = rig.parents[foot]
    local[use,foot] = world[use,parent,:3,:3].transpose(0,2,1)@rotation@world[use,foot,:3,:3]
    out = world.copy()
    out[use] = rig.fk(local[use],offsets[use])
    return out


def planted_orientation(rig,world,windows,clock,cuts,observed,valid,kneel):
    """Use the authored flat-foot frame for stationary support with no forefoot witness."""
    local,offsets=rig.localize(world[...,:3,:3],world[...,:3,3])
    changed=False
    for col,side in enumerate("LR"):
        spans=[(a,b) for s,a,b,_,_,method in windows if s==side and method!="stationary_bilateral_kneel"]
        if not spans or observed[side].all():continue
        j=rig.ids["Foot_"+side];p=rig.parents[j]
        heel,toe=[rig.ids[part+"_"+side] for part in ("Heel","Toe")]
        frame=world[:,j,:3,:3]
        flat=rig.rest[toe]-rig.rest[heel]
        flat[1]=0.
        forward=world[:,toe,:3,3]-world[:,heel,:3,3]
        weights=np.zeros(len(clock))
        for a,b in spans:
            direction=np.median(forward[a:b],axis=0)
            direction[1]=0.
            if np.linalg.norm(direction)<1e-7:continue
            neutral=swing(flat,direction)@rig.bind[j,:3,:3]
            distance=np.maximum(clock[a]-clock,clock-clock[b-1])
            gain=np.clip(1.-distance/.10,0.,1.)
            gain*=gain*(3.-2.*gain)
            part=np.searchsorted(cuts,np.arange(len(clock)),side="right")
            use=(gain>weights)&valid[:,col]&~observed[side]&(kneel==0.)&(part==part[a])
            if not use.any():continue
            q=quaternions(neutral)
            blend=matrices([q_slerp(old,q,w) for old,w in zip(quaternions(frame[use]),gain[use])])
            local[use,j]=world[use,p,:3,:3].transpose(0,2,1)@blend
            weights[use]=gain[use];changed=True
    return rig.fk(local,offsets) if changed else world


def treadmill_support(world,source,source_pos,soles,windows,clock,cuts,valid):
    """Recover ground travel only for a stationary pelvis and alternating low backstrokes."""
    if windows or len(cuts) or set(soles)!={"L","R"} or len(clock)<8 or clock[-1]-clock[0]<.45:
        return world,windows,{}
    pelvis=source_pos[:,source.ids["Hips"]]
    feet=source_pos[:,[source.ids["Foot_L"],source.ids["Foot_R"]]]
    if (not valid.all() or np.linalg.norm(np.ptp(pelvis[:,[0,2]],axis=0))>.05 or
        np.median(pelvis[:,1]-feet[...,1].min(axis=1))<.42 or
        any("tail" in n.lower() for n in source.skeleton.names)):
        return world,windows,{}
    flat=feet[:,:,[0,2]]
    centered=(flat-flat.mean(axis=0)).reshape(-1,2)
    _,s,vt=np.linalg.svd(centered,full_matrices=False)
    along=flat@vt[0]
    if s[0]<4*s[1] or np.ptp(along,axis=0).min()<.28 or np.corrcoef(along.T)[0,1]>-.65:
        return world,windows,{}
    velocity=np.gradient(along,clock,axis=0)
    h=feet[...,1]
    low=(h<np.quantile(h,.4,axis=0))&(h<h[:,::-1]-.015)
    phases=[]
    speeds=[]
    for col in range(2):
        if low[:,col].sum()<3:return world,windows,{}
        speed=np.median(velocity[low[:,col],col])
        phase=low[:,col]&(velocity[:,col]*np.sign(speed)>.25)
        spans=[(a,b) for a,b in runs(phase) if b-a>=2 and clock[b-1]-clock[a]>=.08]
        if not spans:return world,windows,{}
        speeds.append(speed);phases.append(spans)
    if speeds[0]*speeds[1]<=0. or min(abs(np.array(speeds)))<.3:return world,windows,{}
    travel=np.zeros((len(clock),3))
    travel[:,[0,2]]=-(clock-clock[0])[:,None]*np.mean(speeds)*vt[0]
    moved=world.copy()
    moved[...,:3,3]+=travel[:,None]
    events=[]
    for side,spans in zip("LR",phases):
        _,nodes=soles[side]
        for a,b in spans:
            node=nodes[int(np.median(moved[...,1,3][a:b,nodes],axis=0).argmin())]
            events.append((side,a,b,node,np.median(moved[a:b,node,:3,3],axis=0),"alternating_in_place_stride"))
    return moved,events,{"inferred_treadmill_travel_m":travel}


def support_windows(world,rig,soles,windows,source_heights,ground,source_ankles,clock,cuts,valid,kneel,
                    landmarks=None):
    result = list(windows)
    for col,side in enumerate("LR"):
        if side not in soles:
            continue
        ankle, nodes = soles[side]
        for part in np.split(np.arange(len(clock)),cuts):
            known = np.zeros(len(clock),bool)
            for s,a,b,*_ in windows:
                if side==s:
                    known[a:b]=True
            h = source_heights[side][part]-ground
            if len(part)<3:
                continue
            slope = np.gradient(h,clock[part])
            # A brief, low vertical plateau can be a stance even in a treadmill
            # cycle. A sustained translating slide supplies no fixed anchor.
            low = (h<.035)&(abs(slope)<.48)&valid[part,col]&(kneel[part]==0.)
            for a,b in runs(low):
                idx = part[a:b]
                if known[idx].any() or len(idx)<3 or clock[idx[-1]]-clock[idx[0]]<.055:
                    continue
                span = np.ptp(source_ankles[side][idx][:,[0,2]],axis=0)
                if np.linalg.norm(span)>.24 or (clock[idx[-1]]-clock[idx[0]]>.48 and np.linalg.norm(span)>.075):
                    continue
                node = nodes[int(np.median(world[idx][:,nodes,1,3],axis=0).argmin())]
                result.append((side,int(idx[0]),int(idx[-1]+1),node,np.median(world[idx,node,:3,3],axis=0),"low_source_support"))
        if not landmarks or side not in landmarks:
            continue
        point,uses_ankle,observed=landmarks[side]
        for part in np.split(np.arange(len(clock)),cuts):
            if len(part)<3:continue
            trace=point[part]
            local_floor=np.percentile(trace[:,1],3)
            speed=np.linalg.norm(np.diff(trace,axis=0),axis=1)/np.diff(clock[part])
            low=(trace[:,1]<=min(local_floor+.045,ground+(.22 if uses_ankle else .13)))
            low &= valid[part,col] & observed[part] & (kneel[part]==0.)
            for a,b in runs(low[:-1]&low[1:]&(speed<.16)):
                first,stop=int(part[a]),int(part[b])+1
                if clock[stop-1]-clock[first]<.075:continue
                touching=[w for w in result if w[0]==side and w[5]!="stationary_bilateral_kneel" and
                          part[0]<=w[1]<=part[-1] and w[1]<stop and first<w[2]]
                if any(w[1]<=first and w[2]>=stop for w in touching):continue
                first=min([first]+[w[1] for w in touching]);stop=max([stop]+[w[2] for w in touching])
                result=[w for w in result if all(w is not v for v in touching)]
                node=nodes[int(np.median(world[...,1,3][first:stop,nodes],axis=0).argmin())]
                result.append((side,first,stop,node,np.median(world[first:stop,node,:3,3],axis=0),
                               "stationary_source_landmark"))
    return result


def fit_floor(rig,spec,world,chains,soles,windows,clock,cuts,valid,kneel,refit,max_reach,supported):
    """Lock the active contact landmark horizontally, allowing a foot to roll."""
    floor=float(spec["reference"]["ground_y_m"])
    count=len(clock)
    plans={}
    revised=[]
    shapes=mesh_points(spec,rig)
    for side,(ankle,nodes) in soles.items():
        label="leg_"+side
        if label not in chains:
            continue
        ids,_,lengths=chains[label]
        leg_geometry=surfaces(spec,rig,side)
        foot_geometry={j:v for j,v in leg_geometry.items() if j not in ids[:2]}
        physical_sole=dict(v for k,v in shapes.items() if k in ("hindfoot_"+side.lower(),"forefoot_"+side.lower()))
        if physical_sole:
            leg_geometry=dict(v for k,v in shapes.items() if k.endswith("_"+side.lower()) and
                              k.startswith(("thigh_surface","shin_surface","hindfoot","forefoot")))
        vertices=surface_vertices(world,physical_sole or foot_geometry)
        height=vertices[:,:,1].min(axis=1)-floor
        current=world[:,ankle,:3,3]
        request=np.zeros_like(current)
        weight=np.zeros(count)
        active=np.zeros(count,bool)
        spans=sorted((w for w in windows if w[0]==side and w[5]!="stationary_bilateral_kneel"),key=lambda w:w[1])
        for k,(_,a,b,node,_,method) in enumerate(spans):
            anchor=np.median(world[a:b,node,:3,3],axis=0)
            lo=a
            while lo>0 and clock[a]-clock[lo-1]<.115 and lo not in cuts and not kneel[lo-1]:
                lo-=1
            hi=b
            while hi<count and clock[hi]-clock[b-1]<.115 and hi not in cuts and not kneel[hi]:
                hi+=1
            if k:lo=max(lo,(spans[k-1][2]+a)//2)
            if k+1<len(spans):hi=min(hi,(b+spans[k+1][1]+1)//2)
            idx=np.arange(lo,hi)
            blend=np.clip(1.-np.maximum(clock[a]-clock[idx],clock[idx]-clock[b-1])/.115,0.,1.)
            blend=blend*blend*(3.-2.*blend)
            contact_geometry=physical_sole or foot_geometry
            phase_specific=method in ("confirmed_heel","confirmed_forefoot","predicted_heel","predicted_forefoot")
            if phase_specific:
                marker=("hindfoot_" if method.endswith("_heel") else "forefoot_")+side.lower()
                if marker in shapes:
                    contact_geometry=dict([shapes[marker]])
            increments=roll_offsets(world[a:b],ankle,contact_geometry,16)[-1]
            roll=np.vstack((np.zeros(3),np.cumsum(increments,axis=0)))-(current[a:b]-current[a])
            roll-=np.median(roll,axis=0)
            correction=roll[np.clip(idx-a,0,b-a-1)].copy()
            if phase_specific:
                contact_height=surface_vertices(world[idx],contact_geometry)[:,:,1].min(axis=1)-floor
                correction[:,1]=-contact_height
            else:
                correction[:,1]=-height[idx]
            request[idx]+=blend[:,None]*correction
            weight[idx]=np.maximum(weight[idx],blend)
            active[a:b]=True
            revised.append((side,a,b,node,anchor,method))
        # Outside a stance the floor is unilateral. Preserve swing clearance.
        request[:,1]=np.maximum(request[:,1],-height)
        mask=valid[:,"LR".index(side)]&(kneel==0.)
        request[~mask]=0.
        plans[side]=(ids,lengths,current+request,active,mask,leg_geometry)
    if not plans:
        return world,windows,{}
    core=dict(v for k,v in shapes.items() if not k.startswith(("upper_arm","forearm","hand_","thigh_","shin_","hindfoot","forefoot")))
    local,offsets=rig.localize(world[...,:3,:3],world[...,:3,3])
    shift=np.zeros((count,3))
    if core:
        shift[:,1]=np.maximum(floor-minimum_height(world,core),0.)
    flight=np.logical_and.reduce([~v[3] for v in plans.values()])&(kneel==0.)
    if shapes:
        shift[flight,1]=np.maximum(shift[flight,1],floor-minimum_height(world,dict(shapes.values()))[flight])
        for ids,_,goal,_,_,_ in plans.values():
            goal[flight,1]=np.maximum(goal[flight,1],world[flight,ids[2],1,3]+shift[flight,1])
    # Project the shared pelvis into both reachable leg volumes.
    for _ in range(24):
        delta=np.zeros_like(shift)
        for side,(ids,lengths,goal,active,mask,_) in plans.items():
            edge=world[:,ids[0],:3,3]+shift-goal
            distance=np.linalg.norm(edge,axis=1)
            excess=np.maximum(distance-max_reach(rig,"leg_"+side,lengths),0.)
            adjust=mask&(active|(np.linalg.norm(goal-world[:,ids[2],:3,3],axis=1)>1e-8))
            delta-=unit(edge)*np.where(adjust,excess,0.)[:,None]
        shift+=.65*delta
        if np.max(np.linalg.norm(delta,axis=1))<1e-8:
            break
    offsets[:,rig.root]+=shift
    result=world
    for _ in range(48):
        for side,(ids,lengths,goal,active,mask,_) in plans.items():
            use=mask&((np.linalg.norm(goal-world[:,ids[2],:3,3],axis=1)>1e-9)|(np.linalg.norm(shift,axis=1)>1e-9))
            if use.any():
                refit(rig,world,local,"leg_"+side,ids,lengths,use,world[use,ids[0],:3,3]+shift[use],
                      goal[use],world[use,ids[2],:3,:3])
        result=rig.fk(local,offsets)
        lift=np.maximum.reduce([np.where(mask,np.maximum(floor-minimum_height(result,g),0.),0.)
                                for ids,lengths,goal,active,mask,g in plans.values()])
        if lift.max()<1e-6:
            break
        # A deeply folded thigh/shin may hit before the foot. Raise the body
        # and refit each planted ankle to the same world anchor.
        shift[:,1]+=lift
        offsets[:,rig.root,1]+=lift
    for side in "LR":
        arm=chains.get("arm_"+side)
        arm_geometry=dict(v for k,v in shapes.items() if k.endswith("_"+side.lower()) and
                          k.startswith(("upper_arm","forearm","hand_")))
        if arm is None or not arm_geometry:
            continue
        ids,_,lengths=arm
        for _ in range(12):
            lift=np.maximum(floor-minimum_height(result,arm_geometry),0.)
            use=(lift>1e-6)&supported[:,list(ids)].all(axis=1)
            if not use.any():
                break
            goals=result[use,ids[2],:3,3].copy()
            goals[:,1]+=lift[use]
            refit(rig,result,local,"arm_"+side,ids,lengths,use,result[use,ids[0],:3,3],goals,result[use,ids[2],:3,:3])
            result=rig.fk(local,offsets)
    # Products of evaluated SDK matrices accumulate roundoff through long
    # hierarchies. Recompose the solved local orientations on SO(3).
    proper = matrices(quaternions(local))
    proper[~supported] = np.broadcast_to(rig.rest_local, proper.shape)[~supported]
    result=rig.fk(proper,offsets)
    revised.extend(w for w in windows if w[5]=="stationary_bilateral_kneel" or w[0] not in plans)
    return result,revised,{"support_pelvis_delta_m":shift}
