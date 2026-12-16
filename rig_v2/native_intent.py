"""Derive body proportions and contact intent from the reference and original motion only."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from fbxpipe.core import FbxFile, fbx_matrix_np
from fbxpipe.skinning import skinned_meshes
from . import native_cleanup as native

BASE = {"torso":.5,"head":.08,"Thigh":.10,"Calf":.046,"Foot":.014,
        "UpperArm":.028,"LowerArm":.016,"Hand":.006}


def profile(path):
    p = Path(path).resolve()
    st = p.stat()
    return _profile(str(p),st.st_size,st.st_mtime_ns)


@lru_cache(maxsize=3)
def _profile(path,size,mtime):
    """Keep only body LOD0, excluding interchangeable gloves, masks and armor."""
    pads = {}
    radius = {}
    with FbxFile(path) as f:
        rig = native.source_rig(f)
        rest,xyz = rig.skeleton.fk()
        pos = {k:xyz[i] for k,i in rig.ids.items()}
        cloud = []
        meshes = []
        for node,mesh,skins in skinned_meshes(f):
            name = node.GetName().lower()
            if not name.endswith("lod0") or not skins[0].GetClusterCount():
                continue
            pad = "legpad" in name
            if not pad and not any(k in name for k in ("_head_","_top_","_bottom_","_handleft_","_handright_","_shoe_","_body_")):
                continue
            mat = f.fbx.FbxAMatrix()
            skins[0].GetCluster(0).GetTransformMatrix(mat)
            pivot = f.fbx.FbxNode.EPivotSet.eSourcePivot
            geom = f.fbx.FbxAMatrix(node.GetGeometricTranslation(pivot),node.GetGeometricRotation(pivot),
                                    node.GetGeometricScaling(pivot))
            pts = np.array([tuple(mesh.GetControlPointAt(i))[:3]+(1.,) for i in range(mesh.GetControlPointsCount())])
            points = pts@fbx_matrix_np(geom).T@fbx_matrix_np(mat).T
            points = points[:,:3]@f.axis_to_canonical().T*f.meters_per_unit
            if pad:
                # A conservative rigid shin proxy. Ignore shoe and thigh attachments.
                for s in "LR":
                    k = "Calf_"+s
                    vec = pos["Foot_"+s]-pos[k]
                    axis = (points-pos[k])@vec/(vec@vec)
                    keep = (axis>=-.12)&(axis<.82)&(np.linalg.norm(points-pos[k]-axis[:,None]*vec,axis=1)<.16)
                    if keep.sum()>10:
                        local = (points[keep]-pos[k])@rest[rig.ids[k],:3,:3]
                        # Support in a set of directions retains extremal points.
                        directions = np.indices((5,5,5)).reshape(3,-1)-2
                        pads[s] = local[np.unique((local@directions).argmax(axis=0))]
            else:
                meshes.append(node.GetName())
                cloud.append(points)
        bodies = {"torso":("Hips","Neck",.155,.59),"head":("Neck","Head",.104,.105)}
        for s in "LR":
            for a,b,r,l in (("Thigh","Calf",.091,.47),("Calf","Foot",.062,.45),("Foot","Ball",.057,.15),
                            ("UpperArm","LowerArm",.055,.30),("LowerArm","Hand",.046,.26)):
                bodies[a+"_"+s] = (a+"_"+s,b+"_"+s,r,l)
        points = np.vstack(cloud) if cloud else np.empty((0,3))
        weights = {"Hand_L":.006,"Hand_R":.006}
        for k,(a,b,r,l) in bodies.items():
            v = pos[b]-pos[a]
            length = np.linalg.norm(v)
            u = (points-pos[a])@v/max(1.e-8,v@v)
            dist = np.linalg.norm(points-pos[a]-u[:,None]*v,axis=1)
            section = dist[(u>.16)&(u<.84)&(dist<1.65*r)&(dist>.4*r)]
            measured = len(section)>=18
            rad = float(np.percentile(section,55)) if measured else r
            ratio = np.clip((rad/r)**2*(length/l),.60,1.55)
            weights[k] = BASE[k.split("_")[0]]*(.5+.5*ratio) if cloud else BASE[k.split("_")[0]]
            radius[k] = dict(radius_m=rad,length_m=float(length),vertices=len(section),estimated=not measured)
        total = sum(weights.values())
        mass = {k:float(x/total) for k,x in weights.items()}
        return dict(mass=mass,sections=radius,body_meshes=meshes,shin_sides=sorted(pads)),pads


def pad_height(world,rig,pads,s):
    if s not in pads:
        return np.full(len(world),np.inf)
    shin = world[:,rig.ids["Calf_"+s]]
    return (shin[:,1,:3]@pads[s].T).min(1)+shin[:,1,3]


def sustained(active,t,seconds):
    mask = np.zeros(len(t),bool)
    for a,b in native.runs(active):
        if t[b-1]-t[a]>=seconds:
            mask[a:b] = True
    return mask


def infer(w,rig,soles,t,pads):
    """Rule-based, multi-label. Never infer a sport or class from a file name."""
    from .native_stable import contact_steps
    n = len(t)
    p = lambda k: w[:,rig.ids[k],:3,3]
    speed = lambda x: np.linalg.norm(np.gradient(x,t,axis=0),axis=1)
    hip = p("Hips")
    xy = hip[:,[0,2]]
    hip_speed = speed(xy)
    torso = p("Neck")-hip
    horizontal = abs(torso[:,1]) < .68*np.linalg.norm(torso,axis=1)
    low_body = (hip[:,1]<.52) & (horizontal | (hip[:,1]<.38))
    # Fast crouches and an airborne dive are not evidence of a slide.
    near = hip[:,1]<.24
    for side in "LR":
        near |= (p("Hand_"+side)[:,1]<.105)|(p("Calf_"+side)[:,1]<.17)
    slide = sustained(low_body & near & (hip_speed>1.1),t,.10)
    for a,b in list(native.runs(slide)):
        line = np.linalg.norm(xy[b-1]-xy[a])
        path = np.linalg.norm(np.diff(xy[a:b],axis=0),axis=1).sum()
        if line<.26 or line<.78*path or np.ptp(hip[a:b,1])>.65*line:
            slide[a:b] = False
    protected = slide.copy()
    events = []
    def add(kind,mask,side,values):
        for a,b in native.runs(mask):
            events.append(dict(kind=kind,side=side,start=int(a),stop=int(b),
                               value=float(np.median(values[a:b]))))
    add("slide",slide,"body",hip_speed)
    h = {s:v[:,:,1].min(1) for s,v in soles.items()}
    for s in "LR":
        foot,ball,calf = (p(k+"_"+s) for k in ("Foot","Ball","Calf"))
        sole = soles[s]
        floor = h[s]
        pad = pad_height(w,rig,pads,s)
        knee = (calf[:,1]<.21)&(abs(pad)<.055)&(speed(calf)<.45)&(hip[:,1]<.83)
        support = sustained(knee&~slide,t,.09)
        add("pad",support,s,1000*pad)
        protected |= support
        v = np.linalg.norm(contact_steps(sole),axis=1)/np.diff(t)
        v = np.r_[v[0],v]
        stable = (v<.34)&(abs(np.gradient(floor,t))<.30)&~low_body
        # Different levels require sustained contact at the lower level AND
        # independent near-zero support elsewhere. No constant Y=0 snap.
        lower = sustained(stable&(floor<-.085)&(floor>-.38),t,.105)
        if np.any(lower):
            upper = np.zeros(n,bool)
            for other in "LR":
                upper |= sustained((abs(h[other])<.04)&(speed(p("Ball_"+other))<.42),t,.10)
            for a,b in native.runs(lower):
                if np.ptp(floor[a:b])>.055:
                    lower[a:b] = False
            add("level" if np.any(upper) else "lower_unknown",lower,s,1000*floor)
            protected |= lower
        axis = ball-foot
        pitch = np.rad2deg(np.arctan2(axis[:,1],np.linalg.norm(axis[:,[0,2]],axis=1)))
        lowest = sole[np.arange(n),sole[:,:,1].argmin(axis=1)]
        projection = np.sum((lowest-foot)*axis,axis=1)/np.maximum(1e-8,np.sum(axis*axis,axis=1))
        pivot = (projection>.65)|(projection<.2)
        roll = sustained((abs(floor)<.036)&pivot&(v<.32)&(abs(np.gradient(pitch,t))>28.)
                         &(speed(foot)>.10)&~slide&~support,t,.055)
        for a,b in list(native.runs(roll)):
            if abs(pitch[b-1]-pitch[a])<6.:
                roll[a:b] = False
        add("roll",roll,s,np.gradient(pitch,t))
        # Keep foot rolls out of the hard stance target on that side only.
    return dict(events=events,protected=[[int(a),int(b)] for a,b in native.runs(protected)],
                samples=n,source="kinematic_skin_rules_v2"),protected

