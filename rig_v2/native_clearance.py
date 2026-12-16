"""Measure the reference shoes and pants in bind space and separate planted leg chains."""
import numpy as np
from fbxpipe.core import FbxFile,fbx_matrix_np
from fbxpipe.skinning import skinned_meshes
from fbxpipe.solver import unit,perpendicular,angle,swing
from rig_v2 import fk_intent

def foot_meshes(file,rig):
    """Prefer authored shoes. Otherwise identify foot regions by skin weights."""
    meshes=list(skinned_meshes(file))
    shoes=[m for m in meshes if "shoe" in m[0].GetName().lower() and m[0].GetName().lower().endswith("lod0")]
    for node,mesh,skins in shoes or meshes:
        skin=skins[0]
        weights=np.zeros(mesh.GetControlPointsCount())
        joints={rig.slots[role+"_"+side] for side in "LR" for role in ("Foot","Ball")}
        for i in range(skin.GetClusterCount()):
            c=skin.GetCluster(i)
            if c.GetLink() and c.GetLink().GetName() in joints:
                weights[np.asarray(c.GetControlPointIndices(),dtype=int)]+=np.asarray(c.GetControlPointWeights())
        if np.any(weights>.5):
            yield node,mesh,skins,(np.ones(len(weights),bool) if shoes else weights>.5)


def bind_profile(path,rig):
    if not path:return {},{}
    shoes={};radii={}
    with FbxFile(path) as f:
        ref=f.canonical_rest_skeleton()
        for s in "LR":
            for k in ("Calf","Foot","Ball"):
                n=rig.slots[k+"_"+s]
                if n not in ref.by_name or np.linalg.norm(ref.by_name[n].rest_t-rig.skeleton.by_name[n].rest_t)>.008:
                    raise ValueError(f"Reference local axis or length differs at {n}")
        basis=f.axis_to_canonical()
        surfaces=list(foot_meshes(f,rig))
        surfaces.extend((node,mesh,skins,None) for node,mesh,skins in skinned_meshes(f)
                        if "bottom" in node.GetName().lower() and node.GetName().lower().endswith("lod0"))
        for node,mesh,skins,region in surfaces:
            pts=np.asarray([tuple(mesh.GetControlPointAt(i))[:3]+(1.,) for i in range(mesh.GetControlPointsCount())])
            pivot=f.fbx.FbxNode.EPivotSet.eSourcePivot
            geom=f.fbx.FbxAMatrix(node.GetGeometricTranslation(pivot),node.GetGeometricRotation(pivot),
                                  node.GetGeometricScaling(pivot))
            pts=pts@fbx_matrix_np(geom).T
            bind={};influences={}
            for i in range(skins[0].GetClusterCount()):
                c=skins[0].GetCluster(i);n=c.GetLink().GetName()
                m=f.fbx.FbxAMatrix();b=f.fbx.FbxAMatrix();c.GetTransformMatrix(m);c.GetTransformLinkMatrix(b)
                verts=pts@fbx_matrix_np(m).T
                bind[n]=fbx_matrix_np(b)
                weights=np.zeros(len(pts));weights[np.asarray(c.GetControlPointIndices())]=c.GetControlPointWeights()
                influences[n]=weights
            for s in "LR":
                a=rig.slots["Foot_"+s];b=rig.slots["Ball_"+s];k=rig.slots["Calf_"+s]
                if region is not None:
                    for role,n,other in (("hindfoot",a,b),("forefoot",b,a)):
                        if n not in influences:continue
                        selected=region&(influences[n]>=influences.get(other,0.))&(influences[n]>.02)
                        if not selected.any():continue
                        p=(verts[selected]@np.linalg.inv(bind[n]).T)[:,:3]@basis.T*f.meters_per_unit
                        key=role+"_"+s.lower()
                        if key in shoes:
                            p=np.vstack((p,shoes[key]["local_points_m"]))
                        # Keep support extrema, including cleats, over rolling and yawing shoes.
                        u=np.linspace(-1,1,11);az=np.arange(48)*np.pi/24
                        dirs=np.array([[np.sqrt(1-y*y)*np.cos(t),y,np.sqrt(1-y*y)*np.sin(t)] for y in u for t in az])
                        p=p[np.unique(np.argmax(p@dirs.T,axis=0))]
                        shoes[key]={"parent":n,"local_points_m":p}
                else:
                    joint=bind.get(k,bind.get(k+"_Blend"))
                    if joint is None:continue
                    knee=(joint[:3,3]@basis.T)*f.meters_per_unit
                    xyz=verts[:,:3]@basis.T*f.meters_per_unit
                    ring=xyz[(abs(xyz[:,1]-knee[1])<.035)&(xyz[:,0]*knee[0]>0.)]-knee
                    if len(ring):radii[s]=float(np.quantile(np.linalg.norm(ring[:,[0,2]],axis=1),.98))
    if len(shoes)!=4:raise ValueError("参考 FBX 缺少左右脚踝或前掌的有效蒙皮权重，请选择同绑定的蒙皮文件")
    return shoes,radii if len(radii)==2 else {}

def leg_clearance(pos,ids,*,garment_width=0.):
    """Capsule axes: knee cap, distal thigh and proximal shin. Distances are in metres."""
    def sections(side):
        hip,knee,ankle=[pos[:,j] for j in ids[side]]
        return np.stack((knee,.82*knee+.18*hip,.65*knee+.35*hip,.49*knee+.51*hip,
                         .82*knee+.18*ankle,.60*knee+.40*ankle,.40*knee+.60*ankle),axis=1)
    delta=sections("L")[:,:,None]-sections("R")[:,None,:]
    dist=np.linalg.norm(delta,axis=-1)
    if garment_width:
        # Relative to the knee radius, a trouser leg widens towards the hip.
        # Ignore the connected crotch; test through the middle of each thigh.
        extra=garment_width*np.array([0.,.035,.07,.11,0.,-.03,-.06])
        dist-=extra[:,None]+extra
    return dist.min(axis=(1,2))

def separate_knees(rig,world,ids,spacing,rate=30.,garment=False):
    """Orbit the knees about the unchanged hip-to-ankle chords, keeping both feet planted."""
    pos=world[...,:3,3]
    width=spacing if garment else 0.
    original=leg_clearance(pos,ids,garment_width=width)
    if np.all(original>=spacing):return world
    goals={}
    outward=unit(pos[:,ids["L"][0]]-pos[:,ids["R"][0]])
    for side in "LR":
        h,k,a=ids[side];hip,knee,ankle=[pos[:,j] for j in (h,k,a)]
        chord=unit(ankle-hip)
        center=hip+chord*((knee-hip)*chord).sum(axis=1,keepdims=True)
        u=knee-center;v=np.cross(chord,u)
        sign=np.where((v*outward).sum(axis=1)>=0,1.,-1.)*(1 if side=="L" else -1)
        goals[side]=center,u,v*sign[:,None]
    def locate(theta):
        p=pos.copy()
        for side,(c,u,v) in goals.items():
            p[:,ids[side][1]]=c+np.cos(theta[:,None])*u+np.sin(theta[:,None])*v
        return p
    # Choose the smallest outward swivel meeting the garment clearance, then ease it in time.
    theta=np.zeros(len(pos));pending=original<spacing
    for rad in np.deg2rad(np.arange(1,66)):
        p=locate(np.full(len(pos),rad));distance=leg_clearance(p,ids,garment_width=width)
        useful=pending&(distance>original)
        theta[useful]=rad;original[useful]=distance[useful]
        pending &= distance<spacing
        if not pending.any():break
    radius=max(2,int(np.ceil(.10*rate)))
    padded=np.pad(theta,radius,mode="edge")
    anticipation=np.maximum.reduce([padded[j:j+len(theta)] for j in range(2*radius+1)])
    x=np.arange(-radius,radius+1)
    weights=np.exp(-.5*(x/(radius*.52))**2)
    theta=np.convolve(np.pad(anticipation,radius,mode="edge"),weights/weights.sum(),mode="valid")
    knees=locate(theta)
    local,offset=rig.localize(world[...,:3,:3],pos)
    for side in "LR":
        h,k,a=ids[side];middle=knees[:,k]
        upper=fk_intent.aim(pos[:,k]-pos[:,h],middle-pos[:,h],world[:,h,:3,:3])
        lower=fk_intent.aim(pos[:,a]-pos[:,k],pos[:,a]-middle,world[:,k,:3,:3])
        local[:,h]=world[:,rig.parents[h],:3,:3].transpose(0,2,1)@upper
        local[:,k]=upper.transpose(0,2,1)@lower
        local[:,a]=lower.transpose(0,2,1)@world[:,a,:3,:3]
    return rig.fk(local,offset)


def repair_isolated_arm_poles(poses):
    """Correct an isolated reversed elbow only when its neighbouring poses agree."""
    shoulder,elbow,hand=poses[:,:,:3,3].transpose(1,0,2)
    chord=unit(hand-shoulder)
    radius=perpendicular(elbow-shoulder,chord)
    pole=unit(radius)
    bend=angle(elbow-shoulder,hand-elbow)
    suspect=np.flatnonzero((angle(pole[1:-1],pole[:-2])>95.) &
                           (angle(pole[1:-1],pole[2:])>95.) &
                           (np.minimum.reduce((bend[:-2],bend[1:-1],bend[2:]))>15.))+1
    fixed=[]
    for i in suspect:
        if max(angle(chord[i-1],chord[i]),angle(chord[i+1],chord[i]))>25.:continue
        prev=swing(chord[i-1],chord[i])@pole[i-1]
        following=swing(chord[i+1],chord[i])@pole[i+1]
        if angle(prev,following)>28.:continue
        desired=elbow[i]-radius[i]+unit(prev+following)*np.linalg.norm(radius[i])
        for j,old,new in ((0,elbow[i]-shoulder[i],desired-shoulder[i]),(1,hand[i]-elbow[i],hand[i]-desired)):
            poses[i,j,:3,:3]=swing(old,new)@poses[i,j,:3,:3]
        poses[i,1,:3,3]=desired
        fixed.append(int(i))
    return fixed
