"""Measure the original take at its native SDK times. Unknown orientation axes stay masked."""
from types import SimpleNamespace
import numpy as np

from fbxpipe.core import ticks_per_second
from fbxpipe.solver import Rig, unit, angle, perpendicular
from rig_v2.native_cleanup import sample
from rig_v2.orientation import anatomical_palm

POINTS = ("Hips","Spine3","Neck","Head","Thigh","Calf","Foot","Ball","Toe","Heel","UpperArm","LowerArm","Hand")
TRIPLES = (("Thigh","Calf","Foot"),("UpperArm","LowerArm","Hand"),("Head","Neck","Spine3"),
           ("Hand","UpperArm","Hips"),("Foot","Thigh","Spine3"),("Head","Hips","Foot"),("Toe","Foot","Calf"))
SYMMETRIC = POINTS[4:]


def measure(file, stack, skeleton, mapping):
    rig = Rig(skeleton, mapping, single_toe_heading=True)
    chosen = [n for n in skeleton.names if n in mapping]
    ticks = np.asarray(file.sample_ticks(stack), dtype=np.int64)
    clock = ticks / ticks_per_second()
    if len(clock) < 2 or np.any(np.diff(clock) <= 0):
        raise ValueError("Need two increasing source times")
    subset = SimpleNamespace(skeleton=SimpleNamespace(names=chosen))
    world = sample(file, stack, subset, ticks)
    if not np.isfinite(world).all():
        raise ValueError("Nonfinite SDK joint transform")
    worlds = {mapping[n]:world[:,i] for i,n in enumerate(chosen)}
    p = np.zeros((len(clock), 2, len(POINTS), 3))
    known = np.zeros((2,len(POINTS)), bool)
    normals = np.zeros((len(clock),2,2,3))
    heading = np.zeros_like(normals)
    axes_known = np.zeros((2,2,2), bool)
    axis_sources = []
    for s, side in enumerate("LR"):
        for j, name in enumerate(POINTS):
            role = name+"_"+side if name in SYMMETRIC else name
            if role in worlds:
                p[:,s,j] = worlds[role][:,:3,3]
                known[s,j] = True
        foot, hand = "Foot_"+side, "Hand_"+side
        foot_method = rig.foot_methods.get(foot)
        if foot in worlds and foot_method and foot_method != "rigid_ankle":
            basis = worlds[foot][:,:3,:3] @ rig.foot_frames[foot]
            heading[:,s,0] = basis[:,:,2]
            normals[:,s,0] = basis[:,:,1]
            axes_known[s,0] = [True, foot_method == "multi_toe_forefoot"]
        palm = anatomical_palm(rig, hand)
        if palm and hand in worlds:
            basis = worlds[hand][:,:3,:3] @ palm[0]
            heading[:,s,1] = basis[:,:,0]
            normals[:,s,1] = basis[:,:,1]
            axes_known[s,1] = True
        axis_sources.append([foot_method or "missing", "knuckles" if palm else "missing"])
    derivative = p
    derivatives = []
    for order in range(3):
        derivative = np.gradient(derivative, clock, axis=0)
        derivatives.append(derivative.astype(np.float32))
    angles, angle_valid, poles, pole_valid = [], [], [], []
    for a,b,c in TRIPLES:
        i,j,k = map(POINTS.index,(a,b,c))
        left, right = p[:,:,i]-p[:,:,j], p[:,:,k]-p[:,:,j]
        valid = known[:,[i,j,k]].all(axis=1) & (np.linalg.norm(left,axis=-1)>1e-6) & (np.linalg.norm(right,axis=-1)>1e-6)
        angles.append(np.where(valid, angle(left,right),0))
        angle_valid.append(valid)
        if b in ("Calf","LowerArm"):
            axis = unit(p[:,:,k]-p[:,:,i])
            plane = perpendicular(-left, axis)
            observable = valid & (np.linalg.norm(plane,axis=-1) > .04*np.linalg.norm(left,axis=-1)) & (np.linalg.norm(axis,axis=-1)>.5)
            poles.append(np.where(observable[...,None], unit(plane), 0))
            pole_valid.append(observable)
    relative = p - p[:,:,[0]]
    relative *= (known & known[:,[0]])[None,:,:,None]
    leg_ids = [POINTS.index(n) for n in ("Thigh","Calf","Foot")]
    lengths = np.linalg.norm(np.diff(p[:,:,leg_ids],axis=2),axis=-1).sum(axis=-1)
    observed_lengths = lengths[:,known[:,leg_ids].all(axis=1)]
    scale = float(np.median(observed_lengths)) if observed_lengths.size else 0.
    anchor_span = np.linalg.norm(p[:,:,POINTS.index("Hips")]-p[:,:,POINTS.index("Foot")],axis=-1)
    available = known[:,POINTS.index("Hips")] & known[:,POINTS.index("Foot")]
    scale_basis = "leg_segments" if scale > 1e-6 else "pelvis_ankle_chord_p90"
    feature_scale = scale if scale > 1e-6 else (float(np.percentile(anchor_span[:,available],90)) if available.any() else 0.)
    return dict(ticks=ticks, timestamps=clock, points=POINTS, position_m=p.astype("f"),leg_length_m=scale,
                feature_scale_m=feature_scale,scale_basis=scale_basis,
                relative_m=relative.astype("f"), point_valid=known, velocity=derivatives[0],
                acceleration=derivatives[1], jerk=derivatives[2], triples=np.asarray(TRIPLES),
                angles_deg=np.stack(angles,axis=2).astype("f"), angle_valid=np.stack(angle_valid,axis=2),
                poles=np.stack(poles,axis=2).astype("f"), pole_valid=np.stack(pole_valid,axis=2),
                forward=heading.astype("f"), normal=normals.astype("f"), axis_valid=axes_known,
                axis_sources=np.asarray(axis_sources))


def temporal_features(packet):
    """Fixed per-side feature order shared by offline training and inference."""
    size = len(packet["ticks"])
    features = []
    scale = float(packet["feature_scale_m"])
    if scale <= 1e-6:
        raise ValueError("No measurable leg chain for scale normalization")
    for key in ("relative_m","velocity","acceleration","jerk"):
        arr = packet[key] / scale
        if key != "relative_m":
            arr = np.sign(arr)*np.log1p(np.abs(arr))
        features.append(arr.reshape(size,2,-1))
    features += [packet["position_m"][...,1]/scale,packet["angles_deg"]/180.,packet["angle_valid"],
                 packet["poles"].reshape(size,2,-1),packet["pole_valid"],
                 (packet["forward"]*packet["axis_valid"][:,:,0,None]).reshape(size,2,-1),
                 (packet["normal"]*packet["axis_valid"][:,:,1,None]).reshape(size,2,-1)]
    for key in ("point_valid","axis_valid"):
        features.append(np.broadcast_to(packet[key].reshape(1,2,-1),(size,2,packet[key].size//2)))
    return np.concatenate(features,axis=-1).astype("f")

