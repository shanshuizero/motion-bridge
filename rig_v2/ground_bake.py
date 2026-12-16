"""Sub-millimetre vertical clearance for the curved FK path between FBX keys."""
import numpy as np

from fbxpipe.core import fbx, fbx_matrix_np, time_from_ticks


def floor_envelope(ticks,heights,density,unit_scale=1.):
    """Smooth upper bound on measured penetration. One value per original sample."""
    if len(ticks)<2:return np.zeros(len(ticks))
    # Keep a few micrometres for SDK float channels and the unsampled extremum.
    pair=np.maximum(0.,-heights[:-1].reshape(-1,density).min(axis=1)*1.12+2.e-6/unit_scale)
    pair=np.maximum(pair,np.maximum(0.,-heights[density::density]*1.12+2.e-6/unit_scale))
    peaks=np.maximum(np.r_[pair[0],pair],np.r_[pair,pair[-1]])
    pad=np.pad(peaks,2,mode="edge")
    envelope=np.maximum.reduce([pad[i:i+len(peaks)] for i in range(5)])
    return np.convolve(np.pad(envelope,1,mode="edge"),[.25,.5,.25],mode="valid")


def apply(file,stack,driver,ticks,*,mesh_names=(),landmarks=(),envelope=None,unit_scale=1.,density=32,max_lift_m=.00095):
    ticks=np.asarray(ticks,dtype=np.int64)
    up=file.axis_to_canonical()[1]
    if envelope is None:
        clock=np.r_[(ticks[:-1,None]+np.diff(ticks)[:,None]*np.arange(density)//density).ravel(),ticks[-1]]
        times=[time_from_ticks(t) for t in clock]
        low=np.full(len(times),np.inf)
        wanted=set(mesh_names)
        pivot=fbx().FbxNode.EPivotSet.eSourcePivot
        for node in file.nodes:
            if node.GetName() not in wanted:continue
            mesh=node.GetMesh()
            points=np.array([list(mesh.GetControlPointAt(i))[:3]+[1.] for i in range(mesh.GetControlPointsCount())])
            geo=fbx().FbxAMatrix(node.GetGeometricTranslation(pivot),node.GetGeometricRotation(pivot),node.GetGeometricScaling(pivot))
            points=points@fbx_matrix_np(geo).T
            if np.array_equal(up,[0.,1.,0.]):
                rows=np.array([[m.Get(i,1) for i in range(4)] for m in
                               (node.EvaluateGlobalTransform(t) for t in times)])
            else:
                rows=np.array([up@fbx_matrix_np(node.EvaluateGlobalTransform(t))[:3] for t in times])
            low=np.minimum(low,(rows@points.T).min(axis=1)*file.meters_per_unit)
            wanted.remove(node.GetName())
        if wanted:raise ValueError(f"Missing ground surfaces: {sorted(wanted)}")
        for name in landmarks:
            node=file.bone_by_name[name].node
            y=np.array([tuple(node.EvaluateGlobalTransform(t).GetT())[:3] for t in times])@up
            low=np.minimum(low,y*file.meters_per_unit)
        if not np.isfinite(low).all():return np.zeros(len(ticks))
        envelope=floor_envelope(ticks,low,density,unit_scale)
    if not np.any(envelope):return envelope
    # Large conflicts require another IK solution; this pass only treats interpolation.
    if envelope.max()*unit_scale>max_lift_m:
        raise ValueError(f"Residual floor collision needs IK review ({envelope.max()*unit_scale:.6f} m)")
    layer=stack.GetMember(0)
    parent=driver.GetParent()
    curves=[driver.LclTranslation.GetCurve(layer,a) for a in "XYZ"]
    if not all(c is not None and c.KeyGetCount()>0 for c in curves):
        raise ValueError("Ground clearance requires a baked center translation")
    key_times=np.array([curves[0].KeyGetTime(i).Get() for i in range(curves[0].KeyGetCount())])
    selected=np.flatnonzero((key_times>=ticks[0])&(key_times<=ticks[-1]))
    seconds=key_times[selected]
    lift=np.interp(seconds-ticks[0],ticks-ticks[0],envelope)/file.meters_per_unit
    axis=np.broadcast_to(up,(len(selected),3))
    if parent is not None and parent!=file.scene.GetRootNode():
        matrices=np.stack([fbx_matrix_np(parent.EvaluateGlobalTransform(time_from_ticks(t)))[:3,:3] for t in seconds])
        axis=np.linalg.solve(matrices,axis[...,None])[...,0]
    for col,curve in enumerate(curves):
        if not np.array_equal(key_times,[curve.KeyGetTime(i).Get() for i in range(curve.KeyGetCount())]):
            raise ValueError("Center translation clocks differ")
        curve.KeyModifyBegin()
        for i,d in zip(selected,lift*axis[:,col]):
            if d:curve.KeySetValue(int(i),curve.KeyGetValue(int(i))+float(d))
        curve.KeyModifyEnd()
    return envelope
