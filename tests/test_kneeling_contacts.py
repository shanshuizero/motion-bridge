import numpy as np

from rig_v2.kneeling import stationary_islands


def test_rolling_support_tracks_material_point_and_restores_scale():
    from rig_v2.contact_fit import roll_offsets
    from umf.core import q_axis_angle, q_to_matrix
    pose=np.broadcast_to(np.eye(4),(4,1,4,4)).copy()
    pivot=np.array([0.,-.12,.07])
    for i in range(4):
        pose[i,0,:3,:3]=q_to_matrix(q_axis_angle("X",.10*i))
    pose[:,0,2,3]=[0.,.1,.2,.3]
    path=roll_offsets(pose,0,{0:pivot[None]},16)
    ankle=np.vstack((np.zeros(3),np.cumsum(path[-1],axis=0)))
    vertex=ankle+pose[:,0,:3,:3]@pivot
    np.testing.assert_allclose(vertex,np.broadcast_to(pivot,vertex.shape),atol=1e-12)


def test_replacing_interval_removes_adjacent_tick_but_preserves_outer_keys():
    from fbxpipe.core import fbx,time_from_ticks
    from fbxpipe.writer_full import create_take,write_pose_tracks
    sdk=fbx();manager=sdk.FbxManager.Create()
    try:
        scene=sdk.FbxScene.Create(manager,"curves")
        node=sdk.FbxNode.Create(scene,"leg");scene.GetRootNode().AddChild(node)
        _,layer=create_take(scene,"kneel",[0,400])
        p=np.broadcast_to(np.eye(4),(5,4,4)).copy()
        write_pose_tracks(scene,layer,[0,100,101,300,400],{"leg":(node,p)},local_space=True)
        curve=node.LclRotation.GetCurve(layer,"Y")
        curve.KeySetValue(0,-40.);curve.KeySetValue(4,31.)
        write_pose_tracks(scene,layer,[100,200,300],{"leg":(node,p[:3])},local_space=True,replace_interval=True)
        assert [curve.KeyGetTime(i).Get() for i in range(curve.KeyGetCount())]==[0,100,200,300,400]
        assert (curve.Evaluate(time_from_ticks(0))[0],curve.Evaluate(time_from_ticks(400))[0])==(-40.,31.)
    finally:
        manager.Destroy()


def test_stationary_kneeling_requires_bilateral_ground_evidence():
    clock = np.arange(70)/30.
    # Thigh, knee and ankle in canonical metres. The two knees support a bow.
    pose = np.array([[.10,.40,-.12],[.10,.055,0.],[.10,.050,-.38]])
    points = np.broadcast_to(pose,(len(clock),2,3,3)).copy()
    points[:,1,:,0] *= -1.
    points[:,:,0,2] += .12*np.sin(4.*clock[:,None])
    points[:,:,1:,0] += (.002*np.sin(57.*clock))[:,None,None]
    valid = np.ones((len(clock),2),bool)
    def islands(p, active=valid, cuts=(), fronts=()):
        return stationary_islands(p,clock,active,cuts,0.,fronts)
    span,weight = islands(points)[0]
    np.testing.assert_array_equal(span,np.arange(len(clock)))
    np.testing.assert_array_equal(weight,1.)
    assert not islands(points + np.array([0.,.45,0.]))
    moving = points.copy()
    moving[...,2] += clock[:,None,None]*.52
    assert not islands(moving)
    rotating = np.stack((np.cos(2.5*clock),np.zeros_like(clock),np.sin(2.5*clock)),axis=1)
    assert not islands(points,fronts=[rotating])
    missing = valid.copy()
    missing[24:34,0] = False
    spans = [idx for idx,_ in islands(points,missing,cuts=[52])]
    assert [(idx[0],idx[-1]) for idx in spans]==[(0,23),(34,51),(52,69)]
