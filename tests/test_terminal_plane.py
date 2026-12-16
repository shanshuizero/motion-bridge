import numpy as np

from rig_v2.orientation import limb_plane_rest, plane_observations


def test_single_toe_in_folded_leg_rejects_inverted_normal():
    from rig_v2.orientation import anatomical_terminal
    from rig_v2.fk_intent import gaussian
    clock=np.arange(18)/30
    plane=np.repeat(spin(-85.)[None],len(clock),axis=0)
    ray=np.repeat(np.array([[0.,-.94,.342]]),len(clock),axis=0)
    ray=(plane@ray[...,None])[...,0]
    fake=plane@np.diag([-1.,-1.,1.])
    flags=np.ones(len(clock),bool)
    points=np.tile([[0.,.8,.3],[0.,.4,.4],[0.,.38,0.]],(len(clock),1,1))
    out,info=anatomical_terminal("Foot_L",plane,fake,np.eye(3),flags,flags,ray,flags,
        np.array([0.,-.342,.94]),np.zeros_like(flags),np.zeros_like(flags),points,clock,[],~flags,gaussian)
    assert info["toe_ray_used"].all() and not info["roll_observed"].any()
    np.testing.assert_allclose(info["anatomical_solved_deg"][:,2],0.,atol=1e-8)
    np.testing.assert_allclose((out@np.array([0.,-.342,.94]))/np.linalg.norm([0.,-.342,.94]),ray/np.linalg.norm(ray[0]),atol=1e-3)


def test_phase_filter_preserves_quadratic_beat_and_cut():
    from rig_v2.fk_intent import phase_filter
    t=np.arange(41)/30
    raw=(.2-(t-.6)**2)[:,None]
    gate=np.ones(len(t))
    gate[20]=0.
    raw[21:]+=.5
    np.testing.assert_allclose(phase_filter(raw,t,gate,.1),raw,atol=1e-9)
    noisy=raw.copy()
    noisy[5:15:2]+=.02
    assert np.linalg.norm(phase_filter(noisy,t,gate,.1)-raw)<np.linalg.norm(noisy-raw)


def test_heel_to_toe_direction_is_body_relative_and_signed():
    from rig_v2.orientation import check_heel_to_toe
    from rig_v2.spec import definition
    from rig_v2.transfer import v2_target
    rig=v2_target(definition())
    world=np.tile(rig.bind,(2,1,1,1))
    turn=spin(160.)
    world[1,:,:3,:3]=turn@world[1,:,:3,:3]
    world[1,:,:3,3]=world[1,:,:3,3]@turn.T
    heel,toe=(rig.ids[s+"_L"] for s in ("Heel","Toe"))
    axis=world[:,toe,:3,3]-world[:,heel,:3,3]
    evidence=(axis/np.linalg.norm(axis,axis=1,keepdims=True),np.ones(2,bool),"heel_to_forefoot")
    result,_=check_heel_to_toe(rig,world,"L",evidence,np.ones(2,bool))
    assert result["reversed_frames"]==0 and result["min_observed_dot"]>.999
    world[1,[heel,toe],:3,3]=world[1,[toe,heel],:3,3]
    with np.testing.assert_raises_regex(ValueError,"sample 1"):
        check_heel_to_toe(rig,world,"L",evidence,np.ones(2,bool))


def spin(degrees):
    t=np.deg2rad(degrees)
    return np.array([[1,0,0],[0,np.cos(t),-np.sin(t)],[0,np.sin(t),np.cos(t)]])


def test_neutral_and_weak_bend():
    rest=np.array([[0.,0.,0.],[1.,.08,0.],[2.,0.,0.]])
    world=np.broadcast_to(rest,(12,3,3)).copy()
    world[4:7,1,1]=[1e-8,0.,-1e-8]
    root=np.broadcast_to(np.eye(3),(12,3,3))
    carried=limb_plane_rest(rest,world,root,[])
    assert np.allclose(carried[0],np.eye(3))
    assert np.min(np.linalg.det(carried))>.99999
    assert np.min(np.trace(carried[:-1].transpose(0,2,1)@carried[1:],axis1=1,axis2=2))>2.98
    measured,changed=plane_observations(carried,None,np.zeros(12,bool),world,np.arange(12)/30,[],64.,.12)
    assert not changed.any() and np.allclose(carried,measured)


def test_short_flip_in_moving_plane_and_intentional_turn():
    clock=np.arange(22)/30
    default=np.stack([spin(i*2) for i in range(len(clock))])
    observed=default.copy()
    observed[5:7]=default[5:7]@spin(150.)
    observed[13:]=default[13:]@spin(150.)
    pts=np.repeat(np.array([[[0.,0.,0.],[1.,.1,0.],[2.,0.,0.]]]),len(clock),axis=0)
    valid=np.ones(len(clock),bool)
    fixed,changed=plane_observations(default,observed,valid,pts,clock,[],64.,.12)
    assert np.array_equal(np.where(changed)[0],[5,6])
    assert np.allclose(fixed[:13],default[:13]) and np.allclose(fixed[13:],observed[13:])
    _,changed=plane_observations(default,observed,valid,pts,clock,[6],64.,.12)
    assert not changed.any()
