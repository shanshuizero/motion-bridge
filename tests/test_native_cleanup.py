import numpy as np

from rig_v2.native_cleanup import smooth_fixed
from rig_v2.native_clearance import repair_isolated_arm_poles
from rig_v2.native_stance import airborne, support_plan
from rig_v2.native_cleanup import support_pole
from rig_v2.native_stable import (_support_height, _protect_support_windows, fit_translation,
                                  contact_steps, jerk_statistics, within_jerk_budget)


def test_center_height_protects_the_other_supporting_foot():
    drift = np.linspace(.001,.051,31)
    soles = {"L":drift, "R":np.full_like(drift,.055)}
    mask = np.ones((2,len(drift)),bool)
    gain = _protect_support_windows(-drift,soles,mask)
    assert 0 < gain < .1
    assert np.ptp(soles["R"]-gain*drift) < .005
    mask[1] = False
    assert _protect_support_windows(-drift,soles,mask)==1.


def test_anticipate_single_support_on_both_sides_without_pinning_a_jump():
    clock = np.arange(181)/120
    for supporting,trailing in (("L","R"),("R","L")):
        stationary = np.zeros((len(clock),1,3))
        stationary[:,0,0] = clock*.065
        stationary[:,0,1] = np.interp(clock,[0,.52,.68,1.5],[.029,.029,.001,.001])
        swing = np.zeros_like(stationary)
        swing[:,0,1] = np.interp(clock,[0,.7,.9,1.5],[0,0,.32,.32])
        soles = {supporting:stationary,trailing:swing}
        _,offset,events = support_plan(soles,clock,np.zeros(len(clock),bool))
        assert len(events)==1 and events[0][2]==supporting
        corrected = stationary[:,0]+offset[supporting]
        np.testing.assert_allclose(corrected[48:150,1],.0007,atol=1e-8)
        assert np.ptp(corrected[48:150,0])<1e-8
    arc = np.maximum(0.,.4-4*(clock-.75)**2)
    flight = airborne(arc,1.+arc,clock)
    assert flight[90] and not flight[0] and not flight[-1]
    both = np.zeros_like(stationary)
    both[:,0,1] = arc
    _,_,events = support_plan({"L":both,"R":both},clock,flight)
    assert not events


def test_support_height_excludes_lower_landing_and_preserves_flight():
    clock = np.arange(241)/120
    contact = clock <= .8
    low = np.where(contact, -.035+.015*np.cos(clock*5), .24)
    low[-8:] = -.18
    knees = np.zeros((61,4,3))
    knees[:,:2,1] = low[::4,None]
    shift, valid = _support_height(low,contact,clock,knees,4,True)
    np.testing.assert_array_equal(valid,contact)
    assert np.max(abs(low[contact]+shift[contact])) < .004
    np.testing.assert_allclose(shift[clock>1.4],0,atol=1e-8)
    assert _support_height(low,~np.ones_like(contact),clock,knees,4,True)[0] is None


def test_short_unconfirmed_support_only_lifts_preserving_the_motion():
    t=np.arange(13)/120
    vertices=np.zeros((len(t),1,3))
    vertices[:,0,0]=t
    vertices[:,0,1]=-.02+.03*t
    shift,_,low=fit_translation({"L":vertices,"R":vertices},[],t)
    np.testing.assert_array_equal(shift[:,[0,2]],0)
    np.testing.assert_allclose(shift[:,1],.0204)
    assert np.min(low+shift[:,1])>=0


def test_contact_velocity_follows_the_same_vertex_during_roll():
    points=np.zeros((3,2,3))
    points[:,1,0]=.2
    points[:,0,1]=[0.,.005,.015]
    points[:,1,1]=[.015,.005,0.]
    np.testing.assert_array_equal(contact_steps(points),0)


def test_world_knee_gate_detects_center_chatter_with_unchanged_limb_rotations():
    clock=np.arange(30)/30.
    points=np.zeros((len(clock),2,3))
    points[:,:,0]=clock[:,None]**3
    before=jerk_statistics(points,clock)
    np.testing.assert_allclose(before,6.,rtol=1e-8)
    points[:,:,1]=.001*(-1.)**np.arange(len(clock))[:,None]
    assert not within_jerk_budget(jerk_statistics(points,clock),before)
    points[:,:,1]=.03
    assert within_jerk_budget(jerk_statistics(points,clock),before)


def test_contact_smoothing_preserves_fixed_points_and_dense_solution():
    rng=np.random.default_rng(591)
    for n in (2,3,16,40):
        pts=rng.normal(size=(n,3))
        fixed=rng.random(n)<.4
        ident=np.eye(n)
        d2=np.diff(ident,2,axis=0)
        d3=np.diff(ident,3,axis=0)
        for rate in (24,30,60):
            system=ident+3*(rate/30)**4*d2.T@d2+12*(rate/30)**6*d3.T@d3
            ref=pts.copy()
            ref[~fixed]=np.linalg.solve(system[np.ix_(~fixed,~fixed)],
                pts[~fixed]-system[np.ix_(~fixed,fixed)]@pts[fixed])
            actual=smooth_fixed(pts,fixed,rate)
            np.testing.assert_allclose(actual,ref,atol=2e-10)
            np.testing.assert_array_equal(actual[fixed],pts[fixed])


def test_arm_repairs_isolated_reversal_and_preserves_sustained_motion():
    poses=np.broadcast_to(np.eye(4),(6,3,4,4)).copy()
    poses[:,2,:3,3]=[.6,0.,0.]
    poses[:,1,:3,3]=[.3,.14,0.]
    poses[2,1,1,3]=-.14
    length=np.linalg.norm(np.diff(poses[:,:,:3,3],axis=1),axis=-1)
    assert repair_isolated_arm_poles(poses)==[2]
    np.testing.assert_allclose(poses[2,1,:3,3],[.3,.14,0.])
    np.testing.assert_allclose(np.linalg.norm(np.diff(poses[:,:,:3,3],axis=1),axis=-1),length)
    poses[2:,1,1,3]*=-1
    keep=poses.copy()
    assert repair_isolated_arm_poles(poses)==[]
    np.testing.assert_array_equal(poses,keep)


def test_support_refit_transports_authored_bend_and_removes_isolated_outlier():
    points=np.zeros((7,3,3))
    points[:,2,1]=-1.
    points[:,1]=[0,-.5,.08]
    points[3,1,2]=-.08
    chord=np.tile([.6,-.8,0.],(7,1))
    proposal=np.tile([.8,.6,0.],(7,1))
    out=support_pole(points,points,chord,proposal)
    np.testing.assert_allclose(out,np.tile([0,0,1.],(7,1)),atol=1e-8)
    # A sustained rotation of the entire leg carries its observed bend along.
    points[3:,1,2]=-.08
    out=support_pole(points,points,chord,proposal)
    np.testing.assert_allclose(out[3:,2],-1.)
