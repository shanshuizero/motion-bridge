import numpy as np
from rig_v2 import native_plausibility as model


def skeleton(n):
    p = {k:np.zeros((n,3)) for k in model.POINTS+("Ball_L","Ball_R")}
    for k,y in (("Hips",.98),("Spine1",1.15),("Neck",1.5),("Head",1.68)):
        p[k][:,1] = y
    for s,sign in zip("LR",(1,-1)):
        for k,x,y,z in (("UpperArm",.22,1.44,0),("LowerArm",.28,1.19,-.05),
                        ("Hand",.24,.96,.1),("Thigh",.12,.98,0),("Calf",.12,.53,.06),
                        ("Foot",.12,.08,0),("Ball",.12,.02,.18)):
            p[k+"_"+s][:] = sign*x,y,z
    return p


def test_gravity_and_contact_cannot_explain_a_hover():
    t = np.arange(61)/60
    phases = np.full(len(t),4)
    com = np.zeros((len(t),3))
    com[:,1] = 1+5*t-model.G*t**2/2
    support = {s:np.zeros((len(t),2)) for s in "LR"}
    assert np.nanmax(model.rollout(com,support,t,phases))<1.e-7
    com[:,1] = 1
    assert np.nanmax(model.rollout(com,support,t,phases))>45
    assert np.nanmax(model.rollout(com,support,t,phases-1))<1.e-7
    assert np.isnan(model.rollout(com,support,t,phases*0)).all()


def test_phase_normal_uses_source_only_and_marks_short_clips_unknown():
    p = np.repeat([1,4],20)
    source = np.where(p[:,None]==1,0.,9.)
    observed = source.copy()
    observed[1] = 2
    z,stats = model.gaussian_scores(source,observed,p)
    assert stats["left"]["mu"]==[0.] and stats["flight"]["mu"]==[9.]
    assert z[1,0]>3.5 and z[-1,0]==0
    assert np.isnan(model.gaussian_scores(source[:6],observed[:6],p[:6])[0]).all()


def test_frame_local_spike_and_unilateral_drop_are_separate():
    t = np.arange(60)/30
    ref = skeleton(len(t))
    phase = np.ones(len(t),int)
    p = skeleton(len(t))
    p["Hand_R"][25,0] += .05
    log,_ = model.curve_features(ref,t)
    soles = {s:np.zeros((len(t),1,3)) for s in "LR"}
    soles["L"][:15,0,1] = .025
    heights = {s:v[:,0,1] for s,v in soles.items()}
    report = model.assess(p,ref,t,phase,heights,log,soles)
    assert any(e["chain"]=="Hand_R" and e["worst"]==25 for e in report["events"])
    assert any(e["issue"]=="单脚踏空候选" for e in report["events"])
    flight = model.assess(p,ref,t,phase+3,heights,log,soles)
    assert not any("踏空" in e["issue"] or "滑移" in e["issue"] for e in flight["events"])


def test_shared_pelvis_reach_and_rigid_translation():
    t = np.arange(60)/30
    p = skeleton(len(t))
    delta = np.array([.3,.1,.4])
    shifted = {k:v+delta for k,v in p.items()}
    np.testing.assert_allclose(model.center_of_mass(shifted),model.center_of_mass(p)+delta,atol=1e-12)
    h = {s:np.zeros(len(t)) for s in "LR"}
    assert model.body_ik(p,p,np.ones(len(t)),h)[0].max()<1e-6
    h["L"][:] = .06
    assert model.body_ik(p,p,np.ones(len(t)),h)[0].min()>20
    assert model.body_ik(p,p,np.full(len(t),4),h)[0].max()<1e-6

