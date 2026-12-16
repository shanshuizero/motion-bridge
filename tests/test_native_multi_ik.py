"""Contact Jacobians, pole transport and time masks."""
import numpy as np
import pytest
from rig_v2.native_multi_ik import limb,norm,rotation,contact_tasks,validate,coupled,articulate
from rig_v2.native_multi_ik import shoe_guard
from types import SimpleNamespace


def test_isolated_foot_penetration_cannot_hide_behind_another_minimum():
    old=dict(L=np.array([-.12,.0004]),R=np.array([.003,.002]))
    shoe_guard(old,old)
    with pytest.raises(ValueError,match="局部蒙皮"):
        shoe_guard(old,dict(old,L=np.array([-.12,-.00062])))


def test_knee_jacobian_and_radii():
    p=np.array([[0.,1.,0.],[.2,.6,.1]])
    q=np.array([[0.,.55,.2],[.2,.14,.17]])
    r=np.array([[0.,.12,0.],[.2,.12,-.29]])
    knee,j,_,_=limb(p,q,r)
    change=np.array([[.002,-.003,.002],[-.004,.001,.005]])
    b=knee(change)
    np.testing.assert_allclose(norm(b-p),norm(q-p),atol=1e-9)
    np.testing.assert_allclose(norm(b-r-change),norm(q-r),atol=1e-9)
    np.testing.assert_allclose((knee(change*.001)-q)*1000,np.einsum('nij,nj->ni',j,change),atol=1e-7)
    R=rotation(change)
    np.testing.assert_allclose(np.linalg.det(R),1.,atol=1e-10)


def test_contact_gates_exclude_slide_roll_flight_and_core():
    t=np.arange(241)/120
    soles={s:np.zeros((len(t),1,3)) for s in "LR"}
    row=dict(windows=[dict(side=s,start=0,end=60) for s in "LR"],
             airborne_samples=[[0,25]],single_support=dict(windows=[dict(start=50,end=60)]),
             contact_intent=dict(events=[dict(kind="slide",start=80,stop=110,side="body"),
                                     dict(kind="roll",start=130,stop=158,side="L")]))
    tasks,windows,locked,_=contact_tasks(row,soles,t,4,False)
    assert all(not v[0][locked].any() for v in tasks.values())
    assert locked[8] and locked[100] and locked[215]
    assert not tasks["L"][0][140] and tasks["R"][0][140]


def test_coupled_pose_and_true_bone_length_check():
    n=41
    t=np.arange(n)/120
    skeleton=dict(Hips=[0,.95,0],Spine1=[0,1,0],Neck=[0,1.48,0],Head=[0,1.6,0])
    tasks={}
    rolls={}
    for s,x in (("L",.1),("R",-.1)):
        for j,y,z in (("Thigh",.93,0),("Calf",.50,.17),("Foot",.09,0),("Ball",.03,.14),
                      ("UpperArm",1.4,0),("LowerArm",1.1,.1),("Hand",.8,.2)):
            skeleton[j+"_"+s]=[x,y,z]
        rolls[s]=np.zeros(n,bool)
        tasks[s]=(np.ones(n,bool),np.tile([0,-.009 if s=="L" else -.003,0],(n,1)),np.full(n,.010))
    rig=SimpleNamespace(ids={k:i for i,k in enumerate(skeleton)})
    old=np.tile(np.eye(4),(n,len(skeleton),1,1))
    old[:,:,:3,3]=list(skeleton.values())
    mask=np.zeros(n,bool)
    mass={k:.02 for k in skeleton}
    mass.update(torso=.5,head=.08)
    x,chains=coupled(old,rig,t,tasks,mask,rolls,{},mass)
    assert x[10,4]<x[10,7]<0 and abs(x[10,1])>1.e-6
    new=articulate(old,rig,chains,x)
    validate(old,new,rig,t,4,np.zeros((2,4)),mask)
    new[:,rig.ids["Calf_R"],1,3]+=.004
    with pytest.raises(ValueError,match="骨长"):
        validate(old,new,rig,t,4,np.zeros((2,4)),mask)
