from dataclasses import replace
import numpy as np

from rig_v2 import relative_mapping as rel
from umf.core import Joint, Skeleton, q_axis_angle


def fixture(monkeypatch):
    joints=[Joint("base",None)]
    slots={"base":"Hips"}
    for side,x in (("L",.2),("R",-.2)):
        joints.extend([Joint(side,"base",rest_t=np.array([x,-.1,0.])),
                       Joint(side+"2",side,rest_t=np.array([0.,-.4,.03]))])
        slots.update({side:"Thigh_"+side,side+"2":"Calf_"+side})
    sk=Skeleton(joints)
    profile=rel.reference(sk,slots,"fixture","fixture")
    template=rel.Relations(profile["parents"],profile["offsets"])
    monkeypatch.setattr(rel,"profiles",lambda:[(profile,template)])
    return joints,slots


def test_name_order_units_and_pose_invariance(monkeypatch):
    joints,slots=fixture(monkeypatch)
    rng=np.random.default_rng(233)
    keys={j.name:"J"+str(i) for j,i in zip(joints,rng.permutation(len(joints)))}
    altered=Skeleton([replace(j,name=keys[j.name],parent=keys.get(j.parent),
        rest_q=q_axis_angle("Y",rng.uniform(-2,2)),
        rest_t=j.rest_t*100 if j.parent else np.array([332.,66.,-4.]))
        for j in rng.permutation(joints)])
    mapping,why=rel.match(altered)
    assert mapping=={keys[n]:s for n,s in slots.items()}
    assert why["min_branch_margin"]>.035


def test_ambiguous_branches_and_wrong_topology(monkeypatch):
    joints,_=fixture(monkeypatch)
    # Coincident sibling mounts yield two indistinguishable assignments.
    for i in (1,3):
        joints[i]=replace(joints[i],rest_t=np.array([0.,-.1,0.]))
    m,trace=rel.match(Skeleton(joints))
    assert not m and trace["requires_review"]
    bad=Skeleton([*joints[:-1],replace(joints[-1],parent=joints[0].name)])
    assert rel.match(bad) is None


def test_same_tree_with_incompatible_offsets(monkeypatch):
    joints,_=fixture(monkeypatch)
    joints[-1]=replace(joints[-1],rest_t=np.array([0.,.4,0.]))
    mapping,trace=rel.match(Skeleton(joints))
    assert not mapping and "relative_geometry_outside_calibration" in trace["reasons"]


def test_unfamiliar_tree_with_recognizable_endpoints():
    from rig_v2.mapping import infer, GRAMS, ROLES
    sk=Skeleton([Joint("Hips",None),Joint("LeftUpLeg","Hips",rest_t=np.array([.1,0,0])),
                 Joint("J843","LeftUpLeg",rest_t=np.array([0.,-.4,0.])),
                 Joint("LeftFoot","J843",rest_t=np.array([0.,-.3,-.2]))])
    mapping,trace=infer(sk,np.zeros((17+GRAMS,len(ROLES))),allow_partial=True)
    assert mapping["J843"]=="Calf_L"
    assert 140<trace["anchored_geometry"]["Calf_L"]["interior_deg"]<155
    sk.by_name["LeftFoot"].rest_t=np.array([0.,-.3,0.])
    mapping,_=infer(sk,np.zeros((17+GRAMS,len(ROLES))),allow_partial=True)
    assert "J843" not in mapping
