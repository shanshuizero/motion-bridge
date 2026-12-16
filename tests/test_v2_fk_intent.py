"""Exercise missing-joint transfer and protected Gaussian smoothing."""
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from fbxpipe.core import build_skeleton_from_global
from fbxpipe.readers import SourceClip
from fbxpipe.solver import CHAINS, Rig, angle, derivatives, extract, perpendicular, quaternions, unit
from rig_v2.fk_intent import (ankle_evidence, floor_support, gaussian, project_ground_height,
                              settle_knees, solve_ik, solve_v2, stabilize_ankles)
from rig_v2.leg_intent import transported
from rig_v2.mapping import prefer_articulated_pelvis
from rig_v2.orientation import DEFAULT_POLICY, continuous_poles, remove_isolated_turns
from rig_v2.spec import definition
from rig_v2.transfer import attachment, lock_v2_root, v2_target
from umf.core import Joint, Skeleton, q_axis_angle, q_to_matrix


def test_missing_driver():
    target = v2_target(definition())
    remove = {"Calf_L","Spine2"}
    selected = {n:s for s,n in target.slots.items() if s not in remove}
    names = [n for n in target.skeleton.names if n in selected]
    parents = {n:next((p for p in reversed(target.skeleton.chain(n)[:-1]) if p in selected),None) for n in names}
    ids = [target.skeleton.index[n] for n in names]
    rest = target.bind[ids]
    skeleton = build_skeleton_from_global(names,parents,dict(zip(names,rest[:,:3,3])),
                                           dict(zip(names,quaternions(rest[:,:3,:3]))))
    source = Rig(skeleton,selected)
    clock = np.arange(20)/30.
    local = np.repeat(source.rest_local[None],len(clock),axis=0)
    offset = np.repeat(source.offsets[None],len(clock),axis=0)
    offset[:,source.root,2] += .1*clock
    world = source.fk(local,offset)
    clip = SourceClip("partial",skeleton,clock,world[...,:3,3],quaternions(world[...,:3,:3]),Fraction(30))
    (transferred,plan), seed = solve_v2(source,target,clip,extract(clip,source,motion_direct=True))
    local, _, _ = attachment(target,transferred)
    assert "leg_L" not in plan["fk_intent"]["limb_flexion"]
    for slot in remove:
        i = target.ids[slot]
        assert not seed["valid_mask"][:,i].any()
        np.testing.assert_allclose(local[:,i],np.broadcast_to(target.rest_local[i],local[:,i].shape),atol=1e-10)


def test_protected_gaussian():
    clock = np.arange(101)/30.
    path = np.zeros((len(clock),1,3))
    path[:,0,0] = np.sin(2.*clock)*.22 + .003*np.sin(40.*clock)
    path[60:,0,0] += 1.
    protected = np.zeros(len(clock),bool)
    protected[[22,59,60,78]] = True
    smoothed = gaussian(path,clock,np.ones(path.shape[:2],bool),protected,np.array([60]))
    np.testing.assert_array_equal(smoothed[protected],path[protected])
    stable = np.r_[np.arange(4,56),np.arange(64,97)]
    jerk = lambda values: np.linalg.norm(derivatives(values,clock)["jerk_mps3"][stable])
    assert jerk(smoothed) < jerk(path)


def test_orientation_quality():
    clock = np.arange(5)/30.
    shape = np.tile(np.array([[.5,.1,0.],[.5,-.1,0.]]),(len(clock),1,1))
    chord = np.tile([0.,1.,0.],(len(clock),1))
    fallback = np.tile([0.,0.,1.],(len(clock),1))
    result = continuous_poles(shape,chord,fallback,clock,np.ones(len(clock),bool),
                              np.array([],int),knee=True,policy=DEFAULT_POLICY)
    np.testing.assert_allclose(result,np.tile([-1.,0.,0.],(len(clock),1)),atol=1e-10)
    # Below the observable bend threshold, opposite quantization noise before
    # the first frame or a cut must select the same reference plane.
    for noise in (-1e-6,1e-6):
        straight = np.tile([[.5,noise,0.],[.5,-noise,0.]],(len(clock),1,1))
        stabilized = continuous_poles(straight,chord,fallback,clock,np.ones(len(clock),bool),
                                       np.array([2]),knee=True,policy=DEFAULT_POLICY)
        np.testing.assert_allclose(stabilized,fallback,atol=1e-10)
    rotation = np.tile(np.eye(3),(len(clock),1,1))
    rotation[2] = np.diag([-1.,-1.,1.])
    np.testing.assert_allclose(remove_isolated_turns(rotation,clock,np.array([],int),64.),
                               np.tile(np.eye(3),(len(clock),1,1)),atol=1e-10)
    np.testing.assert_array_equal(remove_isolated_turns(rotation,clock,np.array([2]),64.),rotation)


def test_articulated_pelvis():
    mapping = {"root":"Hips","chest":"Spine1","left":"Thigh_L","right":"Thigh_R"}
    trunk = [Joint("root",None),Joint("pelvis","root"),Joint("chest","pelvis"),Joint("left","pelvis")]
    good = Skeleton(trunk+[Joint("right","pelvis")])
    bad = Skeleton(trunk+[Joint("right","root")])
    assert prefer_articulated_pelvis(good,mapping)=={
        "root":"motion_root","pelvis":"Hips","chest":"Spine1","left":"Thigh_L","right":"Thigh_R",
    }
    assert prefer_articulated_pelvis(bad,mapping)==mapping


def test_knee_reference_prebend():
    reference = definition()
    reference["joints"]["shin_l"]["reference_position_m"][2] += .025
    rig = v2_target(reference)
    clock = np.arange(8)/24.
    seed = np.repeat(rig.bind[None],len(clock),axis=0)
    points = seed[...,:3,3]
    ids = tuple(rig.ids[s] for s in CHAINS["leg_L"])
    a,b,c = ids
    rest_edges = np.diff(rig.rest[list(ids)],axis=0)
    lengths = np.linalg.norm(rest_edges,axis=1)
    chord = unit(rest_edges.sum(axis=0))
    pole = unit(perpendicular(rest_edges[0],chord))
    edge = np.tile(chord,(len(clock),2,1))
    edge[:,0] += (-1.)**np.arange(len(clock))[:,None]*1.e-6*pole
    soles = [rig.ids[f"{slot}_L"] for slot in ("Heel","Ball","Toe")]
    floor = rig.rest[soles,1].min()
    anchor = rig.rest[soles[0]]+np.array([0.,0.,.22])
    windows = [("L",0,len(clock),soles[0],anchor,"fixture")]
    posed = solve_ik(rig,seed,{"leg_L":(ids,edge,lengths)},np.ones(points.shape[:2],bool),
                     clock,{"L":(c,soles)},floor,windows,np.empty(0,int))
    output = posed[...,:3,3]
    lower,upper = output[:,c]-output[:,b],output[:,b]-output[:,a]
    np.testing.assert_allclose(np.stack((np.linalg.norm(upper,axis=1),np.linalg.norm(lower,axis=1)),axis=1),
                               np.broadcast_to(lengths,(len(clock),2)),atol=1.e-9)
    assert angle(upper,lower).min() >= angle(*rest_edges)-1.e-6
    actual_chord = unit(output[:,c]-output[:,a])
    bent = unit(perpendicular(upper,actual_chord))
    np.testing.assert_allclose(bent,transported(actual_chord,chord,pole),atol=1.e-8)


def test_elbow_keeps_authored_bend_on_extension():
    reference = definition()
    reference["joints"]["forearm_r"]["reference_position_m"][2] -= .018
    rig = v2_target(reference)
    clock = np.arange(12)/24.
    world = np.repeat(rig.bind[None],len(clock),axis=0)
    a,b,c = ids = tuple(rig.ids[s] for s in CHAINS["arm_R"])
    rest = np.diff(rig.rest[list(ids)],axis=0)
    lengths = np.linalg.norm(rest,axis=1)
    direction = unit(rest.sum(axis=0))
    pole = unit(perpendicular(rest[0],direction))
    edges = np.tile(direction,(len(clock),2,1))*lengths[None,:,None]
    edges[:,0] += (-1.)**np.arange(len(clock))[:,None]*1.e-6*pole
    solved = solve_ik(rig,world,{"arm_R":(ids,edges,lengths)},np.ones(world.shape[:2],bool),
                      clock,{},0.,[],np.empty(0,int))
    p = solved[...,:3,3][:,ids]
    e = np.diff(p,axis=1)
    np.testing.assert_allclose(np.linalg.norm(e,axis=2),np.tile(lengths,(len(clock),1)),atol=1.e-9)
    np.testing.assert_allclose(angle(e[:,0],e[:,1]),angle(*rest),atol=1.e-7)
    chord = unit(p[:,2]-p[:,0])
    np.testing.assert_allclose(unit(perpendicular(e[:,0],chord)),transported(chord,direction,pole),atol=1.e-8)


def test_temporal_knee_smoothing_holds_stance():
    rig = v2_target(definition())
    clock = np.arange(24)/24.
    seed = np.repeat(rig.bind[None],len(clock),axis=0)
    seed[5:19,:,1,3] -= .004 + .003*(-1.)**np.arange(14)[:,None]
    label = "leg_L"
    a,b,c = ids = tuple(rig.ids[s] for s in CHAINS[label])
    rest = np.diff(rig.rest[list(ids)],axis=0)
    lengths = np.linalg.norm(rest,axis=1)
    nodes = [rig.ids[f"{slot}_L"] for slot in ("Heel","Ball","Toe")]
    floor = rig.rest[nodes,1].min()
    chains = {label:(ids,np.tile(rest,(len(clock),1,1)),lengths)}
    world = solve_ik(rig,seed,chains,np.ones(seed.shape[:2],bool),clock,{"L":(c,nodes)},
                     floor,[("L",2,22,nodes[0],rig.rest[nodes[0]],"fixture")],np.empty(0,int))
    grounded = np.zeros((len(clock),2),bool)
    grounded[2:22,0] = True
    valid = np.broadcast_to([True,False],grounded.shape)
    gaps = np.broadcast_to([0.,np.inf],grounded.shape).copy()
    original = world.copy()
    for _ in range(2):
        world,_ = settle_knees(rig,world,chains,clock,np.empty(0,int),grounded,valid,gaps)
    np.testing.assert_array_equal(world[~grounded[:,0]],original[~grounded[:,0]])
    np.testing.assert_allclose(world[grounded[:,0],c],original[grounded[:,0],c],atol=1.e-10)
    roughness = lambda w: np.linalg.norm(derivatives(w[:,b,:3,3],clock)["jerk_mps3"][6:18])
    assert roughness(world) < roughness(original)
    assert attachment(rig,world)[2] < 1.e-9
    edges = np.diff(world[...,:3,3][:,[a,b,c]],axis=1)
    assert angle(edges[:,0],edges[:,1]).min() >= angle(*rest)-1.e-7


def test_floor_contact_through_transfer():
    clock = np.arange(12)/30.
    heights = {side:np.full(len(clock),.006) for side in "LR"}
    for track in heights.values():
        track[8:10] = .08
    windows = [("L",0,3),("R",5,8),("L",10,12)]
    support,bridge = floor_support(heights,windows,0.,clock,np.empty(0,int))
    np.testing.assert_array_equal(np.flatnonzero(bridge.any(axis=1)),[3,4])
    np.testing.assert_array_equal(np.flatnonzero(~support.any(axis=1)),[8,9])
    assert not floor_support(heights,windows,0.,clock,np.array([4]))[1].any()

    spec = definition()
    rig = v2_target(spec)
    soles = {s:(rig.ids[f"Foot_{s}"],[rig.ids[f"{n}_{s}"] for n in ("Heel","Ball","Toe")]) for s in "LR"}
    original = np.tile(rig.bind,(len(clock),1,1,1))
    original[...,1,3] += .025
    # Tip the supported left leg upward with the swing foot still lower.
    left = [rig.ids[n] for n in CHAINS["leg_L"]]
    hip,knee,ankle = left
    local,offsets = rig.localize(original[...,:3,:3],original[...,:3,3])
    parent = original[:2,rig.parents[hip],:3,:3]
    turn = q_to_matrix(q_axis_angle("X",.22))
    local[:2,hip] = parent.transpose(0,2,1) @ turn @ original[:2,hip,:3,:3]
    shin = turn @ original[:2,knee,:3,:3]
    local[:2,ankle] = shin.transpose(0,2,1) @ original[:2,ankle,:3,:3]
    original = rig.fk(local,offsets)
    support[1,:] = True  # Check exact contact for both feet in double support.
    projected = original.copy()
    before,after,delta = project_ground_height(spec,rig,projected,soles,support,np.ones_like(support))
    active = support.any(axis=1)
    assert before[0,0] > before[0,1]+.001
    np.testing.assert_allclose(after[support],0.,atol=1.e-10)
    assert after[active].min() >= -1.e-10
    np.testing.assert_array_equal(projected[~active],original[~active])
    np.testing.assert_allclose(projected[:,rig.root,1,3]-original[:,rig.root,1,3],delta,atol=1.e-12)
    for side in "LR":
        h,k,a = (rig.ids[n] for n in CHAINS[f"leg_{side}"])
        first = np.diff(original[...,:3,3][:,[h,k,a]],axis=1)
        final = np.diff(projected[...,:3,3][:,[h,k,a]],axis=1)
        np.testing.assert_allclose(angle(*np.moveaxis(first,1,0)),angle(*np.moveaxis(final,1,0)),atol=1.e-9)
        np.testing.assert_allclose(projected[:,a,:3,:3],original[:,a,:3,:3],atol=1.e-12)
    assert attachment(rig,projected)[2] < 1.e-9


def test_root_lock_keeps_pelvis_trajectory():
    rig = v2_target(definition())
    root, pelvis = rig.root, rig.ids["Hips"]
    solved = np.repeat(rig.bind[None],3,axis=0)
    shift = np.array([[0.,.02,0.],[.1,.05,-.7],[.3,-.03,-1.5]])
    solved[...,:3,3] += shift[:,None,:]
    locked = lock_v2_root(rig,solved)
    np.testing.assert_array_equal(locked[:,root],np.repeat(np.eye(4)[None],3,axis=0))
    body = [i for i in range(len(rig.parents)) if i != root]
    np.testing.assert_array_equal(locked[:,body],solved[:,body])
    local, offsets = rig.localize(locked[...,:3,:3],locked[...,:3,3])
    np.testing.assert_allclose(offsets[:,pelvis],rig.offsets[pelvis]+shift,atol=1.e-12)
    shape = [i for i in body if i != pelvis]
    np.testing.assert_allclose(offsets[:,shape],np.repeat(rig.offsets[None,shape],3,axis=0),atol=1.e-12)
    np.testing.assert_allclose(rig.fk(local,offsets),locked,atol=1.e-12)


def test_ankle_lock_preserves_contact_and_airborne_phase():
    spec = definition()
    rig = v2_target(spec)
    clock = np.arange(42)/30.+.3
    world = np.repeat(rig.bind[None],len(clock),axis=0)
    world[16:29,:,1,3] += .18
    original = world.copy()
    positions = world[...,:3,3].copy()
    positions[...,0] += .0005*(-1.)**np.arange(len(clock))[:,None]
    clip = SourceClip("fixture",rig.skeleton,clock,positions,quaternions(world[...,:3,:3]),Fraction(30))
    tracks = ankle_evidence(rig,clip,positions,np.empty(0,int))
    soles = {s:(rig.ids[f"Foot_{s}"],[rig.ids[f"{n}_{s}"] for n in ("Heel","Ball","Toe")]) for s in "LR"}
    chains = {}
    for side in "LR":
        label = f"leg_{side}"
        ids = [rig.ids[n] for n in CHAINS[label]]
        lengths = np.linalg.norm(np.diff(rig.rest[ids],axis=0),axis=1)
        chains[label] = (ids,np.diff(positions[:,ids],axis=1),lengths)
    world[...,0,3] += .006*(-1.)**np.arange(len(clock))[:,None]
    lock = stabilize_ankles(spec,rig,world,chains,soles,tracks,clock,np.empty(0,int),
                            np.zeros(len(clock),bool),np.ones((len(clock),2),bool),np.zeros(3),{})
    accepted = lock["ankle_lock_achieved_lr"]
    assert accepted[:12].all() and not accepted[20:25].any()
    np.testing.assert_allclose(lock["ankle_lock_sole_gap_lr_m"][accepted],0.,atol=1.e-10)
    assert lock["ankle_lock_sole_gap_lr_m"][21:24].min() > .1
    for side,(i,_) in soles.items():
        np.testing.assert_allclose(world[:12,i,:3,3],np.broadcast_to(world[0,i,:3,3],(12,3)),atol=1.e-10)
        np.testing.assert_allclose(world[:12,i,:3,:3],original[:12,i,:3,:3],atol=1.e-10)
    assert attachment(rig,world)[2] < 1.e-9


if __name__=="__main__":
    test_missing_driver()
    test_protected_gaussian()
    test_orientation_quality()
    test_articulated_pelvis()
    test_knee_reference_prebend()
    test_elbow_keeps_authored_bend_on_extension()
    test_temporal_knee_smoothing_holds_stance()
    test_floor_contact_through_transfer()
    test_root_lock_keeps_pelvis_trajectory()
    test_ankle_lock_preserves_contact_and_airborne_phase()
    print("PASS missing drivers, protected beats, poles, knee pre-bend, floor contact and pelvis locomotion")
