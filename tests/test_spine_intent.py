"""Rest curvature, whole-body motion, signed bending and incomplete spine evidence."""
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fbxpipe.readers import SourceClip
from fbxpipe.solver import Rig, angle, quaternions
from rig_v2.fk_intent import fk_baseline, match_joints
from rig_v2.spine_intent import ANCHORS, assess, prepare
from rig_v2.spec import definition
from rig_v2.transfer import v2_target
from umf.core import Skeleton, q_axis_angle, q_mul, q_to_matrix


def example():
    target = v2_target(definition())
    # Give the source different segment lengths and a visibly different neutral arc.
    joints = list(target.skeleton.joints)
    for slot, degrees, scale in (("Spine1", -13., .7), ("Spine3", 25., 1.3)):
        i = target.ids[slot]
        j = joints[i]
        joints[i] = replace(j, rest_q=q_mul(j.rest_q, q_axis_angle("X", np.deg2rad(degrees))),
                            rest_t=j.rest_t*scale)
    source = Rig(Skeleton(joints), target.mapping)
    local = np.tile(source.rest_local, (7, 1, 1, 1))
    offsets = np.tile(source.offsets, (7, 1, 1))
    r = lambda ax, deg: q_to_matrix(q_axis_angle(ax, np.deg2rad(deg)))
    hip, chest, neck = [source.ids[s] for s in ANCHORS]
    local[1:, hip] = r("Y", 65.) @ r("X", 42.) @ local[1:, hip]
    offsets[1:, hip] += [1., .2, -.4]
    # Apply these bends in source reference world axes about the chest.
    for frame, axis, deg in ((2, "X", 26.), (3, "Z", -21.), (4, "X", .4), (5, "X", -22.)):
        ref = source.bind[chest, :3, :3]
        local[frame, chest] = local[frame, chest] @ ref.T @ r(axis, deg) @ ref
    world = source.fk(local, offsets)
    mask = np.ones(world.shape[:2], bool)
    mask[5, neck] = False
    clip = SourceClip("torso", source.skeleton, np.arange(7)/30., world[..., :3, 3].copy(),
                      quaternions(world[..., :3, :3]), Fraction(30), valid_mask=mask)
    clip.positions[6, neck] = clip.positions[6, chest]
    return source, target, clip


def execute(source, target, clip, common):
    drives, samples, meta = prepare(source, target, clip, common)
    terminals = {s: np.tile(target.bind[t, :3, :3], (len(clip.time), 1, 1))
                 for s, (_, t) in common.items() if s.startswith("Foot_")}
    world, _, supported = fk_baseline(source, target, clip, {}, common, 1., terminals=terminals, spine=drives)
    assess(target, world, samples, meta)
    return world, supported, samples, meta


def test_rest_rigid_motion_relative_bends_and_invalid_frames():
    source, target, clip = example()
    world, valid, samples, meta = execute(source, target, clip, match_joints(source, target))
    assert meta["reference"] == "source_file_reference"
    assert meta["valid_frames"] == 5
    np.testing.assert_array_equal(samples["spine_valid"], [1, 1, 1, 1, 1, 0, 0])
    assert not valid[5:, target.ids["Spine3"]].any()
    chain = target.spine[1:]
    rotations, _ = target.localize(world[..., :3, :3], world[..., :3, 3])
    for f in (0, 1, 4, 5, 6):
        np.testing.assert_allclose(rotations[f, chain], target.rest_local[chain], atol=1e-7)
    assert meta["max_chain_length_error_m"] < 1e-10
    ids = [target.ids[s] for s in ANCHORS]
    e0, e1 = np.moveaxis(np.diff(world[..., :3, 3][:, ids], axis=1), 1, 0)
    lower, upper = np.diff(target.rest[ids], axis=0)
    np.testing.assert_allclose(angle(e0[:2], e1[:2]), angle(lower, upper), atol=1e-7)
    # Independently verify forward and side excursions in the raw measured directions.
    delta = samples["spine_source_delta_deg"]
    assert abs(delta[2, 3]) > 20 and abs(delta[3, 2]) > 15
    np.testing.assert_allclose(samples["spine_target_delta_deg"][2:4], delta[2:4], atol=1e-6)
    assert meta["bend_p95_deg"] < 1e-6


def test_missing_sternum_keeps_spine_locals():
    source, target, clip = example()
    common = match_joints(source, target)
    common.pop("Spine3")
    world, support, _, meta = execute(source, target, clip, common)
    assert meta["valid_frames"] == 0 and meta["missing"] == ["Spine3"]
    joints = target.spine[1:-1]
    assert not support[:, joints].any()
    rotations, _ = target.localize(world[..., :3, :3], world[..., :3, 3])
    np.testing.assert_allclose(rotations[:, joints], np.tile(target.rest_local[joints], (7, 1, 1, 1)), atol=1e-9)


def test_coincident_neck_target_uses_the_nearest_distinct_spine_ancestor():
    source,target,clip=example()
    chest,neck=source.ids["Spine3"],source.ids["Neck"]
    clip.positions[:,neck]=clip.positions[:,chest]
    _,samples,meta=prepare(source,target,clip,match_joints(source,target))
    old,new=meta["observed_chord_proxies"]["coincident_chest_neck"]
    assert old==source.skeleton.names[chest] and new in source.skeleton.chain(old)[:-1]
    assert samples["spine_valid"].any()
    clip.valid_mask[:,source.skeleton.index[new]]=False
    _,samples,_=prepare(source,target,clip,match_joints(source,target))
    assert not samples["spine_valid"].any()
