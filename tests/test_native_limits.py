"""Source skeleton regression tests for validation, rollback and review export."""
from types import SimpleNamespace

import numpy as np

from rig_v2 import native_stable as stable
from rig_v2.native_stance import low_support
from product.native_repair import rejected_repair
from product.workflow import file_hash, read_json


def test_weighted_height_gate_applies_even_with_unrestricted_other_foot():
    clock = np.arange(241)/120
    flight = clock < .8
    valid = ~flight
    bearing = np.full(len(clock),.02)
    knees = np.zeros((61,4,3))
    knees[:,:2,1] = 3*clock[::4,None]**3
    mask = np.array([valid,valid])
    soles = dict(L=bearing,R=bearing)
    change = np.full_like(clock,-.019)
    assert stable._protect_support_windows(change,soles,mask) == 1.
    chosen,rejected = stable.select_height(change,bearing,valid,soles,mask,clock,flight,knees,4,{})
    assert rejected and "三阶导数" in rejected[0]["reason"]
    assert chosen
    delta,plan = chosen
    assert plan["support_gain"] < 1 or plan["transition_seconds"] > .1
    assert np.all(delta[flight]==0)
    corrected = knees.copy()
    corrected[:,:2,1] += delta[::4,None]
    assert stable.within_jerk_budget(stable.jerk_statistics(corrected,clock[::4]),
                                     stable.jerk_statistics(knees,clock[::4]))


def test_sustained_low_shin_is_protected_without_using_file_names():
    rig = SimpleNamespace(ids=dict(Calf_L=0,Calf_R=1,Foot_L=2,Foot_R=3))
    clock = np.arange(61)/120
    world = np.zeros((len(clock),4,4,4))
    world[:,:2,1,3] = .48
    world[:,2:,1,3] = .08
    assert not low_support(world,rig,clock).any()
    world[:,0,1,3] = .10
    assert low_support(world,rig,clock).all()
    world[:,0,0,3] = clock
    assert not low_support(world,rig,clock).any()


def test_each_window_is_protected_even_if_the_worst_window_improves():
    windows = [dict(side="L",start=0,end=10,source_rms_mps=.25,fit_rms_mps=.10),
               dict(side="R",start=10,end=16,source_rms_mps=.01,fit_rms_mps=.03)]
    issues = stable.slip_warnings(windows)
    assert len(issues)==1 and "R脚 10–16" in issues[0]


def test_horizontal_conflict_keeps_quiet_foot_and_preserves_flight():
    t = np.arange(61)/120
    offset = np.stack((.05*t,np.zeros_like(t)),axis=1)
    steps = {"L":np.zeros((60,2)), "R":-np.diff(offset,axis=0)}
    windows = [("L",0,25),("R",16,61)]
    free = np.ones(len(t))
    free[:8] = 0
    limits = np.asarray(stable.window_metrics(steps,t,windows))+1e-7
    fit = stable.protect_horizontal(offset,steps,t,windows,limits,free)
    assert np.all(fit[:8]==0.)
    after = {s:d+np.diff(fit,axis=0) for s,d in steps.items()}
    assert np.all(stable.window_metrics(after,t,windows)<=limits)


def test_first_validation_failure_exports_verified_source(tmp_path,monkeypatch):
    from fbxpipe.readers import read_bvh
    from research.soma_reference import convert_clip
    bvh = tmp_path/"source.bvh"
    bvh.write_text("""HIERARCHY
ROOT Hip
{
OFFSET 0 0 0
CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
JOINT Knee
{
OFFSET 0 -40 0
CHANNELS 3 Zrotation Xrotation Yrotation
End Site
{
OFFSET 0 -40 0
}
}
}
MOTION
Frames: 4
Frame Time: 0.0333333333333333
0 100 0 0 0 0 0 0 0
1 100 0 3 0 0 5 0 0
2 100 0 6 0 0 10 0 0
3 100 0 9 0 0 15 0 0
""",encoding="ascii")
    src,dst=tmp_path/"in.fbx",tmp_path/"out.fbx"
    convert_clip(read_bvh(bvh,.01,False),src)
    def reject(*args):
        raise ValueError("左膝峰值超限")
    monkeypatch.setattr(stable,"_stable_pass",reject)
    report = stable.stable_repair(src,dst,tmp_path/"reference.fbx")
    assert file_hash(src)==file_hash(dst)
    assert report["status"]=="reference_review" and report["export_stage"]=="source"
    assert "左膝峰值超限" in report["reason"]


def test_late_validation_errors_export_initial_checkpoint(tmp_path,monkeypatch):
    def initial(source,first,ref):
        first.write_bytes(b"initial")
        return dict(status="repaired",reason="初步通过",frames=20)
    def reject(*args):
        raise ValueError("左膝超限")
    monkeypatch.setattr(stable,"_stable_pass",initial)
    monkeypatch.setattr(stable,"refine_support_height",reject)
    monkeypatch.setattr(stable,"stance_pass",reject)
    dst = tmp_path/"result.fbx"
    report = stable.stable_repair(tmp_path/"source.fbx",dst,tmp_path/"skin.fbx")
    assert dst.read_bytes()==b"initial"
    assert report["export_stage"]=="initial" and report["outcome"]=="fallback"
    assert report["status"]=="partial_review" and "左膝超限" in report["reason"]


def test_generic_rejected_write_publishes_marked_original(tmp_path):
    src = tmp_path/"source.fbx"
    src.write_bytes(b"original")
    row = dict(source=str(src),source_sha256=file_hash(src),candidates=[])
    q = rejected_repair(tmp_path,row,"越限")
    assert read_json(tmp_path/"quality.json")==q
    assert q["decision"]=="review" and q["outcome"]=="fallback"
    assert file_hash(tmp_path/q["candidate_file"])==q["source_sha256"]

