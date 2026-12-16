import numpy as np
import pytest

from product.evaluation import contact_metrics, match_event_times
from research.native_labels import expand
from research.native_repair_corpus import assign_groups
from fbxpipe.readers import read_bvh
from research.soma_reference import convert_clip


def test_one_prediction_cannot_match_multiple_events():
    assert match_event_times([.10,.13],[.12]) == pytest.approx([.01])
    assert match_event_times([0,.19],[.095,.2]) == pytest.approx([.095,.01])
    assert match_event_times([0],[1]) == []
    truth = np.array([[0,0],[1,-1],[0,-1],[-1,-1],[1,-1]])
    row = dict(phase=truth,baseline=np.zeros_like(truth),clock=np.arange(5)*.03)
    m=contact_metrics([row],"baseline")
    assert m["contact_events"]==2 and m["missed_event_candidates"]==2 and m["extra_events"]==0


def test_model_contact_windows_respect_seconds_protection_and_surface():
    from types import SimpleNamespace
    from product.native_candidate import contact_plan
    from rig_v2.native_cleanup import support_geometry
    rig=SimpleNamespace(ids={"Foot_L":0,"Ball_L":1,"Foot_R":2,"Ball_R":3})
    phase=np.zeros((12,2,4))
    phase[:,0,1]=phase[:,1,3]=1
    heads=np.ones((12,2,9))
    heads[:,:,6]=0
    heads[3:7,0,6]=1
    heads[:9,1,7]=.2
    world=np.zeros((12,4,4,4))
    windows,allowed=contact_plan(phase,heads,np.arange(12)/30,rig,world)
    assert [(s,a,b,j,tag) for s,a,b,j,_,tag in windows]==[
        ("L",0,3,0,"predicted_heel"),("L",7,12,0,"predicted_heel"),("R",9,12,3,"predicted_forefoot")]
    assert not allowed[3:7,0].any()
    geo={"L":{0:"heel",1:"forefoot"},"R":{2:"heel",3:"forefoot"}}
    assert support_geometry(rig,geo,"L","confirmed_heel")=={0:"heel"}
    assert support_geometry(rig,geo,"R","predicted_forefoot")=={3:"forefoot"}


def test_group_splits_are_transitive_and_input_order_independent():
    rows=[dict(source=n+".fbx",sha256=n,category="gait",trajectory=None) for n in "abcde"]
    identities={"a.fbx":{"recording":"1"},"b.fbx":{"recording":"1","actor":"p"},"c.fbx":{"actor":"p"}}
    assign_groups(rows,identities)
    assert len({r["group"] for r in rows[:3]})==1
    reversed_rows=list(reversed([r.copy() for r in rows]))
    assign_groups(reversed_rows,identities)
    assert [r["split"] for r in rows]==[r["split"] for r in reversed(reversed_rows)]


def test_signed_direction_consensus_and_near_extension_denominator():
    from research.native_orientation import consensus,score
    label={"frame":1,"side":"R","axis":"knee_pole","xyz":[0.,0.,2.],"basis":"heel and knee measured in source scene"}
    left={"directions":[label,dict(label,frame=2),dict(label,frame=3)]}
    right={"directions":[label,dict(label,frame=2,xyz=[0,0,-1])]}
    gold,disagreement=consensus([left,right],4)
    assert disagreement==1 and np.count_nonzero(gold)==1
    raw=gold.copy()
    raw[1,1,0]=[0,0,-1]
    mask=np.linalg.norm(gold,axis=3)>0
    near=np.zeros((4,2,2),bool)
    near[1:3,1,0]=True
    m=score([dict(direction_truth=gold,direction_observed=raw,direction_valid=mask,near_extension=near)])["knee_pole"]
    assert m["near_extension_coverage"]==.5 and m["error_p95_degrees"]==180 and m["extra_jumps_per_10000_pairs"] is None


def test_pending_labels_and_conflicting_frames():
    row=dict(source="a.fbx",sha256="abc",take="test",frames=5)
    label=dict(**row,status="pending")
    assert expand(label,row) is None
    label.update(status="confirmed",reviewer="reviewer",recording="recording",skeleton={"confirmed_mapping":{"Hips":"Hips"}},
                 metadata={n:[] for n in ("age","gender","played_age","body_state","emotion","style","action")},
                 intervals=[dict(start=1,end=4,side="L",values={"phase":"flat"})])
    y=expand(label,row)
    assert y[1,0,0]==2 and y[4,0,0]==-1 and (y[:,1]<0).all()
    label["intervals"].append(dict(start=2,end=3,side="L",values={"phase":"air"}))
    with pytest.raises(ValueError,match="Overlapping"):
        expand(label,row)


def test_bvh_adapter_keeps_clock_and_child_motion(tmp_path):
    bvh=tmp_path/"clock.bvh"
    bvh.write_text("""HIERARCHY
ROOT Hips
{
OFFSET 0 0 0
CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
JOINT Foot
{
OFFSET 0 -50 0
CHANNELS 3 Zrotation Xrotation Yrotation
End Site
{
OFFSET 0 0 15
}
}
}
MOTION
Frames: 4
Frame Time: 0.04166666667
0 100 0 0 0 0 0 0 0
1 100 0 3 0 0 0 5 0
2 100 0 6 0 0 0 10 0
3 100 0 9 0 0 0 15 0
""",encoding="ascii")
    report=convert_clip(read_bvh(bvh,.01,False),tmp_path/"clock.fbx")
    assert report["canonical_position_max_m"]<.001 and report["frames"]==4


def test_palm_only_native_write_without_leg_or_ground(tmp_path):
    from fbxpipe.core import FbxFile
    from product.native_repair import repair_job
    from product.workflow import fingerprint
    channels="CHANNELS 3 Zrotation Xrotation Yrotation"
    parts=[]
    mapping={"Hip":"Hips"}
    for side,sign in (("L",1),("R",-1)):
        children=[]
        for digit,z in (("index",2),("pinky",-2)):
            children.append(f"JOINT {digit}_{side}\n{{\nOFFSET {sign*9} 0 {z}\n{channels}\nEnd Site\n{{\nOFFSET {sign} 0 0\n}}\n}}")
        parts.append(f"JOINT hand_{side}\n{{\nOFFSET {sign*40} 40 0\n{channels}\n"+"\n".join(children)+"\n}")
        mapping["hand_"+side]="Hand_"+side
    frames=[np.zeros(24,int) for _ in range(7)]
    frames[3][6]=170
    bvh=tmp_path/"hands.bvh"
    bvh.write_text("HIERARCHY\nROOT Hip\n{\nOFFSET 0 0 0\nCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"+
                   "\n".join(parts)+"\n}\nMOTION\nFrames: 7\nFrame Time: 0.0333333333333333\n"+
                   "\n".join(" ".join(map(str,row)) for row in frames),encoding="ascii")
    source=tmp_path/"hands.fbx"
    convert_clip(read_bvh(bvh,.01,False),source)
    with FbxFile(source,motion_only=True) as fb:
        fp=fingerprint(fb.canonical_rest_skeleton())
    report=repair_job(dict(source=str(source),scope="palms",profile=dict(mapping=mapping,confirmed=True,fingerprint=fp)),
                      tmp_path/"result",lambda *args:None)
    assert report["decision"]=="repaired",report
    quality=report["candidates"][0]["quality"]
    assert [(r["node"],r["frame"]) for r in quality["actions"]]==[("hand_L",3)]
    assert quality["protected_local_properties"]>0


def test_fault_pairs_modify_evaluated_sdk_pose_without_retiming(tmp_path):
    from fbxpipe.core import FbxFile,time_from_ticks,fbx_matrix_np
    from research.native_fault_pairs import damage,FAULTS
    bvh=tmp_path/"leg.bvh"
    motion="\n".join(f"{i} 100 0 0 0 0 {i} 0 0 0 0 0" for i in range(18))
    bvh.write_text("""HIERARCHY
ROOT Hip
{
OFFSET 0 0 0
CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
JOINT Knee
{
OFFSET 0 -40 8
CHANNELS 3 Zrotation Xrotation Yrotation
JOINT Foot
{
OFFSET 0 -40 -8
CHANNELS 3 Zrotation Xrotation Yrotation
End Site
{
OFFSET 0 0 15
}
}
}
}
MOTION
Frames: 18
Frame Time: 0.0333333333333333
"""+motion+"\n",encoding="ascii")
    fbx=tmp_path/"leg.fbx"
    convert_clip(read_bvh(bvh,.01,False),fbx)
    slots={"Hips":"Hip","Thigh_L":"Hip","Calf_L":"Knee","Foot_L":"Foot"}
    for kind in FAULTS:
        with FbxFile(fbx) as file:
            ticks=file.sample_ticks()
            sk=file.canonical_rest_skeleton()
            def poses():
                return np.array([[fbx_matrix_np(b.node.EvaluateGlobalTransform(time_from_ticks(t))) for b in file.bones]
                                 for t in ticks])
            before=poses()
            damage(file,file.take(),sk,slots,ticks,(3,15),"L",kind,np.random.default_rng(3))
            after=poses()
            assert file.sample_ticks()==ticks
            assert np.max(abs(after[3:15]-before[3:15]))>.00001,kind
            np.testing.assert_allclose(after[[0,1,-2,-1]],before[[0,1,-2,-1]],atol=1e-5)

