from types import SimpleNamespace
import numpy as np
import pytest
from rig_v2.native_intent import infer
from research.train_native_rating import fit,prepare,FEATURES


def fixture():
    names=["Hips","Neck"]+[a+"_"+s for s in "LR" for a in ("Foot","Ball","Calf","Hand")]
    ids={k:i for i,k in enumerate(names)}
    t=np.arange(61)/60
    w=np.tile(np.eye(4),(len(t),len(names),1,1))
    p={k:w[:,j,:3,3] for k,j in ids.items()}
    for k in p:
        p[k][:,1]=.7
    p["Neck"][:,1]=1.3
    for s in "LR":
        p["Foot_"+s][:,1]=.08
        p["Ball_"+s][:]=[0,.04,.16]
    soles={s:np.zeros((len(t),1,3)) for s in "LR"}
    pads={}
    def detect():
        result,_=infer(w,SimpleNamespace(ids=ids),soles,t,pads)
        return {e["kind"] for e in result["events"]}
    return t,p,soles,pads,detect


def test_knee_requires_pad_geometry():
    t,p,v,pads,detect=fixture()
    p["Calf_L"][:,1]=.09
    assert not detect()
    pads["L"]=np.array([[0,-.09,0]])
    assert detect()=={"pad"}


def test_level_requires_second_plane():
    t,p,v,_,detect=fixture()
    v["R"][:,:,1]=-.16
    assert detect()=={"level"}
    v["L"][:,:,1]=.22
    assert detect()=={"lower_unknown"}


def test_slide_not_flight_or_pitch():
    t,p,_,__,detect=fixture()
    p["Hips"][:,0]=p["Neck"][:,0]=2*t
    p["Hips"][:,1]=.5
    assert not detect()
    p["Hips"][:,1]=.31
    assert not detect()
    p["Calf_L"][:,1]=.13
    assert detect()=={"slide"}


def test_rolling_forefoot():
    t,p,v,_,detect=fixture()
    p["Foot_R"][:,1]=.05+.2*t
    v["R"][:,:,2]=.18
    assert detect()=={"roll"}


def test_human_rating_requires_confirmations_and_disjoint_recordings():
    assert not prepare({},[{"status":"pending"}])
    assert "weights" not in fit([])
    samples=[(str(i//2),np.full(len(FEATURES),i%5),[1+i%5]) for i in range(30)]
    report=fit(samples)
    assert report["test_size"]==6 and report["mae"]<report["baseline_mae"]
    row=dict(name="demo",sha256="A",frames=4,events=[],versions={"src":dict(sha="A",slip=None,
             extra=0,jerk=0,rigid=dict(p95=0,root=0,depth_mm=0))})
    tag=dict(status="confirmed",name="demo",sha="A",source_sha="A",version="src",
             reviewer="test",recording="take",score=4,start=0,end=3)
    with pytest.raises(ValueError):
        prepare({"demo":row},[tag,dict(tag,recording="other")])
    with pytest.raises(ValueError):
        prepare({"demo":row},[dict(tag,sha="incorrect")])
