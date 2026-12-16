from copy import deepcopy
from dataclasses import replace
import numpy as np
import pytest

from fbxpipe.core import FbxFile,fbx
from fbxpipe.writer_full import export_scene
from product import standards
from product.workflow import inspect, edit_contacts, get_reference, MODELS
from rig_v2.mapping import infer
from umf.core import Skeleton


def test_standard_lifecycle(tmp_path,monkeypatch):
    monkeypatch.setenv("MB_STANDARD_STORE",str(tmp_path/"store"))
    base=standards.standard_version()
    spec=standards.load(base)
    initial_count=len(spec["joints"])
    spec["joints"]["jaw"]["fbx_name"]="JawReview"
    spec["joints"]["extra_thorax"]=deepcopy(spec["joints"]["thorax_lower"])
    spec["joints"]["extra_thorax"]["parent"]="thorax_lower"
    p=np.array(spec["joints"]["chest"]["reference_position_m"])
    q=np.array(spec["joints"]["thorax_lower"]["reference_position_m"])
    spec["joints"]["extra_thorax"]["reference_position_m"]=((p+q)/2).tolist()
    spec["joints"]["chest"]["parent"]="extra_thorax"
    out=tmp_path/"preview"
    out.mkdir()
    run=lambda **data:standards.standard_job(data,out,lambda *_:None)
    review=run(command="preview",spec=spec,base_version=base)
    assert set(review["checks"])=={"m","cm"} and len(review["motion"])==73
    assert run(command="open")["active"]==base
    spec=review["spec"]
    for filename in standards.FILES.values():
        path=out/filename
        restored,pending=standards.read_dcc(path,spec,base,{})
        assert not pending and not standards.differences(spec,restored)
    with FbxFile(path) as file:
        assert file.scene.GetSrcObjectCount(fbx().FbxCriteria.ObjectType(fbx().FbxConstraintSingleChainIK.ClassId))==4
        jaw=file.bone_by_name["JawReview"].node
        jaw.FindProperty("MBRigId").Destroy()
        jaw.SetName("RenamedInMaya")
        modified=tmp_path/"changed.fbx"
        export_scene(file.manager,file.ios,file.scene,modified)
    _,pending=standards.read_dcc(modified,spec,base,{})
    assert "jaw" in pending["RenamedInMaya"]
    corrected,_=standards.read_dcc(modified,spec,base,{"RenamedInMaya":"jaw"})
    assert [d["id"] for d in standards.differences(spec,corrected)]==["jaw"]
    with pytest.raises(ValueError):
        run(command="publish",base_version=base,generation=0,version="0"*64,reviewed=str(out),reviewer="fixture")
    publish=dict(command="publish",generation=0,version=review["version"],base_version=base,reviewed=str(out),reviewer="fixture")
    run(**publish)
    with pytest.raises(ValueError):
        run(**publish)
    assert len(get_reference(review["version"])[0]["joints"])==initial_count+1
    assert standards.read_dcc(path,spec,review["version"],{})[1]=={}
    run(command="activate",generation=1,version=base,base_version=review["version"],reviewer="fixture")
    assert run(command="open")["active"]==base
    invalid=deepcopy(spec)
    invalid["joints"]["pelvis"]["parent"]="head"
    with pytest.raises(ValueError):
        standards.validate(invalid)
    del spec["joints"]["forearm_l"]
    with pytest.raises((ValueError,KeyError)):
        standards.validate(spec)


def test_static_and_anonymous(tmp_path,monkeypatch):
    monkeypatch.setenv("MB_STANDARD_STORE",str(tmp_path/"store"))
    spec,target=get_reference()
    result=inspect({"source":str(standards.package(None)/standards.FILES["m"])},tmp_path,lambda *_:None)
    assert result["takes"]==[] and result["profile"]["confirmed"] is False
    assert result["source_skeleton"]["names"] and result["tpose"]["sample_count"]==1
    rig=target.skeleton
    names={n:f"segment_{i:03}" for i,n in enumerate(rig.names)}
    anon=Skeleton([replace(j,name=names[j.name],parent=names.get(j.parent)) for j in rig.joints])
    with np.load(MODELS/"joint-ranker-quality-v2.npz",allow_pickle=False) as model:
        mapping,why=infer(anon,model["all_families"],allow_partial=True)
    assert not mapping and why["requires_review"] and all(len(x)==3 for x in why["chains"].values())
    events=[{"foot":"L","start":3,"stop":18,"slot":"Heel_L"}]
    result=edit_contacts(events,{"first":6,"last":10,"release_support":"L"})
    assert [(x["start"],x["stop"],x["disabled"]) for x in result]==[(3,6,False),(6,10,True),(10,18,False)]
