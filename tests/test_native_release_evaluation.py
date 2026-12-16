from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from research import native_release_evaluation as evaluation
from research.native_labels import TARGETS
from research.native_data_ablation import ARMS,compare
from research.native_refreeze import isolate


def test_shared_motion_keeps_original_blind_and_calibration_anchors():
    rows=[dict(sha256=a,source=a,group=group,split=split) for a,group,split in (
        ("a","group1","train"),("b","group1","train"),("c","group2","calibration"),("d","group3","blind"))]
    isolate(rows,[dict(sha_a="a",sha_b="c",a="a",b="c")])
    assert [r["split"] for r in rows]==["calibration","calibration","calibration","blind"]
    assert rows[0]["group"]==rows[1]["group"]==rows[2]["group"]
    assert not rows[0]["motion_representative"] and rows[2]["motion_representative"]
    assert "motion_representative" not in rows[1]


def test_unknown_frames_split_faults_and_partial_clean_is_not_clip_clean():
    labels=np.full((5,2,len(TARGETS)),-1.)
    labels[[0,1,3],0,TARGETS.index("slide")]=1
    labels[:2,1,TARGETS.index("clean")]=1
    events,clean=evaluation.inspected_ranges(labels)
    assert [(e["start"],e["end"]) for e in events]==[(0,2),(3,4)]
    assert not clean
    labels[0,0,TARGETS.index("clean")]=1
    with pytest.raises(ValueError,match="both clean and faulty"):
        evaluation.inspected_ranges(labels)


def test_fixed_upstream_trial_uses_adjudicated_support_windows_only():
    import json
    labels=np.full((5,2,len(TARGETS)),-1.)
    labels[:3,0,0]=2
    labels[1:3,0,TARGETS.index("allow_sliding")]=0
    labels[1,0,TARGETS.index("slide")]=1
    labels[3:,:,TARGETS.index("protected_event")]=1
    record=dict(sha256="abc",take="test",fingerprint="skeleton")
    data=dict(labels=labels,reviewers=np.array(["fixture"]),confirmed_mapping=json.dumps({"hip":"Hips"}))
    assert evaluation.fixed_inputs(data,record,"automatic")=={}
    assert list(evaluation.fixed_inputs(data,record,"fixed-mapping"))==["profile"]
    fixed=evaluation.fixed_inputs(data,record,"fixed-mapping-evidence")
    assert fixed["annotation"]["intervals"]==[
        dict(start=1,end=3,side="L",values=dict(phase="flat",allow_sliding=0)),
        dict(start=3,end=5,side="both",values=dict(protected_event=1))]


def test_outcome_review_is_bound_to_source_and_candidate(tmp_path,monkeypatch):
    read=evaluation.load
    write=evaluation.write
    digest=evaluation.digest
    reviewed=tmp_path/"reviewed";reviewed.mkdir()
    write(reviewed/"index.json",{})
    write(tmp_path/"manifest.json",{})
    engine=tmp_path/"engine";engine.mkdir()
    installer=tmp_path/"fixture.exe";installer.write_bytes(b"fixture")
    package=tmp_path/"package.json"
    write(package,dict(engine=str(engine),installer=installer.name,installer_sha256=digest(installer)))
    decisions=["repaired","unchanged","review","worker_error","repaired"]
    cases=[]
    for i,decision in enumerate(decisions):
        src=tmp_path/f"recording{i}.fbx"
        src.write_bytes(src.name.encode())
        sha=digest(src)
        labels=np.full((3,2,len(TARGETS)),-1.)
        if i in (1,4):
            labels[:,:,TARGETS.index("clean")]=1
        else:
            labels[1:,0,TARGETS.index("slide")]=1
        np.savez(reviewed/(sha+".npz"),labels=labels,timestamps=[0,.5,1])
        row=dict(source=src.name,sha256=sha,frames=3,ticks=[0,1,2],ticks_per_second=2,take="test",family="test",category="test")
        cases.append((row,dict(recording=str(i))))
    monkeypatch.setattr(evaluation,"cohort",lambda root:(tmp_path,cases))
    def worker(command,**kwargs):
        job=Path(command[-1])
        inp=read(job/"request.json")["inputs"]
        assert set(inp)=={"source","ground_y_m","take"}
        source=Path(inp["source"])
        i=int(source.stem[-1])
        decision=decisions[i]
        if decision=="worker_error":
            write(job/"failure.json",{"error":"fixture"})
            return SimpleNamespace(returncode=1)
        q=dict(source_sha256=digest(source),decision=decision,take="test")
        if decision in ("repaired","unchanged"):
            path=job/"staging/repaired.fbx"
            path.write_bytes(source.read_bytes()+(b"changed" if decision=="repaired" else b""))
            q["output_sha256"]=digest(path)
        write(job/"staging/quality.json",q)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(evaluation.subprocess,"run",worker)
    folder=tmp_path/"trial"
    evaluation.run(tmp_path,package,folder,0.)
    draft=folder/"outcome-review.json"
    evaluation.score(folder,folder/"pending.json")
    p=read(folder/"pending.json")["all"]
    assert p["faults"]["slide"]["success_bounds"]==[0,1/3] and p["clean_mis_edit_bounds"]==[0,.5]
    sheet=read(draft)
    for row in sheet["items"]:
        row.update(reviewer="engineering fixture",basis="test only",verdict="mis_edit" if row["kind"]=="clean_clip" else "fixed")
    write(draft,sheet)
    evaluation.score(folder,folder/"scored.json")
    q=read(folder/"scored.json")
    assert q["all"]["manual_review_rate"]==.2
    assert q["all"]["faults"]["slide"]["success_bounds"]==[1/3,1/3]
    assert q["all"]["clean_mis_edit_bounds"]==[.5,.5]
    assert q["recording_bootstrap"]["independent_recordings"]==5
    sheet["items"][0]["start"]+=1
    write(draft,sheet)
    with pytest.raises(ValueError,match="frozen take"):
        evaluation.score(folder,folder/"invalid.json")
    write(draft,dict(sheet,items=sheet["items"][:-1]))
    with pytest.raises(ValueError,match="outcome task"):
        evaluation.score(folder,folder/"missing.json")


def test_three_arm_gain_pairs_same_recordings_and_rejects_different_budgets(tmp_path):
    write=evaluation.write
    sha=evaluation.digest
    root=tmp_path
    (root/"reviewed").mkdir()
    rows=[dict(split="blind" if i<2 else "train",sha256=str(i),recording=str(i),family="f",category="g") for i in range(240)]
    write(root/"reviewed/index.json",dict(cases=rows))
    write(root/"manifest.json",dict(cases=rows))
    for i,arm in enumerate(ARMS):
        folder=root/"models"/("supervised-"+arm);folder.mkdir(parents=True)
        weights=folder/"native-evidence-candidate.onnx";weights.write_bytes(arm.encode())
        norm=folder/"feature-normalization.npz";norm.write_bytes(b"same norm")
        pools={k:1 for k in ["local_recorded","real_soma","generated_soma"][:i+1]}
        update=dict(pools,local_recorded=4-i)
        card=dict(arm=arm,pretrained_sha256="same",injected_index_sha256=None,parameters=1,epochs=1,
                  seed=0,optimizer_updates=4,steps_per_epoch_budget=4,selected_updates_by_pool=update,updates_by_pool=update,
                  selected_epoch=1,source_manifest_sha256=sha(root/"manifest.json"),reviewed_index_sha256=sha(root/"reviewed/index.json"),
                  normalization_sha256=sha(norm),onnx_sha256=sha(weights),
                  external_sources=dict(real_soma=[dict(source_sha256="real",features_sha256="f",recording="r")] if i else []))
        write(folder/"native-evidence-candidate.json",card)
        inputs=[]
        for row in rows[:2]:
            m=np.zeros((4,4),int);m[0,0]=3;m[1,0]=2-i;m[1,1]=i
            inputs.append(dict(row,candidate=dict(confusion=m.tolist())))
        write(folder/"blind-evidence-report.json",dict(candidate_sha256=sha(weights),paired_inputs=inputs,all={}))
    compare(root,root/"gain.json")
    result=evaluation.load(root/"gain.json")["all"]
    assert result["phase_macro_f1"]["real-generated"]==1 and result["independent_recordings"]==2
    assert result["paired_differences"]["real_minus_local"]["recording_bootstrap_ci95"][0]>0
    path=folder/"native-evidence-candidate.json"
    write(path,dict(evaluation.load(path),optimizer_updates=6))
    with pytest.raises(ValueError,match="Unequal training"):
        compare(root,root/"different.json")
