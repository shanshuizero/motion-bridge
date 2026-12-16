"""Run original and independently anonymized FBX files through product mapping and retarget."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import csv
import json

import numpy as np
from fbxpipe.core import FbxFile
from fbxpipe.writer_full import export_scene
from product import workflow as w
from research.knees_mapping_check import LIBRARY, native_roles
from rig_v2.mapping import infer
from rig_v2.standard_asset import standard_version
from umf.core import Skeleton


DEST=w.WORKSPACE/"umf-data/knees-relative-mapping"


def one(source):
    folder=DEST/source.stem
    folder.mkdir(parents=True,exist_ok=True)
    original_sha=w.file_hash(source)
    rng=np.random.default_rng(int(original_sha[:16],16))
    truth=native_roles()
    anon=folder/"anonymous-source.fbx"
    with FbxFile(source) as f:
        names=f.canonical_rest_skeleton().names
        rename={n:"J"+str(uuid) for n,uuid in zip(names,rng.permutation(np.arange(1001,1001+len(names))))}
        for bone in f.bones:
            bone.node.SetName(rename[bone.name])
        export_scene(f.manager,f.ios,f.scene,anon)
    result=dict(source=str(source),sha256=original_sha,rename=rename)
    for version,path,expected in (("original",source,truth),("anonymous",anon,{rename[n]:s for n,s in truth.items()})):
        out=folder/version
        out.mkdir(exist_ok=True)
        inp=dict(source=str(path),take="Take 001",standard_version=standard_version())
        inspection=w.inspect(inp,out,lambda *_:None)
        pr=inspection["profile"]
        trace=inspection["diagnostics"]
        if pr["mapping"]!=expected or trace.get("mapping_method")!="calibrated_relative_geometry":
            raise ValueError(f"Invalid mapping {path}: {pr['mapping']}")
        with FbxFile(path,motion_only=True) as f, np.load(w.MODELS/"joint-ranker-quality-v2.npz") as weights:
            sk=f.canonical_rest_skeleton()
            previous,_=infer(sk,weights["all_families"],allow_partial=True,use_relations=False)
            shuffled=Skeleton([replace(sk.joints[i],source_name=None) for i in rng.permutation(len(sk.joints))])
            remap,_=infer(shuffled,weights["all_families"],allow_partial=True)
            assert remap==expected
        pr.update(confirmed=True,confirmation_origin="batch_reference_crosscheck")
        w.solve(dict(**inp,profile=pr),out,lambda *_:None,export_units=("m",),export_review_candidate=True)
        with FbxFile(path,motion_only=True) as src,FbxFile(out/"motion.m.fbx",motion_only=True) as dst:
            ticks=src.sample_ticks(src.take(inp["take"]))
            assert ticks==dst.sample_ticks(dst.take(inp["take"])) and src.fps_fraction==dst.fps_fraction
        result[version]=dict(mapping=pr["mapping"],trace=trace["relative_evidence"],method=trace["mapping_method"],
            margin=trace["min_branch_margin"],previous_slots=len(previous),frames=len(ticks),fbx=str(out/"motion.m.fbx"))
    # Compare the source FK tracks and both target solutions, on identical native sample times.
    def compare(kind):
        filename="native.npz" if kind=="source" else "v2.npz"
        with np.load(folder/"original/take.umf"/filename) as a,np.load(folder/"anonymous/take.umf"/filename) as b:
            assert np.array_equal(a["time"],b["time"])
            names=b["names"].tolist()
            ids=[names.index(rename[n] if kind=="source" else n) for n in a["names"].tolist()]
            if kind=="source":
                pos=np.linalg.norm(a["positions_m"]-b["positions_m"][:,ids],axis=-1)
                dot=np.abs((a["rotation_xyzw"]*b["rotation_xyzw"][:,ids]).sum(axis=-1))
                rot=2*np.degrees(np.arccos(dot.clip(0,1)))
            else:
                u,v=a["world_m"],b["world_m"][:,ids]
                pos=np.linalg.norm(u[...,:3,3]-v[...,:3,3],axis=-1)
                trace=(u[...,:3,:3]*v[...,:3,:3]).sum(axis=(-1,-2))
                rot=np.degrees(np.arccos(((trace-1)/2).clip(-1,1)))
            return dict(max_m=float(pos.max()),max_deg=float(rot.max()))
    result["source_delta"]=compare("source")
    result["target_delta"]=compare("target")
    assert result["source_delta"]["max_m"]<.00001 and result["source_delta"]["max_deg"]<.01
    w.write_json(folder/"result.json",result)
    return result


def read_export(row):
    from contextlib import ExitStack
    with ExitStack() as stack:
        a,b=[stack.enter_context(FbxFile(row[key]["fbx"],motion_only=True)) for key in ("original","anonymous")]
        assert {(j.name,j.parent) for j in a.bones}=={(j.name,j.parent) for j in b.bones}
        assert a.stack_names()==b.stack_names() and a.fps_fraction==b.fps_fraction
        take="Take 001"
        ticks=a.sample_ticks(a.take(take))
        assert ticks==b.sample_ticks(b.take(take))
        tracks=[f.sample_world(list(range(len(ticks))),f.take(take))[0] for f in (a,b)]
        max_m=max_deg=0.
        for name,u in tracks[0].items():
            v=tracks[1][name]
            delta=u["p"]*a.meters_per_unit-v["p"]*b.meters_per_unit
            q,r=u["q"],v["q"]
            # Orient both unit quaternions to the same hemisphere before measuring their chord.
            q=q/np.linalg.norm(q,axis=1,keepdims=True)
            r=r/np.linalg.norm(r,axis=1,keepdims=True)
            r=np.where(np.sum(q*r,axis=1,keepdims=True)<0,-r,r)
            angle=4*np.degrees(np.arcsin(np.clip(np.linalg.norm(q-r,axis=1)/2,0,1)))
            assert np.isfinite(delta).all() and np.isfinite(angle).all()
            max_m=max(max_m,float(np.linalg.norm(delta,axis=1).max()))
            max_deg=max(max_deg,float(angle.max()))
        assert max_m<.001 and max_deg<1
        return dict(source=row["source"],bones=len(a.bones),frames=len(ticks),max_m=max_m,max_deg=max_deg)


def regression(source):
    from rig_v2.mapping import profile_match
    with FbxFile(source,motion_only=True) as f,np.load(w.MODELS/"joint-ranker-quality-v2.npz") as weights:
        sk=f.canonical_rest_skeleton()
        known=profile_match(sk,weights)
        maps=[]
        issues=[]
        for enabled in (False,True):
            mapped=known if known is not None else infer(sk,weights["all_families"],allow_partial=True,use_relations=enabled)[0]
            maps.append(mapped)
            try:
                w.validate_mapping(sk,mapped)
                issues.append(None)
            except ValueError as exc:
                issues.append(str(exc))
        old,new=maps
        return dict(source=str(source),before=len(old),after=len(new),validation=issues,
                    changes={n:[old.get(n),new.get(n)] for n in sorted(old.keys()|new.keys()) if old.get(n)!=new.get(n)})


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true",help="Read back exported files and compare mappings on the 240-source cohort")
    args=parser.parse_args()
    if args.verify:
        rows=json.loads((DEST/"results.json").read_bytes())
        manifest=json.loads((DEST.parent/"native-repair-training-v2/manifest.json").read_bytes())
        with ProcessPoolExecutor(8) as pool:
            checks=list(pool.map(read_export,rows))
            w.write_json(DEST/"readback.json",checks)
            cohort=list(pool.map(regression,[Path(manifest["library"])/r["source"] for r in manifest["cases"]]))
            w.write_json(DEST/"mapping-regression-240.json",cohort)
        return
    sources=sorted(LIBRARY.glob("*.fbx"))
    with ProcessPoolExecutor(14) as pool:
        rows=list(pool.map(one,sources))
    w.write_json(DEST/"results.json",rows)
    with (DEST/"checks.csv").open("w",newline="",encoding="utf-8-sig") as fh:
        out=csv.writer(fh)
        out.writerow(["库源 FBX","帧","旧版匿名槽位","新版原名槽位","新版匿名槽位","源 FK 差 mm","目标姿势差 mm",
                      "目标旋转差 °","原名重定向 FBX","匿名重定向 FBX"])
        for r in rows:
            a,b=r["original"],r["anonymous"]
            out.writerow([r["source"],a["frames"],b["previous_slots"],len(a["mapping"]),len(b["mapping"]),
                1000*r["source_delta"]["max_m"],1000*r["target_delta"]["max_m"],r["target_delta"]["max_deg"],a["fbx"],b["fbx"]])


if __name__=="__main__":
    main()
