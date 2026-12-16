"""Convert an authorized SOMA BVH reference at original proportion and tick times."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from fbxpipe.core import FbxFile, fbx, ticks_per_second
from fbxpipe.readers import read_bvh, read_fbx
from fbxpipe.solver import matrices
from fbxpipe.writer_full import add_pose_take, create_skeleton_scene, export_scene, set_time_mode
from rig_v2.transfer import file_hash


def convert_clip(clip,destination):
    ticks=np.rint(clip.time*ticks_per_second()).astype(np.int64)
    sdk=fbx()
    manager=sdk.FbxManager.Create()
    try:
        ios=sdk.FbxIOSettings.Create(manager,sdk.IOSROOT)
        manager.SetIOSettings(ios)
        scene,nodes=create_skeleton_scene(manager,clip.skeleton)
        settings=scene.GetGlobalSettings()
        settings.SetAxisSystem(sdk.FbxAxisSystem.MayaYUp)
        settings.SetSystemUnit(sdk.FbxSystemUnit.m)
        set_time_mode(scene,sdk.FbxTime.EMode.eCustom,clip.fps)
        transforms=np.broadcast_to(np.eye(4),(*clip.positions.shape[:2],4,4)).copy()
        transforms[...,:3,:3]=matrices(clip.rotations)
        transforms[...,:3,3]=clip.positions
        tracks={n:(node,transforms[:,clip.skeleton.index[n]]) for n,node in nodes.items()}
        add_pose_take(scene,clip.name,ticks,tracks)
        report=export_scene(manager,ios,scene,destination,[(clip.name,ticks,tracks)])[0]
    finally:
        manager.Destroy()
    with FbxFile(destination) as result:
        actual=np.asarray(result.sample_ticks(result.take(clip.name)))
        if len(actual)!=len(ticks) or np.max(abs(actual-ticks))>1:
            raise ValueError("SOMA original clock differs by more than one SDK tick")
    replay=next(read_fbx(destination,take=clip.name))
    if [(j.name,j.parent) for j in replay.skeleton.joints]!=[(j.name,j.parent) for j in clip.skeleton.joints]:
        raise ValueError("SOMA skeleton hierarchy mismatch")
    error=float(np.linalg.norm(clip.positions-replay.positions,axis=-1).max())
    if error>.001:
        raise ValueError(f"SOMA canonical-space FK readback differs by {error} m")
    return dict(**report,canonical_position_max_m=error,clock_tolerance_ticks=1)


def ingest(metadata,output):
    spec=json.loads(metadata.read_bytes())
    required=("source","source_sha256","pool","version","representation","rest_pose","definition","joint_order",
              "measured_joints","unit_m","up_axis","license_record","recording")
    if any(not spec.get(k) for k in required):
        raise ValueError("Missing source, joint definition, rest pose, units, recording or authorization record")
    if spec["pool"] not in ("real_soma","generated_soma") or spec["representation"] not in ("Uniform","Proportional"):
        raise ValueError("Invalid SOMA pool or proportions")
    if spec["up_axis"] not in ("Y","Z") or spec["definition"] not in ("SOMA30","SOMA77"):
        raise ValueError("Unsupported joint definition or up axis")
    if spec["pool"]=="generated_soma" and not {"generator","weights","prompt","seed"}<=spec.keys():
        raise ValueError("Generated sample requires generator, weights, seed and prompt")
    license_path=(metadata.parent/spec["license_record"]).resolve(strict=True)
    permission=json.loads(license_path.read_bytes())
    if permission.get("internal_model_training") is not True or not all(permission.get(k) for k in ("holder","terms","reviewer")):
        raise ValueError("Missing reviewed internal training authorization")
    path=(metadata.parent/spec["source"]).resolve(strict=True)
    if path.suffix.lower()!=".bvh" or file_hash(path)!=spec["source_sha256"]:
        raise ValueError("Expected an immutable BVH source")
    clip=read_bvh(path,float(spec["unit_m"]),spec["up_axis"]=="Z")
    order=spec["joint_order"]
    if len(set(order))!=int(spec["definition"][4:]) or len(order)!=len(set(order)):
        raise ValueError("Declared SOMA definition must list every native joint exactly once")
    if [n for n in clip.skeleton.names if n in set(order)]!=order:
        raise ValueError("SOMA joint definition does not match the source hierarchy traversal")
    if not set(spec["measured_joints"])<=set(order):
        raise ValueError("A generated end site cannot be recorded as an independently observed joint")
    if len(set(spec["measured_joints"]))!=len(spec["measured_joints"]) or not set(spec["measured_joints"])<=set(clip.skeleton.names):
        raise ValueError("Measured joints must exist in the source representation")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage=Path(tmp)/"sample"
        stage.mkdir()
        feedback=convert_clip(clip,stage/"reference.fbx")
        report=dict(**spec,readback=feedback,reference_sha256=file_hash(stage/"reference.fbx"),
                    reviewed_license_sha256=file_hash(license_path),original_fps=str(clip.fps),
                    original_timestamps_s=clip.time.tolist(),
                    inferred_joints=sorted(set(clip.skeleton.names)-set(spec["measured_joints"])))
        (stage/"reference.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
        stage.replace(output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    ingest(args.metadata,args.output)

