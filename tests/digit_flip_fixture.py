"""Exercise the full SDK-source to V2 solver with a known, reversible wrist fault."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fbxpipe.readers import read_fbx
from fbxpipe.solver import Rig, extract, matrices, quaternions
from rig_v2.fk_intent import solve_v2
from rig_v2.mapping import infer
from rig_v2.transfer import v2_target


def run(pack, workspace):
    spec=json.loads((pack/"rig.json").read_text(encoding="utf-8"))
    source_path=workspace/"new_animation_lib/running/run_stop.fbx"
    clips=read_fbx(source_path)
    try:
        clip=next(clips)
    finally:
        clips.close()
    with np.load(workspace/"retarget_anims/joint-ranker-quality-v2.npz",allow_pickle=False) as model:
        mapping,_=infer(clip.skeleton,model["all_families"],allow_partial=True)
    src=Rig(clip.skeleton,mapping,single_toe_heading=True)
    hand=src.ids["Hand_R"]
    wrist=src.skeleton.names[hand]
    branch=[i for i,n in enumerate(src.skeleton.names) if wrist in src.skeleton.chain(n)]
    turn=np.deg2rad(150)
    twist=np.array([[1,0,0],[0,np.cos(turn),-np.sin(turn)],[0,np.sin(turn),np.cos(turn)]])
    for frame in [25,26,*range(48,66)]:
        r=matrices(clip.rotations[frame])
        delta=r[hand]@twist@r[hand].T
        pivot=clip.positions[frame,hand].copy()
        clip.positions[frame,branch]=(clip.positions[frame,branch]-pivot)@delta.T+pivot
        clip.rotations[frame,branch]=quaternions(delta@r[branch])
    (_,plan),_=solve_v2(src,v2_target(spec),clip,extract(clip,src,motion_direct=True),spec=spec)
    data=plan["fk_intent"]["terminal_plane_evidence"]["Hand_R"]
    assert set(data["corrected_frames"])=={25,26},data
    return {"source":str(source_path),"side":"Hand_R","injected_degrees":150,"transient_frames":[25,26],
            "sustained_range":[48,66],"result":data}


if __name__=="__main__":
    root=Path(__file__).resolve().parents[2]
    out=Path(sys.argv[1])
    result=run(out,root)
    (out/"flip-fixture.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result)
