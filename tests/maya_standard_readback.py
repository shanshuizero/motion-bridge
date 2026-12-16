"""Run with mayapy on the generated target FBXs, using Maya's default FBX take selection."""
import json
from math import dist
from pathlib import Path
import sys
import traceback


def check(folder,cmds,mel):
    expected=json.loads((folder/"quality.json").read_text(encoding="utf-8"))
    cmds.file(new=True,force=True)
    cmds.currentUnit(linear="cm")
    mel.eval("FBXResetImport")
    mel.eval('FBXImport -f "'+(folder/"target.fbx").as_posix()+'"')
    frames=expected["sdk_reference_frames"]
    errors=[]
    meshes=[m for m in cmds.ls(type="mesh",long=True) if not cmds.getAttr(m+".intermediateObject")]
    samples={m:[] for m in meshes}
    for frame in frames:
        cmds.currentTime(str(frame["seconds"])+"sec",edit=True)
        for row in frame["joints"].values():
            names=cmds.ls(row["node"],type="joint",long=True) or [
                n for n in cmds.ls(type="joint",long=True) if n.split("|")[-1].split(":")[-1]==row["node"].split(":")[-1]]
            if len(names)!=1:
                raise ValueError("Cannot uniquely resolve "+row["node"])
            xyz=cmds.xform(names[0],query=True,worldSpace=True,translation=True)
            errors.append(dist([x*.01 for x in xyz],row["meters"]))
        for m in meshes:
            vertex=cmds.polyEvaluate(m,vertex=True)//2
            samples[m].append(cmds.pointPosition(f"{m}.vtx[{vertex}]",world=True))
    movement=max((dist(a[0],p)*.01 for a in samples.values() for p in a),default=0)
    return {"entrypoint":"FBXResetImport; FBXImport -f (no take index)","max_position_error_m":max(errors),"samples":len(errors),"skin_clusters":len(cmds.ls(type="skinCluster")),
            "meshes":len(meshes),"representative_vertex_travel_m":movement,"default_take_verified":max(errors)<=.001 and movement>.001}


if __name__=="__main__":
    import maya.standalone
    maya.standalone.initialize(name="python")
    from maya import cmds,mel
    cmds.loadPlugin("fbxmaya",quiet=True)
    folder=Path(sys.argv[1]).resolve()
    rows={}
    for case in sorted(folder.glob("mixamo_*")):
        try:
            rows[case.name]=check(case,cmds,mel)
        except Exception:
            rows[case.name]={"error":traceback.format_exc()}
    (folder/"maya-default-import.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print(json.dumps(rows,indent=2),flush=True)
    maya.standalone.uninitialize()
    sys.exit(int(not rows or not all(r.get("default_take_verified") for r in rows.values())))
