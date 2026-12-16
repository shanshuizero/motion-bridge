"""Independent Maya FBX import and functional checks for the digit reference."""
import json
import math
from pathlib import Path
import sys
import numpy as np


def inspect(path):
    from maya import cmds,mel
    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    if path.suffix.lower() == ".ma":
        cmds.file(str(path), open=True, force=True)
    else:
        mel.eval("FBXResetImport")
        mel.eval("FBXImportConstraints -v true")
        mel.eval("FBXImportSetTake -takeIndex 1")
        cmds.file(path.resolve().as_posix(), i=True, type="FBX", namespace=":")
    return inspect_loaded()


def inspect_loaded():
    from maya import cmds
    def pos(n):
        return cmds.xform(n,q=True,ws=True,t=True)
    def plane(first,middle,end):
        a,b,c=(np.array(pos(n)) for n in (first,middle,end))
        x=(c-b)/np.linalg.norm(c-b)
        y=np.cross(b-a,x);y/=np.linalg.norm(y)
        return np.column_stack((x,y,np.cross(x,y)))
    def relative(first,middle,end):
        rotation=np.array(cmds.xform(end,q=True,ws=True,matrix=True)).reshape(4,4).T[:3,:3]
        return plane(first,middle,end).T@rotation
    result={"bones":len(cmds.ls(type="joint")),"handles":cmds.ls(type="ikHandle"),
            "pole_constraints":cmds.ls(type="poleVectorConstraint"),"moves":[]}
    for side in "lr":
        for end,kind,middle,pole in (("ankle","foot","shin","knee"),("wrist","hand","forearm","elbow")):
            joint=end+"_"+side
            goal="guide_"+kind+"_ik_"+side
            pv="guide_"+pole+"_pole_"+side
            p=pos(goal)
            first=("thigh" if kind=="foot" else "upper_arm")+"_"+side
            mid=middle+"_"+side
            neutral=relative(first,mid,joint)
            delta=[0.,4.,2.] if kind=="foot" else [(-1 if side=="l" else 1)*7.,2.,-4.]
            requested=[a+b for a,b in zip(p,delta)]
            initial=math.dist(pos(joint),p)
            cmds.xform(goal,ws=True,t=requested)
            residual=math.dist(pos(joint),requested)
            start=pos(middle+"_"+side)
            orig=pos(pv)
            cmds.xform(pv,ws=True,t=[orig[0]+7,orig[1]+5,orig[2]+3])
            pole_response=math.dist(start,pos(middle+"_"+side))
            actual=relative(first,mid,joint)
            default_error=float(np.degrees(np.arccos(np.clip((np.trace(neutral.T@actual)-1)*.5,-1,1))))
            cmds.xform(pv,ws=True,t=orig)
            cmds.xform(goal,ws=True,t=p)
            result["moves"].append(dict(end=joint,start_error_cm=initial,endpoint_error_cm=residual,
                                        pole_response_cm=pole_response,plane_relative_error_deg=default_error))
    result["fk"]=[]
    for root in (digit+"_01_"+side for side in "lr" for digit in
                 ("thumb","index","middle","ring","pinky","bigtoe","indextoe","middletoe","ringtoe","littletoe")):
        tip=root.replace("_01_","_end_");before=pos(tip)
        cmds.setAttr(root+".rotateZ",25)
        result["fk"].append(dict(joint=root,tip_travel_cm=math.dist(before,pos(tip))))
        cmds.setAttr(root+".rotateZ",0)
    return result


if __name__=="__main__":
    import maya.standalone
    maya.standalone.initialize(name="python")
    from maya import cmds
    cmds.loadPlugin("fbxmaya",quiet=True)
    path=Path(sys.argv[1])
    result=inspect(path)
    print(json.dumps(result),flush=True)
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2),encoding="utf-8")
    maya.standalone.uninitialize()
    assert result["bones"]==131 and len(result["handles"])==len(result["pole_constraints"])==4
    assert all(r["endpoint_error_cm"]<.01 and r["pole_response_cm"]>.1 for r in result["moves"])
    assert all(r["tip_travel_cm"]>.1 for r in result["fk"])
