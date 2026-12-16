import numpy as np
import pytest

from fbxpipe.alignment import strict_tpose
from fbxpipe.pipeline import aim_children
from product.workflow import validate_mapping
from umf.core import Joint, Skeleton
from umf.cranial import cranial_landmarks
from umf.semantic import resolve


def rig(extra):
    nodes=[("Hips",None,(0,0,0)),("Neck","Hips",(0,.5,0)),("Head","Neck",(0,.1,0)),
           ("Thigh_L","Hips",(.1,0,0)),("Thigh_R","Hips",(-.1,0,0)),*extra]
    return Skeleton([Joint(n,p,rest_t=np.array(t,dtype=float)) for n,p,t in nodes])


def test_eye_and_mouth_endpoints_never_extend_the_axial_chain():
    skel=rig([("Left_Eye","Head",(.03,.07,.09)),("Right_Eye","Head",(-.03,.07,.09)),
              ("MouthTip","Head",(0,.04,.08)),("Head_End","MouthTip",(0,.12,-.07))])
    mapping,_=resolve(skel,allow_partial=True)
    assert mapping["Left_Eye"]=="Eye_L" and mapping["Right_Eye"]=="Eye_R"
    assert "HeadEnd" not in mapping.values() and "Head" not in aim_children(skel)
    slots={s:n for n,s in mapping.items()}
    _,_,info=strict_tpose(skel,slots)
    assert info["center_nodes"][-1]=="Head"
    with pytest.raises(ValueError,match="HeadEnd"):
        validate_mapping(skel,{**mapping,"Left_Eye":"HeadEnd"})
    with pytest.raises(ValueError,match="HeadEnd"):
        validate_mapping(skel,{**mapping,"Head_End":"HeadEnd"})


def test_unique_central_nub_and_ambiguous_mirrored_ends():
    ends=[("a_End","Head",(.016,.14,.01)),("b_End","Head",(-.016,.14,.01))]
    skel=rig(ends+[("HeadNub","Head",(0,.18,0))])
    mapping,_=resolve(skel,allow_partial=True)
    assert mapping["HeadNub"]=="HeadEnd"
    slots={s:n for n,s in mapping.items()}
    _,p=skel.fk()
    rotated=p[:,[2,0,1]]+[5.,-3.,6.]
    record=cranial_landmarks(skel,slots,rotated)
    assert record["crown"]=="HeadNub"
    assert all(record["candidates"][n]["role"]=="paired_off_axis" for n,_,_ in ends)
    assert "HeadEnd" not in resolve(rig(ends),allow_partial=True)[0].values()
    unnamed=rig([("pt01","Head",(0,.16,0))])
    assert "HeadEnd" not in resolve(unnamed,allow_partial=True)[0].values()
