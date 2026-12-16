from types import SimpleNamespace

import numpy as np

from fbxpipe.solver import Rig
from rig_v2.cervical import fit
from rig_v2.fk_intent import gaussian
from umf.core import Joint, Skeleton


def make_rig(scale=1.,head_pivot=.10):
    nodes=[("Hips",None,(0,.9,0)),("Spine3","Hips",(0,.35,0)),("Neck","Spine3",(0,.14,0)),
           ("Head","Neck",(0,head_pivot,0))]
    for side,sign in (("L",1),("R",-1)):
        nodes.extend([(f"Eye_{side}","Head",(.03*sign,.17-head_pivot,.06)),
                      (f"Clavicle_{side}","Spine3",(.04*sign,.11,0)),
                      (f"UpperArm_{side}",f"Clavicle_{side}",(.14*sign,.015,0))])
    return Rig(Skeleton([Joint(n,p,rest_t=scale*np.array(offset)) for n,p,offset in nodes]),{n:n for n,_,_ in nodes})


def test_angles_transfer_with_different_scales_and_neck_pivots():
    target=make_rig()
    world=np.tile(target.bind,(8,1,1,1))
    t=target.ids["Neck"]
    local,offsets=target.localize(world[...,:3,:3],world[...,:3,3])
    a=np.radians(55)
    local[:,t]=[[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]]
    old=target.fk(local,offsets)
    outputs=[]
    for rig in (make_rig(),make_rig(4.,.015)):
        valid=np.ones(old.shape[:2],bool)
        valid[3,rig.ids["Eye_R"]]=False
        clip=SimpleNamespace(positions=np.tile(rig.rest,(8,1,1)),time=np.arange(8)/30.,valid_mask=valid)
        common={s:(i,target.ids[s]) for s,i in rig.ids.items()}
        out,report,_=fit(rig,target,clip,old,common,np.ones_like(valid),np.zeros(8,bool),[],gaussian,False)
        assert report["valid_frames"]==7 and report["solved_ray_p95_deg"]<.01
        np.testing.assert_array_equal(old[3],out[3])
        np.testing.assert_allclose(target.localize(out[...,:3,:3],out[...,:3,3])[1],offsets,atol=1e-10)
        outputs.append(out)
    np.testing.assert_allclose(*outputs,atol=1e-9)
