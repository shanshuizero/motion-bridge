from umf.core import Joint, Skeleton
from umf.mapping import auto_map, skel_segment_roles


def test_segment_side_and_parent_chain():
    joints=[Joint("actor:skel_hips",None)]
    for side in "lr":
        parent=joints[0].name
        for label in ("leg_u"+side,"leg_l"+side,"foot_"+side,"foot_"+side+"_effector"):
            name="actor:skel_"+label
            joints.append(Joint(name,parent))
            parent=name
    sk=Skeleton(joints)
    mapping,_=auto_map(sk)
    assert mapping["actor:skel_leg_lr"]=="Calf_R"
    assert mapping["actor:skel_leg_ul"]=="Thigh_L"
    assert "actor:skel_foot_l_effector" not in mapping
    sk.by_name["actor:skel_foot_r"].parent="actor:skel_leg_ll"
    assert "actor:skel_leg_lr" not in skel_segment_roles(sk)
    assert "actor:skel_leg_ll" in skel_segment_roles(sk)
    duplicate=Skeleton([*joints,Joint("other:skel_leg_ul",joints[0].name)])
    assert "actor:skel_leg_ul" not in skel_segment_roles(duplicate)
