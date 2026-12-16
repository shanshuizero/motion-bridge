"""FBX branch selection keeps helper roots out of the default character preview."""
from dataclasses import replace

from product.workflow import select_fbx_branch
from umf.core import Joint, Skeleton, load_cst_template


def test_named_humanoid_with_helper_branch_opens_by_default():
    body = load_cst_template("core")
    helper = [Joint("geometry",None),Joint("mesh_marker","geometry")]
    skeleton = Skeleton([*helper,*body.joints])
    chosen,root,info = select_fbx_branch(skeleton,None)
    assert info["root_selection"] == "unique_humanoid_branch"
    assert root != "geometry" and chosen.names == body.names
    assert select_fbx_branch(skeleton,"geometry")[0].names == ["geometry","mesh_marker"]


def test_two_character_branches_require_a_choice():
    body = load_cst_template("core")
    second = [replace(j,name="actor2:"+j.name,parent="actor2:"+j.parent if j.parent else None) for j in body.joints]
    branch,root,info = select_fbx_branch(Skeleton([*body.joints,*second]),None)
    assert root is None and branch is None and info["root_selection"] == "requires_choice"
    assert [c["joints"] for c in info["root_candidates"]] == [len(body.joints)]*2
