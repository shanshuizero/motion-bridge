import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fbx")
from fbxpipe.core import FbxFile
from rig_v2.pole_bake import bake, read_chains, world


@pytest.mark.parametrize("filename", ["four_limb_pole_controls_maya_cm.fbx", "parent-guides-live.fbx"])
def test_maya_control_export_against_independent_maya_samples(tmp_path, filename):
    folder = Path(__file__).resolve().parents[2] / "base_joint/unified_biped_v2_digits/pole_driver_sdk"
    if not folder.is_dir():
        pytest.skip("V2 Maya round-trip fixture is outside this checkout")
    quality = json.loads((folder / "quality.json").read_text())
    if filename == "parent-guides-live.fbx":
        quality = quality["explicit_parent_constraint_test"]
    source = folder / filename
    with FbxFile(source) as file:
        chains, _ = read_chains(file)
        assert {c[2].GetName(): c[3].GetName() for c in chains} == {
            "wrist_l": "ikHandle1", "wrist_r": "ikHandle2", "ankle_l": "ikHandle3", "ankle_r": "ikHandle4"}
    output = tmp_path / "solver.fbx"
    assert bake(source, output)[0]["frames"] == 25
    with FbxFile(output) as file:
        assert len(file.bones) == 131
        for frame, joints in quality["maya_reference_positions_cm"].items():
            time = file.time_at(int(frame))
            for name, expected in joints.items():
                actual = world(file.bone_by_name[name].node, time)[:3, 3]
                assert np.linalg.norm(actual - expected) < .01, (frame, name)
