"""Locate the same authored reference package in a checkout and in the desktop engine."""
from functools import lru_cache
import json
from pathlib import Path

from .spec import hash_definition


FILES = {"m": "base_human_skeleton_tpose.fbx", "cm": "base_human_skeleton_tpose_maya_cm.fbx"}
ENGINE = Path(__file__).resolve().parents[1]
FOLDER = (ENGINE / "product-assets" if (ENGINE / "product-assets").is_dir()
          else ENGINE.parent / "base_joint") / "base_human_skeleton"


@lru_cache(maxsize=1)
def standard_version():
    return hash_definition(json.loads((FOLDER / "rig.json").read_text(encoding="utf-8")))
