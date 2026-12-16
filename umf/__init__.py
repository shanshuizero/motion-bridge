"""umf — Motion Bridge 统一动作格式（UMF 1.1）与角色 Profile 的纯 Python 实现。

快速开始：
    python -m umf cst
    python -m umf demo
    python -m umf profile build --bvh samples/demo_walk.bvh --name demo_bvh
"""
from .core import (CST_TEMPLATE_PATH, IDENTITY_Q, Joint, Skeleton, derive_tpose,
                   load_cst_template, measure_morphology, q_axis_angle, q_conj,
                   q_from_euler_channels, q_from_matrix, q_from_to, q_mul, q_norm,
                   q_slerp, q_to_matrix)
from .profile import CharacterProfile, ProfileStore, build_cst_instance, build_profile
from .mapping import auto_map, transfer_rotations
from .io import UMFDocument, UMF_VERSION, build_umf
from .contacts import detect as detect_contacts
from .style import analyze as analyze_style
from .bvh import bvh_to_source, parse_bvh, write_bvh

__all__ = [
    "CST_TEMPLATE_PATH", "IDENTITY_Q", "Joint", "Skeleton", "derive_tpose",
    "load_cst_template", "measure_morphology", "q_axis_angle", "q_conj",
    "q_from_euler_channels", "q_from_matrix", "q_from_to", "q_mul", "q_norm",
    "q_slerp", "q_to_matrix",
    "CharacterProfile", "ProfileStore", "build_cst_instance", "build_profile",
    "auto_map", "transfer_rotations", "UMFDocument", "UMF_VERSION", "build_umf",
    "detect_contacts", "analyze_style", "bvh_to_source", "parse_bvh", "write_bvh",
]
