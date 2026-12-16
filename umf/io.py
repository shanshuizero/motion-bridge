"""umf.io — UMF 文档构建、保存/加载、校验（manifest.json + data.npz）。"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .contacts import detect, summarize
from .core import IDENTITY_Q, Skeleton, measure_morphology, q_norm
from .style import analyze

UMF_VERSION = "1.3.0"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class UMFDocument:
    manifest: dict
    local_rotation: np.ndarray
    root_translation: np.ndarray
    root_rotation: np.ndarray
    style_per_frame: Dict[str, np.ndarray] = field(default_factory=dict)
    timestamps: Optional[np.ndarray] = None
    local_translation: Optional[np.ndarray] = None
    valid_mask: Optional[np.ndarray] = None

    # -- 骨架 -------------------------------------------------------------
    def skeleton(self) -> Skeleton:
        return Skeleton.from_dict(self.manifest["skeleton"])

    # -- 保存 / 加载 ------------------------------------------------------
    def save(self, out_dir: Path) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        arrays = {
            "local_rotation": self.local_rotation.astype(np.float32),
            "root_translation": self.root_translation.astype(np.float32),
            "root_rotation": self.root_rotation.astype(np.float32),
        }
        for k, v in self.style_per_frame.items():
            arrays[f"style_{k}"] = np.asarray(v, dtype=np.float32)
        for key, dtype in (("timestamps", np.float64), ("local_translation", np.float32),
                           ("valid_mask", np.uint8)):
            value = getattr(self, key)
            if value is not None:
                arrays[key] = np.asarray(value, dtype=dtype)
        np.savez_compressed(out_dir / "data.npz", **arrays)
        (out_dir / "manifest.json").write_text(
            json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, umf_dir: Path) -> "UMFDocument":
        umf_dir = Path(umf_dir)
        manifest = json.loads((umf_dir / "manifest.json").read_text(encoding="utf-8"))
        with np.load(umf_dir / "data.npz", allow_pickle=False) as data:
            style = {k[len("style_"):]: data[k] for k in data.files if k.startswith("style_")}
            return cls(manifest=manifest,
                       local_rotation=data["local_rotation"].astype(np.float64),
                       root_translation=data["root_translation"].astype(np.float64),
                       root_rotation=data["root_rotation"].astype(np.float64),
                       style_per_frame=style, timestamps=data.get("timestamps"),
                       local_translation=data.get("local_translation"), valid_mask=data.get("valid_mask"))

    # -- 校验 -------------------------------------------------------------
    def validate(self) -> List[str]:
        errors: List[str] = []
        m = self.manifest
        T = m["timebase"]["frame_count"]
        J = len(m["skeleton"]["joints"])
        if self.local_rotation.shape != (T, J, 4):
            errors.append(f"local_rotation 形状 {self.local_rotation.shape} != {(T, J, 4)}")
        if self.root_translation.shape != (T, 3):
            errors.append(f"root_translation 形状 {self.root_translation.shape} != {(T, 3)}")
        if self.root_rotation.shape != (T, 4):
            errors.append(f"root_rotation 形状 {self.root_rotation.shape} != {(T, 4)}")
        for key in ("local_rotation", "root_rotation"):
            value = getattr(self, key)
            if value.shape[-1:] == (4,):
                norms = np.linalg.norm(value, axis=-1)
                if not np.isfinite(norms).all() or np.any(np.abs(norms - 1.0) > 1e-3):
                    errors.append(f"{key} contains invalid unit quaternions")
        if not np.all(np.isfinite(self.root_translation)):
            errors.append("root_translation 含 NaN/Inf")
        if self.timestamps is not None and (self.timestamps.shape != (T,) or
                not np.isfinite(self.timestamps).all() or np.any(np.diff(self.timestamps) <= 0)):
            errors.append("timestamps must be finite and strictly increasing")
        if self.local_translation is not None and (self.local_translation.shape != (T, J, 3) or
                not np.isfinite(self.local_translation).all()):
            errors.append("invalid local_translation")
        if self.valid_mask is not None and (self.valid_mask.shape != (T, J) or
                not np.isin(self.valid_mask, [0, 1]).all()):
            errors.append("invalid valid_mask")
        names = [j["name"] for j in m["skeleton"]["joints"]]
        if len(set(names)) != len(names):
            errors.append("duplicate skeleton joint names")
        for j in m["skeleton"]["joints"]:
            if j.get("parent") and j["parent"] not in names:
                errors.append(f"关节 {j['name']} 的父级 {j['parent']} 不存在")
            elif j.get("parent") and names.index(j["name"]) <= names.index(j["parent"]):
                errors.append(f"关节 {j['name']} 出现在父级之前")
        return errors

    def info(self) -> dict:
        m = self.manifest
        return {
            "umf_version": m["umf_version"],
            "id": m["id"],
            "frames": m["timebase"]["frame_count"],
            "fps": m["timebase"]["fps"],
            "duration_s": m["timebase"].get("duration_sec", round(m["timebase"]["frame_count"] / m["timebase"]["fps"], 3)),
            "joints": len(m["skeleton"]["joints"]),
            "contact_windows": len(m.get("contacts", {}).get("windows", [])),
            "style": m.get("style", {}).get("params", {}),
            "sps": m.get("style", {}).get("sps", {}),
            "morphology": {k: m.get("morphology", {}).get(k) for k in
                           ("height_m", "gender", "body_type", "has_fingers", "has_toes")},
            "profile": m.get("provenance", {}).get("profile_id"),
        }


def build_umf(profile, motion: dict, fps: float,
              source_meta: Optional[dict] = None) -> UMFDocument:
    """profile + 逐帧局部旋转/根变换 -> UMF 文档（含接触、风格、体形、溯源）。"""
    skel = profile.cst_skeleton
    if skel is None:
        raise ValueError("profile 缺少 cst_skeleton")
    lr = np.asarray(motion["local_rotation"], dtype=np.float64)
    rt = np.asarray(motion["root_translation"], dtype=np.float64)
    rr = np.asarray(motion["root_rotation"], dtype=np.float64)
    T, J = lr.shape[0], len(skel.joints)
    lr = np.array([[q_norm(q) for q in frame] for frame in lr])
    height = float(profile.morphology.get("height_m") or 1.7)

    timestamps = motion.get("timestamps")
    shift = motion.get("local_translation")
    mask = motion.get("valid_mask")
    _, pos = skel.fk_sequence(lr, rt, rr, shift)
    contacts = detect(skel, pos, fps, height=height, valid_mask=mask, timestamps=timestamps)
    style = analyze(skel, lr, rt, rr, fps, contacts, profile.morphology,
                    timestamps=timestamps, local_translation=shift)

    manifest = {
        "umf_version": UMF_VERSION if timestamps is not None else "1.1.0",
        "id": str(uuid.uuid4()),
        "created_utc": _now(),
        "labels": {"source": (source_meta or {}).get("format", "unknown")},
        "timebase": {"fps": fps, "frame_count": int(T), "start_frame": 0,
                     "duration_sec": round(T / fps, 4)},
        "world": {"up_axis": "Y", "forward_axis": "Z", "handedness": "right",
                  "unit": "m", "unit_scale_to_m": 1.0},
        "skeleton": {"template_id": skel.template_id,
                     "joints": [j.to_dict() for j in skel.joints]},
        "motion": {
            "storage": "npz",
            "channels": {
                "root_translation": {"shape": [T, 3], "dtype": "f32"},
                "root_rotation": {"shape": [T, 4], "dtype": "f32", "encoding": "xyzw"},
                "local_rotation": {"shape": [T, J, 4], "dtype": "f32", "encoding": "xyzw"},
            },
            "root_motion_mode": "world",
            "rotation_encoding": "quat_xyzw",
        },
        "contacts": summarize(contacts),
        "style": {
            "schema": "SPS-12@partial",
            "params": style["params"],
            "sps": style["sps"],
            "per_frame_keys": list(style["per_frame"].keys()),
            "source": "computed",
            "note": "SPS 为临时归一化（未用 100STYLE 校准），仅用于演示与筛选",
        },
        "morphology": profile.morphology,
        "provenance": {
            "source_format": (source_meta or {}).get("format", "unknown"),
            "source_file": (source_meta or {}).get("file"),
            "profile_id": profile.profile_id,
            "profile_fingerprint": profile.fingerprint,
            "pipeline_version": "umf-py 1.0.0",
        },
        "qc": {
            "frames": int(T), "fps": fps,
            "contact_ratio": round(float(np.mean([np.asarray(v).sum() / T
                                                  for v in contacts.get("binary", {}).values()]))
                                    if contacts.get("binary") else 0.0, 4),
            "ok": True,
        },
    }
    if timestamps is not None:
        time = manifest["timebase"]
        time["duration_sec"] = float(timestamps[-1] - timestamps[0])
        time["timestamps"] = np.asarray(timestamps).tolist()
        if source_meta and "fps_rational" in source_meta:
            time["fps_rational"] = source_meta["fps_rational"]
        channels = manifest["motion"]["channels"]
        if shift is not None:
            channels["local_translation"] = {"shape": [T, J, 3], "dtype": "f32"}
        if mask is not None:
            channels["valid_mask"] = {"shape": [T, J], "dtype": "u8"}
    return UMFDocument(manifest=manifest, local_rotation=lr,
                       root_translation=rt, root_rotation=rr,
                       style_per_frame=style["per_frame"], timestamps=timestamps,
                       local_translation=shift, valid_mask=mask)
