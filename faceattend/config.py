"""Settings, loaded from a YAML file with env var overrides.

Everything has a default so the system runs with no config file at all.
Env vars use the FA_ prefix and the dotted path in upper case, e.g.
FA_RECOGNITION__THRESHOLD=0.5 sets recognition.threshold.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DetectionConfig:
    backend: str = "mtcnn"          # mtcnn | yunet | haar
    min_face: int = 48              # pixels, smaller faces are ignored
    min_prob: float = 0.92
    yunet_model: str = "weights/face_detection_yunet_2023mar.onnx"


@dataclass
class RecognitionConfig:
    backend: str = "facenet"        # facenet (pretrained) | arcface (own checkpoint)
    checkpoint: str = "weights/arcface_ir50.pt"
    arch: str = "ir50"
    device: str = "cpu"
    flip_tta: bool = True
    threshold: float = 0.55         # cosine similarity needed to accept a match
    margin: float = 0.05            # best match must beat the runner-up by this much


@dataclass
class TrackingConfig:
    iou_match: float = 0.3
    max_missed: int = 10            # frames a track may go unseen before it is dropped
    min_frames: int = 3             # frames needed before a track is allowed to vote
    aggregation: str = "quality"    # quality | mean | best


@dataclass
class LivenessConfig:
    enabled: bool = False
    checkpoint: str = "weights/antispoof.pt"
    threshold: float = 0.7
    motion_check: bool = True
    min_motion: float = 0.004


@dataclass
class AttendanceConfig:
    shift_start: str = "09:30"
    shift_end: str = "17:30"
    grace_minutes: int = 10
    early_leave_minutes: int = 15
    cooldown_seconds: int = 60      # ignore repeat sightings of the same person inside this window
    weekend_days: list[int] = field(default_factory=lambda: [5, 6])   # Mon=0
    holidays: list[str] = field(default_factory=list)                  # YYYY-MM-DD
    timezone: str = "Asia/Kolkata"


@dataclass
class StorageConfig:
    db_path: str = "data/attendance.db"
    gallery_path: str = "data/gallery.npz"
    snapshot_dir: str = "data/snapshots"


@dataclass
class ApiConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    api_key: str = ""               # empty means no auth (fine for local use only)


@dataclass
class Config:
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    recognition: RecognitionConfig = field(default_factory=RecognitionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    liveness: LivenessConfig = field(default_factory=LivenessConfig)
    attendance: AttendanceConfig = field(default_factory=AttendanceConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    api: ApiConfig = field(default_factory=ApiConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge(obj: Any, values: dict[str, Any]) -> None:
    names = {f.name: f for f in fields(obj)}
    for key, val in values.items():
        if key not in names:
            raise KeyError(f"unknown config key: {key}")
        cur = getattr(obj, key)
        if is_dataclass(cur) and isinstance(val, dict):
            _merge(cur, val)
        else:
            setattr(obj, key, val)


def _cast(raw: str, current: Any) -> Any:
    if isinstance(current, bool):
        return raw.lower() in ("1", "true", "yes", "on")
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, list):
        return yaml.safe_load(raw)
    return raw


def _apply_env(cfg: Config, environ: dict[str, str]) -> None:
    for key, raw in environ.items():
        if not key.startswith("FA_"):
            continue
        parts = key[3:].lower().split("__")
        if len(parts) != 2:
            continue
        section = getattr(cfg, parts[0], None)
        if section is None or not hasattr(section, parts[1]):
            continue
        setattr(section, parts[1], _cast(raw, getattr(section, parts[1])))


def load_config(path: str | os.PathLike | None = None, environ: dict[str, str] | None = None) -> Config:
    cfg = Config()
    if path is None:
        default = Path("configs/default.yaml")
        path = default if default.exists() else None
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        _merge(cfg, data)
    _apply_env(cfg, dict(os.environ) if environ is None else environ)
    return cfg
