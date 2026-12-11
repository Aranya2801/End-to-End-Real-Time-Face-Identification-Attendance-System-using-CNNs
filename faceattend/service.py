"""Wires config, models, gallery and database together.

Models are loaded lazily, so the API can start (and serve reports) on a
machine with no weights downloaded yet. Enrollment and recognition load
them on first use.
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime

import cv2
import numpy as np

from .alignment import align_face
from .attendance import AttendanceEngine
from .gallery import Gallery
from .pipeline import Pipeline, save_snapshot
from .quality import face_quality
from .storage import Store

log = logging.getLogger(__name__)


class EnrollmentError(ValueError):
    pass


class System:
    def __init__(self, cfg, detector=None, embedder=None, liveness=None):
        self.cfg = cfg
        self.store = Store(cfg.storage.db_path)
        self.engine = AttendanceEngine(self.store, cfg.attendance)
        self.gallery = Gallery.load_or_new(cfg.storage.gallery_path)
        self._detector = detector
        self._embedder = embedder
        self._liveness = liveness
        self._model_lock = threading.Lock()
        # a single lock around inference: torch on CPU already uses all cores,
        # running two cameras' forward passes at once only adds contention
        self.infer_lock = threading.Lock()

    # ---- lazy model loading ----

    @property
    def detector(self):
        with self._model_lock:
            if self._detector is None:
                from .detection import build_detector
                self._detector = build_detector(self.cfg.detection, self.cfg.recognition.device)
        return self._detector

    @property
    def embedder(self):
        with self._model_lock:
            if self._embedder is None:
                from .embedder import build_embedder
                self._embedder = build_embedder(self.cfg.recognition)
        return self._embedder

    @property
    def liveness(self):
        lc = self.cfg.liveness
        if not lc.enabled or not os.path.exists(lc.checkpoint):
            return None
        with self._model_lock:
            if self._liveness is None:
                from .liveness import PassiveLiveness
                self._liveness = PassiveLiveness(lc.checkpoint, self.cfg.recognition.device)
        return self._liveness

    # ---- enrollment ----

    def face_embeddings(self, images: list[np.ndarray], min_quality: float = 0.25) -> tuple[np.ndarray, list[str]]:
        """Embed the single largest face in each image. Returns embeddings and a list
        of warnings for images that were skipped."""
        crops, warnings = [], []
        for i, img in enumerate(images):
            if img is None:
                warnings.append(f"image {i}: could not be decoded")
                continue
            dets = self.detector(img)
            if not dets:
                warnings.append(f"image {i}: no face found")
                continue
            if len(dets) > 1:
                areas = sorted((d.width * d.height for d in dets), reverse=True)
                if areas[1] > 0.5 * areas[0]:
                    warnings.append(f"image {i}: more than one face, skipped")
                    continue
            d = max(dets, key=lambda d: d.width * d.height)
            crop = align_face(img, d.landmarks, d.box, self.embedder.input_size)
            q = face_quality(crop, d.box, d.landmarks, d.score)
            if q < min_quality:
                warnings.append(f"image {i}: low quality ({q:.2f}), skipped")
                continue
            crops.append(crop)
        with self.infer_lock:
            embs = self.embedder.embed(crops)
        return embs, warnings

    def enroll(self, person_id: str, images: list[np.ndarray]) -> dict:
        if self.store.get_person(person_id) is None:
            raise EnrollmentError(f"unknown person {person_id}")
        embs, warnings = self.face_embeddings(images)
        if len(embs) == 0:
            raise EnrollmentError("no usable face in the uploaded images: " + "; ".join(warnings))
        # warn if the new photos look like somebody else who is already enrolled
        if len(self.gallery) > 0:
            ids, s = self.gallery.scores(embs.mean(0, keepdims=True) / np.linalg.norm(embs.mean(0)))
            for pid, sc in zip(ids, s[0]):
                if pid != person_id and sc >= self.cfg.recognition.threshold:
                    warnings.append(f"these photos look similar to {pid} (score {sc:.2f})")
        self.gallery.add(person_id, embs)
        self.gallery.save(self.cfg.storage.gallery_path)
        return {"person_id": person_id, "added": int(len(embs)),
                "templates": self.gallery.count(person_id), "warnings": warnings}

    def unenroll(self, person_id: str) -> int:
        n = self.gallery.remove(person_id)
        self.gallery.save(self.cfg.storage.gallery_path)
        return n

    # ---- recognition ----

    def make_pipeline(self, camera: str = "cam0") -> Pipeline:
        snaps = self.cfg.storage.snapshot_dir

        def on_event(pid, score, tid, frame, box):
            ts = self.engine.now()
            name = f"{ts:%Y%m%d_%H%M%S}_{pid}_{camera}.jpg"
            path = save_snapshot(frame, box, snaps, name)
            row = self.engine.record(pid, ts, camera, float(score), tid, path)
            if row is not None:
                log.info("attendance %s %s score=%.3f camera=%s", pid, row["status"], score, camera)

        def on_unknown(score, frame, box):
            ts = self.engine.now()
            path = save_snapshot(frame, box, snaps, f"{ts:%Y%m%d_%H%M%S}_unknown_{camera}.jpg")
            self.store.execute("INSERT INTO unknown_events (ts, camera, score, snapshot) VALUES (?, ?, ?, ?)",
                               (ts.isoformat(timespec="seconds"), camera, float(score), path))

        p = Pipeline(self.detector, self.embedder, self.gallery, self.cfg, self.liveness, on_event, camera)
        p.on_unknown = on_unknown
        return p

    def identify_image(self, img: np.ndarray) -> list[dict]:
        """Single-image identification (no tracking, no attendance side effects)."""
        out = []
        dets = self.detector(img)
        crops = [align_face(img, d.landmarks, d.box, self.embedder.input_size) for d in dets]
        with self.infer_lock:
            embs = self.embedder.embed(crops)
        rc = self.cfg.recognition
        for d, e in zip(dets, embs):
            m = self.gallery.match(e, rc.threshold, rc.margin)
            out.append({"box": [round(float(v), 1) for v in d.box], "person_id": m.person_id,
                        "candidate": m.candidate, "score": round(m.score, 4),
                        "runner_up": round(m.runner_up, 4)})
        return out


def decode_image(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")
