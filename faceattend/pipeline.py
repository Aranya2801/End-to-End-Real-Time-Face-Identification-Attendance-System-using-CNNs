"""Per-frame pipeline: detect -> align -> (liveness) -> embed -> track -> decide.

One Pipeline object per camera, since the tracker state belongs to a
single video stream. The detector, embedder and gallery can be shared
between cameras.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .alignment import align_face
from .gallery import Gallery
from .liveness import nonrigid_motion
from .quality import face_quality
from .tracker import IoUTracker


@dataclass
class FaceResult:
    track_id: int
    box: np.ndarray
    person_id: str | None
    score: float
    quality: float
    live: float | None = None
    state: str = "pending"          # pending | known | unknown | spoof
    new_event: bool = False         # True on the frame the identity was first confirmed


@dataclass
class FrameStats:
    detect_ms: float = 0.0
    embed_ms: float = 0.0
    total_ms: float = 0.0
    faces: int = 0
    timings: list[float] = field(default_factory=list)


class Pipeline:
    def __init__(self, detector, embedder, gallery: Gallery, cfg, liveness_model=None,
                 on_event=None, camera: str = "cam0"):
        self.detector = detector
        self.embedder = embedder
        self.gallery = gallery
        self.cfg = cfg
        self.live_model = liveness_model
        self.on_event = on_event            # callback(person_id, score, track_id, frame, box)
        self.on_unknown = None              # callback(score, frame, box), optional
        self.camera = camera
        tc = cfg.tracking
        self.tracker = IoUTracker(tc.iou_match, tc.max_missed)
        self.stats = FrameStats()

    def _liveness_ok(self, tr) -> tuple[bool, float | None]:
        lc = self.cfg.liveness
        if not lc.enabled:
            return True, None
        live = float(np.mean(tr.live_scores)) if tr.live_scores else None
        if live is not None and live < lc.threshold:
            return False, live
        if lc.motion_check and len(tr.landmarks) >= 3:
            if nonrigid_motion(tr.landmarks) < lc.min_motion:
                return False, live
        return True, live

    def process(self, frame: np.ndarray) -> list[FaceResult]:
        t0 = time.perf_counter()
        dets = self.detector(frame)
        t1 = time.perf_counter()

        size = self.embedder.input_size
        crops = [align_face(frame, d.landmarks, d.box, size) for d in dets]
        embs = self.embedder.embed(crops) if crops else np.zeros((0, 1), np.float32)
        t2 = time.perf_counter()

        ids = self.tracker.update([d.box for d in dets])
        rc, tc = self.cfg.recognition, self.cfg.tracking
        results: list[FaceResult] = []

        for det, crop, emb, tid in zip(dets, crops, embs, ids):
            tr = self.tracker.tracks[tid]
            q = face_quality(crop, det.box, det.landmarks, det.score)
            live = None
            if self.live_model is not None and self.cfg.liveness.enabled:
                live = self.live_model(frame, det.box)
            tr.add(det.box, emb, q, det.landmarks, live)

            res = FaceResult(tid, det.box, tr.person_id, tr.score, q, live)
            if tr.person_id is not None:
                res.state = "known"
            elif tr.age >= tc.min_frames:
                ok, live_mean = self._liveness_ok(tr)
                res.live = live_mean
                if not ok:
                    res.state = "spoof"
                else:
                    m = self.gallery.match(tr.pooled(tc.aggregation), rc.threshold, rc.margin)
                    res.score = m.score
                    if m.person_id is not None:
                        tr.person_id, tr.score = m.person_id, m.score
                        res.person_id, res.state = m.person_id, "known"
                        if not tr.reported:
                            tr.reported = True
                            res.new_event = True
                            if self.on_event:
                                self.on_event(m.person_id, m.score, tid, frame, det.box)
                    else:
                        res.state = "unknown"
                        # report each unknown track once, after it has been seen for a while
                        if not tr.reported and tr.age >= 3 * tc.min_frames and self.on_unknown:
                            tr.reported = True
                            self.on_unknown(m.score, frame, det.box)
            results.append(res)

        t3 = time.perf_counter()
        self.stats.detect_ms = (t1 - t0) * 1000
        self.stats.embed_ms = (t2 - t1) * 1000
        self.stats.total_ms = (t3 - t0) * 1000
        self.stats.faces = len(dets)
        self.stats.timings = (self.stats.timings + [self.stats.total_ms])[-100:]
        return results


COLORS = {"known": (80, 200, 60), "unknown": (40, 40, 230), "pending": (0, 200, 230), "spoof": (200, 0, 200)}


def draw(frame: np.ndarray, results: list[FaceResult], names: dict[str, str], stats: FrameStats | None = None):
    for r in results:
        x1, y1, x2, y2 = r.box.astype(int)
        col = COLORS[r.state]
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        if r.state == "known":
            label = f"{names.get(r.person_id, r.person_id)} {r.score:.2f}"
        else:
            label = r.state if r.state != "unknown" else f"unknown {r.score:.2f}"
        cv2.rectangle(frame, (x1, y1 - 20), (x1 + 8 * len(label) + 6, y1), col, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if stats and stats.timings:
        fps = 1000.0 / max(np.mean(stats.timings), 1e-3)
        cv2.putText(frame, f"{fps:.1f} fps  det {stats.detect_ms:.0f}ms  emb {stats.embed_ms:.0f}ms",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def save_snapshot(frame: np.ndarray, box: np.ndarray, folder: str, name: str) -> str:
    os.makedirs(folder, exist_ok=True)
    x1, y1, x2, y2 = box.astype(int)
    h, w = frame.shape[:2]
    pad = int(0.25 * (x2 - x1))
    crop = frame[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    path = os.path.join(folder, name)
    cv2.imwrite(path, crop)
    return path
