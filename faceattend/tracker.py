"""IoU tracker with track-level identity decisions.

Single-frame identification is noisy: one blurred or half-turned frame can
push a genuine match under the threshold, or, worse, a stranger over it.
Instead of deciding per frame we keep a track per face and pool the
embeddings seen so far. The pooled embedding is compared to the gallery
once the track has at least `min_frames` observations.

Pooling options (compared in faceattend.evaluation.video_ablation):

  best     embedding of the single highest-quality frame
  mean     plain average of all embeddings
  quality  average weighted by the per-frame quality score (default)

Association is greedy IoU, which is fine for an entrance camera where
people walk through one or two at a time. For crowded scenes a proper
tracker (ByteTrack, OC-SORT) would be the next step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def pool_embeddings(embs: np.ndarray, quals: np.ndarray, mode: str) -> np.ndarray:
    embs = np.atleast_2d(embs)
    if mode == "best":
        e = embs[int(np.argmax(quals))]
    elif mode == "mean":
        e = embs.mean(axis=0)
    elif mode == "quality":
        w = np.asarray(quals, np.float32)
        w = w / w.sum() if w.sum() > 0 else np.full(len(embs), 1.0 / len(embs))
        e = (embs * w[:, None]).sum(axis=0)
    else:
        raise ValueError(f"unknown pooling mode {mode}")
    return e / max(np.linalg.norm(e), 1e-8)


@dataclass
class Track:
    track_id: int
    box: np.ndarray
    embeddings: list[np.ndarray] = field(default_factory=list)
    qualities: list[float] = field(default_factory=list)
    landmarks: list[np.ndarray] = field(default_factory=list)
    live_scores: list[float] = field(default_factory=list)
    missed: int = 0
    age: int = 0
    person_id: str | None = None     # set once the track is identified
    score: float = 0.0
    reported: bool = False           # attendance event already emitted for this track

    def add(self, box, emb, quality, landmarks=None, live=None, keep: int = 30):
        self.box = box
        self.embeddings.append(emb)
        self.qualities.append(quality)
        if landmarks is not None:
            self.landmarks.append(landmarks)
        if live is not None:
            self.live_scores.append(live)
        # keep a sliding window so a long track does not grow forever
        for lst in (self.embeddings, self.qualities, self.landmarks, self.live_scores):
            del lst[:-keep]
        self.missed = 0
        self.age += 1

    def pooled(self, mode: str) -> np.ndarray:
        return pool_embeddings(np.stack(self.embeddings), np.array(self.qualities), mode)


class IoUTracker:
    def __init__(self, iou_match: float = 0.3, max_missed: int = 10):
        self.iou_match = iou_match
        self.max_missed = max_missed
        self.tracks: dict[int, Track] = {}
        self._next = 1

    def update(self, boxes: list[np.ndarray]) -> list[int]:
        """Associate this frame's boxes with tracks. Returns a track id per box
        (new tracks are created for unmatched boxes)."""
        ids: list[int | None] = [None] * len(boxes)
        pairs = []
        for tid, tr in self.tracks.items():
            for j, b in enumerate(boxes):
                v = iou(tr.box, b)
                if v >= self.iou_match:
                    pairs.append((v, tid, j))
        pairs.sort(reverse=True)
        used_t, used_b = set(), set()
        for _, tid, j in pairs:
            if tid in used_t or j in used_b:
                continue
            ids[j] = tid
            used_t.add(tid)
            used_b.add(j)
        for j, b in enumerate(boxes):
            if ids[j] is None:
                tid = self._next
                self._next += 1
                self.tracks[tid] = Track(tid, np.asarray(b, np.float32))
                ids[j] = tid
        for tid in list(self.tracks):
            if tid not in used_t and tid not in ids:
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > self.max_missed:
                    del self.tracks[tid]
        return [int(i) for i in ids]
