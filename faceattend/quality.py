"""Cheap per-frame face quality score.

Used to weight embeddings when they are pooled over a track. It is a
hand-made score, not a learned one (SER-FIQ / MagFace style quality would
be better, see docs/method.md). Each part is mapped to [0, 1]:

  sharpness  variance of the Laplacian on the aligned crop
  size       short side of the detection box
  pose       how symmetric the eyes are around the nose (frontal = 1)
  det        detector confidence
"""

from __future__ import annotations

import cv2
import numpy as np


def sharpness(face: np.ndarray) -> float:
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY) if face.ndim == 3 else face
    v = cv2.Laplacian(gray, cv2.CV_64F).var()
    # ~400 is already a crisp 112px face from a webcam; saturate there
    return float(min(1.0, v / 400.0))


def size_score(box: np.ndarray, full: int = 120) -> float:
    side = min(box[2] - box[0], box[3] - box[1])
    return float(np.clip((side - 40) / (full - 40), 0.0, 1.0))


def frontal_score(landmarks: np.ndarray | None) -> float:
    if landmarks is None:
        return 0.5
    le, re, nose = landmarks[0], landmarks[1], landmarks[2]
    d_l = np.linalg.norm(nose - le)
    d_r = np.linalg.norm(nose - re)
    if max(d_l, d_r) < 1e-6:
        return 0.0
    return float(min(d_l, d_r) / max(d_l, d_r))


def face_quality(face: np.ndarray, box: np.ndarray, landmarks: np.ndarray | None, det_score: float) -> float:
    parts = np.array([sharpness(face), size_score(box), frontal_score(landmarks), det_score])
    # geometric mean so one terrible factor (e.g. motion blur) drags the score down
    parts = np.clip(parts, 1e-3, 1.0)
    return float(np.exp(np.log(parts).mean()))
