"""Face detectors.

All detectors return a list of Detection objects with boxes in pixel
coordinates (x1, y1, x2, y2) and, when the detector provides them, the
five landmarks in the usual order: left eye, right eye, nose tip, left
mouth corner, right mouth corner (left/right from the viewer's side).

MTCNN is the default because it gives landmarks, its weights ship inside
the facenet-pytorch wheel and it runs acceptably on a CPU at 640x480.
YuNet is faster but needs the ONNX file from opencv_zoo.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    box: np.ndarray                 # (4,) float32, x1 y1 x2 y2
    score: float
    landmarks: np.ndarray | None    # (5, 2) float32 or None

    @property
    def width(self) -> float:
        return float(self.box[2] - self.box[0])

    @property
    def height(self) -> float:
        return float(self.box[3] - self.box[1])


class MTCNNDetector:
    def __init__(self, min_face: int = 48, min_prob: float = 0.92, device: str = "cpu"):
        try:
            from facenet_pytorch import MTCNN
        except ImportError as exc:  # pragma: no cover
            raise ImportError("MTCNN backend needs facenet-pytorch: pip install facenet-pytorch --no-deps") from exc
        # min_face_size here is MTCNN's pyramid floor; we still filter by size later
        self.net = MTCNN(keep_all=True, min_face_size=max(20, min_face // 2), device=device, post_process=False)
        self.min_face = min_face
        self.min_prob = min_prob

    def __call__(self, frame_bgr: np.ndarray) -> list[Detection]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        boxes, probs, points = self.net.detect(rgb, landmarks=True)
        out: list[Detection] = []
        if boxes is None:
            return out
        for box, prob, pts in zip(boxes, probs, points):
            if prob is None or prob < self.min_prob:
                continue
            det = Detection(box.astype(np.float32), float(prob), pts.astype(np.float32))
            if min(det.width, det.height) >= self.min_face:
                out.append(det)
        return out


class YuNetDetector:
    def __init__(self, model_path: str, min_face: int = 48, min_prob: float = 0.9):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"{model_path} not found. Download face_detection_yunet_2023mar.onnx from opencv_zoo."
            )
        self.net = cv2.FaceDetectorYN.create(model_path, "", (320, 320), min_prob, 0.3, 5000)
        self.min_face = min_face

    def __call__(self, frame_bgr: np.ndarray) -> list[Detection]:
        h, w = frame_bgr.shape[:2]
        self.net.setInputSize((w, h))
        _, faces = self.net.detect(frame_bgr)
        out: list[Detection] = []
        if faces is None:
            return out
        for f in faces:
            x, y, bw, bh = f[:4]
            # YuNet landmark order: right eye, left eye (subject's), nose, mouth r, mouth l
            # which is the same as viewer-left first, so no reordering needed
            lm = f[4:14].reshape(5, 2).astype(np.float32)
            det = Detection(np.array([x, y, x + bw, y + bh], np.float32), float(f[14]), lm)
            if min(bw, bh) >= self.min_face:
                out.append(det)
        return out


class HaarDetector:
    """Last-resort detector, no landmarks. Only useful for quick demos."""

    def __init__(self, min_face: int = 48):
        root = cv2.data.haarcascades if hasattr(cv2, "data") else ""
        self.cascade = cv2.CascadeClassifier(os.path.join(root, "haarcascade_frontalface_default.xml"))
        if self.cascade.empty():
            raise RuntimeError("Haar cascade not found in this OpenCV build (OpenCV 5 dropped them)")
        self.min_face = min_face

    def __call__(self, frame_bgr: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        rects = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(self.min_face, self.min_face))
        return [Detection(np.array([x, y, x + w, y + h], np.float32), 1.0, None) for x, y, w, h in rects]


def build_detector(cfg, device: str = "cpu"):
    name = cfg.backend.lower()
    if name == "mtcnn":
        return MTCNNDetector(cfg.min_face, cfg.min_prob, device)
    if name == "yunet":
        return YuNetDetector(cfg.yunet_model, cfg.min_face, cfg.min_prob)
    if name == "haar":
        return HaarDetector(cfg.min_face)
    raise ValueError(f"unknown detector backend: {cfg.backend}")
