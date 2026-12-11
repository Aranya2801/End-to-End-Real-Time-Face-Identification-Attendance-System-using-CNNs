"""Five-point similarity alignment.

The reference points are the ones used by InsightFace for 112x112 ArcFace
crops. For other sizes the template is scaled, and for 160x160 (FaceNet)
it is also shifted so the face sits roughly where FaceNet's training crops
put it.
"""

from __future__ import annotations

import cv2
import numpy as np

ARCFACE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def template(size: int) -> np.ndarray:
    if size == 112:
        return ARCFACE_112.copy()
    # scale the 112 template, then nudge it up a bit: FaceNet crops include more forehead
    t = ARCFACE_112 * (size / 112.0)
    if size == 160:
        t[:, 1] -= 4.0
    return t


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity (Umeyama, no reflection). Returns a 2x3 matrix."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s_c, d_c = src - mu_s, dst - mu_d
    var_s = (s_c ** 2).sum() / n
    cov = d_c.T @ s_c / n
    u, sig, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1
    rot = u @ np.diag(d) @ vt
    scale = (sig * d).sum() / var_s
    t = mu_d - scale * rot @ mu_s
    m = np.zeros((2, 3), np.float32)
    m[:, :2] = scale * rot
    m[:, 2] = t
    return m


def align_face(image: np.ndarray, landmarks: np.ndarray | None, box: np.ndarray | None = None,
               size: int = 112) -> np.ndarray:
    """Return a size x size aligned crop. Falls back to a square box crop without landmarks."""
    if landmarks is not None:
        m = similarity_transform(landmarks, template(size))
        return cv2.warpAffine(image, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if box is None:
        return cv2.resize(image, (size, size))
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * 0.6
    src = np.float32([[cx - half, cy - half], [cx + half, cy - half], [cx - half, cy + half]])
    dst = np.float32([[0, 0], [size, 0], [0, size]])
    m = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(image, m, (size, size), borderMode=cv2.BORDER_REPLICATE)


def crop_scaled(image: np.ndarray, box: np.ndarray, scale: float, size: int) -> np.ndarray:
    """Crop a box enlarged by `scale` around its centre. Used for the anti-spoof model,
    which needs context (paper edges, screen bezels) around the face."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * scale
    a = int(round(max(0, cx - side / 2)))
    b = int(round(max(0, cy - side / 2)))
    c = int(round(min(w, cx + side / 2)))
    d = int(round(min(h, cy + side / 2)))
    if c <= a or d <= b:
        return np.zeros((size, size, 3), np.uint8)
    return cv2.resize(image[b:d, a:c], (size, size))
