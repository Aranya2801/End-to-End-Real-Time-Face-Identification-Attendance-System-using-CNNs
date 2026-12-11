import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from faceattend.config import Config  # noqa: E402
from faceattend.detection import Detection  # noqa: E402


class FakeDetector:
    """Finds 'faces' drawn as solid squares: colour encodes identity."""

    def __call__(self, frame):
        out = []
        for colour in np.unique(frame.reshape(-1, 3), axis=0):
            if colour.sum() == 0:
                continue
            ys, xs = np.where((frame == colour).all(axis=2))
            box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)
            if box[2] - box[0] < 20:
                continue
            w = box[2] - box[0]
            lm = np.array([[box[0] + 0.3 * w, box[1] + 0.4 * w], [box[0] + 0.7 * w, box[1] + 0.4 * w],
                           [box[0] + 0.5 * w, box[1] + 0.6 * w], [box[0] + 0.35 * w, box[1] + 0.8 * w],
                           [box[0] + 0.65 * w, box[1] + 0.8 * w]], np.float32)
            out.append(Detection(box, 0.99, lm))
        return out


class FakeEmbedder:
    """Embedding = normalised mean colour of the crop, padded to 8 dims."""
    input_size = 112

    def embed(self, faces):
        if not faces:
            return np.zeros((0, 8), np.float32)
        out = []
        for f in faces:
            c = f.reshape(-1, 3).mean(0).astype(np.float32)
            v = np.r_[c, c[::-1], c[:2]]
            out.append(v / max(np.linalg.norm(v), 1e-8))
        return np.stack(out)


def square_frame(colours_and_pos, h=240, w=320):
    frame = np.zeros((h, w, 3), np.uint8)
    for colour, (x, y, s) in colours_and_pos:
        frame[y:y + s, x:x + s] = colour
    return frame


@pytest.fixture
def cfg(tmp_path):
    c = Config()
    c.storage.db_path = str(tmp_path / "att.db")
    c.storage.gallery_path = str(tmp_path / "gallery.npz")
    c.storage.snapshot_dir = str(tmp_path / "snaps")
    c.recognition.threshold = 0.9
    c.recognition.margin = 0.0
    return c
