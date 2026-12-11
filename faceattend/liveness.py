"""Liveness checks.

1. Passive: AntiSpoofNet on a 2.7x context crop, needs a trained
   checkpoint (faceattend.training.train_antispoof).

2. Motion: a printed photo or a phone held in front of the camera moves
   rigidly. A real face also moves rigidly, but on top of that the
   landmarks shift relative to each other (blinks, small expression
   changes, slight head rotation in depth). We remove the rigid part by
   aligning each frame's landmarks to the first frame with a similarity
   transform and look at what is left, normalised by the inter-ocular
   distance.

The motion cue is weak on its own: a video replay on a phone shows real
non-rigid motion and passes it. It is meant to sit next to the passive
model, not replace it. Both are off by default (see configs/default.yaml).
"""

from __future__ import annotations

import numpy as np
import torch

from .alignment import crop_scaled, similarity_transform
from .models import AntiSpoofNet


def nonrigid_motion(landmark_seq: list[np.ndarray]) -> float:
    if len(landmark_seq) < 3:
        return 0.0
    ref = landmark_seq[0]
    iod = np.linalg.norm(ref[1] - ref[0])
    if iod < 1e-6:
        return 0.0
    res = []
    for lm in landmark_seq[1:]:
        m = similarity_transform(lm, ref)
        warped = lm @ m[:, :2].T + m[:, 2]
        res.append(np.linalg.norm(warped - ref, axis=1).mean() / iod)
    return float(np.std(res) + np.mean(res))


class PassiveLiveness:
    def __init__(self, checkpoint: str, device: str = "cpu"):
        state = torch.load(checkpoint, map_location="cpu")
        self.model = AntiSpoofNet(use_fft=state.get("use_fft", True))
        self.model.load_state_dict(state["model"])
        self.model.to(device).eval()
        self.device = device

    def __call__(self, frame_bgr: np.ndarray, box: np.ndarray) -> float:
        crop = crop_scaled(frame_bgr, box, 2.7, 80)[:, :, ::-1].astype(np.float32)
        x = torch.from_numpy((crop - 127.5) / 127.5).permute(2, 0, 1)[None].to(self.device)
        return float(self.model.live_prob(x)[0])
