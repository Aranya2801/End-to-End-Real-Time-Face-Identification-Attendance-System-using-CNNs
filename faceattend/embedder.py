"""Turns aligned face crops into L2-normalised embeddings.

Two backends:

  facenet  InceptionResnetV1 pretrained on VGGFace2 (facenet-pytorch).
           Works out of the box, 512-d, 160x160 input.
  arcface  Our own IResNet/MobileFaceNet checkpoint from
           faceattend.training.train_recognition. 112x112 input.

Both take BGR uint8 crops that were already aligned to the right size,
see Embedder.input_size.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .models import build_backbone


class Embedder:
    input_size: int = 112

    def __init__(self, model: torch.nn.Module, input_size: int, mean: float, std: float,
                 device: str = "cpu", flip_tta: bool = True):
        self.model = model.to(device).eval()
        self.input_size = input_size
        self.mean = mean
        self.std = std
        self.device = device
        self.flip_tta = flip_tta

    def _to_tensor(self, faces: list[np.ndarray]) -> torch.Tensor:
        arr = np.stack([f[:, :, ::-1] for f in faces]).astype(np.float32)     # BGR -> RGB
        arr = (arr - self.mean) / self.std
        return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(self.device)

    @torch.no_grad()
    def embed(self, faces: list[np.ndarray], batch_size: int = 64) -> np.ndarray:
        if not faces:
            return np.zeros((0, self.dim), np.float32)
        outs = []
        for i in range(0, len(faces), batch_size):
            x = self._to_tensor(faces[i:i + batch_size])
            e = self.model(x)
            if self.flip_tta:
                # sum of original + mirrored embedding, a cheap and reliable gain on LFW-type data
                e = e + self.model(torch.flip(x, dims=[3]))
            outs.append(F.normalize(e, dim=1).cpu().numpy())
        return np.concatenate(outs).astype(np.float32)

    @property
    def dim(self) -> int:
        with torch.no_grad():
            x = torch.zeros(1, 3, self.input_size, self.input_size, device=self.device)
            return int(self.model(x).shape[1])


def load_arcface(checkpoint: str, arch: str = "ir50", device: str = "cpu", flip_tta: bool = True) -> Embedder:
    state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict) and "backbone" in state:
        arch = state.get("arch", arch)
        emb_size = state.get("embedding_size", 512)
        state = state["backbone"]
    else:
        emb_size = 512
    model = build_backbone(arch, embedding_size=emb_size)
    model.load_state_dict(state)
    emb = Embedder(model, 112, 127.5, 127.5, device, flip_tta)
    emb.arch = arch
    return emb


def load_facenet(device: str = "cpu", flip_tta: bool = True) -> Embedder:
    try:
        from facenet_pytorch import InceptionResnetV1
    except ImportError as exc:  # pragma: no cover
        raise ImportError("facenet backend needs facenet-pytorch: pip install facenet-pytorch --no-deps") from exc
    model = InceptionResnetV1(pretrained="vggface2")
    # facenet-pytorch uses (x - 127.5) / 128
    return Embedder(model, 160, 127.5, 128.0, device, flip_tta)


def build_embedder(cfg) -> Embedder:
    if cfg.backend == "facenet":
        return load_facenet(cfg.device, cfg.flip_tta)
    if cfg.backend == "arcface":
        return load_arcface(cfg.checkpoint, cfg.arch, cfg.device, cfg.flip_tta)
    raise ValueError(f"unknown recognition backend {cfg.backend}")
