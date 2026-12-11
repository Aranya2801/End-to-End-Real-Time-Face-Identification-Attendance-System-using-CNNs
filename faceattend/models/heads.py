"""Margin-based classification heads used only during training.

All three normalise both the features and the class weights so the logit
for class j is s * cos(theta_j). They differ in how the target logit is
penalised:

  NormSoftmax  s * cos(theta)                 (no margin, baseline)
  CosFace      s * (cos(theta) - m)           additive cosine margin
  ArcFace      s * cos(theta + m)             additive angular margin

For ArcFace the usual "easy margin" trick is not used. When theta + m
goes past pi, cos stops being monotonic, so for those samples we fall
back to cos(theta) - m*sin(m) (same as InsightFace).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class _NormLinear(nn.Module):
    def __init__(self, in_features: int, num_classes: int, s: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.normal_(self.weight, std=0.01)
        self.s = s

    def cosine(self, emb: torch.Tensor) -> torch.Tensor:
        return F.linear(F.normalize(emb), F.normalize(self.weight)).clamp(-1 + 1e-7, 1 - 1e-7)


class NormSoftmax(_NormLinear):
    def __init__(self, in_features, num_classes, s: float = 30.0):
        super().__init__(in_features, num_classes, s)

    def forward(self, emb, labels):
        return self.s * self.cosine(emb)


class CosFace(_NormLinear):
    def __init__(self, in_features, num_classes, s: float = 64.0, m: float = 0.35):
        super().__init__(in_features, num_classes, s)
        self.m = m

    def forward(self, emb, labels):
        cos = self.cosine(emb)
        one_hot = F.one_hot(labels, cos.size(1)).to(cos.dtype)
        return self.s * (cos - one_hot * self.m)


class ArcFace(_NormLinear):
    def __init__(self, in_features, num_classes, s: float = 64.0, m: float = 0.5):
        super().__init__(in_features, num_classes, s)
        self.m = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, emb, labels):
        cos = self.cosine(emb)
        target = cos.gather(1, labels.view(-1, 1))
        sin = torch.sqrt(1.0 - target ** 2)
        phi = target * self.cos_m - sin * self.sin_m          # cos(theta + m)
        phi = torch.where(target > self.th, phi, target - self.mm)
        out = cos.scatter(1, labels.view(-1, 1), phi)
        return self.s * out


def build_head(name: str, in_features: int, num_classes: int, **kw) -> nn.Module:
    name = name.lower()
    if name == "arcface":
        return ArcFace(in_features, num_classes, **kw)
    if name == "cosface":
        return CosFace(in_features, num_classes, **kw)
    if name in ("softmax", "normsoftmax"):
        return NormSoftmax(in_features, num_classes, **kw)
    raise ValueError(f"unknown head {name}")
