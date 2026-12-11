"""Small passive anti-spoofing CNN.

Input is an 80x80 crop taken at 2.7x the face box (so the model sees the
border of a phone screen or printed sheet if there is one). Two branches:

  rgb   plain depthwise-separable conv stack on the colour crop
  fft   the same kind of stack on the log magnitude spectrum of the
        grayscale crop. Replay and print attacks leave moire and halftone
        patterns that are much easier to see in the frequency domain.

Output is two logits: [spoof, live].
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _sep(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
        nn.BatchNorm2d(cin),
        nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


def _branch(cin):
    return nn.Sequential(
        nn.Conv2d(cin, 32, 3, 2, 1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        _sep(32, 64, 1),
        _sep(64, 96, 2),
        _sep(96, 128, 2),
        _sep(128, 128, 2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def log_spectrum(x: torch.Tensor) -> torch.Tensor:
    """x: (B, 3, H, W) in [-1, 1] -> (B, 1, H, W) centred log-magnitude, roughly normalised."""
    gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    spec = torch.fft.fftshift(torch.fft.fft2(gray), dim=(-2, -1))
    mag = torch.log1p(spec.abs())
    mag = (mag - mag.mean(dim=(-2, -1), keepdim=True)) / (mag.std(dim=(-2, -1), keepdim=True) + 1e-6)
    return mag.unsqueeze(1)


class AntiSpoofNet(nn.Module):
    def __init__(self, use_fft: bool = True, dropout: float = 0.2):
        super().__init__()
        self.use_fft = use_fft
        self.rgb = _branch(3)
        self.fft = _branch(1) if use_fft else None
        feat = 256 if use_fft else 128
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat, 2))

    def forward(self, x):
        f = self.rgb(x)
        if self.fft is not None:
            f = torch.cat([f, self.fft(log_spectrum(x))], dim=1)
        return self.classifier(f)

    @torch.no_grad()
    def live_prob(self, x):
        return F.softmax(self.forward(x), dim=1)[:, 1]
