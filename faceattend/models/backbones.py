"""Embedding CNNs for 112x112 aligned faces.

IResNet follows the "improved residual" unit from the ArcFace paper
(BN-Conv-BN-PReLU-Conv-BN, stride on the second conv) with the BN-Dropout-
FC-BN output block instead of global pooling. Global pooling throws away
the spatial layout that matters a lot for faces, the flattened 7x7 map
keeps it.

MobileFaceNet is here for the CPU / edge case. It is ~1M params and
runs at real-time rates on a laptop CPU.
"""

from __future__ import annotations

import torch
from torch import nn


class IBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: nn.Module | None = None):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inplanes, eps=1e-5)
        self.conv1 = nn.Conv2d(inplanes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, eps=1e-5)
        self.prelu = nn.PReLU(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes, eps=1e-5)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.bn1(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        return out + identity


class IResNet(nn.Module):
    def __init__(self, layers: list[int], embedding_size: int = 512, dropout: float = 0.0, width: int = 64):
        super().__init__()
        self.inplanes = width
        self.conv1 = nn.Conv2d(3, width, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width, eps=1e-5)
        self.prelu = nn.PReLU(width)
        self.layer1 = self._make_layer(width, layers[0], stride=2)
        self.layer2 = self._make_layer(width * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(width * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(width * 8, layers[3], stride=2)
        self.bn2 = nn.BatchNorm2d(width * 8, eps=1e-5)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(width * 8 * 7 * 7, embedding_size)
        self.features = nn.BatchNorm1d(embedding_size, eps=1e-5)
        nn.init.constant_(self.features.weight, 1.0)
        self.features.weight.requires_grad = False

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        # zero-init the last BN in each residual branch, helps early training a lot
        for m in self.modules():
            if isinstance(m, IBasicBlock):
                nn.init.constant_(m.bn3.weight, 0)

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes, eps=1e-5),
            )
        layers = [IBasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers += [IBasicBlock(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.prelu(self.bn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.bn2(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return self.features(x)


def iresnet18(**kw) -> IResNet:
    return IResNet([2, 2, 2, 2], **kw)


def iresnet34(**kw) -> IResNet:
    return IResNet([3, 4, 6, 3], **kw)


def iresnet50(**kw) -> IResNet:
    return IResNet([3, 4, 14, 3], **kw)


# ---- MobileFaceNet (Chen et al. 2018) ----

class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k=1, s=1, p=0, groups=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.PReLU(cout) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DepthWise(nn.Module):
    def __init__(self, cin, cout, stride, groups, residual=False):
        super().__init__()
        self.residual = residual
        self.body = nn.Sequential(
            ConvBlock(cin, groups),
            ConvBlock(groups, groups, 3, stride, 1, groups=groups),
            ConvBlock(groups, cout, act=False),
        )

    def forward(self, x):
        out = self.body(x)
        return x + out if self.residual else out


class Residual(nn.Module):
    def __init__(self, c, num_block, groups):
        super().__init__()
        self.body = nn.Sequential(*[DepthWise(c, c, 1, groups, residual=True) for _ in range(num_block)])

    def forward(self, x):
        return self.body(x)


class MobileFaceNet(nn.Module):
    def __init__(self, embedding_size: int = 128):
        super().__init__()
        self.body = nn.Sequential(
            ConvBlock(3, 64, 3, 2, 1),
            ConvBlock(64, 64, 3, 1, 1, groups=64),
            DepthWise(64, 64, 2, 128),
            Residual(64, 4, 128),
            DepthWise(64, 128, 2, 256),
            Residual(128, 6, 256),
            DepthWise(128, 128, 2, 512),
            Residual(128, 2, 256),
            ConvBlock(128, 512),
            # global depthwise conv instead of average pooling (7x7 -> 1x1)
            ConvBlock(512, 512, 7, 1, 0, groups=512, act=False),
        )
        self.linear = nn.Conv2d(512, embedding_size, 1, bias=False)
        self.bn = nn.BatchNorm2d(embedding_size)

    def forward(self, x):
        x = self.bn(self.linear(self.body(x)))
        return torch.flatten(x, 1)


def build_backbone(arch: str, embedding_size: int = 512, dropout: float = 0.0) -> nn.Module:
    arch = arch.lower()
    if arch == "ir18":
        return iresnet18(embedding_size=embedding_size, dropout=dropout)
    if arch == "ir34":
        return iresnet34(embedding_size=embedding_size, dropout=dropout)
    if arch == "ir50":
        return iresnet50(embedding_size=embedding_size, dropout=dropout)
    if arch == "mobilefacenet":
        return MobileFaceNet(embedding_size=embedding_size)
    raise ValueError(f"unknown arch {arch}")
