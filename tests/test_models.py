import math

import pytest
import torch
import torch.nn.functional as F

from faceattend.models import AntiSpoofNet, ArcFace, CosFace, NormSoftmax, build_backbone


@pytest.mark.parametrize("arch,dim", [("ir18", 512), ("mobilefacenet", 128)])
def test_backbone_shapes(arch, dim):
    m = build_backbone(arch, dim).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 3, 112, 112))
    assert out.shape == (2, dim)
    assert torch.isfinite(out).all()


def test_arcface_penalises_only_target():
    torch.manual_seed(0)
    head = ArcFace(16, 5, s=1.0, m=0.5)
    base = NormSoftmax(16, 5, s=1.0)
    base.weight.data.copy_(head.weight.data)
    emb = torch.randn(4, 16)
    y = torch.tensor([0, 1, 2, 3])
    a, b = head(emb, y), base(emb, y)
    mask = F.one_hot(y, 5).bool()
    assert torch.allclose(a[~mask], b[~mask])
    # where theta + m stays below pi, the target logit is exactly cos(theta + m)
    theta = torch.acos(b[mask].clamp(-1, 1))
    ok = theta + 0.5 < math.pi
    assert torch.allclose(a[mask][ok], torch.cos(theta[ok] + 0.5), atol=1e-5)
    assert (a[mask] < b[mask]).all()


def test_cosface_margin():
    head = CosFace(8, 3, s=2.0, m=0.35)
    emb, y = torch.randn(3, 8), torch.tensor([0, 1, 2])
    cos = head.cosine(emb)
    out = head(emb, y)
    assert torch.allclose(out, 2.0 * (cos - 0.35 * F.one_hot(y, 3)))


def test_arcface_trains_on_toy_problem():
    """A tiny backbone + ArcFace should separate 4 synthetic classes."""
    torch.manual_seed(0)
    centres = torch.randn(4, 32) * 3
    x = torch.cat([centres[i] + 0.3 * torch.randn(64, 32) for i in range(4)])
    y = torch.arange(4).repeat_interleave(64)
    net = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 16))
    head = ArcFace(16, 4, s=16.0, m=0.3)
    opt = torch.optim.Adam(list(net.parameters()) + list(head.parameters()), lr=1e-2)
    for _ in range(200):
        loss = F.cross_entropy(head(net(x), y), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    e = F.normalize(net(x))
    same = (e[:64] @ e[:64].T).mean()
    diff = (e[:64] @ e[64:128].T).mean()
    assert same > 0.9 and diff < 0.5


def test_antispoof_output():
    m = AntiSpoofNet().eval()
    p = m.live_prob(torch.randn(3, 3, 80, 80))
    assert p.shape == (3,) and ((p >= 0) & (p <= 1)).all()
