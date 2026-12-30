"""Straightening trial (30 Dec 2026): the branch also reads the signal turned back by its own reference angle."""
import math
import os
import sys

import pytest
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import build_model, count_params  # noqa: E402
from models.amp_branch import straighten  # noqa: E402


def make(name, dtype=torch.double):
    cfg = dict(yaml.safe_load(open(os.path.join(ROOT, "configs", name + ".yaml"), encoding="utf-8"))["model"])
    torch.manual_seed(0)
    return build_model(cfg.pop("name"), 24, **cfg).to(dtype).eval()


def turn(x, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return torch.stack([c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1]], 1)


@pytest.mark.parametrize("name,params", [("pe_cssmnet_v2b_amp_clean_cfo_rml2018", 82030),
                                         ("pe_cssmnet_v2b_amp_align_cfo_rml2018", 82482),
                                         ("pe_cssmnet_v2b_amp_align_nossm_cfo_rml2018", 66610)])
def test_size_and_phase_invariance(name, params):
    m = make(name)
    assert count_params(m) == params
    m.amp.clean.wi.data.normal_(0, 0.2)
    x = torch.randn(3, 2, 1024, dtype=torch.double)
    for deg in (17, 90, 200, 359):
        assert (m(x) - m(turn(x, deg))).abs().max() < 1e-9


def test_straightened_signal():
    x = turn(torch.randn(5, 2, 256, dtype=torch.double) + 0.3, 40)
    r, i = x[:, :1], x[:, 1:]
    a, b = straighten(r, i, r, i)
    assert torch.allclose(a * a + b * b, r * r + i * i)                       # only turned, not changed
    assert b.mean(-1).abs().max() < 1e-12 and (a.mean(-1) > 0).all()          # reference angle is now 0


def test_training_is_finite_when_the_average_is_zero():
    m = make("pe_cssmnet_v2b_amp_align_nossm_cfo_rml2018", torch.float).train()
    x = torch.randn(8, 2, 1024)
    x[0] = 0
    x[1] = torch.stack([torch.cos(torch.arange(1024) * math.pi / 2), torch.sin(torch.arange(1024) * math.pi / 2)])
    m(x).square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
