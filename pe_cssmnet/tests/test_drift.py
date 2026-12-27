"""Drift fix (27 Dec 2026): window averages and random_cfo training."""
import math
import os
import sys

import numpy as np
import pytest
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval.robustness import apply_cfo  # noqa: E402
from models import build_model, count_params  # noqa: E402
from train import random_cfo  # noqa: E402


def make(name, n):
    cfg = dict(yaml.safe_load(open(os.path.join(ROOT, "configs", name + ".yaml"), encoding="utf-8"))["model"])
    torch.manual_seed(0)
    return build_model(cfg.pop("name"), n, **cfg).double().eval()


def test_window_same_as_before_on_short_signals():
    a, b = make("pe_cssmnet_v2b_amp_rml2018", 24), make("pe_cssmnet_v2b_amp_win_rml2018", 24)
    assert count_params(a) == count_params(b)
    b.load_state_dict(a.state_dict())
    x = torch.randn(4, 2, 128, dtype=torch.double)
    assert torch.equal(a(x), b(x))
    x = torch.randn(4, 2, 1024, dtype=torch.double)
    assert not torch.allclose(a(x), b(x))


@pytest.mark.parametrize("deg", [17, 45, 90, 200])
def test_window_model_is_phase_invariant(deg):
    m = make("pe_cssmnet_v2b_amp_win_rml2018", 24)
    x = torch.randn(4, 2, 1024, dtype=torch.double)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    y = torch.stack([c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1]], 1)
    assert (m(x) - m(y)).abs().max() < 1e-9


def test_window_average_survives_slow_drift():
    from models.pe_cssmnet import PECSSMNet
    t = torch.arange(128, dtype=torch.double)[None, :, None]
    re, im = torch.cos(2 * math.pi * t / 128), torch.sin(2 * math.pi * t / 128)      # one full turn
    whole, win = PECSSMNet.stats_features(re, im), PECSSMNet.stats_features(re, im, window=16)
    assert whole[0, 2] < 1e-3 and win[0, 2] > 0.95


def test_random_cfo_matches_test_time_drift(monkeypatch):
    x = torch.randn(3, 2, 1024)
    monkeypatch.setattr(torch, "rand", lambda *a, **k: torch.ones(*a))               # f = +f_max
    np.testing.assert_allclose(random_cfo(x, 0.002).numpy(), apply_cfo(x.numpy(), 0.002), atol=2e-3)
