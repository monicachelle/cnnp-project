"""Noisy-signal trial (29 Dec 2026): clean filters and longer lags in the amplitude branch."""
import math
import os
import sys

import pytest
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import build_model, count_params  # noqa: E402
from models.amp_branch import CleanFilters, invariant_rows  # noqa: E402


def make(name):
    cfg = dict(yaml.safe_load(open(os.path.join(ROOT, "configs", name + ".yaml"), encoding="utf-8"))["model"])
    torch.manual_seed(0)
    return build_model(cfg.pop("name"), 11, **cfg).double().eval()


@pytest.mark.parametrize("name,params", [("pe_cssmnet_v2b_amp_rml2016a", 79793),
                                         ("pe_cssmnet_v2b_amp_clean_rml2016a", 81185),
                                         ("pe_cssmnet_v2b_amp_lags_rml2016a", 81149)])
@pytest.mark.parametrize("deg", [17, 45, 90, 200])
def test_size_and_phase_invariance(name, params, deg):
    m = make(name)
    assert count_params(m) == params
    if m.amp.clean is not None:                                    # also with trained-like, truly complex filters
        m.amp.clean.wi.data.normal_(0, 0.2)
    x = torch.randn(4, 2, 128, dtype=torch.double)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    y = torch.stack([c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1]], 1)
    assert (m(x) - m(y)).abs().max() < 1e-9


def test_products_and_filters_match_complex_arithmetic():
    z = torch.randn(2, 1, 32, dtype=torch.cdouble)
    rows = invariant_rows(z.real, z.imag, (1, 4))
    p = z[0, 0, 4:] * z[0, 0, :-4].conj()
    assert torch.allclose(rows[0, 3, 4:], p.real) and torch.allclose(rows[0, 4, 4:], p.imag)
    f = CleanFilters(2).double()
    f.wi.data.normal_()
    a, b = f(z.real, z.imag)
    w = torch.complex(f.wr, f.wi)
    want = sum(w[1, 0, k] * z[0, 0, 10 + k] for k in range(9))      # output 14 is centred on sample 14
    assert torch.allclose(torch.complex(a, b)[0, 1, 14], want)


def test_filters_receive_gradients():
    m = make("pe_cssmnet_v2b_amp_clean_rml2016a").train()
    m(torch.randn(8, 2, 128, dtype=torch.double)).square().sum().backward()
    assert m.amp.clean.wr.grad.abs().sum() > 0 and m.amp.clean.wi.grad.abs().sum() > 0
