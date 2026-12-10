"""
Mandatory before any training (handoff section 5): phase-equivariance tests.

Blocks:  f(x * e^{j*phi}) == f(x) * e^{j*phi}        (equivariant)
Model:   model(x * e^{j*phi}) == model(x)              (invariant class scores)
Checked for random inputs and random angles, model in eval mode, atol 1e-4.
For blocks with large outputs the tolerance is relative: 1e-4 * max(1, max|output|) - float32 rounding
grows with the output size (in float64 the same blocks agree to ~1e-11).

Run:  python -m pytest tests -q
"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.complex_layers import CAvgPool1d, CConv1d, CRMSNorm, ModReLU, rotate  # noqa: E402
from models.pe_cdsc import PECDSC  # noqa: E402
from models.pe_cssm import PECSSM  # noqa: E402
from models.pe_cssmnet import PECSSMNet  # noqa: E402

ATOL = 1e-4
ANGLES = [0.3, math.pi / 2, 2.0, math.pi, 4.4, 5.9]


def _rand_pair(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g), torch.randn(*shape, generator=g)


def _check_equivariant(f, re, im):
    out_r, out_i = f(re, im)
    tol = ATOL * max(1.0, float(torch.maximum(out_r.abs().max(), out_i.abs().max())))
    for phi in ANGLES:
        rr, ri = f(*rotate(re, im, phi))
        er, ei = rotate(out_r, out_i, phi)
        err = float(max((rr - er).abs().max(), (ri - ei).abs().max()))
        assert err <= tol, f"not equivariant at phi={phi:.3f}: max err {err:.2e} (tolerance {tol:.2e})"


@pytest.mark.parametrize("layer", [
    CConv1d(4, 6, 5), CConv1d(6, 6, 5, stride=2, groups=6), CConv1d(4, 8, 1, stride=2),
    ModReLU(6), CRMSNorm(6), CAvgPool1d(2),
], ids=["cconv", "cconv_depthwise_s2", "cconv_1x1_s2", "modrelu", "crmsnorm", "cavgpool"])
def test_layers_equivariant(layer):
    torch.manual_seed(1)
    if isinstance(layer, ModReLU):                      # make the bias matter (init is 0)
        torch.nn.init.uniform_(layer.b, -0.5, 0.5)
    if isinstance(layer, CRMSNorm):
        torch.nn.init.uniform_(layer.gamma, 0.5, 1.5)
    cin = layer.wr.shape[1] * layer.groups if isinstance(layer, CConv1d) else 6
    layer.eval()
    with torch.no_grad():
        _check_equivariant(layer, *_rand_pair(3, cin, 32))


@pytest.mark.parametrize("cin,cout", [(32, 32), (32, 48), (48, 64)])
def test_pe_cdsc_equivariant(cin, cout):
    torch.manual_seed(2)
    blk = PECDSC(cin, cout).eval()
    for p in blk.parameters():                          # random, non-trivial weights
        torch.nn.init.normal_(p, 0, 0.3)
    with torch.no_grad():
        _check_equivariant(blk, *_rand_pair(3, cin, 64, seed=3))


def test_pe_cssm_equivariant_float64():
    """Exactness check without float32 rounding."""
    torch.manual_seed(4)
    blk = PECSSM(d_model=64, d_state=16, rank=16).eval().double()
    with torch.no_grad():
        for p in (blk.w_u.weight, blk.w_b.weight, blk.w_c.weight, blk.w_g.weight):
            torch.nn.init.normal_(p, 0, 0.3)
        re, im = _rand_pair(3, 16, 64, seed=5)
        re, im = re.double(), im.double()
        out = blk(re, im)
        for phi in ANGLES:
            rr, ri = blk(*rotate(re, im, phi))
            er, ei = rotate(*out, phi)
            assert float(max((rr - er).abs().max(), (ri - ei).abs().max())) < 1e-8


def test_pe_cssm_equivariant():
    torch.manual_seed(4)
    blk = PECSSM(d_model=64, d_state=16, rank=16).eval()
    with torch.no_grad():
        for p in (blk.w_u.weight, blk.w_b.weight, blk.w_c.weight, blk.w_g.weight):
            torch.nn.init.normal_(p, 0, 0.3)
        _check_equivariant(blk, *_rand_pair(3, 16, 64, seed=5))   # (B, T, D)


@pytest.mark.parametrize("num_classes,length", [(11, 128), (10, 128), (11, 1024)])
def test_model_phase_invariant(num_classes, length):
    torch.manual_seed(6)
    model = PECSSMNet(num_classes=num_classes).eval()
    g = torch.Generator().manual_seed(7)
    x = torch.randn(4, 2, length, generator=g)
    with torch.no_grad():
        ref = model(x)
        for phi in ANGLES:
            i, q = rotate(x[:, 0], x[:, 1], phi)
            out = model(torch.stack([i, q], dim=1))
            assert torch.allclose(out, ref, atol=ATOL), \
                f"scores change at phi={phi:.3f}: max err {(out - ref).abs().max():.2e}"
            assert torch.equal(out.argmax(1), ref.argmax(1))


@pytest.mark.parametrize("kw", [dict(norm="seq", pool="stats", head_hidden=64),
                                dict(norm="batch", pool="stats", head_hidden=64)])
def test_v2_options_phase_invariant(kw):
    """PE-CSSMNet v2 options (10 Dec 2026) keep the class scores phase-invariant (float64)."""
    from models.pe_cssmnet import PECSSMNet
    torch.manual_seed(0)
    m = PECSSMNet(11, **kw).double().eval()
    x = torch.randn(3, 2, 128, dtype=torch.float64)
    r, i = rotate(x[:, 0], x[:, 1], 2.0)
    assert (m(x) - m(torch.stack([r, i], 1))).abs().max() < 1e-9
