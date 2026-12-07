"""Shape tests: every stage has the size given in the handoff table; gradients flow; no NaNs.

Run:  python -m pytest tests -q
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import build_model  # noqa: E402
from models.complex_layers import rms_normalize_input  # noqa: E402
from models.pe_cssmnet import PECSSMNet  # noqa: E402


def test_stage_shapes():
    m = PECSSMNet(11).eval()
    x = torch.randn(2, 2, 128)
    re, im = rms_normalize_input(x[:, 0:1], x[:, 1:2])
    assert re.shape == (2, 1, 128)
    re, im = m.stem_act(*m.stem_norm(*m.stem_conv(re, im)))
    assert re.shape == (2, 32, 128)
    expected = [(32, 64), (48, 32), (64, 16)]
    for blk, (c, length) in zip(m.blocks, expected):
        re, im = blk(re, im)
        assert re.shape == im.shape == (2, c, length)
    re, im = re.transpose(1, 2), im.transpose(1, 2)
    for blk in m.ssm:
        re, im = blk(re, im)
        assert re.shape == (2, 16, 64)
    assert m(x).shape == (2, 11)


@pytest.mark.parametrize("name", ["pe_cssmnet", "cdscnn", "mdscnet", "mamca"])
@pytest.mark.parametrize("num_classes", [10, 11])
def test_forward_backward(name, num_classes):
    torch.manual_seed(0)
    m = build_model(name, num_classes).train()
    x = torch.randn(8, 2, 128)
    y = torch.randint(0, num_classes, (8,))
    out = m(x)
    assert out.shape == (8, num_classes)
    loss = torch.nn.functional.cross_entropy(out, y)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad]
    assert all(g is not None for g in grads), "some parameter got no gradient"
    assert all(torch.isfinite(g).all() for g in grads), "NaN/Inf gradient"


def test_zero_input_is_finite():
    m = PECSSMNet(11).eval()
    out = m(torch.zeros(2, 2, 128))
    assert torch.isfinite(out).all()


def test_length_1024():
    m = PECSSMNet(24).eval()
    assert m(torch.randn(2, 2, 1024)).shape == (2, 24)
