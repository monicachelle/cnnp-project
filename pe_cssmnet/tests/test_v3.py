"""Tests for PE-CSSMNet v3 and distillation (22 Dec 2026). Run:  python -m pytest tests -q"""
import glob
import os
import sys

import pytest
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from distill import kd_loss, load_teacher  # noqa: E402
from models import build_model, count_params  # noqa: E402
from models.complex_layers import rotate  # noqa: E402
from models.pe_cssmnet_v3 import PEMSBlock  # noqa: E402

NEW = {"pe_cssmnet_v3_rml2016a": 71_819, "pe_cssmnet_v3_kd_rml2016a": 71_819,
       "pe_cssmnet_v2b_kd_rml2016a": 59_531, "pe_cssmnet_v2b_kd_rml22": 59_531, "pe_cssmnet_v2b_nossm_rml2016a": 43_659}


def from_config(name, classes=11):
    with open(os.path.join(ROOT, "configs", name + ".yaml"), encoding="utf-8") as f:
        m = dict(yaml.safe_load(f)["model"])
    return build_model(m.pop("name"), classes, **m)


@pytest.mark.parametrize("train", [True, False])
def test_ms_block_equivariant(train):
    torch.manual_seed(0)
    b = PEMSBlock(48).double().train(train)
    re, im = torch.randn(4, 48, 32).double(), torch.randn(4, 48, 32).double()
    out = b(re, im)
    assert out[0].shape == re.shape
    for phi in (0.3, 2.0, 4.4):
        a, e = b(*rotate(re, im, phi)), rotate(*out, phi)
        if train:                       # running average changes, but the batch statistics used here do not
            assert torch.allclose(a[0], e[0], atol=1e-10) and torch.allclose(a[1], e[1], atol=1e-10)
        else:
            assert max((a[0] - e[0]).abs().max(), (a[1] - e[1]).abs().max()) < 1e-10


@pytest.mark.parametrize("name", NEW)
def test_configs(name):
    torch.manual_seed(0)
    m = from_config(name)
    assert count_params(m) == NEW[name]
    m(torch.randn(16, 2, 128)).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    m = m.double().eval()
    x = torch.randn(3, 2, 128).double()
    r, i = rotate(x[:, 0], x[:, 1], 2.0)
    assert (m(x) - m(torch.stack([r, i], 1))).abs().max() < 1e-9


def test_other_datasets():
    m = build_model("pe_cssmnet_v3", 24)
    assert m(torch.randn(2, 2, 1024)).shape == (2, 24)


def test_kd_loss():
    s, y = torch.randn(8, 11), torch.randint(0, 11, (8,))
    ce = torch.nn.functional.cross_entropy(s, y)
    assert torch.allclose(kd_loss(s, s, ce, 0.5, 2.0), 0.5 * ce, atol=1e-6)      # teacher = student -> KL = 0
    assert torch.allclose(kd_loss(s, torch.randn(8, 11), ce, 0.0, 2.0), ce)      # alpha 0 -> plain training


@pytest.mark.parametrize("folder,dataset", [("cdscnn_aug_rml2016a", "rml2016a"), ("cdscnn_rml22", "rml22"),
                                            ("cdscnn_rml2018", "rml2018"), ("cdscnn_rml2016b", "rml2016b")])
def test_teachers(folder, dataset):
    files = sorted(glob.glob(os.path.join(ROOT, "teachers", folder, "seed*.pt")))
    assert len(files) == 3
    for s, p in enumerate(files):
        c = torch.load(p, map_location="cpu", weights_only=True)["classes"]
        load_teacher(p, dataset, s, c, "cpu")
        with pytest.raises(ValueError):
            load_teacher(p, dataset, s + 1, c, "cpu")             # wrong seed must be refused
        with pytest.raises(ValueError):
            load_teacher(p, "another_dataset", s, c, "cpu")              # wrong dataset must be refused
