"""Tests for the ablation options and the CDSCNN + teacher configs (25 Dec 2026)."""
import os
import sys

import pytest
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import build_model, count_params  # noqa: E402
from models.complex_layers import rotate  # noqa: E402


def cfg(name):
    with open(os.path.join(ROOT, "configs", name + ".yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def rotation_change(m):
    x = torch.randn(3, 2, 128).double()
    r, i = rotate(x[:, 0], x[:, 1], 2.0)
    return (m(x) - m(torch.stack([r, i], 1))).abs().max().item()


@pytest.mark.parametrize("name,params", [("pe_cssmnet_v2b_crelu_rml2016a", 59_355), ("pe_cssmnet_v2b_realssm_rml2016a", 62_091)])
def test_ablation_breaks_phase(name, params):
    torch.manual_seed(0)
    c = dict(cfg(name)["model"])
    m = build_model(c.pop("name"), 11, **c)
    assert count_params(m) == params
    m(torch.randn(16, 2, 128)).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert rotation_change(m.double().eval()) > 1e-4               # the guarantee is really gone


def test_only_one_part_changed():
    base = cfg("pe_cssmnet_v2b_rml2016a")
    for name, key in (("pe_cssmnet_v2b_crelu_rml2016a", "act"), ("pe_cssmnet_v2b_realssm_rml2016a", "memory")):
        c = cfg(name)
        c["model"].pop(key)
        assert c == base


@pytest.mark.parametrize("ds", ["rml2016a", "rml2018"])
def test_cdscnn_teacher_same_as_method_b(ds):
    c = cfg(f"cdscnn_kd_{ds}")
    assert c["train"] == cfg(f"pe_cssmnet_v2b_kd_{ds}")["train"]
    assert c["model"]["name"] == "cdscnn" and c["model"]["num_blocks"] == 7


def test_mdscnet_v2_matches_paper_counts():
    assert count_params(build_model("mdscnet_v2", 11)) == 47_739
    assert count_params(build_model("mdscnet_v2", 11, dilations_ms=[1])) == 43_483
    for length, n in ((128, 11), (1024, 24)):
        m = build_model("mdscnet_v2", n)
        m(torch.randn(4, 2, length)).sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


@pytest.mark.parametrize("name,params", [("pe_cssmnet_v2b_norot_rml2016a", 59_531), ("pe_cssmnet_v2b_amp_rml22", 79_793)])
def test_invariant_variants(name, params):
    torch.manual_seed(0)
    c = dict(cfg(name)["model"])
    m = build_model(c.pop("name"), 11, **c)
    assert count_params(m) == params
    m(torch.randn(16, 2, 128)).sum().backward()
    if "norot" in name:
        assert all(b.omega.abs().max() == 0 and b.omega.grad is None for b in m.ssm)
    assert rotation_change(m.double().eval()) < 1e-9              # the guarantee is kept


def test_final_model_configs():
    """One model design on all datasets; the no-memory ablation differs only in ssm_blocks."""
    base = cfg("pe_cssmnet_v2b_amp_rml2016a")
    for ds, n, length, params in (("rml2016b", 10, 128, 79_728), ("rml22", 11, 128, 79_793), ("rml2018", 24, 1024, 80_638)):
        c = cfg(f"pe_cssmnet_v2b_amp_{ds}")
        assert c["dataset"] == ds and c["model"] == base["model"] and c["train"] == base["train"]
        k = dict(c["model"])
        m = build_model(k.pop("name"), n, **k)
        assert count_params(m) == params and m(torch.randn(2, 2, length)).shape == (2, n)
    for ds in ("rml2016a", "rml22"):
        c = cfg(f"pe_cssmnet_v2b_amp_nossm_{ds}")
        assert c["dataset"] == ds and c["model"] == dict(base["model"], ssm_blocks=0)
        k = dict(c["model"])
        m = build_model(k.pop("name"), 11, **k)
        assert count_params(m) == 63_921 and rotation_change(m.double().eval()) < 1e-9


@pytest.mark.parametrize("name,params,safe", [("amp_rml2016b", 79_793, True), ("amp_rml2018", 79_793, True),
                                              ("amp_nossm_rml2016a", 63_921, True), ("amp_nossm_rml22", 63_921, True),
                                              ("amp_crelu_rml2016a", 79_617, False), ("amp_realssm_rml2016a", 82_353, False)])
def test_final_model_and_its_ablations(name, params, safe):
    torch.manual_seed(0)
    full = cfg("pe_cssmnet_v2b_" + name)
    c = dict(full["model"])
    m = build_model(c.pop("name"), 11, **c)
    assert count_params(m) == params
    m(torch.randn(16, 2, 128)).sum().backward()
    assert (rotation_change(m.double().eval()) < 1e-9) == safe
    ref = cfg("pe_cssmnet_v2b_amp_rml22")                          # nothing differs except the intended option
    diff = {k for k in {**full["model"], **ref["model"]} if full["model"].get(k) != ref["model"].get(k)}
    assert diff == ({"ssm_blocks"} if "nossm" in name else {"act"} if "crelu" in name else {"memory"} if "real" in name else set())
    assert full["train"] == ref["train"] == {}
