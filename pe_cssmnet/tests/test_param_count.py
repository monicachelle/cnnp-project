"""Parameter budget: PE-CSSMNet must be about 39k and never above 80k (handoff section 5).

Run:  python -m pytest tests -q
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import build_model, count_params  # noqa: E402

TABLE = {  # handoff table, approximate parameters per part
    "stem": 500, "pe_cdsc_1": 2_400, "pe_cdsc_2": 6_500, "pe_cdsc_3": 12_800, "pe_cssm": 7_900, "classifier": 700,
}


def test_total_budget():
    for m_classes in (10, 11, 24):
        n = count_params(build_model("pe_cssmnet", m_classes))
        assert n <= 80_000, f"{n} parameters is above the 80k limit"
    n11 = count_params(build_model("pe_cssmnet", 11))
    assert 35_000 <= n11 <= 43_000, f"expected about 39k, got {n11}"


def test_parts_match_table():
    m = build_model("pe_cssmnet", 11)
    parts = {
        "stem": sum(count_params(x) for x in (m.stem_conv, m.stem_norm, m.stem_act)),
        "pe_cdsc_1": count_params(m.blocks[0]), "pe_cdsc_2": count_params(m.blocks[1]),
        "pe_cdsc_3": count_params(m.blocks[2]), "pe_cssm": count_params(m.ssm[0]),
        "classifier": count_params(m.classifier),
    }
    for k, expected in TABLE.items():
        assert abs(parts[k] - expected) <= 0.1 * expected + 100, f"{k}: {parts[k]} vs about {expected}"


def test_cdscnn_unchanged_size():
    assert count_params(build_model("cdscnn", 11)) == 335_054      # same as the base-paper reproduction


def test_baseline_sizes():
    assert count_params(build_model("mdscnet", 11)) == 47_691      # paper: 47,739 (details not published)
    assert count_params(build_model("mamca", 11)) == 30_411        # = official MAMCA code, RML2016 settings
