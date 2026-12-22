"""
T6 - Ablation / design evolution on RadioML2016.10a: what each design change contributes.
Every row is a trained configuration (mean ± std over the seeds that exist; n = number of seeds).
The old-design seed 0 was trained on the laptop GPU (7 Dec); all other runs on Tesla T4.
"""
import numpy as np
import yaml

import common as c
import tablewriter as tw

ROWS = [  # prefix, name, normalisation, pooling / head
    ("pe_cssmnet",      "Old design (handoff)",  "per-time-step channel RMS", "|mean_t z|, linear"),
    ("pe_cssmnet_w1",   "Old design, w1",        "per-time-step channel RMS", "|mean_t z|, linear"),
    ("pe_cssmnet_w3",   "Old design, w3",        "per-time-step channel RMS", "|mean_t z|, linear"),
    ("pe_cssmnet_w4",   "Old design, w4",        "per-time-step channel RMS", "|mean_t z|, linear"),
    ("pe_cssmnet_wmax", "Old design, wmax",      "per-time-step channel RMS", "|mean_t z|, linear"),
    ("pe_cssmnet_v2",   "v2",                    "per-signal (sequence) scale", "5 invariant stats, MLP"),
    ("pe_cssmnet_v2b",  "v2b (final)",           "batch-statistics magnitude", "5 invariant stats, MLP"),
    ("pe_cssmnet_v2bw", "v2b, wider",            "batch-statistics magnitude", "5 invariant stats, MLP"),
    ("pe_cssmnet_v2b_nossm", "v2b without PE-CSSM", "batch-statistics magnitude", "5 invariant stats, MLP"),
    ("pe_cssmnet_v3",   "v2b + multi-scale blocks", "batch-statistics magnitude", "5 invariant stats, MLP"),
    ("pe_cssmnet_v2b_kd", "v2b + distillation",  "batch-statistics magnitude", "5 invariant stats, MLP"),
    ("pe_cssmnet_v3_kd", "v2b + multi-scale + distillation", "batch-statistics magnitude", "5 invariant stats, MLP"),
    ("cdscnn",          "CDSCNN",                "complex batch norm (whitening)", "complex FC, modulus"),
    ("cdscnn_aug",      "CDSCNN + phase aug.",   "complex batch norm (whitening)", "complex FC, modulus"),
]
DS = "rml2016a"


def main():
    base = None
    ref = np.mean([c.results("pe", DS, s)["overall_acc"] for s in c.SEEDS])      # v2b, the final model
    rows = []
    for prefix, name, norm, head in ROWS:
        rs = []
        for s in c.SEEDS:
            try:
                rs.append(c.results(None, DS, s, prefix=prefix))
            except FileNotFoundError:
                pass
        if not rs:
            continue
        with open(c.run_dir(None, DS, int(rs[0]["seed"]), prefix) + "/config_used.yaml", encoding="utf-8") as f:
            ch = yaml.safe_load(f)["config"]["model"].get("channels", "–")
        oa = c.mean_std([r["overall_acc"] for r in rs])
        ge = c.mean_std([r["avg_acc_snr_ge0"] for r in rs])
        lt = c.mean_std([r["avg_acc_snr_lt0"] for r in rs])
        if base is None:
            base = oa[0]
        n = len(rs)
        f = (lambda v: f"{v[0]:.2f} ± {v[1]:.2f}") if n > 1 else (lambda v: f"{v[0]:.2f}")
        cells = [name, norm, head, str(ch).replace(" ", ""), f"{rs[0]['params'] / 1e3:.1f}k", str(n),
                 {"t": f(oa), "b": prefix == "pe_cssmnet_v2b"}, f(ge), f(lt), f"{oa[0] - base:+.2f}", f"{oa[0] - ref:+.2f}"]
        opts = {"_shade": True} if prefix == "pe_cssmnet_v2b" else {}
        if prefix in ("pe_cssmnet_v2", "pe_cssmnet_v2b_nossm", "cdscnn"):
            opts["_rule"] = True
        rows.append(cells + ([opts] if opts else []))
    tw.write("T6_ablation", "TABLE VI. Ablation and design evolution on RadioML2016.10a",
             ["Variant", "Normalisation", "Pooling / head", "Channels", "Params", "n", "OA (%)",
              "Acc. SNR ≥ 0 (%)", "Acc. SNR < 0 (%)", "Δ vs old\n(pp)", "Δ vs v2b\n(pp)"], rows,
             notes="n = number of seeds (mean ± std when n > 1). Widening the old design (up to the size of CDSCNN) "
                   "gains at most 1 point; replacing the per-time-step normalisation (which removes the amplitude "
                   "envelope) and the |mean| pooling by magnitude batch statistics and 5 phase-invariant statistics "
                   "gains 3.7 points at 59.5k parameters. Removing the two PE-CSSM blocks costs 2.8 points. "
                   "Multi-scale blocks: two residual blocks with dilations 1, 2, 4 before the third PE-CDSC block. "
                   "Distillation: teacher CDSCNN + phase aug. of the same seed, weight 0.5, temperature 2. Old-design seed 0 trained on a laptop GPU, all others on Tesla T4.")


if __name__ == "__main__":
    main()
