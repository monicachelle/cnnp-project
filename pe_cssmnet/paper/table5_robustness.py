"""
T5 - Robustness to channel impairments (RadioML2016.10a and 10b, full test sets for 10a, 25% for 10b),
from runs/robustness/robustness.csv (eval/robustness.py). Mean over 3 seeds; worst phase = mean over seeds of
the lowest accuracy among the 13 angles 0-180 deg; drop = worst phase - clean; spread = max - min over angles.
Best value per column and dataset in bold (c.CONTROLS are not ranked).
"""
import common as c
import robust_data as rd
import tablewriter as tw

COLS = [("clean", "Clean"), ("worst", "Worst\nphase"), ("drop", "Drop\n(phase)"), ("spread", "Spread\nover φ"),
        ("rand", "Random\nphase"), ("cfo1", "CFO\n1e-3"), ("cfo2", "CFO\n2e-3"), ("cfo5", "CFO\n5e-3"),
        ("cfo10", "CFO\n1e-2"), ("flat", "Flat\nfading"), ("t3", "3-tap\nRayleigh"), ("t5", "5-tap\nRayleigh")]


def main():
    data = rd.load()
    rows = []
    for di, ds in enumerate(("rml2016a", "rml2016b")):
        vals = {}
        for m in rd.models_in(data, ds):
            g = lambda t, v: data[(ds, m, t, v)][0]
            clean = g("phase_deg", "0")
            vals[m] = dict(clean=clean, worst=g("phase_worst", "-"), drop=g("phase_worst", "-") - clean,
                           spread=g("phase_spread", "-"), rand=g("phase_deg", "random"), cfo1=g("cfo", "0.001"),
                           cfo2=g("cfo", "0.002"), cfo5=g("cfo", "0.005"), cfo10=g("cfo", "0.01"),
                           flat=g("multipath", "flat"), t3=g("multipath", "3tap"), t5=g("multipath", "5tap"))
        ranked = [m for m in vals if m not in c.CONTROLS]
        best = {k: (min if k == "spread" else max)(vals[m][k] for m in ranked) for k, _ in COLS}
        for j, (m, v) in enumerate(vals.items()):
            cells = [dict(c.DATASETS)[ds] if j == 0 else "", c.MODEL[m]["label"] + c.CONTROLS.get(m, "")]
            for k, _ in COLS:
                t = f"{v[k]:+.2f}" if k == "drop" else f"{v[k]:.2f}"
                cells.append({"t": t, "b": m not in c.CONTROLS and abs(v[k] - best[k]) < 1e-9})
            opts = {}
            if m == "pe":
                opts["_shade"] = True
            if j == 0 and di:
                opts["_rule"] = True
            rows.append(cells + ([opts] if opts else []))
    tw.write("T5_robustness",
             "TABLE V. Accuracy (%) under phase rotation, carrier frequency offset and multipath fading",
             ["Dataset", "Method"] + [h for _, h in COLS], rows,
             notes="Mean of 3 seeds. Phase: test signals rotated by φ = 0°, 15°, ..., 180° (and a random φ per signal). "
                   "CFO in cycles/sample. Fading: random complex gain (flat) or exponential-power Rayleigh channels with "
                   "3 (τ = 1 sample) and 5 (τ = 2 samples) taps, channel seed 2026. Impairments are applied before RMS "
                   "normalisation. RadioML2016.10b: 25% stratified sample of the test set (60,000 signals). "
                   "† CDSCNN trained with random-phase augmentation; ‡ PE-CSSMNet trained with knowledge distillation "
                   "(teacher: CDSCNN+aug). Both are controls and not ranked. Bold = best.")


if __name__ == "__main__":
    main()
