"""
T3 - Statistical significance of PE-CSSMNet vs every baseline, per dataset.
T3b - the same tests for PE-CSSMNet trained with knowledge distillation (22 Dec 2026).

  ΔOA            = OA(ours) - OA(baseline), mean over 3 seeds, with the 95% Welch confidence interval
                   and Cohen's d (pooled standard deviation of the 3+3 runs).
  McNemar        = exact two-sided test on the SAME test signals for each seed (b = only ours correct,
                   c = only the baseline correct; b and c summed over the 3 seeds are shown);
                   reported p = the LARGEST of the 3 per-seed p-values (conservative).
  Wilcoxon (SNR) = signed-rank test over the SNR levels on the seed-averaged per-SNR accuracies
                   (20 to 26 paired values) - is ours consistently better/worse across SNR?
  Holm           = Holm-Bonferroni correction over all comparisons of the table, per test family.
  Verdict        = "better" / "worse" if both corrected tests have p < 0.05 and agree in sign, else "n.s.".
"""
import numpy as np
from scipy import stats

import common as c
import tablewriter as tw


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def pfmt(p):
    return "< 1e-10" if p < 1e-10 else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def compare(ours, skip, name, caption, who):
    comps = []
    for ds, dname in c.DATASETS:
        for b in c.MODEL:
            if b == ours or b in skip or not c.available(b, ds) or not c.available(ours, ds):
                continue
            oa_p = np.array([c.results(ours, ds, s)["overall_acc"] for s in c.SEEDS])
            oa_b = np.array([c.results(b, ds, s)["overall_acc"] for s in c.SEEDS])
            diff = oa_p.mean() - oa_b.mean()
            se = np.sqrt(oa_p.var(ddof=1) / 3 + oa_b.var(ddof=1) / 3)
            dof = se ** 4 / ((oa_p.var(ddof=1) / 3) ** 2 / 2 + (oa_b.var(ddof=1) / 3) ** 2 / 2) if se > 0 else 4
            half = stats.t.ppf(0.975, dof) * se
            sp = np.sqrt((oa_p.var(ddof=1) + oa_b.var(ddof=1)) / 2)
            d = diff / sp if sp > 0 else np.inf
            bs = cs = 0
            pmax = 0.0
            for s in c.SEEDS:
                pp, y, _ = c.preds(ours, ds, s)
                pb, yb, _ = c.preds(b, ds, s)
                assert np.array_equal(y, yb), "test sets differ"
                okp, okb = pp == y, pb == y
                bb, cc = int(np.sum(okp & ~okb)), int(np.sum(~okp & okb))
                bs, cs = bs + bb, cs + cc
                pmax = max(pmax, stats.binomtest(bb, bb + cc, 0.5).pvalue if bb + cc else 1.0)
            ra = [c.results(ours, ds, s)["acc_per_snr"] for s in c.SEEDS]
            rb = [c.results(b, ds, s)["acc_per_snr"] for s in c.SEEDS]
            keys = sorted(ra[0], key=int)
            ca = np.mean([[r[k] for k in keys] for r in ra], 0)
            cb = np.mean([[r[k] for k in keys] for r in rb], 0)
            w = stats.wilcoxon(ca, cb)
            wins = int(np.sum(ca > cb))
            comps.append(dict(ds=ds, dname=dname, b=b, diff=diff, lo=diff - half, hi=diff + half, d=d, bs=bs, cs=cs,
                              p_mc=pmax, p_w=w.pvalue, wins=wins, nsnr=len(keys)))
    for key in ("p_mc", "p_w"):
        adj = holm([x[key] for x in comps])
        for x, a in zip(comps, adj):
            x[key + "_h"] = a
    rows = []
    for i, x in enumerate(comps):
        first = i == 0 or comps[i - 1]["ds"] != x["ds"]
        sig = x["p_mc_h"] < 0.05 and x["p_w_h"] < 0.05
        verdict = ("better" if x["diff"] > 0 else "worse") if sig else "n.s."
        cells = [x["dname"] if first else "", f"vs {c.MODEL[x['b']]['label']}",
                 {"t": f"{x['diff']:+.2f}", "b": sig and x["diff"] > 0},
                 f"[{x['lo']:+.2f}, {x['hi']:+.2f}]", f"{x['d']:+.1f}",
                 f"{x['bs']:,} / {x['cs']:,}", pfmt(x["p_mc_h"]),
                 f"{x['wins']}/{x['nsnr']}", pfmt(x["p_w_h"]),
                 {"t": verdict, "b": verdict == "better"}]
        rows.append(cells + ([{"_rule": True}] if first and i else []))
    tw.write(name, caption,
             ["Dataset", "Comparison", "ΔOA\n(pp)", "95% CI of ΔOA\n(Welch)", "Cohen's\nd",
              "McNemar b / c\n(sum of 3 seeds)", "McNemar p\n(max seed, Holm)", "SNR levels\nours better",
              "Wilcoxon p\n(SNR, Holm)", "Verdict"], rows,
             notes=f"ΔOA = OA({who}) − OA(compared model) in percentage points. b = test signals only {who} "
                   "classifies correctly, c = only the compared model. McNemar: exact test per seed on identical test sets, "
                   "largest p of the 3 seeds. Wilcoxon: signed-rank test over the per-SNR accuracies (seed means). "
                   "Holm-Bonferroni correction over all rows per test. Verdict 'better'/'worse' when both corrected "
                   "p < 0.05; n.s. = not significant.")
    for x in comps:
        print(f"  {x['ds']:9s} vs {x['b']:7s} Δ {x['diff']:+.2f} [{x['lo']:+.2f},{x['hi']:+.2f}] "
              f"McN {pfmt(x['p_mc_h'])}  Wil {pfmt(x['p_w_h'])}  wins {x['wins']}/{x['nsnr']}")


def main():
    compare("pe", ("kd",), "T3_significance",
            "TABLE III. Statistical comparison of PE-CSSMNet with each baseline (3 seeds; Holm-corrected p-values)",
            "PE-CSSMNet")
    if c.available("kd", "rml2016a"):          # distilled model: own table, own Holm family (T3 is unchanged)
        print("  -- PE-CSSMNet + knowledge distillation")
        compare("kd", (), "T3b_significance_KD",
                "TABLE III(b). Statistical comparison of PE-CSSMNet with knowledge distillation (3 seeds)",
                "PE-CSSMNet+KD")


if __name__ == "__main__":
    main()
