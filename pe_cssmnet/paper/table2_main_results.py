"""
T2 - Main results on the four datasets: mean ± sample std over the 3 seeds.
Columns: OA, macro precision / recall / F1, Cohen's kappa (from the saved predictions), accuracy at
SNR >= 0 and < 0 dB, peak accuracy of the seed-averaged SNR curve (and its SNR), minimum validation loss,
parameters. Best value per dataset in bold, second best underlined (c.CONTROLS are not ranked).
"""
import numpy as np
from sklearn.metrics import cohen_kappa_score

import common as c
import tablewriter as tw

METRICS = [("oa", "OA\n(%)", True), ("prec", "Precision\n(%)", True), ("rec", "Recall\n(%)", True),
           ("f1", "Macro-F1\n(%)", True), ("kappa", "Cohen's κ\n(%)", True), ("ge0", "Acc. SNR ≥ 0\n(%)", True),
           ("lt0", "Acc. SNR < 0\n(%)", True), ("peak", "Peak acc.\n(%) @ SNR", True),
           ("vloss", "Min. val.\nloss", False), ("params", "Params", None)]


def collect():
    rows = []
    for ds, dname in c.DATASETS:
        for m in c.MODEL:
            if not c.available(m, ds):
                continue
            v = {k: [] for k, *_ in METRICS}
            curves = []
            for s in c.SEEDS:
                r = c.results(m, ds, s)
                p, y, _ = c.preds(m, ds, s)
                v["oa"].append(r["overall_acc"]); v["prec"].append(r["macro_precision"])
                v["rec"].append(r["macro_recall"]); v["f1"].append(r["macro_f1"])
                v["kappa"].append(100 * cohen_kappa_score(y, p))
                v["ge0"].append(r["avg_acc_snr_ge0"]); v["lt0"].append(r["avg_acc_snr_lt0"])
                v["vloss"].append(r["best_val_loss"]); v["params"].append(r["params"])
                keys = sorted(r["acc_per_snr"], key=int)
                curves.append([r["acc_per_snr"][k] for k in keys])
            mc = np.mean(curves, 0)
            j = int(mc.argmax())
            row = {"ds": ds, "dataset": dname, "key": m}
            for k, *_ in METRICS:
                if k == "peak":
                    row[k] = (mc[j], np.std([cv[j] for cv in curves], ddof=1), int(keys[j]))
                elif k == "params":
                    row[k] = (v[k][0], 0)
                else:
                    row[k] = c.mean_std(v[k])
            rows.append(row)
    for ds, _ in c.DATASETS:
        grp = [r for r in rows if r["ds"] == ds and r["key"] not in c.CONTROLS]
        for k, _, hib in METRICS:
            if hib is None:
                continue
            order = sorted(grp, key=lambda r: r[k][0], reverse=hib)
            for r in grp:
                r.setdefault("rank", {})[k] = order.index(r)
    return rows


def fmt(r, k):
    v = r[k]
    if k == "params":
        return f"{v[0] / 1e3:.1f}k"
    if k == "peak":
        return f"{v[0]:.2f} ± {v[1]:.2f} @{v[2]} dB"
    if k == "vloss":
        return f"{v[0]:.4f} ± {v[1]:.4f}"
    return f"{v[0]:.2f} ± {v[1]:.2f}"


def main():
    rows = collect()
    out = []
    for i, r in enumerate(rows):
        first = i == 0 or rows[i - 1]["ds"] != r["ds"]
        cells = [r["dataset"] if first else "", c.MODEL[r["key"]]["label"] + c.CONTROLS.get(r["key"], "")]
        for k, *_ in METRICS:
            rk = r.get("rank", {}).get(k)
            cells.append({"t": fmt(r, k), "b": rk == 0, "u": rk == 1})
        opts = {}
        if r["key"] == "pe":
            opts["_shade"] = True
        if first and i > 0:
            opts["_rule"] = True
        out.append(cells + ([opts] if opts else []))
    tw.write("T2_main_results",
             "TABLE II. Performance comparison on four benchmark datasets (mean ± standard deviation over 3 seeds)",
             ["Dataset", "Method"] + [lab for _, lab, _ in METRICS], out,
             notes="Bold = best, underlined = second best per dataset. † CDSCNN+aug (CDSCNN trained with random-phase "
                   "augmentation) is a control and is not ranked. ‡ PE-CSSMNet+KD: the same network trained with knowledge "
                   "distillation from CDSCNN+aug or CDSCNN; the baselines were not distilled, so it is not ranked. OA = overall accuracy over all SNRs; "
                   "recall equals OA because every test class is balanced. Peak acc. = highest per-SNR accuracy of the "
                   "seed-averaged curve and the SNR where it occurs. Shaded = proposed model.")


if __name__ == "__main__":
    main()
