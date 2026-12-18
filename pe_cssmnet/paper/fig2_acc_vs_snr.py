"""
F2 - Classification accuracy vs SNR on the four datasets.
Every curve = mean of the 3 seeds, shaded band = +-1 std over seeds. Zoom inset on the high-SNR plateau
(placed in an empty region of each panel); the dotted rectangle marks the zoomed area.
"""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import common as c

c.setup_style()
# per panel: inset box (axes fraction) and position of the overall-accuracy box
LAYOUT = {"rml2016a": dict(ins=[0.50, 0.07, 0.47, 0.42], oa="upper left"),
          "rml2016b": dict(ins=[0.50, 0.07, 0.47, 0.42], oa="upper left"),
          "rml22":    dict(ins=[0.50, 0.07, 0.47, 0.42], oa="upper left"),
          "rml2018":  dict(ins=[0.075, 0.43, 0.25, 0.40], oa="lower right", z0=10)}


style_kw = c.line_style


fig, axes = plt.subplots(2, 2, figsize=(7.16, 6.1))
for i, (ds, title) in enumerate(c.DATASETS):
    ax = axes.flat[i]; lay = LAYOUT[ds]
    curves = {}
    for m in c.MODEL:
        if not c.available(m, ds):
            continue
        per = [c.results(m, ds, s)["acc_per_snr"] for s in c.SEEDS]
        snrs = sorted(int(k) for k in per[0])
        a = np.array([[p[str(k)] for k in snrs] for p in per])
        oa = np.mean([c.results(m, ds, s)["overall_acc"] for s in c.SEEDS])
        curves[m] = (np.array(snrs), a.mean(0), a.std(0, ddof=1), oa)
    order = [m for m in c.MODEL if m in curves and m != "pe"] + ["pe"]
    for m in order:
        x, mu, sd, _ = curves[m]
        ax.fill_between(x, mu - sd, mu + sd, color=c.MODEL[m]["color"], alpha=0.18, lw=0)
        ax.plot(x, mu, **style_kw(m))
    x0 = curves["pe"][0]; xmax = x0.max()
    step = 4 if xmax <= 20 else 5
    ax.set_xlim(-21, xmax + 1); ax.set_xticks(np.arange(-20, xmax + 1, step))
    ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 10))
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Accuracy (%)")
    ax.text(0.5, -0.19, f"({'abcd'[i]}) {title}", transform=ax.transAxes, ha="center", va="top", fontsize=9)
    # overall-accuracy box (marker + value), ours first
    hs = [Line2D([], [], **{k: v for k, v in style_kw(m).items() if k != "zorder"}) for m in c.MODEL if m in curves]
    ls = [f"{curves[m][3]:.2f}" for m in c.MODEL if m in curves]
    ax.legend(hs, ls, loc=lay["oa"], title="Overall acc. (%)", title_fontsize=7, fontsize=7,
              handlelength=2.4, borderpad=0.35, labelspacing=0.25, handletextpad=0.5)
    # zoom inset: SNR >= 0, y-range of the models within 15 points of the best
    z0 = lay.get("z0", 0)
    best = max(curves[m][1][curves[m][0] >= z0].mean() for m in curves)
    shown = [m for m in order if curves[m][1][curves[m][0] >= z0].mean() > best - 15]
    lo = min(curves[m][1][curves[m][0] >= z0].min() for m in shown)
    hi = max(curves[m][1][curves[m][0] >= z0].max() for m in shown)
    pad = (hi - lo) * 0.10 + 0.4
    y0, y1 = lo - pad, hi + pad
    ins = ax.inset_axes(lay["ins"])
    for m in shown:
        x, mu, sd, _ = curves[m]; sel = x >= z0
        ins.fill_between(x[sel], (mu - sd)[sel], (mu + sd)[sel], color=c.MODEL[m]["color"], alpha=0.18, lw=0)
        ins.plot(x[sel], mu[sel], **style_kw(m, small=True))
    ins.set_xlim(z0 - 0.6, xmax + 0.6); ins.set_ylim(y0, y1)
    ins.set_xticks(np.arange(z0, xmax + 1, step))
    ins.tick_params(labelsize=6.5, pad=1.5)
    ins.set_title(f"Zoom: SNR $\\geq$ {z0} dB" + ("" if len(shown) == len(order) else "\n(MAMCA off-scale)"),
                  fontsize=6.5, pad=2)
    for sp in ins.spines.values():
        sp.set_linewidth(0.5); sp.set_edgecolor("#666666")
    ax.add_patch(Rectangle((z0 - 0.6, y0), xmax - z0 + 1.2, y1 - y0, fill=False, ec="#666666", lw=0.6, ls=":", zorder=6))

# one shared legend for model identity
hs = [Line2D([], [], **{k: v for k, v in style_kw(m).items() if k != "zorder"}) for m in c.MODEL]
fig.legend(hs, [c.MODEL[m]["label"] + (" (10a only)" if m == "aug" else "") for m in c.MODEL],
           loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), handlelength=2.8, columnspacing=1.4,
           fontsize=8, borderpad=0.4)
fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=2.6, w_pad=1.2)
c.save(fig, "F2_accuracy_vs_snr")
