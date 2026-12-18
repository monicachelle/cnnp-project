"""
F6 - Accuracy under carrier frequency offset (CFO), RadioML2016.10a and 10b.

Test signal r[k] is multiplied by exp(j*2*pi*f*k), f in cycles/sample (0 ... 1e-2), before RMS
normalisation. The x-axis is categorical (equally spaced, roughly logarithmic offsets).
Line = mean of 3 seeds, band = +-1 std; the legend gives every model's accuracy at f = 5e-3 and 1e-2.
"""
import numpy as np
import matplotlib.pyplot as plt

import common as c
import robust_data as rd


def main():
    c.setup_style()
    data = rd.load()
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 5.0), sharex=True)
    x = np.arange(len(rd.CFOS))
    for i, ds in enumerate(("rml2016a", "rml2016b")):
        ax = axes[i]
        ms = rd.models_in(data, ds)
        for m in [k for k in ms if k != "pe"] + ["pe"]:
            mu = np.array([data[(ds, m, "cfo", f)][0] for f in rd.CFOS])
            sd = np.array([data[(ds, m, "cfo", f)][1] for f in rd.CFOS])
            ax.fill_between(x, mu - sd, mu + sd, color=c.MODEL[m]["color"], alpha=0.15, lw=0)
            ax.plot(x, mu, label=f"{c.MODEL[m]['label']}:  {mu[6]:.1f} / {mu[7]:.1f}", **c.line_style(m))
        ax.set_ylim(15, 70)
        ax.set_xlim(-0.3, 7.9)
        ax.set_ylabel("Accuracy (%)")
        h, l = ax.get_legend_handles_labels()
        order = [next(j for j, t in enumerate(l) if t.startswith(c.MODEL[m]["label"] + ":")) for m in c.MODEL if m in ms]
        ax.legend([h[j] for j in order], [l[j] for j in order], loc="lower left", fontsize=6.6, handlelength=2.4,
                  labelspacing=0.2, borderpad=0.3, title="Model:  acc. (%) at $f$ = 5e-3 / 1e-2", title_fontsize=6.6)
        ax.text(0.5, -0.13 if i == 0 else -0.29, f"({'ab'[i]}) {dict(c.DATASETS)[ds]}", transform=ax.transAxes,
                ha="center", va="top", fontsize=8.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(rd.CFO_LABELS)
    axes[1].set_xlabel("Normalised CFO $f$ (cycles/sample)")
    fig.tight_layout(h_pad=2.0)
    c.save(fig, "F6_cfo")


if __name__ == "__main__":
    main()
