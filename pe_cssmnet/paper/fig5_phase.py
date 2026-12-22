"""
F5 - Accuracy under carrier-phase rotation, 0-180 degrees in 15-degree steps (RadioML2016.10a and 10b).

Every test signal is multiplied by exp(j*phi) before the RMS normalisation (eval/robustness.py).
Line = mean of the 3 seeds, band = +-1 std. The value at the worst angle and the largest drop from
0 degrees are given in the legend. PE-CSSMNet is phase-invariant by construction -> a flat line.
"""
import numpy as np
import matplotlib.pyplot as plt

import common as c
import robust_data as rd


def main():
    c.setup_style()
    data = rd.load()
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.9), sharex=True)
    x = np.array([int(a) for a in rd.PHASES])
    for i, ds in enumerate(("rml2016a", "rml2016b")):
        ax = axes[i]
        lo, hi = 100, 0
        for m in [k for k in rd.models_in(data, ds) if k != "pe"] + ["pe"]:
            mu = np.array([data[(ds, m, "phase_deg", a)][0] for a in rd.PHASES])
            sd = np.array([data[(ds, m, "phase_deg", a)][1] for a in rd.PHASES])
            drop = mu.min() - mu[0]
            lab = f"{c.MODEL[m]['label']}:  worst {mu.min():.2f}  ({drop:+.2f})"
            ax.fill_between(x, mu - sd, mu + sd, color=c.MODEL[m]["color"], alpha=0.15, lw=0)
            ax.plot(x, mu, label=lab, **c.line_style(m))
            lo, hi = min(lo, (mu - sd).min()), max(hi, (mu + sd).max())
        ax.set_ylim(lo - 0.25 * (hi - lo), hi + (1.45 if ds == "rml2016a" else 0.95) * (hi - lo))
        ax.set_xlim(-5, 185)
        ax.set_xticks(range(0, 181, 30))
        ax.set_ylabel("Accuracy (%)")
        h, l = ax.get_legend_handles_labels()
        order = [l.index(next(t for t in l if t.startswith(c.MODEL[m]["label"] + ":"))) for m in c.MODEL if any(t.startswith(c.MODEL[m]["label"] + ":") for t in l)]
        ax.legend([h[j] for j in order], [l[j] for j in order], loc="upper center", ncol=1, fontsize=6.6,
                  title="Model:  worst-angle acc. (change from 0°)", title_fontsize=6.6,
                  handlelength=2.4, labelspacing=0.2, borderpad=0.3)
        ax.text(0.5, -0.13 if i == 0 else -0.27, f"({'ab'[i]}) {dict(c.DATASETS)[ds]}", transform=ax.transAxes,
                ha="center", va="top", fontsize=8.5)
    axes[1].set_xlabel("Phase rotation $\\phi$ (degrees)")
    fig.tight_layout(h_pad=2.0)
    c.save(fig, "F5_phase_rotation")


if __name__ == "__main__":
    main()
