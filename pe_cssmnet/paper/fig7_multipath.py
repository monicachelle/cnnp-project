"""
F7 - Accuracy under multipath fading (RadioML2016.10a and 10b).

Profiles: no fading; flat Rayleigh (1 tap = random complex gain); 3-tap (tau = 1 sample) and
5-tap (tau = 2 samples) exponential-power Rayleigh channels; fixed channel seed 2026.
Bar = mean of 3 seeds, error bar = +-1 std, value written above every bar.
The y-axis starts at 0 so bar heights are proportional; CDSCNN+aug is hatched (control, 10a only).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import common as c
import robust_data as rd


def main():
    c.setup_style()
    data = rd.load()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9), sharey=True)
    for i, ds in enumerate(("rml2016a", "rml2016b")):
        ax = axes[i]
        ms = rd.models_in(data, ds)
        n = len(ms)
        w = 0.8 / n
        g = np.arange(len(rd.PATHS))
        for j, m in enumerate(ms):
            mu = np.array([data[(ds, m, "multipath", p)][0] for p in rd.PATHS])
            sd = np.array([data[(ds, m, "multipath", p)][1] for p in rd.PATHS])
            xs = g - 0.4 + w * (j + 0.5)
            ax.bar(xs, mu, w * 0.92, color=c.MODEL[m]["color"], alpha=1.0 if m == "pe" else 0.85,
                   edgecolor="#333333", lw=0.4, yerr=sd, error_kw=dict(lw=0.6, capsize=1.2, capthick=0.6),
                   zorder=3, hatch="//" if m == "aug" else None)
            for xv, v, e in zip(xs, mu, sd):
                ax.text(xv, v + e + 0.6, f"{v:.1f}", ha="center", va="bottom", rotation=90, fontsize=5.8,
                        fontweight="bold" if m == "pe" else "normal", color="#111111")
        ax.set_xticks(g)
        ax.set_xticklabels(rd.PATH_LABELS, fontsize=7.5)
        ax.set_ylim(0, 80)
        ax.set_yticks(range(0, 81, 10))
        ax.grid(axis="x", visible=False)
        if i == 0:
            ax.set_ylabel("Accuracy (%)")
        ax.text(0.5, -0.17, f"({'ab'[i]}) {dict(c.DATASETS)[ds]}", transform=ax.transAxes, ha="center",
                va="top", fontsize=8.5)
    hs = [Patch(fc=c.MODEL[m]["color"], ec="#333333", lw=0.4, hatch="//" if m == "aug" else None,
                label=c.MODEL[m]["label"] + (" (10a only)" if m == "aug" else "")) for m in c.MODEL]
    fig.legend(handles=hs, loc="upper center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, 1.0), borderpad=0.35)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.0)
    c.save(fig, "F7_multipath")


if __name__ == "__main__":
    main()
