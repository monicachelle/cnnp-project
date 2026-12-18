"""
F4 - t-SNE of the learned features (as in the CDSCNN paper, Fig. 5), RadioML2016.10a test set, seed 0.

Rows: PE-CSSMNet (ours) and CDSCNN; columns: SNR = -4 dB and 18 dB (2,200 test signals each).
Features = input of the final linear layer of each model (computed in step2_features.py).
Each class has its own colour AND marker shape (readable in grey-scale print).
The silhouette score (in the original feature space, true classes; higher = better separated clusters)
is printed in every panel. t-SNE axes have no units, so they are not labelled.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import common as c

COLORS = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7",
          "#000000", "#999999", "#8C510A", "#7B3294"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h"]


def main():
    c.setup_style()
    d = np.load(c.OUT + "/features_tsne.npz", allow_pickle=True)
    classes = list(d["classes"])
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 6.6))
    for r, m in enumerate(("pe", "cdscnn")):
        for k, s in enumerate((-4, 18)):
            ax = axes[r, k]
            emb, y, sil = d[f"{m}_{s}_emb"], d[f"{m}_{s}_y"], float(d[f"{m}_{s}_sil"])
            for j in range(len(classes)):
                sel = y == j
                ax.scatter(emb[sel, 0], emb[sel, 1], s=5, c=COLORS[j], marker=MARKERS[j], lw=0.15,
                           edgecolors="white", alpha=0.85, rasterized=True)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.set_title(f"({'abcd'[2 * r + k]}) {c.MODEL[m]['label']},  SNR = {s} dB", fontsize=8.5, pad=3)
            ax.text(0.02, 0.02, f"silhouette = {sil:.3f}", transform=ax.transAxes, fontsize=7,
                    bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="#999999", lw=0.5))
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
    hs = [Line2D([], [], ls="", marker=MARKERS[j], color=COLORS[j], mec="white", mew=0.3, ms=6) for j in range(len(classes))]
    fig.legend(hs, classes, loc="lower center", ncol=11, fontsize=7.5, handletextpad=0.1, columnspacing=0.9,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.0, w_pad=0.6)
    c.save(fig, "F4_tsne_10a")


if __name__ == "__main__":
    main()
