"""
F3 - Confusion matrices on RadioML2016.10a at SNR = -4 dB (as in the CDSCNN paper, Fig. 7).

Counts are summed over the 3 seeds (3 x 2,200 test signals at -4 dB) and normalised per true class
(rows sum to 100 %). The value of every cell is written inside it (empty = 0 %); text colour switches
to white on dark cells. Panel (f) = difference PE-CSSMNet minus CDSCNN in percentage points: on the
diagonal blue = ours classifies that class more often correctly; off the diagonal blue = ours makes that
confusion more often.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import common as c

DS, SNR = "rml2016a", -4
CMAP = LinearSegmentedColormap.from_list("seq_purple", ["#FFFFFF", "#DADAEB", "#9E9AC8", "#6A51A3", "#3F007D"])
DIV = LinearSegmentedColormap.from_list("div", ["#B2182B", "#F4A582", "#F7F7F7", "#92C5DE", "#2166AC"])


def confusion(m, snr):
    k = len(c.results(m, DS, 0)["classes"])
    cm = np.zeros((k, k))
    for s in c.SEEDS:
        p, y, sn = c.preds(m, DS, s)
        sel = sn == snr
        np.add.at(cm, (y[sel], p[sel]), 1)
    return 100 * cm / cm.sum(1, keepdims=True)


def draw(ax, mat, classes, cmap, norm, fmt, title, show_y):
    im = ax.imshow(mat, cmap=cmap, norm=norm)
    n = len(classes)
    for i in range(n):
        for j in range(n):
            v = mat[i, j]
            s = fmt(v)
            if s:
                ax.text(j, i, s, ha="center", va="center", fontsize=5.2,
                        color=c.text_color_on(cmap(norm(v))), fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(n))
    ax.set_xticklabels(classes, rotation=90, fontsize=6)
    ax.set_yticks(range(n))
    ax.set_yticklabels(classes if show_y else [], fontsize=6)
    ax.set_xlabel("Predicted label", fontsize=7, labelpad=1)
    if show_y:
        ax.set_ylabel("True label", fontsize=7, labelpad=1)
    ax.set_title(title, fontsize=7.5, pad=3)
    ax.grid(False)
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
    return im


def main():
    c.setup_style()
    classes = c.results("pe", DS, 0)["classes"]
    keys = [m for m in c.MODEL if c.available(m, DS) and m != "kd"]     # 5 panels + difference
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 5.35))
    from matplotlib.colors import Normalize
    seq = Normalize(0, 100)
    mats = {}
    for k, (m, ax) in enumerate(zip(keys, axes.flat)):
        mats[m] = confusion(m, SNR)
        acc = np.mean([np.mean(c.preds(m, DS, s)[0][c.preds(m, DS, s)[2] == SNR] ==
                               c.preds(m, DS, s)[1][c.preds(m, DS, s)[2] == SNR]) * 100 for s in c.SEEDS])
        im1 = draw(ax, mats[m], classes, CMAP, seq, lambda v: f"{v:.0f}" if v >= 1 else "",
                   f"({'abcdef'[k]}) {c.MODEL[m]['label']}  —  acc. {acc:.2f}%", show_y=(k % 3 == 0))
    diff = mats["pe"] - mats["cdscnn"]
    lim = max(5, np.abs(diff).max())
    dn = TwoSlopeNorm(0, -lim, lim)
    ax = axes.flat[5]
    im2 = draw(ax, diff, classes, DIV, dn, lambda v: f"{v:+.0f}" if abs(v) >= 1 else "",
               "(f) Difference: PE-CSSMNet − CDSCNN", show_y=False)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.16, top=0.955, wspace=0.08, hspace=0.42)
    cb1 = fig.add_axes([0.10, 0.045, 0.50, 0.014])
    fig.colorbar(im1, cax=cb1, orientation="horizontal").set_label("Share of the true class (%)  —  panels (a)–(e)", fontsize=7)
    cb2 = fig.add_axes([0.68, 0.045, 0.30, 0.014])
    fig.colorbar(im2, cax=cb2, orientation="horizontal").set_label("Difference (percentage points)  —  panel (f)", fontsize=7)
    for cb in (cb1, cb2):
        cb.tick_params(labelsize=6.5, length=2)
    c.save(fig, "F3_confusion_10a_m4dB")


if __name__ == "__main__":
    main()
