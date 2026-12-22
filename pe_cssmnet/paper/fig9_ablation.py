"""
F9 - Design evolution / ablation of PE-CSSMNet on RadioML2016.10a (dot plot).

Each row is one variant: dot = mean overall accuracy, error bar = +-1 std (3 seeds) or a single seed
(hollow dot, 'n=1'). Parameter count is given in the label. Dashed vertical lines = CDSCNN and MDSCNet
(mean of 3 seeds). A dot plot is used instead of bars because the differences are small and a bar
must start at zero.
  Old design: per-time-step channel RMS norm + |mean| pooling (the handoff design), and wider versions
  v2:  per-signal norm + 5 phase-invariant statistics + 2-layer head
  v2b: batch-statistics magnitude norm + statistics head  (final model)
  Ablations of v2b (22 Dec 2026): without the memory blocks; with two multi-scale blocks;
  with knowledge distillation (teacher CDSCNN + random-phase augmentation, same seed); with both
"""
import numpy as np
import matplotlib.pyplot as plt

import common as c

VARIANTS = [  # (run prefix, label, group)
    ("pe_cssmnet",            "Old design (channel norm, |mean| pool)", "old"),
    ("pe_cssmnet_w1",         "Old design, wider w1",                   "old"),
    ("pe_cssmnet_w3",         "Old design, wider w3",                   "old"),
    ("pe_cssmnet_w4",         "Old design, wider w4",                   "old"),
    ("pe_cssmnet_wmax",       "Old design, wmax (≈ CDSCNN size)",       "old"),
    ("pe_cssmnet_v2",         "v2: per-signal norm + stats head",       "v2"),
    ("pe_cssmnet_v2b",        "v2b: batch-stat norm + stats head (final)", "v2b"),
    ("pe_cssmnet_v2bw",       "v2b, wider",                             "v2b"),
    ("pe_cssmnet_v2b_nossm",  "v2b without PE-CSSM (memory)",           "abl"),
    ("pe_cssmnet_v3",         "v2b + multi-scale blocks",               "abl"),
    ("pe_cssmnet_v2b_kd",     "v2b + distillation",                     "kd"),
    ("pe_cssmnet_v3_kd",      "v2b + multi-scale + distillation",       "kd"),
]
GROUP_COLOR = {"old": c.GREY, "v2": "#E69F00", "v2b": c.MODEL["pe"]["color"],
               "abl": "#0072B2", "kd": c.MODEL["kd"]["color"]}
DS = "rml2016a"


def runs_of(prefix):
    out = []
    for s in c.SEEDS:
        try:
            out.append(c.results(None, DS, s, prefix=prefix))
        except FileNotFoundError:
            pass
    return out


def main():
    c.setup_style()
    fig, ax = plt.subplots(figsize=(3.5, 4.9))
    rows = []
    for prefix, label, grp in VARIANTS:
        rs = runs_of(prefix)
        if not rs:
            continue
        acc = [r["overall_acc"] for r in rs]
        rows.append((label, grp, np.mean(acc), np.std(acc, ddof=1) if len(acc) > 1 else 0, len(acc), rs[0]["params"]))
    y = np.arange(len(rows))[::-1]
    for yi, (label, grp, mu, sd, n, p) in zip(y, rows):
        col = GROUP_COLOR[grp]
        ax.errorbar(mu, yi, xerr=sd if n > 1 else None, fmt="o", ms=5.5 if grp == "v2b" else 4.5, color=col,
                    mfc=col if n > 1 else "white", mec=col, mew=1.1, elinewidth=0.8, capsize=2, zorder=4)
        ax.text(mu + (sd if n > 1 else 0) + 0.3, yi + 0.28, f"{mu:.2f}" + ("" if n > 1 else "  (n=1)"), va="center",
                fontsize=6.5, fontweight="bold" if grp == "v2b" and "final" in label else "normal",
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"), zorder=5)
    for m, ls in (("cdscnn", "--"), ("mdsc", ":")):
        v = np.mean([c.results(m, DS, s)["overall_acc"] for s in c.SEEDS])
        ax.axvline(v, color=c.MODEL[m]["color"], ls=ls, lw=0.9, zorder=2, label=f"{c.MODEL[m]['label']} ({v:.2f}%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.32, -0.11), ncol=2, fontsize=6.3, title="Reference (mean of 3 seeds)", title_fontsize=6.3, borderpad=0.3,
              handlelength=2.2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r[0]}\n({r[5] / 1e3:.1f}k params)" for r in rows], fontsize=6.3)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlim(54.5, 64.5)
    ax.set_xlabel("Overall accuracy on RadioML2016.10a (%)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    c.save(fig, "F9_ablation_10a")


if __name__ == "__main__":
    main()
