"""
F1 - PE-CSSMNet architecture and a measured phase-equivariance demonstration.

(a) Whole network, with the tensor size after every stage (channels x time, L = 128 input samples).
    Blue = complex phase-EQUIVARIANT layers (rotating the input by phi rotates every feature by phi),
    orange = complex selective state-space blocks (also equivariant), grey = real phase-INVARIANT part.
(b) PE-CDSC block (phase-equivariant complex depthwise-separable convolution).
(c) PE-CSSM block (phase-equivariant complex selective state-space memory).
(d)-(f) Measured on the trained model (10a, seed 0) with one QAM16 test signal at 18 dB rotated by
    0, 60 and 120 degrees: (d) input I/Q samples, (e) one internal complex feature channel after the
    PE-CSSM blocks (it rotates with the input), (f) output class probabilities (identical).
Data for (d)-(f) come from step2_features.py (out/equivariance_demo.npz).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import common as c

BLUE, BLUE_E = "#DCEAF7", "#2C6FAC"
ORANGE, ORANGE_E = "#FCE3D2", "#C85A12"
GREY, GREY_E = "#EDEDED", "#555555"
GREEN, GREEN_E = "#E3F1E8", "#2E7D4F"
ANG_COL = {0: "#222222", 60: "#0072B2", 120: "#D55E00"}


def box(ax, x, y, w, h, text, fc, ec, fs=6.3, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.8))
    lines = text.split("\n")
    if bold_first:
        ax.text(x + w / 2, y + h / 2, lines[0] + ("\n" + "\n".join(["\u2009"] * (len(lines) - 1)) if len(lines) > 1 else ""),
                ha="center", va="center", fontsize=fs, fontweight="bold", color="#111111", linespacing=1.25)
        if len(lines) > 1:
            ax.text(x + w / 2, y + h / 2, "\u2009\n" + "\n".join(lines[1:]), ha="center", va="center",
                    fontsize=fs - 0.4, color="#222222", linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#111111", linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, p, q, color="#333333", lw=0.8, style="-|>", rad=0.0):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle=style, color=color, lw=lw, mutation_scale=7,
                                                    shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def right(b):
    return (b[0] + b[2], b[1] + b[3] / 2)


def left(b):
    return (b[0], b[1] + b[3] / 2)


def panel_a(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    specs = [("I/Q input\n2 × 128\n(real pairs)", GREEN, GREEN_E),
             ("RMS input\nnormalisation\n1 × 128\ncomplex", BLUE, BLUE_E),
             ("Stem\nCConv1d, k=7\nCMagBN,\nModReLU\n32 × 128", BLUE, BLUE_E),
             ("PE-CDSC\n32→32, s=2\n32 × 64", BLUE, BLUE_E),
             ("PE-CDSC\n32→48, s=2\n48 × 32", BLUE, BLUE_E),
             ("PE-CDSC\n48→64, s=2\n64 × 16", BLUE, BLUE_E),
             ("PE-CSSM ×2\nD=64, N=16,\nrank 16\n64 × 16", ORANGE, ORANGE_E),
             ("Invariant\nstatistics\n5 per channel\n320 real", GREY, GREY_E),
             ("MLP head\n320→64→M\nReLU,\ndropout 0.3", GREY, GREY_E),
             ("Class\nscores\nM", GREEN, GREEN_E)]
    n = len(specs)
    gap, w, h, y = 0.0125, (0.985 - 0.0125 * (n - 1)) / n, 0.52, 0.11
    bs = []
    for i, (t, fc, ec) in enumerate(specs):
        bs.append(box(ax, 0.0075 + i * (w + gap), y, w, h, t, fc, ec, fs=6.1))
    for a, b in zip(bs[:-1], bs[1:]):
        arrow(ax, right(a), left(b))
    # braces / spans above
    def span(i0, i1, text, col):
        x0, x1 = bs[i0][0], bs[i1][0] + bs[i1][2]
        yy = y + h + 0.07
        ax.plot([x0, x0, x1, x1], [yy - 0.03, yy, yy, yy - 0.03], color=col, lw=0.9)
        ax.text((x0 + x1) / 2, yy + 0.03, text, ha="center", va="bottom", fontsize=6.4, color=col)
    span(1, 6, "complex, phase-EQUIVARIANT:  x → x e$^{j\\phi}$  rotates every feature by $\\phi$", BLUE_E)
    span(7, 9, "real, phase-INVARIANT", GREY_E)
    ax.text(0.5, -0.02, "(a) PE-CSSMNet (59.5k parameters for 11 classes); sizes are channels × time steps for L = 128",
            ha="center", va="top", fontsize=8)


def panel_b(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    w, h = 0.30, 0.13
    x0 = 0.08
    ys = [0.80, 0.60, 0.40, 0.20]
    names = ["CDW: complex depthwise\nconv, k = 5, stride 2", "CPW: complex pointwise\nconv 1 × 1",
             "CMagBN: magnitude\nbatch-statistics norm", "ModReLU\nReLU(|z| + b) · z/|z|"]
    bs = [box(ax, x0, yy, w, h, t, BLUE, BLUE_E, fs=6.0, bold_first=False) for t, yy in zip(names, ys)]
    ax.text(x0 + w / 2, 0.985, "input z  (C$_{in}$ × T)", ha="center", va="top", fontsize=6.3)
    arrow(ax, (x0 + w / 2, 0.955), (x0 + w / 2, ys[0] + h))
    for a, b in zip(bs[:-1], bs[1:]):
        arrow(ax, (a[0] + a[2] / 2, a[1]), (b[0] + b[2] / 2, b[1] + b[3]))
    sk = box(ax, 0.55, 0.50, 0.40, 0.16, "Skip: complex avg-pool (s=2)\nor CConv1d 1 × 1, s=2", GREY, GREY_E, fs=6.0,
             bold_first=False)
    ax.plot([x0 + w / 2, 0.75, 0.75], [0.93, 0.93, 0.66], color="#333333", lw=0.8)
    arrow(ax, (0.75, 0.67), (0.75, 0.66))
    plus = (x0 + w / 2, 0.08)
    ax.add_patch(plt.Circle(plus, 0.03, fc="white", ec="#333333", lw=0.8))
    ax.text(*plus, "+", ha="center", va="center", fontsize=8)
    arrow(ax, (x0 + w / 2, ys[-1]), (plus[0], plus[1] + 0.03))
    ax.plot([0.75, 0.75], [0.50, 0.08], color="#333333", lw=0.8)
    arrow(ax, (0.75, 0.08), (plus[0] + 0.03, 0.08))
    ax.text(plus[0] + 0.06, 0.005, "output (C$_{out}$ × T/2)", ha="left", va="bottom", fontsize=6.3)
    ax.text(0.5, -0.06, "(b) PE-CDSC block", ha="center", va="top", fontsize=8)


def panel_c(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    b1 = box(ax, 0.03, 0.80, 0.42, 0.13, "Channel-RMS prenorm\n(γ · x / rms)", BLUE, BLUE_E, fs=6.0, bold_first=False)
    b2 = box(ax, 0.03, 0.58, 0.42, 0.15, "Invariant selection inputs\nu$_t$ = [ |x$_t$|, Re p$_t$, Im p$_t$ ]\np$_t$ = x$_t$ x$^*_{t-1}$ / (|x$_t$||x$_{t-1}$|)",
             GREY, GREY_E, fs=5.8, bold_first=False)
    b3 = box(ax, 0.03, 0.36, 0.42, 0.15, "q$_t$ = W$_u$ u$_t$  (rank 16) →\nΔ$_t$ = softplus(·), B$_t$, C$_t$,\ngate g$_t$ = σ(·)  (all real)",
             GREY, GREY_E, fs=5.8, bold_first=False)
    b4 = box(ax, 0.55, 0.50, 0.42, 0.22, "Complex selective scan\nh$_t$ = e$^{Δ_t A}$ h$_{t-1}$ + Δ$_t$ B$_t$ x$_t$\ny$_t$ = C$_t$ h$_t$ + D x$_t$\nA = −e$^{a}$ + jω  (complex)",
             ORANGE, ORANGE_E, fs=5.8, bold_first=False)
    b5 = box(ax, 0.55, 0.16, 0.42, 0.14, "Gated residual\no$_t$ = x$_t$ + g$_t$ $\\odot$ y$_t$", BLUE, BLUE_E, fs=6.0,
             bold_first=False)
    ax.text(0.24, 0.985, "input x (T × D, complex)", ha="center", va="top", fontsize=6.3)
    arrow(ax, (0.24, 0.955), (0.24, 0.93))
    arrow(ax, (0.24, 0.80), (0.24, 0.73))
    arrow(ax, (0.24, 0.58), (0.24, 0.51))
    arrow(ax, (0.45, 0.43), (0.55, 0.56))
    ax.plot([0.45, 0.50, 0.50], [0.865, 0.865, 0.68], color="#333333", lw=0.8)
    arrow(ax, (0.50, 0.68), (0.55, 0.68))
    ax.text(0.505, 0.88, "x", fontsize=6, ha="left")
    arrow(ax, (0.76, 0.50), (0.76, 0.30))
    ax.plot([0.45, 0.50, 0.50], [0.38, 0.38, 0.23], color="#333333", lw=0.8)
    arrow(ax, (0.50, 0.23), (0.55, 0.23))
    ax.text(0.47, 0.31, "g$_t$", fontsize=6)
    ax.text(0.76, 0.07, "output (T × D)", ha="center", va="center", fontsize=6.3)
    arrow(ax, (0.76, 0.16), (0.76, 0.10))
    ax.text(0.03, 0.12, "Every factor that multiplies x is\nbuilt from rotation-invariant\nquantities → the block is\nphase-equivariant.",
            fontsize=5.8, va="center", ha="left", color="#333333", style="italic")
    ax.text(0.5, -0.06, "(c) PE-CSSM block", ha="center", va="top", fontsize=8)


def panels_def(fig, axd, axe, axf):
    d = np.load(c.OUT + "/equivariance_demo.npz", allow_pickle=True)
    angles = [int(a) for a in d["angles"]]
    classes = [str(x) for x in d["classes"]]
    for a in angles:
        x = d[f"x_{a}"]
        axd.scatter(x[0], x[1], s=3.5, color=ANG_COL[a], alpha=0.8, lw=0, label=f"{a}°")
        f = d[f"feat_{a}"]
        axe.plot(f[0], f[1], "-", lw=0.5, color=ANG_COL[a], alpha=0.45)
        axe.plot(f[0], f[1], "o", ms=2.8, color=ANG_COL[a], label=f"{a}°")
    for ax, t in ((axd, "(d) Input I/Q samples"), (axe, f"(e) Feature channel {int(d['channel'])} after PE-CSSM")):
        lim = max(np.abs(ax.get_xlim()).max(), np.abs(ax.get_ylim()).max())
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.axhline(0, color="#BBBBBB", lw=0.5); ax.axvline(0, color="#BBBBBB", lw=0.5)
        ax.set_xlabel("In-phase (Re)", fontsize=7); ax.set_ylabel("Quadrature (Im)", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.text(0.5, -0.3, t, transform=ax.transAxes, ha="center", va="top", fontsize=8)
    k = len(classes)
    w = 0.26
    for j, a in enumerate(angles):
        p = d[f"prob_{a}"]
        axf.bar(np.arange(k) + (j - 1) * w, p, w * 0.95, color=ANG_COL[a], label=f"{a}°", zorder=3)
    top = int(np.argmax(d["prob_0"]))
    axf.text(top, d["prob_0"][top] + 0.04, f"{d['prob_0'][top]:.4f}\n(all 3)", ha="center", va="bottom", fontsize=6)
    axf.set_xticks(range(k)); axf.set_xticklabels(classes, rotation=90, fontsize=6)
    axf.set_ylim(0, 1.32); axf.set_ylabel("Probability", fontsize=7); axf.tick_params(axis="y", labelsize=6)
    axf.grid(axis="x", visible=False)
    axf.text(0.5, -0.42, "(f) Output probabilities (identical)", transform=axf.transAxes, ha="center", va="top",
             fontsize=8)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker="s", ms=6, color=ANG_COL[a]) for a in angles]
    fig.legend(hs, [f"$\\phi$ = {a}°" for a in angles], loc="center", bbox_to_anchor=(0.5, 0.325), ncol=3,
               fontsize=7, title=f"Input rotated by $\\phi$  —  {d['class']} test signal at 18 dB, trained model (10a, seed 0)",
               title_fontsize=7, borderpad=0.35, columnspacing=1.8)


def main():
    c.setup_style()
    fig = plt.figure(figsize=(7.16, 7.4))
    axa = fig.add_axes([0.0, 0.79, 1.0, 0.20])
    axb = fig.add_axes([0.02, 0.385, 0.44, 0.355])
    axc = fig.add_axes([0.52, 0.385, 0.47, 0.355])
    axd = fig.add_axes([0.07, 0.07, 0.21, 0.21])
    axe = fig.add_axes([0.385, 0.07, 0.21, 0.21])
    axf = fig.add_axes([0.70, 0.10, 0.29, 0.18])
    panel_a(axa); panel_b(axb); panel_c(axc)
    panels_def(fig, axd, axe, axf)
    c.save(fig, "F1_architecture")


if __name__ == "__main__":
    main()
