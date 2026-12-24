"""
F8 - Accuracy vs model size, with computational cost, one panel per dataset.

x = number of parameters (log scale), y = overall accuracy (mean of 3 seeds, error bar = +-1 std).
Every point is labelled with the model name, FLOPs per signal and batch-1 CPU latency (PyTorch,
1 thread), both measured by step1_efficiency.py on your computer. Better models sit top-left.
"""
import csv

import matplotlib.pyplot as plt

import common as c

LABEL_H = 17      # height of a two-line label in points (used to keep labels apart)

LEFT = {("rml2016a", "mdsc"), ("rml22", "mamca"), ("rml2018", "mdsc")}      # labels fixed left of the marker
BELOW = {("rml2018", "pe")}                                                  # label fixed below right


def main():
    c.setup_style()
    eff = {}
    with open(c.OUT + "/efficiency.csv") as f:
        for r in csv.DictReader(f):
            eff[(r["dataset"], r["model"])] = r
            if r["model"] == "pe":                      # distillation does not change the network
                eff[(r["dataset"], "kd")] = r
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.4))
    for i, (ds, title) in enumerate(c.DATASETS):
        ax = axes.flat[i]
        pts = []
        for m in c.MODEL:
            if not c.available(m, ds) or (ds, m) not in eff:
                continue
            e = eff[(ds, m)]
            oa, sd = c.mean_std([c.results(m, ds, s)["overall_acc"] for s in c.SEEDS])
            ax.errorbar(int(e["params"]), oa, yerr=sd, fmt="none", ecolor="#444444", elinewidth=0.6, capsize=1.8, zorder=2)
            st = c.line_style(m)
            ax.plot(int(e["params"]), oa, ls="", marker=st["marker"], ms=7 if m == "pe" else 6, mfc=st["mfc"] if m == "pe" else "white",
                    mec=st["color"], mew=1.3, zorder=4)
            pts.append((int(e["params"]), oa, m, float(e["torch_ms"]), float(e["flops"]) / 1e6))
        ys = [q[1] for q in pts]
        span = max(max(ys) - min(ys), 2)
        ax.set_ylim(min(ys) - 0.45 * span, max(ys) + (0.60 if ds == "rml2016a" else 0.45) * span)
        ax.set_xscale("log")
        ax.set_xlim(*((3e3, 6e6) if ds in ("rml2016a", "rml22", "rml2018") else (1.2e4, 3e6)))
        fig.canvas.draw()
        # label placement: try right, left, then below/above on both sides; a candidate is rejected when
        # its box (W x LABEL_H points) overlaps another marker or an already placed label
        disp = {q[2]: ax.transData.transform((q[0], q[1])) * 72 / fig.dpi for q in pts}
        bb = ax.get_window_extent()
        ax_x0, ax_x1 = bb.x0 * 72 / fig.dpi, bb.x1 * 72 / fig.dpi
        ax_y0, ax_y1 = bb.y0 * 72 / fig.dpi, bb.y1 * 72 / fig.dpi
        boxes = []
        def free(x0, y0):
            if x0 < ax_x0 + 3 or x0 + W > ax_x1 - 3 or y0 - LABEL_H / 2 < ax_y0 + 2 or y0 + LABEL_H / 2 > ax_y1 - 2:
                return False
            if any(x0 < bx1 and x0 + W > bx0 and abs(y0 - by) < LABEL_H for bx0, bx1, by in boxes):
                return False
            return not any(x0 - 5 < dx < x0 + W + 5 and abs(dy - y0) < LABEL_H / 2 + 5 for dx, dy in disp.values())
        for p, oa, m, ms, mf in sorted(pts, key=lambda q: -q[1]):
            xd, yd = disp[m]
            W = 3.05 * max(len(c.MODEL[m]["label"]), len(f"{mf:.1f} MFLOPs · {ms:.1f} ms"))
            for side, dy in ([(-1, 0)] if (ds, m) in LEFT else [(1, -18)] if (ds, m) in BELOW else []) + [(1, 0), (-1, 0), (1, -18), (-1, -18), (1, 18), (-1, 18), (1, -32), (-1, -32), (1, 32), (-1, 32)]:
                x0 = xd + 9 if side > 0 else xd - 9 - W
                if free(x0, yd + dy) or (ds, m) in LEFT | BELOW:   # fixed: left of the marker
                    break
            else:
                side, dy = 1, 0
                x0 = xd + 9
            boxes.append((x0, x0 + W, yd + dy))
            ax.annotate(f"{c.MODEL[m]['label']}\n{mf:.1f} MFLOPs · {ms:.1f} ms", (p, oa), xytext=(9 * side, dy),
                        textcoords="offset points", fontsize=6.2, va="center", ha="left" if side > 0 else "right",
                        color="#111111", fontweight="bold" if m == "pe" else "normal",
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="#888888", shrinkA=0, shrinkB=3.5) if dy else None)
        ax.set_xlabel("Parameters (log scale)")
        ax.set_ylabel("Overall accuracy (%)")
        ax.text(0.5, -0.2, f"({'abcd'[i]}) {title}", transform=ax.transAxes, ha="center", va="top", fontsize=8.5)
    fig.tight_layout(h_pad=2.2, w_pad=1.2)
    c.save(fig, "F8_accuracy_params_latency")


if __name__ == "__main__":
    main()
