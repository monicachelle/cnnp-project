"""
Draw a table as an image (PNG 600 dpi + vector PDF) in IEEE paper style:
caption on top, thick top/bottom rules, thin rule under the header and between dataset groups,
proposed model rows shaded, best values bold, second best underlined, notes underneath.
Used by tablewriter.write() for every table.
"""
import os
import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import common as c

FS = 7.5          # body font size (pt)
PAD_X, PAD_Y = 6.0, 3.2   # cell padding (pt)
SHADE = "#FBE9DF"


def render(name, caption, header, rows, notes=""):
    c.setup_style()
    fig = plt.figure(figsize=(4, 4))
    rend = fig.canvas.get_renderer()

    def size(text, bold=False, fs=FS):
        t = fig.text(0, 0, text, fontsize=fs, fontweight="bold" if bold else "normal")
        bb = t.get_window_extent(renderer=rend)
        t.remove()
        return bb.width * 72 / fig.dpi, bb.height * 72 / fig.dpi

    ncol = len(header)
    head = [h.split("\n") for h in header]
    nhl = max(len(h) for h in head)
    body = [[x for x in cells] for cells, _ in rows]
    widths = [0.0] * ncol
    line_h = size("Ag")[1]
    for j in range(ncol):
        for ln in head[j]:
            widths[j] = max(widths[j], size(ln, True)[0])
        for r in body:
            for ln in r[j]["t"].split("\n"):
                widths[j] = max(widths[j], size(ln, r[j].get("b"))[0])
    widths = [w + 2 * PAD_X for w in widths]
    row_h = [max(len(x["t"].split("\n")) for x in r) * line_h + 2 * PAD_Y for r in body]
    head_h = nhl * line_h + 2 * PAD_Y
    W = sum(widths)
    cap_lines = textwrap.wrap(caption, width=max(40, int(W / (FS * 0.48))))
    note_lines = textwrap.wrap(notes, width=max(40, int(W / (FS * 0.9 * 0.47)))) if notes else []
    cap_h = len(cap_lines) * line_h * 1.25 + 6
    note_h = len(note_lines) * line_h * 1.1 + (6 if notes else 0)
    H = cap_h + head_h + sum(row_h) + note_h + 4
    plt.close(fig)

    fig = plt.figure(figsize=(W / 72 + 0.1, H / 72 + 0.1))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-3.6, W + 3.6)
    ax.set_ylim(H + 3.6, -3.6)          # y grows downwards, in points
    ax.axis("off")
    y = 0
    for ln in cap_lines:
        ax.text(W / 2, y, ln, ha="center", va="top", fontsize=FS + 0.5)
        y += line_h * 1.25
    y += 6
    ax.plot([0, W], [y, y], color="black", lw=1.1)
    xs = [sum(widths[:j]) for j in range(ncol)]
    for j in range(ncol):
        for k, ln in enumerate(head[j]):
            ax.text(xs[j] + widths[j] / 2, y + PAD_Y + k * line_h, ln, ha="center", va="top", fontsize=FS,
                    fontweight="bold" if k == 0 else "normal", color="#111111" if k == 0 else "#444444")
    y += head_h
    ax.plot([0, W], [y, y], color="black", lw=0.6)
    for (cells, o), h in zip(rows, row_h):
        if o.get("_rule"):
            ax.plot([0, W], [y, y], color="black", lw=0.4)
        if o.get("_shade"):
            x0 = widths[0]
            ax.add_patch(Rectangle((x0, y + 0.3), W - x0, h - 0.6, fc=SHADE, ec="none", zorder=0))
        for j, x in enumerate(cells):
            lines = x["t"].split("\n")
            align_left = j == 0
            for k, ln in enumerate(lines):
                tx = xs[j] + (PAD_X if align_left else widths[j] / 2)
                ty = y + PAD_Y + k * line_h
                ax.text(tx, ty, ln, ha="left" if align_left else "center", va="top", fontsize=FS,
                        fontweight="bold" if x.get("b") else "normal", color="#111111", zorder=2)
                if x.get("u"):
                    tw = size(ln, x.get("b"))[0]
                    cx = tx if align_left else tx - tw / 2
                    ax.plot([cx, cx + tw], [ty + line_h + 0.2] * 2, color="#111111", lw=0.5, zorder=2)
        y += h
    ax.plot([0, W], [y, y], color="black", lw=1.1)
    y += 6
    for ln in note_lines:
        ax.text(0, y, ln, ha="left", va="top", fontsize=FS * 0.9, color="#333333")
        y += line_h * 1.1
    fig.savefig(os.path.join(c.OUT, name + ".png"), dpi=600)
    fig.savefig(os.path.join(c.OUT, name + ".pdf"))
    if c.SHOW:
        try:
            fig.canvas.manager.set_window_title(name)
        except Exception:
            pass
        plt.show()
    plt.close(fig)
