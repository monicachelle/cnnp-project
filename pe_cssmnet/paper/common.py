"""
Shared settings for all paper figures and tables (PE-CSSMNet paper).

Everything is read from YOUR result files in this project:
  runs/kaggle_zips/*.zip               - every finished training run (results, predictions, best.pt)
  runs/robustness/robustness.csv       - phase / CFO / multipath tests (eval/robustness.py)
step0_extract_runs.py unpacks the needed files into paper/_runs/ (git-ignored working copy).
All outputs go to paper/out/ : figures as PDF (vector, for LaTeX) + PNG 600 dpi (for Word),
tables as CSV + LaTeX (.tex) + Word (.docx).
"""
import json
import os
import sys

import numpy as np

PAPER = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(PAPER)                       # .../pe_cssmnet
sys.path.insert(0, PROJECT)                            # so "from models import ..." works
ZIPS = os.path.join(PROJECT, "runs", "kaggle_zips")
ROBUST_CSV = os.path.join(PROJECT, "runs", "robustness", "robustness.csv")
RUNS = os.path.join(PAPER, "_runs")
OUT = os.path.join(PAPER, "out")
os.makedirs(OUT, exist_ok=True)

DATASETS = [("rml2016a", "RadioML2016.10a"), ("rml2016b", "RadioML2016.10b"),
            ("rml22", "RML22"), ("rml2018", "RadioML2018.01A (2% subset)")]
DS_SHORT = {"rml2016a": "10a", "rml2016b": "10b", "rml22": "RML22", "rml2018": "RML2018"}

# key, run-folder prefix, label, colour (Okabe-Ito, colour-blind safe), marker, line style, filled marker
MODELS = [
    ("pe",     "pe_cssmnet_v2b", "PE-CSSMNet (ours)", "#D55E00", "o", "-",  True),
    ("kd",     "pe_cssmnet_v2b_kd", "PE-CSSMNet+KD (ours)", "#8C510A", "P", "--", True),
    ("cdscnn", "cdscnn",         "CDSCNN",            "#0072B2", "s", "-",  False),
    ("aug",    "cdscnn_aug",     "CDSCNN+aug",        "#56B4E9", "s", "--", False),
    ("mdsc",   "mdscnet",        "MDSCNet",           "#009E73", "^", "-",  False),
    ("mamca",  "mamca",          "MAMCA",             "#CC79A7", "D", "-",  False),
]
MODEL = {m[0]: dict(zip(("key", "prefix", "label", "color", "marker", "ls", "filled"), m)) for m in MODELS}
SEEDS = (0, 1, 2)
# Trained with something the baselines do not get (extra augmentation / a teacher): shown, marked, never ranked.
#   aug = CDSCNN + random-phase augmentation;  kd = PE-CSSMNet v2b + distillation from CDSCNN+aug (22 Dec 2026)
CONTROLS = {"aug": " †", "kd": " ‡"}
GREY = "#7F7F7F"


def run_dir(model_key, ds, seed, prefix=None):
    p = prefix or MODEL[model_key]["prefix"]
    return os.path.join(RUNS, f"{p}_{ds}", f"seed{seed}")


def available(model_key, ds):
    return all(os.path.isfile(os.path.join(run_dir(model_key, ds, s), "results.json")) for s in SEEDS)


def only_on(m):
    """Legend note for a control that was not run on every dataset, e.g. ' (10a only)'."""
    if m not in CONTROLS:
        return ""
    have = [DS_SHORT[ds] for ds, _ in DATASETS if available(m, ds)]
    miss = [DS_SHORT[ds] for ds, _ in DATASETS if DS_SHORT[ds] not in have]
    if len(miss) == 1:
        return f" (not {miss[0]})"
    return f" ({', '.join(have)} only)" if miss else ""


def results(model_key, ds, seed, prefix=None):
    with open(os.path.join(run_dir(model_key, ds, seed, prefix), "results.json")) as f:
        return json.load(f)


def preds(model_key, ds, seed):
    """(predicted class, true class, SNR) for every test signal of one run."""
    d = np.load(os.path.join(run_dir(model_key, ds, seed), "test_preds.npz"))
    return d["logits"].argmax(1), d["y"], d["snr"]


def setup_style():
    """IEEE look: Times New Roman 8-9 pt, thin axes, light grid, ticks inside, vector-safe fonts."""
    import matplotlib as mpl
    from matplotlib import font_manager
    import glob
    for p in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"):
        font_manager.fontManager.addfont(p)                # Linux fallback only (Windows has Times New Roman)
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "axes.linewidth": 0.6, "axes.edgecolor": "#333333", "axes.labelcolor": "#111111",
        "xtick.color": "#333333", "ytick.color": "#333333", "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.grid": True, "grid.color": "#D9D9D9", "grid.linewidth": 0.4, "axes.axisbelow": True,
        "legend.frameon": True, "legend.framealpha": 0.95, "legend.edgecolor": "#999999", "legend.fancybox": False,
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 100,
    })


def line_style(m, small=False):
    """Matplotlib keyword arguments for model m (ours: thicker line, filled markers, drawn on top)."""
    st = MODEL[m]
    ours = m == "pe"
    if small:
        lw, ms, mew = (1.3 if ours else 0.9), 2.6, 0.6
    else:
        lw, ms, mew = (1.6 if ours else 1.0), (3.6 if ours else 3.2), 0.8
    return dict(ls=st["ls"], color=st["color"], lw=lw, marker=st["marker"], ms=ms, mew=mew,
                mfc=st["color"] if st["filled"] else "white", mec=st["color"], zorder=5 if ours else 3)


def text_color_on(rgba):
    """Black or white text, whichever is readable on a cell of colour rgba (relative luminance)."""
    r, g, b = rgba[:3]
    lum = 0.2126 * r ** 2.2 + 0.7152 * g ** 2.2 + 0.0722 * b ** 2.2
    return "white" if lum < 0.30 else "black"


SHOW = os.environ.get("SHOW_RESULTS") == "1"      # set by show_results.py: open every figure in a window


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=600)
    print("  saved", name + ".pdf / .png")
    if SHOW:
        import matplotlib.pyplot as plt
        try:
            fig.canvas.manager.set_window_title(name)
        except Exception:
            pass
        print("  -> showing", name, "(close the window to continue)")
        plt.show()


def mean_std(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
