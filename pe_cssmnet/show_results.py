"""
show_results.py - run this to SEE all results of the PE-CSSMNet project.

    python show_results.py            (from the pe_cssmnet folder)

It reads the trained runs (runs/kaggle_zips) and the robustness tests (runs/robustness/robustness.csv),
then opens every figure in its own window (close a window to go to the next one) and prints every
table in this terminal. The same figures and tables are also saved in paper/out/ (PDF/PNG for the paper,
LaTeX/Word/CSV for the tables).

The slow preparation steps run only the first time (or with --fresh):
  unpack the result zips, measure CPU latency (about 10 min), compute t-SNE features (about 3 min).
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "paper")
OUT = os.path.join(PAPER, "out")

FIGURES = [("fig1_architecture.py", "Fig. 1  Architecture + phase-equivariance demo"),
           ("fig2_acc_vs_snr.py", "Fig. 2  Accuracy vs SNR, 4 datasets"),
           ("fig3_confusion.py", "Fig. 3  Confusion matrices, 10a, -4 dB"),
           ("fig4_tsne.py", "Fig. 4  t-SNE of learned features"),
           ("fig5_phase.py", "Fig. 5  Phase rotation"),
           ("fig6_cfo.py", "Fig. 6  Carrier frequency offset"),
           ("fig7_multipath.py", "Fig. 7  Multipath fading"),
           ("fig8_efficiency.py", "Fig. 8  Accuracy vs parameters vs latency"),
           ("fig9_ablation.py", "Fig. 9  Design evolution (ablation)")]
TABLES = ["table1_datasets_setup.py", "table2_main_results.py", "table3_significance.py",
          "table4_complexity.py", "table5_robustness.py", "table6_ablation.py"]


def run(script, show):
    env = dict(os.environ, SHOW_RESULTS="1" if show else "0")
    r = subprocess.run([sys.executable, os.path.join(PAPER, script)], cwd=PAPER, env=env)
    if r.returncode != 0:
        sys.exit(f"\nSTOPPED: {script} failed (see the error above).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="redo the slow preparation steps")
    ap.add_argument("--no_window", action="store_true", help="only save files, do not open windows")
    ap.add_argument("--only", nargs="+", help="e.g. --only 2 5  -> show only Fig. 2 and Fig. 5")
    args = ap.parse_args()
    show = not args.no_window

    print("== Preparing results")
    if args.fresh or not os.path.isfile(os.path.join(PAPER, "_runs", "run_sources.json")):
        run("step0_extract_runs.py", False)
    if args.fresh or not os.path.isfile(os.path.join(OUT, "efficiency.csv")):
        run("step1_efficiency.py", False)
    if args.fresh or not os.path.isfile(os.path.join(OUT, "equivariance_demo.npz")):
        run("step2_features.py", False)

    figs = FIGURES if not args.only else [f for i, f in enumerate(FIGURES, 1) if str(i) in args.only]
    for script, title in figs:
        print(f"\n== {title}")
        run(script, show)
    if not args.only:
        print("\n== Tables")
        for script in TABLES:
            run(script, show)
    print(f"\nDone. All figures and tables are also saved in {OUT}")


if __name__ == "__main__":
    main()
