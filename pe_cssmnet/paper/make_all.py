"""
Make ALL paper figures and tables with one command (run from the pe_cssmnet folder):

    python paper/make_all.py                    # everything (about 15-25 min, most of it = latency timing)
    python paper/make_all.py --skip_efficiency  # reuse out/efficiency.csv (figures/tables only, ~3 min)

Steps: 0 unpack result zips -> 1 complexity/latency -> 2 learned features -> figures F1-F9 -> tables T1-T6.
Everything is written to paper/out/ (PDF + PNG figures; CSV + LaTeX + Word tables).
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["step0_extract_runs.py", "step1_efficiency.py", "step2_features.py",
         "fig1_architecture.py", "fig2_acc_vs_snr.py", "fig3_confusion.py", "fig4_tsne.py", "fig5_phase.py",
         "fig6_cfo.py", "fig7_multipath.py", "fig8_efficiency.py", "fig9_ablation.py",
         "table1_datasets_setup.py", "table2_main_results.py", "table3_significance.py", "table4_complexity.py",
         "table5_robustness.py", "table6_ablation.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_efficiency", action="store_true", help="keep the existing out/efficiency.csv")
    ap.add_argument("--only", nargs="+", help="run only these scripts, e.g. --only fig2_acc_vs_snr.py")
    args = ap.parse_args()
    steps = args.only or STEPS
    if args.skip_efficiency:
        steps = [s for s in steps if s != "step1_efficiency.py"]
    t_all = time.time()
    for s in steps:
        t0 = time.time()
        print(f"\n=== {s}")
        r = subprocess.run([sys.executable, os.path.join(HERE, s)], cwd=HERE)
        if r.returncode != 0:
            sys.exit(f"\nSTOPPED: {s} failed (see the error above). Fix it and run again.")
        print(f"    done in {time.time() - t0:.0f} s")
    print(f"\nALL DONE in {(time.time() - t_all) / 60:.1f} min -> {os.path.join(HERE, 'out')}")


if __name__ == "__main__":
    main()
