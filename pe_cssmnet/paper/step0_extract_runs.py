"""
Step 0 - unpack the result files of every finished run from runs/kaggle_zips/ into paper/_runs/.

When the same run is in several zips (resumed Kaggle sessions), the zip listed LATER in ORDER wins
(it holds the finished version). The original CDSCNN+aug seed 0 is kept (the 14-Dec repeat is not used).
Writes paper/_runs/run_sources.json = which zip every run came from (traceability).
"""
import glob
import json
import os
import re
import zipfile

from common import RUNS, ZIPS

ORDER = [  # oldest -> newest
    "10a_baselines_and_width_tests_runs_20261209_2049.zip", "10a_v2_v2b_runs_20261210_0558.zip",
    "10a_v2b_confirm_runs_20261210_0835.zip", "10b_session1_version6_results.zip",
    "10b_session2_swami_runs_20261210_0303.zip", "10b_session3_swami_runs_20261210_1234.zip",
    "10b_v2b_seed2_monisha_version4.zip", "10b_v2b_s0s1_runs_20261211_0118.zip",
    "rml22_pe_v2b_3seeds_gpu_laptop.zip", "2018_session1_raji_runs_20261211_1454.zip",
    "2018_session2_raji_runs_20261211_2244.zip", "rml22_baselines_session1_raji_partial.zip",
    "10a_cdscnn_s0_rerun_raji_runs_20261214_1003.zip", "rml22_mamca_s0s2_session2_raji_runs_20261214_0009.zip",
    "10a_v3_runs_20261222_1148.zip"]
KEEP = ("results.json", "acc_per_snr.csv", "history.csv", "test_preds.npz", "config_used.yaml", "best.pt")


def main():
    os.makedirs(RUNS, exist_ok=True)
    src = {}
    # RML22 and RML2018 distillation runs: picked up automatically once its zip is in runs/kaggle_zips
    later = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ZIPS, "rml2*_kd_runs_*.zip")))
    for zn in ORDER + later:
        path = os.path.join(ZIPS, zn)
        if not os.path.isfile(path):
            print("  MISSING zip (skipped):", zn)
            continue
        with zipfile.ZipFile(path) as zf:
            runs = {}
            for n in zf.namelist():
                m = re.search(r"runs/([^/]+/seed\d+)/([^/]+)$", n.replace("\\", "/"))
                if m and m.group(2) in KEEP:
                    runs.setdefault(m.group(1), {})[m.group(2)] = n
            for run, files in runs.items():
                if "results.json" not in files:          # unfinished run in this zip
                    continue
                if run == "cdscnn_aug_rml2016a/seed0" and zn.startswith("10a_cdscnn_s0_rerun"):
                    continue
                d = os.path.join(RUNS, run)
                os.makedirs(d, exist_ok=True)
                for f, n in files.items():
                    with open(os.path.join(d, f), "wb") as fh:
                        fh.write(zf.read(n))
                src[run] = zn
    if not src:
        raise SystemExit(f"No result zips found in {ZIPS} - run this from the project that holds runs/kaggle_zips")
    with open(os.path.join(RUNS, "run_sources.json"), "w") as f:
        json.dump(dict(sorted(src.items())), f, indent=1)
    print(f"  {len(src)} finished runs unpacked to {RUNS}")


if __name__ == "__main__":
    main()
