"""
Robustness tests E2-E4 for already-trained models, on CPU (no GPU needed).

  E2  phase offset   : every test signal multiplied by e^{j*phi}, phi = 0, 15, ..., 180 deg (+ "random" per signal)
  E3  carrier freq.  : x[n] * e^{j*2*pi*f*n}, normalized offset f (cycles/sample) = 0 ... 0.01
      offset (CFO)
  E4  multipath      : Rayleigh fading channel per signal, taps h_k ~ CN(0, p_k), exponential power profile
      fading           p_k ~ exp(-k / tau), sum p_k = 1 ("flat" = 1 tap, "3tap" tau=1, "5tap" tau=2)

The impairment is applied to the RAW test signal, then the usual RMS input normalization is applied
(exactly what the model saw in training). Same impaired signals for every model (fixed random seed),
so the comparison is fair. The test split of the run's own seed is used.

Usage (from the pe_cssmnet folder):
  # straight from a Kaggle results zip (no unzipping needed); several runs at once:
  python eval/robustness.py --zip runs/kaggle_zips/10a_v2b_confirm_runs_20261210_0835.zip ^
      --runs pe_cssmnet_v2b_rml2016a/seed1 pe_cssmnet_v2b_rml2016a/seed2
  # or from an unzipped run folder:
  python eval/robustness.py --run_dir runs/cdscnn_rml2016a/seed1
  # faster CPU check on a stratified 25% of the test set:
  python eval/robustness.py --zip ... --runs ... --subset_frac 0.25

Results are appended to runs/robustness/robustness.csv (one row per run x test x setting) and printed.
"""
import argparse
import csv
import io
import math
import os
import sys
import time
import zipfile

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data.rml import RMLDataset, rms_normalize  # noqa: E402
from models import build_model, count_params  # noqa: E402

PHASES_DEG = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180]
CFOS = [0.0, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2]
MULTIPATH = {"none": None, "flat": (1, 1.0), "3tap": (3, 1.0), "5tap": (5, 2.0)}
CHANNEL_SEED = 2026


# ----------------------------------------------------------------------------- impairments
def apply_phase(x, deg, rng=None):
    """x: (N, 2, L) float32. deg: number, or "random" (independent uniform phase per signal)."""
    if deg == "random":
        phi = rng.uniform(0, 2 * math.pi, size=(x.shape[0], 1))
    else:
        phi = np.full((x.shape[0], 1), math.radians(float(deg)))
    c, s = np.cos(phi), np.sin(phi)
    i, q = x[:, 0], x[:, 1]
    return np.stack([i * c - q * s, i * s + q * c], axis=1).astype(np.float32)


def apply_cfo(x, f):
    """Carrier frequency offset: multiply sample n by e^{j 2 pi f n}."""
    n = np.arange(x.shape[-1])
    phi = 2 * math.pi * f * n
    c, s = np.cos(phi)[None], np.sin(phi)[None]
    i, q = x[:, 0], x[:, 1]
    return np.stack([i * c - q * s, i * s + q * c], axis=1).astype(np.float32)


def apply_multipath(x, profile, rng):
    """Independent Rayleigh channel per signal (causal convolution, output length = input length)."""
    if MULTIPATH[profile] is None:
        return x
    n_taps, tau = MULTIPATH[profile]
    p = np.exp(-np.arange(n_taps) / tau)
    p = p / p.sum()
    h = (rng.standard_normal((x.shape[0], n_taps)) + 1j * rng.standard_normal((x.shape[0], n_taps)))
    h = h * np.sqrt(p / 2.0)[None]
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64)
    out = np.zeros_like(z)
    L = z.shape[1]
    for k in range(n_taps):
        out[:, k:] += h[:, k:k + 1] * z[:, :L - k]
    return np.stack([out.real, out.imag], axis=1).astype(np.float32)


# ----------------------------------------------------------------------------- loading runs
def _read_from_zip(zf, run, fname):
    """Find '<...>/runs/<run>/<fname>' inside a Kaggle results zip (any prefix)."""
    suffix = f"runs/{run}/{fname}".replace("\\", "/")
    hits = [n for n in zf.namelist() if n.replace("\\", "/").endswith(suffix)]
    if not hits:
        raise FileNotFoundError(f"{suffix} not found in {zf.filename}")
    return zf.read(hits[0])


def load_run(run=None, zip_path=None, run_dir=None):
    """Returns (model, config_used dict, run label)."""
    if zip_path:
        with zipfile.ZipFile(zip_path) as zf:
            used = yaml.safe_load(_read_from_zip(zf, run, "config_used.yaml"))
            state = torch.load(io.BytesIO(_read_from_zip(zf, run, "best.pt")), map_location="cpu",
                               weights_only=False)
        label = run
    else:
        with open(os.path.join(run_dir, "config_used.yaml"), encoding="utf-8") as f:
            used = yaml.safe_load(f)
        state = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
        label = os.path.join(os.path.basename(os.path.dirname(os.path.normpath(run_dir))),
                             os.path.basename(os.path.normpath(run_dir))).replace("\\", "/")
    cfg = used["config"]
    mcfg = dict(cfg["model"])
    from data.rml import load_meta
    n_cls = len(load_meta(cfg["dataset"])["classes"])
    model = build_model(mcfg.pop("name"), num_classes=n_cls, **mcfg)
    model.load_state_dict(state["model"])
    model.eval()
    return model, used, label


@torch.no_grad()
def evaluate(model, x, y, snr, batch=512):
    pred = np.empty(len(y), np.int64)
    dev = next(model.parameters()).device                          # CPU unless --device cuda
    for b in range(0, len(y), batch):
        pred[b:b + batch] = model(torch.from_numpy(x[b:b + batch]).to(dev)).argmax(1).cpu().numpy()
    ok = pred == y
    return {"acc": 100 * ok.mean(), "acc_snr_ge0": 100 * ok[snr >= 0].mean(),
            "acc_snr_lt0": 100 * ok[snr < 0].mean()}


# ----------------------------------------------------------------------------- main
def run_tests(model, used, label, tests, subset_frac, out_csv, split="test"):
    cfg = used["config"]
    seed = int(used["seed"])
    ds = RMLDataset(cfg["dataset"], split, seed, normalize=None, subset_frac=subset_frac)
    raw = ds.X.numpy()
    y, snr = ds.y.numpy(), ds.snr.numpy()
    model_name = cfg["model"]["name"]
    n_par = count_params(model)
    rows = []

    def record(test, value, x_imp):
        r = evaluate(model, rms_normalize(x_imp).astype(np.float32), y, snr)
        rows.append({"dataset": cfg["dataset"], "run": label, "model": model_name, "params": n_par,
                     "seed": seed, "test": test, "value": value, "n_test": len(y),
                     **{k: round(v, 2) for k, v in r.items()}})
        print(f"  {test:9s} {str(value):>8s} : acc {r['acc']:6.2f}%  | SNR>=0 {r['acc_snr_ge0']:6.2f}%  "
              f"| SNR<0 {r['acc_snr_lt0']:6.2f}%", flush=True)

    print(f"\n{label}  ({model_name}, {n_par:,} params, {cfg['dataset']}, seed {seed}, "
          f"{len(y):,} {split} signals)")
    t0 = time.time()
    if "phase" in tests:
        for d in PHASES_DEG:
            record("phase_deg", d, apply_phase(raw, d))
        record("phase_deg", "random", apply_phase(raw, "random", np.random.default_rng(CHANNEL_SEED)))
    if "cfo" in tests:
        for f in CFOS:
            record("cfo", f, apply_cfo(raw, f))
    if "multipath" in tests:
        for prof in MULTIPATH:
            record("multipath", prof, apply_multipath(raw, prof, np.random.default_rng(CHANNEL_SEED)))
    print(f"  done in {time.time() - t0:.0f}s")

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    new = not os.path.isfile(out_csv)
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Robustness tests (phase, CFO, multipath) for trained runs.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip", help="Kaggle results zip that contains the runs")
    src.add_argument("--run_dir", nargs="+", help="unzipped run folder(s), e.g. runs/cdscnn_rml2016a/seed1")
    ap.add_argument("--runs", nargs="+", help="with --zip: run names like pe_cssmnet_v2b_rml2016a/seed1")
    ap.add_argument("--tests", nargs="+", default=["phase", "cfo", "multipath"],
                    choices=["phase", "cfo", "multipath"])
    ap.add_argument("--subset_frac", type=float, default=1.0, help="stratified fraction of the test set")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="cuda = much faster on Kaggle")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "robustness", "robustness.csv"))
    ap.add_argument("--redo", action="store_true", help="run again even if this run is already in --out")
    ap.add_argument("--split", default="test", choices=["test", "val"], help="val = to choose between versions")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.set_flush_denormal(True)  # tiny weights -> very slow CPU maths otherwise (30x); results unchanged
    if args.zip and not args.runs:
        ap.error("--zip needs --runs")
    items = [(r, args.zip, None) for r in args.runs] if args.zip else [(None, None, d) for d in args.run_dir]
    done = set()  # (run, n_test) pairs already in the results file -> skipped, so a stopped job can be restarted
    if os.path.isfile(args.out):
        with open(args.out, newline="", encoding="utf-8") as f:
            done = {(r["run"], r["n_test"]) for r in csv.DictReader(f)}
    for run, zp, rd in items:
        model, used, label = load_run(run, zp, rd)
        if not args.redo:
            ds = RMLDataset(used["config"]["dataset"], args.split, int(used["seed"]), normalize=None,
                            subset_frac=args.subset_frac)
            if (label, str(len(ds.y))) in done:
                print(f"{label}: already in {args.out} ({len(ds.y):,} test signals) - skipped")
                continue
        run_tests(model.to(args.device), used, label, args.tests, args.subset_frac, args.out, args.split)
    print(f"\nResults appended to {args.out}")


if __name__ == "__main__":
    main()
