"""
Check the prepared datasets and splits: sizes, balance, no overlap, normalization.

Usage (from the pe_cssmnet folder):
    python scripts/check_data.py                       # all prepared datasets, seed 0
    python scripts/check_data.py --datasets rml2016a --seed 1
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.rml import RMLDataset, cache_dir, get_splits, load_meta  # noqa: E402

ALL = ["rml2016a", "rml2016b", "rml22"]
CHOICES = ALL + ["rml2018"]          # rml2018: subset cache built by data/rml2018.py (11 Dec 2026)


def check(name, seed):
    meta = load_meta(name)
    d = cache_dir(name)
    y = np.load(os.path.join(d, "y.npy"))
    s = np.load(os.path.join(d, "snr.npy"))
    sp = get_splits(name, seed)
    ok = True

    def line(label, value, good=True):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'OK' if good else '!!'}] {label:<34}: {value}")

    print(f"\n{name}  (seed {seed})")
    line("signals / classes / SNRs", f"{meta['n_samples']:,} / {len(meta['classes'])} / {len(meta['snrs'])}")
    line("classes", ", ".join(meta["classes"]))
    n = {k: len(v) for k, v in sp.items()}
    line("train / val / test", f"{n['train']:,} / {n['val']:,} / {n['test']:,}",
         sum(n.values()) == meta["n_samples"])
    inter = (np.intersect1d(sp["train"], sp["val"]).size + np.intersect1d(sp["train"], sp["test"]).size
             + np.intersect1d(sp["val"], sp["test"]).size)
    line("no sample in two splits", "no overlap" if inter == 0 else f"{inter} overlaps", inter == 0)
    groups = len(meta["classes"]) * len(meta["snrs"])
    per = meta["per_group"]
    exp_test = int(round(0.2 * per))
    exp_val = int(round(0.1 * (per - exp_test)))
    for k, e in (("test", exp_test), ("val", exp_val), ("train", per - exp_test - exp_val)):
        cnt = np.unique(np.stack([y[sp[k]], s[sp[k]]], 1), axis=0, return_counts=True)[1]
        line(f"{k}: every (class, SNR) group", f"{cnt.min()}..{cnt.max()} signals each, {len(cnt)} groups",
             len(cnt) == groups and cnt.min() == cnt.max() == e)
    sp2 = get_splits(name, seed)
    line("split reloads identically", "yes" if all(np.array_equal(sp[k], sp2[k]) for k in sp) else "NO",
         all(np.array_equal(sp[k], sp2[k]) for k in sp))
    ds = RMLDataset(name, "test", seed, subset_frac=0.05)
    x, yy, ss = ds[0]
    pw = (ds.X ** 2).sum(1).mean(1)
    line("x shape / dtype", f"{tuple(x.shape)} / {x.dtype}", tuple(x.shape) == (2, meta["sample_shape"][-1]))
    line("power after RMS normalization", f"mean {pw.mean():.4f} (should be 1.0000)",
         abs(float(pw.mean()) - 1) < 1e-3)
    raw = np.load(os.path.join(d, "X.npy"), mmap_mode="r")[sp["test"][:2000]]
    line("raw mean energy per signal", f"{(raw.astype(np.float64) ** 2).sum((1, 2)).mean():.4g}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=ALL, choices=CHOICES)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    results = {}
    for name in args.datasets:
        if not os.path.isfile(os.path.join(cache_dir(name), "meta.json")):
            print(f"\n{name}: not prepared yet - run  python scripts/prepare_datasets.py --datasets {name}")
            continue
        results[name] = check(name, args.seed)
    print("\n" + ("All checks passed." if results and all(results.values()) else "Some checks FAILED (see !! lines)."))


if __name__ == "__main__":
    main()
