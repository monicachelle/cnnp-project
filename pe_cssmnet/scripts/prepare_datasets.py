"""
One-time conversion of the pickled datasets into fast .npy files + saved splits.

Usage (from the pe_cssmnet folder):
    python scripts/prepare_datasets.py                      # all three: rml2016a rml2016b rml22
    python scripts/prepare_datasets.py --datasets rml2016a  # only one
    python scripts/prepare_datasets.py --seeds 0 1 2        # which split seeds to create

Creates datasets/cache/<name>/ (git-ignored). Running it again skips what already exists
(add --force to rebuild).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.rml import convert_to_cache, get_splits, load_meta, load_paths  # noqa: E402

ALL = ["rml2016a", "rml2016b", "rml22"]
CHOICES = ALL + ["rml2018"]          # rml2018: subset cache built by data/rml2018.py (11 Dec 2026)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=ALL, choices=CHOICES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    root, files = load_paths()
    print(f"data_root: {root}")
    for name in args.datasets:
        t0 = time.time()
        convert_to_cache(name, root, files, force=args.force)
        meta = load_meta(name, root)
        for seed in args.seeds:
            sp = get_splits(name, seed, root)
            print(f"[{name}] seed {seed}: train {len(sp['train']):,} | val {len(sp['val']):,} | "
                  f"test {len(sp['test']):,}")
        print(f"[{name}] {meta['n_samples']:,} signals, {len(meta['classes'])} classes, "
              f"SNR {meta['snrs'][0]}..{meta['snrs'][-1]} dB - done in {time.time() - t0:.1f}s\n")


if __name__ == "__main__":
    main()
