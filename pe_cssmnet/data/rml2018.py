"""
RadioML 2018.01A -> small stratified subset in the SAME cache format as the other datasets
(<data_root>/cache/rml2018/X.npy (N, 2, L) float32, y.npy, snr.npy, meta.json), so train.py,
RMLDataset, the splits and every model work unchanged.

Source file: GOLD_XYZ_OSC.0001_1024.hdf5 (Kaggle dataset "pinxau1000/radioml2018"), HDF5 with
  X (2,555,904, 1024, 2) float32 | Y (N, 24) one-hot | Z (N, 1) SNR in dB (-20 ... 30, step 2)
  24 classes x 26 SNRs = 624 groups of 4,096 signals, stored group after group.

The full file is ~21 GB (8x longer signals than RML2016), far too big for our GPU budget, so we keep
a stratified fraction per (class, SNR) group: frac 0.02 -> 82 signals per group -> 51,168 signals.
The selection uses a fixed seed (0), so every machine builds the identical subset.

Class names: the order of the one-hot columns in the released file (as documented by the dataset
authors' corrected class list).

Usage (Kaggle; the notebook's fetch step calls this for you):
  python -c "from data.rml2018 import build_rml2018_subset as b; b('/kaggle/input/.../GOLD_XYZ_OSC.0001_1024.hdf5', '/kaggle/tmp_datasets')"
"""
import json
import os
import time

import numpy as np

CLASSES_2018 = ["OOK", "4ASK", "8ASK", "BPSK", "QPSK", "8PSK", "16PSK", "32PSK", "16APSK", "32APSK",
                "64APSK", "128APSK", "16QAM", "32QAM", "64QAM", "128QAM", "256QAM", "AM-SSB-WC",
                "AM-SSB-SC", "AM-DSB-WC", "AM-DSB-SC", "FM", "GMSK", "OQPSK"]
DEFAULT_FRAC = 0.02
DEFAULT_LENGTH = 1024


def build_rml2018_subset(h5_path, data_root, frac=DEFAULT_FRAC, length=DEFAULT_LENGTH, seed=0,
                         name="rml2018", force=False, log=print):
    import h5py
    out = os.path.join(data_root, "cache", name)
    if not force and os.path.isfile(os.path.join(out, "meta.json")):
        log(f"[{name}] cache already exists: {out}")
        return out
    t0 = time.time()
    with h5py.File(h5_path, "r") as f:
        X, Y, Z = f["X"], f["Y"], f["Z"]
        n_all, L_all, _ = X.shape
        if length > L_all:
            raise ValueError(f"length {length} > signal length {L_all}")
        log(f"[{name}] source {h5_path}: {n_all:,} signals x {L_all} samples")
        # labels for all signals (small): class from one-hot, SNR
        y_all = np.argmax(Y[:], axis=1).astype(np.int64)
        s_all = Z[:].reshape(-1).astype(np.int64)
        if Y.shape[1] != len(CLASSES_2018):
            raise ValueError(f"expected {len(CLASSES_2018)} classes, file has {Y.shape[1]}")
        rng = np.random.default_rng(seed)
        groups = sorted(set(zip(y_all.tolist(), s_all.tolist())))
        picks = []
        for c, s in groups:
            idx = np.flatnonzero((y_all == c) & (s_all == s))
            k = max(1, int(round(frac * len(idx))))
            picks.append(np.sort(rng.choice(idx, k, replace=False)))
        sel = np.concatenate(picks)                                   # ordered by (class, SNR)
        n = len(sel)
        os.makedirs(out, exist_ok=True)
        tmp_x = os.path.join(out, "X.tmp.npy")
        Xo = np.lib.format.open_memmap(tmp_x, mode="w+", dtype=np.float32, shape=(n, 2, length))
        pos = 0
        for gi, p in enumerate(picks):
            # read the contiguous block that holds this group, then keep the chosen rows
            lo, hi = int(p.min()), int(p.max()) + 1
            if hi - lo <= 4 * 4096:                                   # normal case: one contiguous block
                rows = X[lo:hi, :length, :][p - lo]
            else:                                                     # unexpected order: read row by row
                rows = X[p, :length, :]
            Xo[pos:pos + len(p)] = np.transpose(rows, (0, 2, 1))
            pos += len(p)
            if (gi + 1) % 52 == 0:
                log(f"[{name}] {gi + 1}/{len(picks)} groups read ({time.time() - t0:.0f}s)")
        Xo.flush()
        del Xo
    os.replace(tmp_x, os.path.join(out, "X.npy"))
    np.save(os.path.join(out, "y.npy"), y_all[sel])
    np.save(os.path.join(out, "snr.npy"), s_all[sel])
    snrs = sorted({s for _, s in groups})
    meta = {"name": name, "source": os.path.basename(h5_path), "classes": CLASSES_2018, "snrs": snrs,
            "n_samples": int(n), "sample_shape": [2, length], "groups": len(groups),
            "per_group": int(n // len(groups)), "subset_frac": frac, "subset_seed": seed,
            "n_source": int(n_all)}
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log(f"[{name}] cache written: {n:,} signals ({frac:.0%} of {n_all:,}), {len(CLASSES_2018)} classes, "
        f"{len(snrs)} SNRs, length {length} ({time.time() - t0:.0f}s) -> {out}")
    return out
