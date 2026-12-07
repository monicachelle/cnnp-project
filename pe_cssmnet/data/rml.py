"""
RadioML-style datasets (RML2016.10a, RML2016.10b, RML22): reading, one-time conversion,
stratified splits and a PyTorch Dataset.

All three are pickled dicts {(modulation, SNR): float32 array (N, 2, 128)}  (verified by
scripts/inspect_datasets.py). Each is converted ONCE into a fast cache:

    <data_root>/cache/<name>/X.npy      float32 (N, 2, 128)  - opened with mmap (no full RAM load)
                             y.npy      int64   (N,)         class index
                             snr.npy    int64   (N,)         SNR in dB
                             meta.json  class names, SNR list, source file
                             splits/seed<S>.npz   train / val / test indices

Split protocol (same for every model): inside every (modulation, SNR) group, 80% train+val and
20% test; 10% of the train+val part is validation (so 72 / 8 / 20 overall). Fixed by the seed.
"""
import json
import os
import pickle
import time

import numpy as np
import torch
from torch.utils.data import Dataset

# name -> file inside data_root (see configs/paths_*.yaml; these are the defaults)
DEFAULT_FILES = {
    "rml2016a": "RML2016.10a_dict_optimized.pkl",
    "rml2016b": "RML2016.10b.dat",
    "rml22": "RML22.01A",
}

_ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
            ("numpy", "ndarray"), ("numpy", "dtype"), ("collections", "OrderedDict"),
            ("_codecs", "encode"), ("copy_reg", "_reconstructor"), ("copyreg", "_reconstructor")}


class _SafeUnpickler(pickle.Unpickler):
    """The datasets only contain NumPy arrays; anything else is refused."""

    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"unexpected object in dataset file: {module}.{name}")


# ----------------------------------------------------------------------------- paths
def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_paths():
    """Read configs/paths_local.yaml (falls back to paths_example.yaml)."""
    import yaml
    cfg_dir = os.path.join(project_root(), "configs")
    for fn in ("paths_local.yaml", "paths_example.yaml"):
        p = os.path.join(cfg_dir, fn)
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            root = cfg.get("data_root", "datasets")
            if not os.path.isabs(root):
                root = os.path.join(project_root(), root)
            files = dict(DEFAULT_FILES)
            files.update({k: v for k, v in (cfg.get("files") or {}).items() if v})
            return os.path.normpath(root), files
    return os.path.join(project_root(), "datasets"), dict(DEFAULT_FILES)


def cache_dir(name, data_root=None):
    root = data_root or load_paths()[0]
    return os.path.join(root, "cache", name)


# ----------------------------------------------------------------------------- conversion
def read_pickle_dict(path):
    with open(path, "rb") as f:
        return _SafeUnpickler(f, encoding="latin1").load()


def convert_to_cache(name, data_root=None, files=None, force=False, log=print):
    """Convert one pickled dataset into the .npy cache. Keys are sorted, so the sample order
    (and therefore every split) is identical on every machine."""
    root, default_files = load_paths()
    root = data_root or root
    files = files or default_files
    out = cache_dir(name, root)
    if not force and os.path.isfile(os.path.join(out, "meta.json")):
        log(f"[{name}] cache already exists: {out}")
        return out
    src = os.path.join(root, files[name])
    if not os.path.isfile(src):
        raise FileNotFoundError(f"[{name}] source file not found: {src}")
    log(f"[{name}] reading {src} ...")
    t0 = time.time()
    d = read_pickle_dict(src)
    log(f"[{name}] read {len(d)} groups in {time.time() - t0:.1f}s")
    classes = sorted({k[0] for k in d})
    snrs = sorted({int(k[1]) for k in d})
    cls_id = {c: i for i, c in enumerate(classes)}
    keys = sorted(d.keys(), key=lambda k: (cls_id[k[0]], int(k[1])))
    n_total = sum(np.asarray(d[k]).shape[0] for k in keys)
    shape = np.asarray(d[keys[0]]).shape[1:]
    os.makedirs(out, exist_ok=True)
    tmp_x = os.path.join(out, "X.tmp.npy")
    X = np.lib.format.open_memmap(tmp_x, mode="w+", dtype=np.float32, shape=(n_total,) + shape)
    y = np.empty(n_total, np.int64)
    s = np.empty(n_total, np.int64)
    pos = 0
    for k in keys:
        a = np.asarray(d[k], dtype=np.float32)
        if a.shape[1:] != shape:
            raise ValueError(f"[{name}] group {k} has shape {a.shape}, expected (N,){shape}")
        n = a.shape[0]
        X[pos:pos + n] = a
        y[pos:pos + n] = cls_id[k[0]]
        s[pos:pos + n] = int(k[1])
        pos += n
        d[k] = None                       # free memory as we go
    X.flush()
    del X, d
    os.replace(tmp_x, os.path.join(out, "X.npy"))
    np.save(os.path.join(out, "y.npy"), y)
    np.save(os.path.join(out, "snr.npy"), s)
    meta = {"name": name, "source": files[name], "classes": classes, "snrs": snrs,
            "n_samples": int(n_total), "sample_shape": list(shape),
            "groups": len(keys), "per_group": int(n_total // len(keys))}
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log(f"[{name}] cache written: {n_total:,} signals, {len(classes)} classes, {len(snrs)} SNRs "
        f"({time.time() - t0:.1f}s) -> {out}")
    return out


def load_meta(name, data_root=None):
    with open(os.path.join(cache_dir(name, data_root), "meta.json"), encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- splits
def make_splits(y, snr, seed, test_frac=0.2, val_frac_of_train=0.1):
    """Stratified per (class, SNR) group. Returns dict of sorted int64 index arrays."""
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    groups = {}
    for i, key in enumerate(zip(y.tolist(), snr.tolist())):
        groups.setdefault(key, []).append(i)
    for key in sorted(groups):
        idx = np.asarray(groups[key], np.int64)
        idx = idx[rng.permutation(len(idx))]
        n_test = int(round(test_frac * len(idx)))
        test, rest = idx[:n_test], idx[n_test:]
        n_val = int(round(val_frac_of_train * len(rest)))
        parts["test"].append(test)
        parts["val"].append(rest[:n_val])
        parts["train"].append(rest[n_val:])
    return {k: np.sort(np.concatenate(v)) for k, v in parts.items()}


def get_splits(name, seed, data_root=None):
    """Load the saved split for this seed, creating and saving it the first time."""
    d = cache_dir(name, data_root)
    p = os.path.join(d, "splits", f"seed{seed}.npz")
    if os.path.isfile(p):
        z = np.load(p)
        return {k: z[k] for k in ("train", "val", "test")}
    y = np.load(os.path.join(d, "y.npy"))
    s = np.load(os.path.join(d, "snr.npy"))
    sp = make_splits(y, s, seed)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p, **sp)
    return sp


# ----------------------------------------------------------------------------- dataset
def rms_normalize(x, eps=1e-8):
    """Per-signal power normalization: r <- r / sqrt(mean_k |r[k]|^2). x: (..., 2, L)."""
    p = (x ** 2).sum(axis=-2, keepdims=True).mean(axis=-1, keepdims=True)
    return x / np.sqrt(p + eps)


class RMLDataset(Dataset):
    """One split of one dataset. Returns (x, y, snr) with x float32 (2, L) = [I; Q].

    normalize="rms" (default, used for EVERY model so the comparison is fair) or None.
    subset_frac < 1 keeps a stratified random fraction (for quick CPU debugging).
    preload=True copies the split into RAM (fast); False reads from the memory-mapped file.
    """

    def __init__(self, name, split, seed, normalize="rms", subset_frac=1.0, preload=True,
                 data_root=None):
        assert split in ("train", "val", "test")
        d = cache_dir(name, data_root)
        if not os.path.isfile(os.path.join(d, "meta.json")):
            raise FileNotFoundError(f"no cache for '{name}' - run: python scripts/prepare_datasets.py")
        self.meta = load_meta(name, data_root)
        self.classes = self.meta["classes"]
        idx = get_splits(name, seed, data_root)[split]
        y_all = np.load(os.path.join(d, "y.npy"))
        s_all = np.load(os.path.join(d, "snr.npy"))
        if subset_frac < 1.0:
            rng = np.random.default_rng(seed + 12345)
            keep = []
            for key in sorted(set(zip(y_all[idx].tolist(), s_all[idx].tolist()))):
                g = idx[(y_all[idx] == key[0]) & (s_all[idx] == key[1])]
                n = max(1, int(round(subset_frac * len(g))))
                keep.append(rng.choice(g, n, replace=False))
            idx = np.sort(np.concatenate(keep))
        self.idx = idx
        self.y = torch.from_numpy(y_all[idx])
        self.snr = torch.from_numpy(s_all[idx])
        X = np.load(os.path.join(d, "X.npy"), mmap_mode="r")
        self.normalize = normalize
        if preload:
            x = np.asarray(X[idx], dtype=np.float32)
            if normalize == "rms":
                x = rms_normalize(x).astype(np.float32)
            self.X = torch.from_numpy(x)
            self._mm = None
        else:
            self.X = None
            self._mm = X

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        if self.X is not None:
            x = self.X[i]
        else:
            x = np.asarray(self._mm[self.idx[i]], dtype=np.float32)
            if self.normalize == "rms":
                x = rms_normalize(x).astype(np.float32)
            x = torch.from_numpy(x)
        return x, self.y[i], self.snr[i]
