"""
Inspect every dataset file in a folder and report its real format
(we never assume a format; the loaders are written from this report).

Usage (from the pe_cssmnet folder):
    python scripts/inspect_datasets.py --root D:/CNNP_datasets

It prints a report and also writes  dataset_inspection.txt  in the current folder.
Paste that text file's contents back into the chat.

Handles: pickle dictionaries (.pkl, .dat, or no extension), HDF5 (.h5/.hdf5),
NumPy (.npy/.npz). Archives (.tar.bz2, .tar.gz, .zip) are listed as "extract first".
Nothing is modified; large HDF5 files are read lazily (only a few rows).
"""
import argparse
import io
import os
import pickle
import sys
import time
import zipfile

import numpy as np

MAGIC = [
    (b"\x89HDF\r\n\x1a\n", "hdf5"),
    (b"\x93NUMPY", "npy"),
    (b"PK\x03\x04", "zip"),
    (b"BZh", "bz2"),
    (b"\x1f\x8b", "gzip"),
    (b"\x80", "pickle"),          # pickle protocol 2+
    (b"(dp", "pickle"),           # pickle protocol 0 (old text format, e.g. RML2016.10b.dat)
    (b"(lp", "pickle"),
    (b"}", "pickle"),             # pickle protocol 1
]

# The RadioML pickles only contain NumPy arrays. Anything else is refused and reported.
_ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
            ("numpy", "ndarray"), ("numpy", "dtype"), ("collections", "OrderedDict"),
            ("_codecs", "encode"),                       # used by old text-format (protocol 0) pickles
            ("copy_reg", "_reconstructor"), ("copyreg", "_reconstructor")}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"file wants to load {module}.{name} (not allowed; report this)")


OUT = io.StringIO()


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.write(s + "\n")


def sniff(path):
    with open(path, "rb") as f:
        head = f.read(16)
    for sig, kind in MAGIC:
        if head.startswith(sig):
            return kind, head
    return "unknown", head


def describe_array(name, a, indent="    "):
    a = np.asarray(a)
    msg = f"{indent}{name}: shape={a.shape} dtype={a.dtype}"
    if a.size and np.issubdtype(a.dtype, np.number):
        sample = a.reshape(-1)[: min(a.size, 200000)].astype(np.float64)
        msg += f" min={sample.min():.4g} max={sample.max():.4g} mean={sample.mean():.4g}"
    log(msg)


def inspect_pickle(path):
    t0 = time.time()
    with open(path, "rb") as f:
        d = SafeUnpickler(f, encoding="latin1").load()
    log(f"  loaded in {time.time() - t0:.1f}s, python type: {type(d).__name__}")
    if isinstance(d, dict):
        keys = list(d.keys())
        log(f"  number of keys: {len(keys)}")
        log(f"  first keys: {keys[:5]}")
        if keys and isinstance(keys[0], tuple) and len(keys[0]) == 2:
            mods = sorted({k[0] for k in keys}, key=str)
            snrs = sorted({k[1] for k in keys})
            log(f"  key format: (modulation, SNR)")
            log(f"  modulations ({len(mods)}): {mods}")
            log(f"  SNRs ({len(snrs)}): {snrs}")
            shapes = {}
            total = 0
            for k in keys:
                a = np.asarray(d[k])
                shapes.setdefault((a.shape[1:], str(a.dtype)), []).append(a.shape[0])
                total += a.shape[0]
            for (shp, dt), counts in shapes.items():
                log(f"  per-key arrays: (N, {', '.join(map(str, shp))}) dtype={dt}; "
                    f"N min/max = {min(counts)}/{max(counts)}; keys with this shape: {len(counts)}")
            log(f"  total signals: {total:,}")
            k = keys[-1]
            a = np.asarray(d[k], dtype=np.float64)
            if a.ndim == 3:
                energy = (a ** 2).sum(axis=tuple(range(1, a.ndim))).mean()
                log(f"  example key {k}: mean energy per signal = {energy:.4g}")
            missing = [(m, s) for m in mods for s in snrs if (m, s) not in d]
            log(f"  missing (mod, SNR) combinations: {len(missing)}" + (f" e.g. {missing[:5]}" if missing else ""))
        else:
            for k in keys[:10]:
                v = d[k]
                if hasattr(v, "shape"):
                    describe_array(repr(k), v)
                else:
                    log(f"    {k!r}: {type(v).__name__}")
    elif isinstance(d, (list, tuple)):
        log(f"  length: {len(d)}")
        for i, v in enumerate(d[:5]):
            if hasattr(v, "shape"):
                describe_array(f"item {i}", v)
            else:
                log(f"    item {i}: {type(v).__name__}")
    elif hasattr(d, "shape"):
        describe_array("array", d)


def inspect_hdf5(path):
    try:
        import h5py
    except ImportError:
        log("  h5py not installed: run  pip install h5py  and try again")
        return
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                log(f"    dataset '{name}': shape={obj.shape} dtype={obj.dtype} chunks={obj.chunks}")
                n = min(3, obj.shape[0]) if obj.shape else 0
                if n:
                    describe_array(f"'{name}'[:{n}]", obj[:n], indent="      ")
        f.visititems(visit)


def inspect_npy(path):
    if path.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            for k in z.files:
                describe_array(k, z[k])
    else:
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        describe_array("array", a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder that holds the dataset files")
    ap.add_argument("--only", default=None, help="inspect only files whose name contains this text")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    log(f"Dataset inspection - root: {root}")
    log(f"Python {sys.version.split()[0]}, NumPy {np.__version__}")
    if not os.path.isdir(root):
        log("ERROR: folder not found")
        sys.exit(1)
    files = []
    for dirpath, _, names in os.walk(root):
        for n in names:
            if args.only is None or args.only in n:
                files.append(os.path.join(dirpath, n))
    for path in sorted(files):
        size = os.path.getsize(path) / 2 ** 20
        kind, head = sniff(path)
        log("")
        log("=" * 72)
        log(f"{os.path.relpath(path, root)}   ({size:,.1f} MB)   format by content: {kind}")
        try:
            if kind == "pickle":
                inspect_pickle(path)
            elif kind == "hdf5":
                inspect_hdf5(path)
            elif kind == "npy":
                inspect_npy(path)
            elif kind == "zip" and zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as z:
                    if path.endswith(".npz"):
                        inspect_npy(path)
                    else:
                        log("  zip archive - extract it first. Contents:")
                        for i in z.infolist()[:20]:
                            log(f"    {i.filename}  ({i.file_size / 2**20:,.1f} MB)")
            elif kind in ("bz2", "gzip"):
                log("  compressed archive - extract it first (see README, step 2)")
            else:
                log(f"  unrecognised format; first bytes: {head!r}")
        except Exception as e:                       # report and continue with the next file
            log(f"  ERROR while reading: {type(e).__name__}: {e}")
    report = "dataset_inspection.txt" if args.only is None else f"dataset_inspection_{args.only}.txt"
    with open(report, "w", encoding="utf-8") as f:
        f.write(OUT.getvalue())
    print(f"\nSaved report to {report} - paste its contents into the chat.")


if __name__ == "__main__":
    main()
