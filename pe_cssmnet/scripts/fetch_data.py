"""
Get dataset files onto a cloud machine (Kaggle / Colab): first look in /kaggle/input (attached
Kaggle datasets), then download from a Google Drive share link. Archives (.tar.bz2 / .tar.gz)
are opened and the dataset file inside is extracted. Afterwards configs/paths_local.yaml is
written so the rest of the code finds the files.

Accepted file names per dataset (the first one found is used):
  rml2016a: RML2016.10a_dict.pkl (original DeepSig file) or RML2016.10a_dict_optimized.pkl
            (both verified identical, 7 Dec 2026: same 220 groups, same values)
  rml2016b: RML2016.10b.dat
  rml22:    RML22.01A
  rml2018:  GOLD_XYZ_OSC.0001_1024.hdf5 - only from an attached Kaggle dataset (pinxau1000/radioml2018),
            never copied (21 GB): a 2% stratified subset is written straight into the cache
            (data/rml2018.py, added 11 Dec 2026)

Usage (the Kaggle notebook calls this for you):
  python scripts/fetch_data.py --data_root /kaggle/tmp_datasets --datasets rml2016a \
      --link rml2016a=https://drive.google.com/file/d/.../view?usp=sharing
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tarfile

CANDIDATES = {
    "rml2016a": ["RML2016.10a_dict.pkl", "RML2016.10a_dict_optimized.pkl"],
    "rml2016b": ["RML2016.10b.dat"],
    "rml22": ["RML22.01A"],
    "rml2018": ["GOLD_XYZ_OSC.0001_1024.hdf5"],
}
SEARCH_ROOTS = ["/kaggle/input", "/content/drive/MyDrive"]


def find_existing(name, data_root):
    for fn in CANDIDATES[name]:
        if os.path.isfile(os.path.join(data_root, fn)):
            return fn
    return None


def extract_any(archive, wanted, dest):
    with tarfile.open(archive, "r:*") as t:
        members = {os.path.basename(m.name): m for m in t.getmembers() if m.isfile()}
        for fn in wanted:
            if fn in members:
                m = members[fn]
                m.name = fn
                try:
                    t.extract(m, dest, filter="data")
                except TypeError:
                    t.extract(m, dest)
                return fn
        raise SystemExit(f"none of {wanted} found inside {archive}; it contains: {sorted(members)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--datasets", nargs="+", required=True, choices=sorted(CANDIDATES))
    ap.add_argument("--link", action="append", default=[], help="name=google-drive-share-link (repeatable)")
    args = ap.parse_args()
    links = dict(item.split("=", 1) for item in args.link if "=" in item and item.split("=", 1)[1].strip())
    os.makedirs(args.data_root, exist_ok=True)
    chosen = {}
    for name in args.datasets:
        if os.path.isfile(os.path.join(args.data_root, "cache", name, "meta.json")):
            print(f"[{name}] already converted - nothing to fetch")
            chosen[name] = find_existing(name, args.data_root) or CANDIDATES[name][0]
            continue
        if name == "rml2018":                     # build the subset directly from the attached input
            hits = [h for root in SEARCH_ROOTS for h in
                    glob.glob(os.path.join(root, "**", CANDIDATES[name][0]), recursive=True)]
            if not hits:
                raise SystemExit("[rml2018] GOLD_XYZ_OSC.0001_1024.hdf5 not found - in Kaggle: Add Input -> "
                                 "search 'radioml2018' (pinxau1000) -> Add")
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from data.rml2018 import build_rml2018_subset
            build_rml2018_subset(hits[0], args.data_root)
            chosen[name] = CANDIDATES[name][0]
            continue
        fn = find_existing(name, args.data_root)
        if fn:
            print(f"[{name}] already here: {fn}")
            chosen[name] = fn
            continue
        hit = None
        for root in SEARCH_ROOTS:
            for cand in CANDIDATES[name]:
                hits = glob.glob(os.path.join(root, "**", cand), recursive=True)
                if hits:
                    hit = hits[0]
                    break
            if hit:
                break
        if hit:
            fn = os.path.basename(hit)
            print(f"[{name}] copying {hit}")
            shutil.copy(hit, os.path.join(args.data_root, fn))
            chosen[name] = fn
            continue
        link = links.get(name)
        if not link:
            raise SystemExit(f"[{name}] not found in {SEARCH_ROOTS} and no Google Drive link given")
        try:
            import gdown
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
            import gdown
        tmp = os.path.join(args.data_root, f"{name}.download")
        print(f"[{name}] downloading from Google Drive ...", flush=True)
        gdown.download(url=link, output=tmp, quiet=False, fuzzy=True)
        if tarfile.is_tarfile(tmp):
            print(f"[{name}] extracting ...", flush=True)
            fn = extract_any(tmp, CANDIDATES[name], args.data_root)
            os.remove(tmp)
        else:
            fn = CANDIDATES[name][0]
            os.replace(tmp, os.path.join(args.data_root, fn))
        print(f"[{name}] ready: {fn} ({os.path.getsize(os.path.join(args.data_root, fn)) / 2**20:.0f} MB)")
        chosen[name] = fn

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "configs", "paths_local.yaml"), "w", encoding="utf-8") as f:
        f.write(f'data_root: "{args.data_root}"\nfiles:\n')
        for name, fn in chosen.items():
            f.write(f'  {name}: "{fn}"\n')
    print("wrote configs/paths_local.yaml:", chosen)


if __name__ == "__main__":
    main()
