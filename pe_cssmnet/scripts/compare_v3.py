"""
Compare the v3 runs on RML2016.10a with v2b (22 Dec 2026).   python scripts/compare_v3.py

RULE: choose the winner from the VALIDATION columns. The test columns are only for reporting afterwards.
Reads runs/<config>/seed<S>/results.json and history.csv; a run that is not finished is shown as "-".
"""
import csv
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [("A  new blocks", "pe_cssmnet_v3_rml2016a"), ("B  v2b + distillation", "pe_cssmnet_v2b_kd_rml2016a"),
        ("C  new blocks + distillation", "pe_cssmnet_v3_kd_rml2016a"),
        ("D  v2b without memory", "pe_cssmnet_v2b_nossm_rml2016a")]
# finished v2b runs, seeds 0 1 2: accuracy (%) at the best epoch on validation, and on test
V2B = {"val": [61.051, 61.506, 60.670], "test": [61.318, 61.200, 60.890]}


def load(name, seed):
    d = os.path.join(ROOT, "runs", name, f"seed{seed}")
    if not os.path.isfile(os.path.join(d, "results.json")):
        return None
    with open(os.path.join(d, "results.json"), encoding="utf-8") as f:
        r = json.load(f)
    with open(os.path.join(d, "history.csv"), encoding="utf-8") as f:
        h = {int(x["epoch"]): float(x["val_acc"]) for x in csv.DictReader(f)}
    return h[r["best_epoch"]], r["overall_acc"], r["params"]


def cells(v):
    s = "  ".join("  -  " if x is None else f"{x:5.2f}" for x in v)
    ok = [x for x in v if x is not None]
    return s + (f" | {st.mean(ok):5.2f} +- {st.stdev(ok):4.2f}" if len(ok) == 3 else " |       -      ")


def main():
    print(f"{'run':30s} {'params':>7s} | {'VALIDATION seeds 0 1 2':22s}| {'mean +- std':14s} | "
          f"{'TEST seeds 0 1 2':20s} | mean +- std")
    print(f"{'v2b (current model)':30s} {59531:>7,d} | {cells(V2B['val'])} | {cells(V2B['test'])}")
    for label, name in RUNS:
        r = [load(name, s) for s in (0, 1, 2)]
        par = next((x[2] for x in r if x), None)
        print(f"{label:30s} {par or 0:>7,d} | {cells([x and x[0] for x in r])} | {cells([x and x[1] for x in r])}")
        if all(r):
            better = sum(x[0] > v for x, v in zip(r, V2B["val"]))
            print(f"{'':30s} {'':7s}   better than v2b on validation in {better} of 3 seeds")


if __name__ == "__main__":
    main()
