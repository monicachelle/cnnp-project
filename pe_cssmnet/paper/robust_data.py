"""Read runs/robustness/robustness.csv -> mean and std over seeds per (dataset, model, test, value)."""
import csv
from collections import defaultdict

import numpy as np

import common as c

PREFIX_TO_KEY = {v["prefix"]: k for k, v in c.MODEL.items()}
PHASES = [str(a) for a in range(0, 181, 15)]
CFOS = ["0.0", "0.0001", "0.0002", "0.0005", "0.001", "0.002", "0.005", "0.01"]
CFO_LABELS = ["0", "1e-4", "2e-4", "5e-4", "1e-3", "2e-3", "5e-3", "1e-2"]
PATHS = ["none", "flat", "3tap", "5tap"]
PATH_LABELS = ["No fading", "Flat (1 tap)", "3-tap Rayleigh", "5-tap Rayleigh"]


def model_key(run):
    prefix = run.split("/")[0].rsplit("_", 1)[0]
    return PREFIX_TO_KEY.get(prefix)


def norm_value(test, v):
    if test == "cfo":
        return v if v in ("random",) else str(float(v))
    return str(v)


def load():
    """{(ds, key, test, value): (mean, std, n_seeds, [per-seed values])} for acc, plus a worst-phase entry."""
    acc = defaultdict(list)
    per_seed_phase = defaultdict(dict)
    with open(c.ROBUST_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = model_key(r["run"])
            if k is None:
                continue
            v = norm_value(r["test"], r["value"])
            acc[(r["dataset"], k, r["test"], v)].append(float(r["acc"]))
            if r["test"] == "phase_deg" and v != "random":
                per_seed_phase[(r["dataset"], k, r["seed"])][v] = float(r["acc"])
    out = {key: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v), v)
           for key, v in acc.items()}
    worst = defaultdict(list)
    spread = defaultdict(list)
    for (ds, k, s), d in per_seed_phase.items():
        worst[(ds, k)].append(min(d.values()))
        spread[(ds, k)].append(max(d.values()) - min(d.values()))
    for (ds, k), v in worst.items():
        out[(ds, k, "phase_worst", "-")] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v), v)
        sp = spread[(ds, k)]
        out[(ds, k, "phase_spread", "-")] = (float(np.mean(sp)), float(np.std(sp, ddof=1)) if len(sp) > 1 else 0.0, len(sp), sp)
    return out


def models_in(data, ds):
    return [m for m in c.MODEL if (ds, m, "phase_deg", "0") in data]
