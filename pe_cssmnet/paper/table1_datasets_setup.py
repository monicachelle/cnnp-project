"""
T1 - Datasets (counted from your result files) and the shared training setup.
Signals per (class, SNR) group are fixed by each dataset (RML2018: our 2% subset); split sizes follow the
same rounding as data/rml.py make_splits (20% test, then 10% of the rest for validation, per group).
The number of test signals is checked against the saved predictions.
"""
import numpy as np

import common as c
import tablewriter as tw

SOURCE = {"rml2016a": "RML2016.10a_dict.pkl (DeepSig)", "rml2016b": "RML2016.10b.dat (DeepSig)",
          "rml22": "RML22.01A (Sathyanarayanan et al.)", "rml2018": "GOLD_XYZ_OSC.0001_1024.hdf5 (DeepSig), 2% subset"}


PER_GROUP = {"rml2016a": 1000, "rml2016b": 6000, "rml22": 2000, "rml2018": 82}


def main():
    rows = []
    for ds, name in c.DATASETS:
        r = c.results("pe", ds, 0)
        _, y, snr = c.preds("pe", ds, 0)
        snrs = sorted(int(k) for k in r["acc_per_snr"])
        groups = len(r["classes"]) * len(snrs)
        g = PER_GROUP[ds]
        g_test = int(round(0.2 * g)); g_val = int(round(0.1 * (g - g_test))); g_train = g - g_test - g_val
        total, n_test = g * groups, g_test * groups
        assert n_test == len(y), (ds, n_test, len(y))
        step = snrs[1] - snrs[0]
        length = 1024 if ds == "rml2018" else 128
        rows.append([name, str(len(r["classes"])), f"{snrs[0]} to {snrs[-1]} dB (step {step})", str(len(snrs)),
                     str(length), f"{total:,}", f"{g_train * groups:,} / {g_val * groups:,} / {n_test:,}",
                     SOURCE[ds]])
    tw.write("T1a_datasets", "TABLE I(a). Datasets used in the experiments",
             ["Dataset", "Classes", "SNR range", "SNR\nlevels", "Length\n(samples)", "Signals",
              "Train / val / test", "Source file"], rows,
             notes="Splits are stratified per (class, SNR) group: 72% train, 8% validation, 20% test, fixed by the seed "
                   "(0, 1, 2) and identical for every model. RadioML2018.01A: stratified 2% subset of the 2,555,904 "
                   "signals (24 classes × 26 SNRs × 82 signals per group = 51,168).")
    setup = [["Optimiser", "Adam, learning rate 1e-3, weight decay 5e-4"],
             ["Batch size / max. epochs", "256 / 100"],
             ["Learning-rate schedule", "ReduceLROnPlateau on validation loss, factor 0.5, patience 5"],
             ["Early stopping", "patience 15 epochs on validation loss; best-validation checkpoint is tested"],
             ["Gradient clipping", "global norm 1.0"],
             ["Loss", "cross-entropy"],
             ["Input normalisation", "per-signal RMS power normalisation (all models)"],
             ["Seeds", "0, 1, 2 (data split, initialisation and batch order); mean ± sample std reported"],
             ["Hardware", "NVIDIA Tesla T4 (Kaggle); RML22 PE-CSSMNet runs on an RTX 3050 laptop GPU"],
             ["Robustness / latency tests", "CPU (laptop), trained best-validation checkpoints"]]
    tw.write("T1b_training_setup", "TABLE I(b). Training setup shared by all models", ["Setting", "Value"], setup,
             wide=False, col_align="ll")


if __name__ == "__main__":
    main()
