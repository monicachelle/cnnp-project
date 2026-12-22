"""
T4 - Model complexity and speed (from out/efficiency.csv, made by step1_efficiency.py on your computer).

Parameters and FLOPs per signal for 128-sample inputs (RadioML2016.10a model, 11 classes) and for
1024-sample inputs (RadioML2018.01A model, 24 classes); FP32 size; batch-1 CPU latency (1 thread)
with PyTorch and ONNX Runtime; GPU training time per epoch and per run on RadioML2016.10a (Tesla T4).
Lowest value per column in bold.
"""
import csv

import common as c
import tablewriter as tw


def main():
    eff = {}
    with open(c.OUT + "/efficiency.csv") as f:
        for r in csv.DictReader(f):
            eff[(r["dataset"], r["model"])] = r
    keys = [m for m in c.MODEL if m not in c.CONTROLS]
    cols = []
    for m in keys:
        a, b = eff[("rml2016a", m)], eff[("rml2018", m)]
        cols.append(dict(
            m=m, p128=int(a["params"]), p1024=int(b["params"]), f128=float(a["flops"]) / 1e6,
            f1024=float(b["flops"]) / 1e6, size=float(a["size_mb_fp32"]), t=float(a["torch_ms"]),
            ts=float(a["torch_ms_std"]), o=float(a["onnx_ms"]) if a["onnx_ms"] else None,
            o1024=float(b["onnx_ms"]) if b["onnx_ms"] else None, t1024=float(b["torch_ms"]),
            ep=float(a["s_per_epoch"]), run=float(a["train_time_h"])))
    def best(k):
        vals = [x[k] for x in cols if x[k] is not None]
        return min(vals) if vals else None
    spec = [("p128", "{:,}"), ("f128", "{:.2f}"), ("size", "{:.2f}"), ("t", "{:.2f}"), ("o", "{:.2f}"),
            ("p1024", "{:,}"), ("f1024", "{:.1f}"), ("t1024", "{:.2f}"), ("o1024", "{:.2f}"), ("ep", "{:.0f}"),
            ("run", "{:.2f}")]
    rows = []
    for x in cols:
        cells = [c.MODEL[x["m"]]["label"]]
        for k, f in spec:
            v = x[k]
            cells.append({"t": "–" if v is None else f.format(v), "b": v is not None and v == best(k)})
        rows.append(cells + ([{"_shade": True}] if x["m"] == "pe" else []))
    cpu = next(iter(eff.values()))["cpu"]
    tw.write("T4_complexity",
             "TABLE IV. Model complexity, CPU inference latency (batch 1, 1 thread) and training time",
             ["Method", "Params\n(L=128)", "MFLOPs\n(L=128)", "Size FP32\n(MB)", "PyTorch\n(ms, L=128)",
              "ONNX RT\n(ms, L=128)", "Params\n(L=1024)", "MFLOPs\n(L=1024)", "PyTorch\n(ms, L=1024)",
              "ONNX RT\n(ms, L=1024)", "Train\n(s/epoch)", "Train\n(h/run)"], rows,
             notes=f"L=128: RadioML2016.10a models (11 classes); L=1024: RadioML2018.01A models (24 classes). "
                   f"FLOPs counted with torch.utils.flop_counter (1 MAC = 2 FLOPs). Latency: median of 300 calls after "
                   f"100 warm-up calls, best of 3 rounds, on {cpu}; weights below 1e-30 set to 0 before timing. Training: Tesla T4, RadioML2016.10a, mean of 3 seeds. Bold = lowest. "
                   f"PE-CSSMNet+KD is the same network as PE-CSSMNet (same size and speed).")


if __name__ == "__main__":
    main()
