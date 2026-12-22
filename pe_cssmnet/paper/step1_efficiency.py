"""
Step 1 - complexity and speed of every model on every dataset (used by F8 and T4).

For the trained seed-0 model of each (model, dataset): parameters, FLOPs per signal
(torch.utils.flop_counter; MAC = FLOPs/2), FP32 model size, and batch-1 CPU latency measured on
THIS computer with PyTorch (1 thread) and, if installed, ONNX Runtime (1 thread).
Latency = median of --runs timed calls after --warmup calls, best of 3 rounds (robust to background load).
Latency is measured once per architecture and input length: on the RadioML2016.10a model for 128-sample
inputs (re-used for 10b and RML22, which differ only in the number of classes) and on the RadioML2018
model for 1024-sample inputs. Parameters and FLOPs are computed for every dataset. Close other programs and keep the
laptop plugged in while this runs (about 10-15 min with the defaults).
Weights below 1e-30 are set to 0 first (22 Dec 2026, see zero_tiny_weights): they slowed down CDSCNN 5-10 times,
so the CDSCNN latencies measured on 18-19 Dec are not valid.
Output: out/efficiency.csv
"""
import argparse
import csv
import io
import os
import platform
import statistics
import tempfile
import time

import numpy as np
import torch
import yaml

import common as c
from models import build_model, count_params


def load_trained(model_key, ds, prefix=None):
    d = c.run_dir(model_key, ds, 0, prefix)
    with open(os.path.join(d, "config_used.yaml"), encoding="utf-8") as f:
        used = yaml.safe_load(f)
    cfg = used["config"]
    mcfg = dict(cfg["model"])
    n_cls = len(c.results(model_key, ds, 0, prefix)["classes"])
    model = build_model(mcfg.pop("name"), num_classes=n_cls, **mcfg)
    state = torch.load(os.path.join(d, "best.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    return model.eval(), n_cls, int(cfg.get("length", 128) or 128)


TINY = 1e-30      # weights below this size cannot change any output


@torch.no_grad()
def zero_tiny_weights(model, x):
    """Set weights smaller than TINY to exactly 0 before timing; returns the share of such parameters.

    Training with weight decay leaves many weights near 1e-40 ("subnormal" numbers; about 80% of the
    CDSCNN weights on RadioML2016.10a). A CPU handles them 5-10 times slower than normal numbers, so the
    timing would measure this artefact and not the network. The output is checked to stay the same.
    """
    torch.set_flush_denormal(False)        # otherwise these weights already look like 0 and are not found
    ref = model(x)
    n = tot = 0
    for p in model.parameters():
        t = (p != 0) & (p.abs() < TINY)
        n, tot = n + int(t.sum()), tot + p.numel()
        p[t] = 0.0
    for b in model.buffers():
        if b.is_floating_point():
            b[b.abs() < TINY] = 0.0
    assert torch.allclose(model(x), ref, atol=1e-5, rtol=1e-5), "zeroing tiny weights changed the output"
    return n / tot


def flops(model, x):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x)
    return fc.get_total_flops()


def timed(fn, warmup, runs, rounds=3):
    """Median latency in ms. Repeated in `rounds` rounds; the lowest median is kept, because background
    activity on a laptop can only make a call slower, never faster. Returns (median, IQR of that round)."""
    best = None
    for _ in range(rounds):
        for _ in range(warmup):
            fn()
        t = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            t.append((time.perf_counter() - t0) * 1e3)
        q = statistics.quantiles(t, n=4)
        cur = (statistics.median(t), q[2] - q[0])
        if best is None or cur[0] < best[0]:
            best = cur
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--runs", type=int, default=300)
    args = ap.parse_args()
    torch.set_flush_denormal(True)
    try:
        import onnxruntime as ort
    except ImportError:
        ort = None
        print("  onnxruntime not installed -> ONNX latency skipped (python -m pip install onnxruntime)")
    rows = []
    for ds, _ in c.DATASETS:
        for m in c.MODEL:
            if m == "kd" or not c.available(m, ds):      # kd = same network as pe, same size and speed
                continue
            model, n_cls, _ = load_trained(m, ds)
            length = 1024 if ds == "rml2018" else 128
            x = torch.randn(1, 2, length)
            tiny = zero_tiny_weights(model, x)
            row = {"dataset": ds, "model": m, "label": c.MODEL[m]["label"], "classes": n_cls, "length": length,
                   "params": count_params(model), "flops": flops(model, x)}
            row["macs"] = row["flops"] / 2
            row["size_mb_fp32"] = row["params"] * 4 / 2 ** 20
            torch.set_num_threads(1)
            ref = next((r for r in rows if r["dataset"] == "rml2016a" and r["model"] == m), None)
            if ds in ("rml2016b", "rml22") and ref is not None:      # same architecture as 10a -> re-use
                for k in ("torch_ms", "torch_ms_std", "onnx_ms", "onnx_ms_std", "onnx_mb"):
                    row[k] = ref[k]
            else:
                torch.set_flush_denormal(True)       # again for every model: ONNX Runtime can switch it off
                with torch.no_grad():
                    row["torch_ms"], row["torch_ms_std"] = timed(lambda: model(x), args.warmup, args.runs)
                row["onnx_ms"] = row["onnx_ms_std"] = row["onnx_mb"] = ""
                if ort is not None:
                    with tempfile.TemporaryDirectory() as tmp:
                        p = os.path.join(tmp, "m.onnx")
                        try:
                            torch.onnx.export(model, (x,), p, input_names=["iq"], output_names=["scores"],
                                              opset_version=17, dynamo=False)
                        except TypeError:
                            torch.onnx.export(model, (x,), p, input_names=["iq"], output_names=["scores"],
                                              opset_version=17)
                        so = ort.SessionOptions()
                        so.intra_op_num_threads = so.inter_op_num_threads = 1
                        sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
                        xn = {"iq": x.numpy()}
                        row["onnx_ms"], row["onnx_ms_std"] = timed(lambda: sess.run(None, xn), args.warmup, args.runs)
                        row["onnx_mb"] = os.path.getsize(p) / 2 ** 20
            tt = [c.results(m, ds, s)["train_time_s"] for s in c.SEEDS]
            ep = [c.results(m, ds, s)["epochs_run"] for s in c.SEEDS]
            row["train_time_h"] = float(np.mean(tt)) / 3600
            row["epochs"] = float(np.mean(ep))
            row["s_per_epoch"] = float(np.sum(tt) / np.sum(ep))
            row["tiny_weight_share"] = tiny
            row["cpu"] = platform.processor() or platform.machine()
            rows.append(row)
            print(f"  {ds:9s} {row['label']:18s} params {row['params']:>8,}  MFLOPs {row['flops']/1e6:8.2f}  "
                  f"torch {row['torch_ms']:.2f} ms" + (f"  onnx {row['onnx_ms']:.2f} ms" if row["onnx_ms"] != "" else "")
                  + f"  (weights ~0: {100 * tiny:.0f}%)")
    with open(os.path.join(c.OUT, "efficiency.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("  saved efficiency.csv")


if __name__ == "__main__":
    main()
