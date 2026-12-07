"""
E8 - efficiency benchmark on THIS computer's CPU (handoff section 9).

For every model: parameters, FLOPs, and batch-1 latency (200 warm-up runs, then the mean of
3000 runs), measured with
  - PyTorch, 1 thread and all threads
  - ONNX Runtime FP32, 1 thread and all threads
  - ONNX Runtime INT8 (dynamic quantization), 1 thread and all threads
plus the ONNX file sizes. Latency does not depend on the trained weights, so this can run before
training finishes (randomly initialised models). INT8 *accuracy* needs trained models (later).

Usage (from the pe_cssmnet folder; close other apps first, keep the laptop plugged in):
  python eval/latency_cpu.py                      # all 4 models, full protocol (~10-20 min)
  python eval/latency_cpu.py --quick              # 20 warm-up / 100 runs, to check it works (~1-2 min)
  python eval/latency_cpu.py --models pe_cssmnet cdscnn

Output: runs/efficiency/latency_<computer>_<date>.csv and a table on screen.
"""
import argparse
import csv
import os
import platform
import statistics
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import build_model, count_params  # noqa: E402

ALL = ["pe_cssmnet", "cdscnn", "mdscnet", "mamca"]


def count_flops(model, x):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x)
    return fc.get_total_flops()


def time_it(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.mean(times), statistics.stdev(times) if len(times) > 1 else 0.0


def export_onnx(model, x, path):
    """Classic TorchScript-based exporter (works for all four models); falls back to the new one."""
    try:
        torch.onnx.export(model, (x,), path, input_names=["iq"], output_names=["scores"], opset_version=17,
                          dynamo=False)
    except TypeError:                                    # very old PyTorch without the dynamo argument
        torch.onnx.export(model, (x,), path, input_names=["iq"], output_names=["scores"], opset_version=17)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL, choices=ALL)
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--num_classes", type=int, default=11)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--runs", type=int, default=3000)
    ap.add_argument("--quick", action="store_true", help="20 warm-up / 100 runs")
    ap.add_argument("--no_onnx", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.warmup, args.runs = 20, 100

    n_all = torch.get_num_threads()
    try:
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic
        have_ort = not args.no_onnx
    except ImportError:
        have_ort = False
        print("onnxruntime not installed - ONNX columns skipped (python -m pip install onnx onnxruntime)")

    host = platform.node() or "pc"
    cpu = platform.processor() or platform.machine()
    print(f"Computer: {host} | {platform.system()} {platform.release()} | CPU: {cpu} | threads: {n_all}")
    print(f"PyTorch {torch.__version__}" + (f" | ONNX Runtime {ort.__version__}" if have_ort else ""))
    print(f"Protocol: batch 1, input (1, 2, {args.length}), {args.warmup} warm-up runs, mean of {args.runs} runs\n")

    rows = []
    tmp = tempfile.mkdtemp(prefix="pe_onnx_")
    torch.manual_seed(0)
    x = torch.randn(1, 2, args.length)
    for name in args.models:
        kwargs = {"length": args.length} if name == "mamca" else {}
        model = build_model(name, args.num_classes, **kwargs).eval()
        row = {"model": name, "params": count_params(model),
               "mflops": count_flops(model, x) / 1e6}
        print(f"[{name}] params {row['params']:,} | {row['mflops']:.2f} MFLOPs")
        with torch.no_grad():
            ref = model(x).numpy()
            for label, th in (("1t", 1), ("all", n_all)):
                torch.set_num_threads(th)
                m, s = time_it(lambda: model(x), args.warmup, args.runs)
                row[f"torch_{label}_ms"], row[f"torch_{label}_std"] = m, s
                print(f"   PyTorch        {label:>3} threads: {m:7.3f} ms (std {s:.3f})")
            torch.set_num_threads(n_all)
        if have_ort:
            fp32 = os.path.join(tmp, f"{name}.onnx")
            int8 = os.path.join(tmp, f"{name}_int8.onnx")
            try:
                export_onnx(model, x, fp32)
                quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8)
                row["onnx_fp32_kb"] = os.path.getsize(fp32) / 1024
                row["onnx_int8_kb"] = os.path.getsize(int8) / 1024
                xn = x.numpy()
                for kind, path in (("fp32", fp32), ("int8", int8)):
                    for label, th in (("1t", 1), ("all", n_all)):
                        so = ort.SessionOptions()
                        so.intra_op_num_threads = th
                        so.inter_op_num_threads = 1
                        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
                        out = sess.run(None, {"iq": xn})[0]
                        if kind == "fp32" and label == "1t":
                            row["onnx_max_abs_diff"] = float(np.abs(out - ref).max())
                        m, s = time_it(lambda: sess.run(None, {"iq": xn}), args.warmup, args.runs)
                        row[f"ort_{kind}_{label}_ms"], row[f"ort_{kind}_{label}_std"] = m, s
                        print(f"   ONNX RT {kind}  {label:>3} threads: {m:7.3f} ms (std {s:.3f})")
                print(f"   ONNX size: FP32 {row['onnx_fp32_kb']:.0f} KB, INT8 {row['onnx_int8_kb']:.0f} KB | "
                      f"FP32 vs PyTorch max difference {row['onnx_max_abs_diff']:.1e}")
            except Exception as e:                       # keep going with the other models
                print(f"   ONNX step failed for {name}: {type(e).__name__}: {e}")
        rows.append(row)
        print()

    out_dir = os.path.join(ROOT, "runs", "efficiency")
    os.makedirs(out_dir, exist_ok=True)
    tag = "quick_" if args.quick else ""
    out = os.path.join(out_dir, f"latency_{tag}{host}_{time.strftime('%Y%m%d_%H%M')}.csv")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "model", k))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    def g(r, k):
        return f"{r[k]:.3f}" if k in r else "-"
    print("Summary (batch-1 latency in ms; lower is better)")
    print(f"{'model':<11} {'params':>8} {'MFLOPs':>8} | {'torch 1t':>9} {'torch all':>9} | {'ORT fp32 1t':>11} "
          f"{'ORT int8 1t':>11}")
    for r in rows:
        print(f"{r['model']:<11} {r['params']:>8,} {r['mflops']:>8.2f} | {g(r, 'torch_1t_ms'):>9} "
              f"{g(r, 'torch_all_ms'):>9} | {g(r, 'ort_fp32_1t_ms'):>11} {g(r, 'ort_int8_1t_ms'):>11}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
