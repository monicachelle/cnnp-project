"""
Count ALL arithmetic operations per signal, with one method for every model (25 Dec 2026).

torch.utils.flop_counter only sees convolutions and matrix products. It misses element-wise work such as the
state updates of PE-CSSMNet and MAMCA, normalisation and activations. Here:
  matrix part  = torch.utils.flop_counter (1 multiply-accumulate = 2 operations)
  element part = one operation per output element of every add, sub, mul, div, exp, sqrt, cos, sin, comparison ...;
                 reductions (sum, mean, var) count their input elements; native batch norm counts 2 per element
Published values may use other rules (the CDSCNN paper reports 9.55 M for a network that needs 37 M here).

Usage:  python eval/count_ops.py
"""
import os
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import build_model  # noqa: E402

UNARY = {"add", "sub", "rsub", "mul", "div", "exp", "log", "log1p", "sqrt", "rsqrt", "cos", "sin", "neg", "abs", "sign",
         "pow", "relu", "sigmoid", "silu", "softplus", "clamp", "clamp_min", "reciprocal", "tanh", "threshold", "sgn",
         "hardtanh", "maximum", "square"}
REDUCE = {"sum", "mean", "var", "max_pool1d_with_indices", "max_pool2d_with_indices", "avg_pool1d", "avg_pool2d",
          "adaptive_avg_pool1d", "_adaptive_avg_pool2d"}
NORM = {"batch_norm", "native_batch_norm", "cudnn_batch_norm", "_batch_norm_impl_index"}
FREE = {"view", "_unsafe_view", "reshape", "transpose", "t", "permute", "slice", "select", "split", "chunk", "cat", "stack",
        "unsqueeze", "squeeze", "expand", "detach", "new_zeros", "zeros", "zeros_like", "alias", "clone", "copy_", "gather",
        "unbind", "split_with_sizes", "narrow", "to", "_to_copy", "convolution", "addmm", "mm", "bmm", "empty", "ones",
        "fill_", "dropout", "flatten", "contiguous", "lift_fresh", "as_strided", "arange", "index", "conv1d", "scalar_tensor"}


class ElementCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops, self.unknown = 0, set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func._schema.name.split("::")[1].rstrip("_") if not func._schema.name.endswith("copy_") else "copy_"
        first = out[0] if isinstance(out, (tuple, list)) else out
        if name in UNARY:
            self.ops += first.numel()
        elif name in REDUCE:
            self.ops += args[0].numel()
        elif name in NORM:
            self.ops += 2 * args[0].numel()
        elif name not in FREE and name + "_" not in FREE:
            self.unknown.add(name)
        return out


@torch.no_grad()
def count(model, length):
    model = model.eval()
    x = torch.randn(1, 2, length)
    fc = FlopCounterMode(display=False)
    with fc:
        model(x)
    ec = ElementCounter()
    with ec:
        model(x)
    if ec.unknown:
        raise RuntimeError(f"operations without a counting rule: {ec.unknown}")
    return fc.get_total_flops(), ec.ops


PE = dict(channels=(32, 32, 48, 64), norm="batch", pool="stats", head_hidden=64)
MODELS = [("PE-CSSMNet v2b", "pe_cssmnet", PE), ("PE-CSSMNet + amplitude branch", "pe_cssmnet", dict(PE, amp_branch=True)),
          ("CDSCNN", "cdscnn", dict(num_blocks=7)), ("MDSCNet (first version)", "mdscnet", {}),
          ("MDSCNet v2 (corrected)", "mdscnet_v2", {}), ("MAMCA", "mamca", {})]

if __name__ == "__main__":
    print(f"{'model':32s} {'length':>6s} {'matrix M':>9s} {'element M':>9s} {'total M':>9s}")
    for length, n_cls in ((128, 11), (1024, 24)):
        for label, name, kw in MODELS:
            kw = dict(kw, length=length) if name == "mamca" else kw
            a, b = count(build_model(name, n_cls, **kw), length)
            print(f"{label:32s} {length:6d} {a / 1e6:9.2f} {b / 1e6:9.2f} {(a + b) / 1e6:9.2f}")
