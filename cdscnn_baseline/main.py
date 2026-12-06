
import argparse
import base64
import glob
import html
import json
import math
import os
import pickle
import platform
import random
import shutil
import sys
import tarfile
import textwrap
import time
import webbrowser

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import matplotlib
    matplotlib.use("Agg")                     # save figures to files, no pop-up windows
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.metrics import confusion_matrix, precision_score, recall_score
except ImportError as _e:
    print(f"\n  A required library is missing: {_e.name}")
    print("  Install the libraries with:  python -m pip install torch numpy scikit-learn matplotlib\n")
    sys.exit(1)


# =============================================================================
# PART 1 - SETTINGS  (all values are the ones used in the paper, Sec. III-B)
# =============================================================================
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")

SETTINGS = {
    "split": [0.8, 0.1, 0.1],     # train / validation / test for every (modulation, SNR) group
    "batch_size": 128,
    "learning_rate": 1e-3,        # Adam optimiser
    "cosine_restart_epochs": 10,  # learning rate follows a cosine curve, restarted every 10 epochs
    "patience": 10,               # early stopping: stop after 10 epochs without improvement
    "max_epochs": 200,
    "num_cdsc_blocks": 7,         # the paper's best setting (Fig. 4)
    "finetune_10b_split": [0.05, 0.01, 0.025],   # 5% train, 1% validation, 2.5% test (Sec. III-G)
}

# Numbers reported in the paper - used to compare our results
PAPER = {"oa": 62.63, "prec": 71.90, "rec": 62.63, "pos": 91.60, "neg": 43.62, "max": 93.19,
         "params": 0.33, "val_loss": 1.038, "val_acc": 62.47, "infer": 2.09}
PAPER_10B = {"oa": 63.15, "pos": 91.12}
PAPER_TABLE = [   # Table II, RadioML2016.10a: OA, precision, recall, params (M), time (ms), min val loss
    ("MCLDNN", "real-valued CNN + LSTM", 61.41, 70.94, 61.41, 0.41, 4.16, 1.061),
    ("CLDNN", "real-valued CNN + LSTM", 57.28, 67.47, 57.28, 0.52, 2.24, 1.126),
    ("IC-AMCNET", "real-valued CNN", 57.00, 66.97, 57.00, 1.26, 3.25, 1.140),
    ("CNN2", "real-valued CNN", 57.24, 66.70, 57.24, 0.86, 3.47, 1.118),
    ("CDSN", "complex-valued CNN", 59.21, 68.37, 59.21, 1.33, 3.18, 1.094),
    ("CDSCNN (paper)", "complex-valued CNN (this method)", 62.63, 71.90, 62.63, 0.33, 2.09, 1.038),
]
PRETTY = {"PAM4": "4-PAM", "QAM16": "16-QAM", "QAM64": "64-QAM"}


def pn(m):
    return PRETTY.get(m, m)


# =============================================================================
# PART 2 - TERMINAL PRINTING (plain ASCII so it looks right in every terminal)
# =============================================================================
W = 76


def title_box(text):
    print("\n" + "=" * W)
    print(text.center(W))
    print("=" * W)


def step(n, total, text):
    print("\n" + "-" * W)
    print(f"  STEP {n}/{total}:  {text}")
    print("-" * W)


def line(label, value, ok=None):
    tag = "" if ok is None else ("[ OK ] " if ok else "[FAIL] ")
    print(f"  {tag}{label:<31}: {value}")


def say(text):
    for ln in textwrap.wrap(text, W - 4) or [""]:
        print("  " + ln)


def fmt_time(sec):
    sec = int(max(0, sec))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


def progress(prefix, done, total, loss, acc, t0):
    """Live progress line (under 80 characters, so it never wraps)."""
    frac = done / total
    bar = "#" * int(frac * 20) + "-" * (20 - int(frac * 20))
    el = time.time() - t0
    eta = el / frac - el if frac > 0 else 0
    print(f"\r {prefix} [{bar}] {frac * 100:3.0f}% | loss {loss:.3f} acc {acc * 100:4.1f}% "
          f"| ~{int(eta // 60)}m{int(eta % 60):02d}s left ", end="", flush=True)


def clear_progress():
    print("\r" + " " * 79 + "\r", end="", flush=True)


# =============================================================================
# PART 3 - COMPLEX-VALUED LAYERS  (paper Sec. II-A to II-E)
#
# A complex feature map with C channels is stored as a real tensor (B, 2C, L):
# the first C channels are the real parts, the last C the imaginary parts.
# A RadioML signal (2, 128) = [I; Q] is therefore 1 complex channel: I + jQ.
# =============================================================================
def split_ri(x):
    c = x.shape[1] // 2
    return x[:, :c], x[:, c:]


def merge_ri(r, i):
    return torch.cat([r, i], dim=1)


class ComplexConv1d(nn.Module):
    """Eq. (1):  K*z = (Kr*zr - Ki*zi) + j(Ki*zr + Kr*zi).
    Computed as one real convolution with the block kernel [[Kr, -Ki], [Ki, Kr]] (same maths, faster).
    Parameters = (K*N + 1)*M*2  (Eq. 13)."""

    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv_r = nn.Conv1d(in_ch, out_ch, kernel_size, stride, padding)
        self.conv_i = nn.Conv1d(in_ch, out_ch, kernel_size, stride, padding)

    def forward(self, x):
        Wr, Wi = self.conv_r.weight, self.conv_i.weight
        W_ = torch.cat([torch.cat([Wr, -Wi], 1), torch.cat([Wi, Wr], 1)], 0)
        b = torch.cat([self.conv_r.bias - self.conv_i.bias, self.conv_i.bias + self.conv_r.bias])
        return F.conv1d(x, W_, b, self.conv_r.stride, self.conv_r.padding)


class ComplexLinear(nn.Module):
    """Eq. (2): complex fully connected layer (CFC)."""

    def __init__(self, in_f, out_f):
        super().__init__()
        self.fc_r = nn.Linear(in_f, out_f)
        self.fc_i = nn.Linear(in_f, out_f)

    def forward(self, x):
        Wr, Wi = self.fc_r.weight, self.fc_i.weight
        W_ = torch.cat([torch.cat([Wr, -Wi], 1), torch.cat([Wi, Wr], 1)], 0)
        b = torch.cat([self.fc_r.bias - self.fc_i.bias, self.fc_i.bias + self.fc_r.bias])
        return F.linear(x, W_, b)


class ComplexBatchNorm1d(nn.Module):
    """Eqs. (3)-(6): complex batch normalisation = 2-D whitening of (real, imag), then
    gamma (2x2 matrix) and beta (complex). Init: gamma_rr = gamma_ii = 1/sqrt(2), gamma_ri = beta = 0."""

    def __init__(self, n, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.gamma_rr = nn.Parameter(torch.full((n,), 1 / math.sqrt(2)))
        self.gamma_ii = nn.Parameter(torch.full((n,), 1 / math.sqrt(2)))
        self.gamma_ri = nn.Parameter(torch.zeros(n))
        self.beta_r = nn.Parameter(torch.zeros(n))
        self.beta_i = nn.Parameter(torch.zeros(n))
        for name, val in [("mean_r", 0.), ("mean_i", 0.), ("Vrr", 1.), ("Vii", 1.), ("Vri", 0.)]:
            self.register_buffer("running_" + name, torch.full((n,), val))

    def forward(self, x):
        xr, xi = split_ri(x)
        dims = [0] + list(range(2, xr.dim()))
        shp = [1, -1] + [1] * (xr.dim() - 2)
        if self.training:
            mr, mi = xr.mean(dims), xi.mean(dims)
            cr, ci = xr - mr.view(shp), xi - mi.view(shp)
            Vrr = (cr * cr).mean(dims) + self.eps
            Vii = (ci * ci).mean(dims) + self.eps
            Vri = (cr * ci).mean(dims)
            with torch.no_grad():
                m = self.momentum
                for buf, val in [(self.running_mean_r, mr), (self.running_mean_i, mi), (self.running_Vrr, Vrr),
                                 (self.running_Vii, Vii), (self.running_Vri, Vri)]:
                    buf.mul_(1 - m).add_(m * val)
        else:
            cr = xr - self.running_mean_r.view(shp)
            ci = xi - self.running_mean_i.view(shp)
            Vrr, Vii, Vri = self.running_Vrr, self.running_Vii, self.running_Vri
        s = torch.sqrt((Vrr * Vii - Vri * Vri).clamp_min(self.eps))     # inverse square root of V
        t = torch.sqrt(Vrr + Vii + 2 * s)
        k = 1.0 / (s * t)
        Wrr, Wii, Wri = ((Vii + s) * k).view(shp), ((Vrr + s) * k).view(shp), (-Vri * k).view(shp)
        zr, zi = Wrr * cr + Wri * ci, Wri * cr + Wii * ci                # whitened z
        g_rr, g_ii, g_ri = self.gamma_rr.view(shp), self.gamma_ii.view(shp), self.gamma_ri.view(shp)
        return merge_ri(g_rr * zr + g_ri * zi + self.beta_r.view(shp),
                        g_ri * zr + g_ii * zi + self.beta_i.view(shp))


class CReLU(nn.Module):
    """Eq. (10): CReLU(z) = ReLU(zr) + j ReLU(zi)."""

    def forward(self, x):
        return F.relu(x)


class ComplexMaxPool1d(nn.Module):
    """Eqs. (7)-(9): max pooling decided by the MAGNITUDE |z|, so each kept value keeps its
    own real and imaginary part (magnitude and phase stay matched)."""

    def __init__(self, k=2):
        super().__init__()
        self.k = k

    def forward(self, x):
        xr, xi = split_ri(x)
        _, idx = F.max_pool1d(torch.sqrt(xr * xr + xi * xi + 1e-12), self.k, self.k, return_indices=True)
        return merge_ri(torch.gather(xr, 2, idx), torch.gather(xi, 2, idx))


class CDSC(nn.Module):
    """Sec. II-E / Fig. 2: complex-valued depthwise separable convolution =
    real depthwise conv (each channel alone) + complex 1x1 pointwise conv (mixes channels).
    Parameters = (K+1)*2N + (N+1)*M*2  (Eq. 15)."""

    def __init__(self, in_ch, out_ch, k=3):
        super().__init__()
        self.dwc = nn.Conv1d(2 * in_ch, 2 * in_ch, k, padding=k // 2, groups=2 * in_ch)
        self.pwc = ComplexConv1d(in_ch, out_ch, 1)

    def forward(self, x):
        return self.pwc(self.dwc(x))


def modulus(x):
    """|O| = sqrt(Or^2 + Oi^2), Eq. (17) - Softmax is applied by the loss function."""
    r, i = split_ri(x)
    return torch.sqrt(r * r + i * i + 1e-8)


# =============================================================================
# PART 4 - THE CDSCNN MODEL  (paper Fig. 3)   ~0.335 M parameters (paper: 0.33 M)
# =============================================================================
def cc_cbn(i, o, k=3, stride=1):
    return nn.Sequential(ComplexConv1d(i, o, k, stride, k // 2), ComplexBatchNorm1d(o))


class ResDownStage(nn.Module):
    """Residual stage that halves the signal length: CDSC layers + CMP, with a projection shortcut."""

    def __init__(self, i, mid, o, pre_act):
        super().__init__()
        layers = [CReLU()] if pre_act else []
        layers += [CDSC(i, mid), ComplexBatchNorm1d(mid), CReLU(),
                   CDSC(mid, o), ComplexBatchNorm1d(o), ComplexMaxPool1d(2)]
        self.main = nn.Sequential(*layers)
        self.shortcut = cc_cbn(i, o, k=1, stride=2)

    def forward(self, x):
        return self.main(x) + self.shortcut(x)


class CDSCBlock(nn.Module):
    """The plug-and-play CDSC block (identity shortcut)."""

    def __init__(self, ch=64):
        super().__init__()
        self.main = nn.Sequential(CReLU(),
                                  CDSC(ch, ch), ComplexBatchNorm1d(ch), CReLU(),
                                  CDSC(ch, ch), ComplexBatchNorm1d(ch), CReLU(),
                                  CDSC(ch, ch), ComplexBatchNorm1d(ch))

    def forward(self, x):
        return self.main(x) + x


class CDSCNN(nn.Module):
    """Input (B, 2, 128) -> stem -> 3 down-stages + 7 CDSC blocks -> CAP (256 complex neurons)
    -> CFC -> modulus -> class scores."""

    def __init__(self, num_classes=11, num_blocks=7):
        super().__init__()
        self.stem = nn.Sequential(cc_cbn(1, 8), CReLU(), cc_cbn(8, 16), CReLU())
        self.stage1 = ResDownStage(16, 32, 32, pre_act=False)           # length 128 -> 64
        self.stage2 = ResDownStage(32, 64, 64, pre_act=True)            # 64 -> 32
        self.blocks = nn.Sequential(*[CDSCBlock(64) for _ in range(num_blocks)])
        self.stage3 = ResDownStage(64, 64, 128, pre_act=True)           # 32 -> 16
        self.head = nn.Sequential(CDSC(128, 256), ComplexBatchNorm1d(256), CReLU())
        self.classifier = ComplexLinear(256, num_classes)
        self.freeze_features = False

    def features(self, x):
        """The 256 complex neurons after complex average pooling (CAP), as 512 real numbers."""
        for part in (self.stem, self.stage1, self.stage2, self.blocks, self.stage3, self.head):
            x = part(x)
        return x.mean(dim=2)

    def forward(self, x):
        return modulus(self.classifier(self.features(x)))

    def freeze_feature_extractor(self, num_classes):
        """For the cross-dataset test: keep everything fixed except a new classifier."""
        self.classifier = ComplexLinear(256, num_classes).to(next(self.parameters()).device)
        for name, p in self.named_parameters():
            p.requires_grad = name.startswith("classifier.")
        self.freeze_features = True

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_features:
            for name, m in self.named_children():
                if name != "classifier":
                    m.eval()
        return self


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# =============================================================================
# PART 5 - DATASET  (RadioML2016.10a / 10b)
# =============================================================================
_ALLOWED_PICKLE = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
                   ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
                   ("numpy", "ndarray"), ("numpy", "dtype")}


class SafeUnpickler(pickle.Unpickler):
    """The dataset only contains NumPy arrays - anything else is refused (protects against bad files)."""

    def find_class(self, module, name):
        if (module, name) in _ALLOWED_PICKLE:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected object in dataset file: {module}.{name}")


def find_dataset(version):
    """Find RadioML2016.<version> in data/. Extracts a .tar.bz2 archive once if needed."""
    pats = (["RML2016.10a_dict.pkl", "RML2016.10a_dict_optimized.pkl", "RML2016.10a*.pkl"] if version == "10a"
            else ["RML2016.10b.dat", "RML2016.10b*.dat", "RML2016.10b*.pkl"])
    for _ in range(2):
        for p in pats:
            hits = sorted(glob.glob(os.path.join(DATA_DIR, p)))
            if hits:
                return hits[0]
        archives = sorted(glob.glob(os.path.join(DATA_DIR, f"RML2016.{version}*.tar*")))
        if not archives:
            return None
        say(f"Found {os.path.basename(archives[0])} - extracting it once (1-2 minutes) ...")
        with tarfile.open(archives[0], "r:*") as tar:
            for m in tar.getmembers():
                if m.isfile() and m.name.endswith((".pkl", ".dat")):
                    m.name = os.path.basename(m.name)
                    try:
                        tar.extract(m, DATA_DIR, filter="data")
                    except TypeError:
                        tar.extract(m, DATA_DIR)
    return None


def load_dataset(path, fractions, seed):
    """Load a RadioML file and split EVERY (modulation, SNR) group with the given fractions.
    Returns: list of (X, y, snr) per split, list of modulations, list of SNRs."""
    with open(path, "rb") as f:
        data = SafeUnpickler(f, encoding="latin1").load()
    mods = sorted({k[0] for k in data})
    snrs = sorted({k[1] for k in data})
    rng = np.random.RandomState(seed)
    parts = [([], [], []) for _ in fractions]
    for mi, mod in enumerate(mods):
        for snr in snrs:
            arr = np.asarray(data[(mod, snr)], dtype=np.float32)
            idx = rng.permutation(len(arr))
            start = 0
            for k, fr in enumerate(fractions):
                cnt = int(round(fr * len(arr)))
                sel = idx[start:start + cnt]
                start += cnt
                parts[k][0].append(arr[sel])
                parts[k][1].append(np.full(len(sel), mi, np.int64))
                parts[k][2].append(np.full(len(sel), snr, np.int64))
    del data
    return [tuple(np.concatenate(a) for a in p) for p in parts], mods, snrs


def make_loader(X, y, batch_size, shuffle):
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


# =============================================================================
# PART 6 - SELF-CHECKS: every layer is compared with true complex arithmetic
# =============================================================================
def self_checks():
    torch.manual_seed(0)
    results = []
    to_c = lambda x: torch.complex(*[t.double() for t in split_ri(x)])

    cc = ComplexConv1d(3, 5, 3, padding=1)
    x = torch.randn(4, 6, 20)
    bias = torch.cat([cc.conv_r.bias - cc.conv_i.bias, cc.conv_i.bias + cc.conv_r.bias]).view(1, -1, 1)
    Wc = torch.complex(cc.conv_r.weight.double(), cc.conv_i.weight.double())
    results.append(("Complex convolution (Eq. 1)",
                    torch.allclose(to_c(cc(x) - bias), F.conv1d(to_c(x), Wc, padding=1), atol=1e-5)))

    fc = ComplexLinear(7, 4)
    z = torch.randn(3, 14)
    bias = torch.cat([fc.fc_r.bias - fc.fc_i.bias, fc.fc_i.bias + fc.fc_r.bias])
    Wl = torch.complex(fc.fc_r.weight.double(), fc.fc_i.weight.double())
    results.append(("Complex fully connected (Eq. 2)", torch.allclose(to_c(fc(z) - bias), to_c(z) @ Wl.T, atol=1e-5)))

    bn = ComplexBatchNorm1d(4)
    with torch.no_grad():
        bn.gamma_rr.fill_(1); bn.gamma_ii.fill_(1)
    a = torch.randn(256, 4, 50)
    yr, yi = split_ri(bn(torch.cat([3 * a + 1, 0.5 * a + 2 * torch.randn(256, 4, 50) - 1], 1)))
    white = (torch.allclose((yr ** 2).mean((0, 2)), torch.ones(4), atol=1e-3) and
             torch.allclose((yi ** 2).mean((0, 2)), torch.ones(4), atol=1e-3) and (yr * yi).mean((0, 2)).abs().max() < 1e-3)
    results.append(("Complex batch norm (Eqs. 3-6)", bool(white)))

    yr, yi = split_ri(ComplexMaxPool1d(2)(torch.tensor([[[3., 0., 0.1, -5.], [0., 2.9, 0.1, 0.]]])))
    results.append(("Complex max pooling (Eqs. 7-9)", torch.equal(yr, torch.tensor([[[3., -5.]]]))))

    results.append(("CDSC parameters (Eq. 15)", n_params(CDSC(64, 128, 3)) == 4 * 128 + 65 * 128 * 2))

    m = CDSCNN()
    out = m(torch.randn(2, 2, 128))
    results.append((f"Whole model ({n_params(m) / 1e6:.3f} M params)",
                    out.shape == (2, 11) and abs(n_params(m) / 1e6 - 0.33) < 0.01 and bool((out >= 0).all())))
    return results


# =============================================================================
# PART 7 - TRAINING  (Adam, cosine restarts, early stopping, keep best model)
#          Progress is saved after every epoch so training can be resumed.
# =============================================================================
def run_epoch(model, loader, device, criterion, optimizer=None, scheduler=None, epoch=0, label=None):
    train = optimizer is not None
    model.train(train)
    total, correct, n = 0.0, 0, 0
    iters, t0 = len(loader), time.time()
    every = max(1, iters // 50)
    with torch.set_grad_enabled(train):
        for it, (xb, yb) in enumerate(loader):
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = criterion(out, yb)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step(epoch + (it + 1) / iters)
            total += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            n += len(yb)
            if label and ((it + 1) % every == 0 or it + 1 == iters):
                progress(label, it + 1, iters, total / n, correct / n, t0)
    if label:
        clear_progress()
    return total / n, correct / n


EPOCH_HEADER = ("  Epoch |   LR     | Train loss | Train acc | Val loss | Val acc |  Time   | Note\n"
                "  ------+----------+------------+-----------+----------+---------+---------+---------------")


def train_model(model, train_dl, val_dl, device, out_dir, info, max_epochs, finish_now=False):
    """Trains with the paper's settings. Saves best_model.pt (lowest validation loss) and
    checkpoint_last.pt (to resume). Returns the training history."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=SETTINGS["cosine_restart_epochs"])
    best_path = os.path.join(out_dir, "best_model.pt")
    last_path = os.path.join(out_dir, "checkpoint_last.pt")
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time"]}
    start, best, wait, best_epoch, spent = 0, float("inf"), 0, 0, 0.0

    if os.path.isfile(last_path):                           # ---- resume ----
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        hist, start, best, wait, best_epoch, spent = (ck["hist"], ck["epoch"], ck["best"], ck["wait"],
                                                      ck["best_epoch"], ck["spent"])
        say(f"RESUMING: {start} epoch(s) were already finished earlier (best so far: epoch {best_epoch}, "
            f"validation loss {best:.4f}). Continuing from epoch {start + 1}.")

    if finish_now:
        info["stop_reason"] = "stopped early by the user (python main.py --finish)"
        if not os.path.isfile(best_path):
            say("No trained model saved yet - nothing to finish. Run  python main.py  first.")
            sys.exit(1)
        return hist, best_epoch, spent

    stop_reason = f"reached the maximum of {max_epochs} epochs"
    if wait >= SETTINGS["patience"]:
        stop_reason = "early stopping - validation loss did not improve for 10 epochs in a row"
        start = max_epochs
    print()
    print(EPOCH_HEADER)
    for i, (trl, tra, val, vaa, lr, et) in enumerate(zip(*[hist[k] for k in
                                                         ["train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time"]])):
        print(f"  {i + 1:5d} | {lr:.2e} | {trl:10.4f} | {tra * 100:8.2f}% | {val:8.4f} | {vaa * 100:6.2f}% "
              f"| {fmt_time(et):>7} | (earlier run)")
    try:
        for epoch in range(start, max_epochs):
            t0 = time.time()
            lr = optimizer.param_groups[0]["lr"]
            trl, tra = run_epoch(model, train_dl, device, criterion, optimizer, scheduler, epoch,
                                 label=f"Ep {epoch + 1:>3} train")
            val, vaa = run_epoch(model, val_dl, device, criterion, label=f"Ep {epoch + 1:>3} val  ")
            et = time.time() - t0
            spent += et
            for k, v in zip(hist, [trl, tra, val, vaa, lr, et]):
                hist[k].append(v)
            if val < best:
                best, wait, best_epoch = val, 0, epoch + 1
                torch.save({"model": model.state_dict()}, best_path)
                note = "best so far (saved)"
            else:
                wait += 1
                note = f"no improvement {wait}/{SETTINGS['patience']}"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "hist": hist, "epoch": epoch + 1, "best": best,
                        "wait": wait, "best_epoch": best_epoch, "spent": spent}, last_path)
            print(f"  {epoch + 1:5d} | {lr:.2e} | {trl:10.4f} | {tra * 100:8.2f}% | {val:8.4f} | {vaa * 100:6.2f}% "
                  f"| {fmt_time(et):>7} | {note}")
            if epoch == start and max_epochs > 2:
                say(f"(One epoch takes about {fmt_time(et)}. Training usually needs 40-80 epochs; it stops by "
                    f"itself. Progress is saved after every epoch.)")
            if wait >= SETTINGS["patience"]:
                stop_reason = "early stopping - validation loss did not improve for 10 epochs in a row"
                print("\n  Early stopping: the validation loss has not improved for 10 epochs - training is done.")
                break
    except KeyboardInterrupt:
        clear_progress()
        print("\n")
        say(f"PAUSED. All finished epochs are saved ({len(hist['val_loss'])} so far).")
        say("To CONTINUE training later:          python main.py")
        say("To STOP here and get results now:    python main.py --finish")
        sys.exit(0)
    info["stop_reason"] = stop_reason
    return hist, best_epoch, spent


# =============================================================================
# PART 8 - TESTING AND MEASURING  (paper Table II, Fig. 6, Fig. 7)
# =============================================================================
@torch.no_grad()
def predict(model, X, device, bs=1024):
    model.eval()
    return np.concatenate([model(torch.from_numpy(X[i:i + bs]).to(device)).argmax(1).cpu().numpy()
                           for i in range(0, len(X), bs)])


@torch.no_grad()
def get_features(model, X, device, bs=1024):
    model.eval()
    return np.concatenate([model.features(torch.from_numpy(X[i:i + bs]).to(device)).cpu().numpy()
                           for i in range(0, len(X), bs)])


@torch.no_grad()
def inference_ms(model, device, n=300):
    model.eval()
    x = torch.randn(1, 2, 128, device=device)
    for _ in range(20):
        model(x)
    t0 = time.perf_counter()
    for _ in range(n):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000 / n


def evaluate(model, X, y, s, mods, snrs, device):
    yp = predict(model, X, device)
    k = list(range(len(mods)))
    res = {"overall_accuracy": float((yp == y).mean() * 100),
           "precision_macro": float(precision_score(y, yp, average="macro", zero_division=0) * 100),
           "recall_macro": float(recall_score(y, yp, average="macro", zero_division=0) * 100),
           "acc_per_snr": {int(v): float((yp[s == v] == y[s == v]).mean() * 100) for v in snrs},
           "confusion_all": confusion_matrix(y, yp, labels=k).tolist(),
           "params_M": n_params(model) / 1e6, "inference_ms": inference_ms(model, device),
           "n_test": int(len(y)), "mods": mods}
    sa = res["acc_per_snr"]
    res["avg_0_18"] = float(np.mean([sa[v] for v in snrs if v >= 0]))
    res["avg_m14_m2"] = float(np.mean([sa[v] for v in snrs if -14 <= v <= -2])) if min(snrs) <= -14 else None
    res["max_acc"] = max(sa.values())
    res["best_snr"] = max(sa, key=sa.get)
    if 4 in snrs:
        res["confusion_4dB"] = confusion_matrix(y[s == 4], yp[s == 4], labels=k).tolist()
    return res


def verdict(oa, paper_oa, quick):
    if quick:
        return "QUICK TRIAL", ("This was a short trial (10% of the data, 2 epochs) to check that everything works. "
                               "Its scores are NOT meant to match the paper. Run  python main.py  for real results.")
    d = oa - paper_oa
    if abs(d) <= 1.0:
        return "REPRODUCED", (f"Our overall accuracy is within 1 percentage point of the paper ({d:+.2f}). Small "
                              "differences like this are normal between runs, computers and software versions.")
    if d > 1.0:
        return "ABOVE PAPER", f"Our overall accuracy is {d:.2f} points higher than the paper."
    if d >= -3.0:
        return "CLOSE", f"Our overall accuracy is {-d:.2f} points below the paper - close, within normal variation."
    return "BELOW PAPER", (f"Our overall accuracy is {-d:.2f} points below the paper. Training was probably stopped "
                           "too early; let it run until it stops by itself.")


def print_results(res, paper, quick, title):
    title_box(title)
    rows = [("Overall accuracy", res["overall_accuracy"], paper.get("oa")),
            ("Precision (average)", res["precision_macro"], paper.get("prec")),
            ("Recall (average)", res["recall_macro"], paper.get("rec")),
            ("Avg accuracy 0..18 dB", res["avg_0_18"], paper.get("pos")),
            ("Avg accuracy -14..-2 dB", res["avg_m14_m2"], paper.get("neg")),
            ("Best accuracy (any SNR)", res["max_acc"], paper.get("max"))]
    print(f"  {'Measure':<26}| {'Ours':>9} | {'Paper':>9} | {'Diff':>7}")
    print("  " + "-" * 26 + "+" + "-" * 11 + "+" + "-" * 11 + "+" + "-" * 8)
    for name, v, p in rows:
        if v is None:
            continue
        print(f"  {name:<26}| {v:8.2f}% | " + (f"{p:8.2f}% | {v - p:+7.2f}" if p is not None else f"{'-':>9} | {'-':>7}"))
    print(f"  {'Model size':<26}| {res['params_M']:7.3f} M | " + (f"{paper['params']:7.2f} M |" if "params" in paper else ""))
    tag, text = verdict(res["overall_accuracy"], paper["oa"], quick)
    print()
    say(f"VERDICT: {tag}. {text}")
    print("\n  Accuracy at each noise level (SNR):")
    for v, a in sorted(res["acc_per_snr"].items()):
        print(f"   {v:>4} dB | {a:6.2f}% | " + "#" * int(round(a / 100 * 40)))


# =============================================================================
# PART 9 - FIGURES  (paper Fig. 5, 6, 7, 9 and training curves)
# =============================================================================
def fig_training(hist, path):
    ep = range(1, len(hist["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, hist["train_loss"], label="training"); ax[0].plot(ep, hist["val_loss"], label="validation")
    ax[0].set(xlabel="epoch", ylabel="loss (lower is better)", title="Loss")
    ax[1].plot(ep, [a * 100 for a in hist["train_acc"]], label="training")
    ax[1].plot(ep, [a * 100 for a in hist["val_acc"]], label="validation")
    ax[1].set(xlabel="epoch", ylabel="accuracy % (higher is better)", title="Accuracy")
    for a in ax:
        a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_acc_snr(acc, path, title):
    snrs = sorted(acc)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(snrs, [acc[s] for s in snrs], "o-", lw=2, label="CDSCNN (ours)")
    ax.axhline(100 / 11, ls="--", c="gray", lw=1, label="random guessing (9.1%)")
    ax.set(xlabel="SNR (dB)   <- noisy        clean ->", ylabel="classification accuracy (%)", title=title, ylim=(0, 100))
    ax.grid(alpha=.3); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_confusion(cm, mods, path, title):
    cm = np.asarray(cm, float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    names = [pn(m) for m in mods]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > .5 else "black")
    ax.set(xlabel="model's answer", ylabel="true type", title=title)
    fig.colorbar(im, fraction=.046, pad=.04)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_tsne(feats, labels, mods, path, title):
    emb = TSNE(n_components=2, init="pca", random_state=0, perplexity=min(30, max(5, len(feats) // 4))).fit_transform(feats)
    emb = (emb - emb.min(0)) / (emb.max(0) - emb.min(0) + 1e-12)
    cmap = plt.get_cmap("tab20" if len(mods) > 10 else "tab10")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for c in range(len(mods)):
        m = labels == c
        ax.scatter(emb[m, 0], emb[m, 1], s=8, color=cmap(c), label=pn(mods[c]))
    ax.set_title(title); ax.legend(fontsize=7, markerscale=2)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_complex_plane(feats, labels, mods, path):
    cols, n = 4, len(mods)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    for c in range(n):
        f = feats[labels == c].mean(0)
        z = f[:256] + 1j * f[256:]
        axes[c].scatter(z.real, z.imag, c=np.mod(np.angle(z), 2 * np.pi), cmap="hsv", vmin=0, vmax=2 * np.pi, s=10)
        axes[c].axhline(0, color="gray", lw=.5); axes[c].axvline(0, color="gray", lw=.5)
        axes[c].set_title(pn(mods[c])); axes[c].set_aspect("equal", adjustable="datalim")
    for a in axes[n:]:
        a.axis("off")
    fig.suptitle("256 complex-valued features per type (distance = strength, colour = phase)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def make_figures(model, Xte, yte, ste, mods, res, hist, device, out):
    fig_training(hist, os.path.join(out, "fig_training_curves.png"))
    fig_acc_snr(res["acc_per_snr"], os.path.join(out, "fig6_accuracy_vs_snr.png"), "Accuracy vs noise level (RadioML2016.10a)")
    fig_confusion(res["confusion_all"], mods, os.path.join(out, "fig_confusion_all_snr.png"), "Confusion matrix - all SNRs")
    if "confusion_4dB" in res:
        fig_confusion(res["confusion_4dB"], mods, os.path.join(out, "fig7_confusion_4dB.png"), "Confusion matrix at 4 dB")
    for snr in (-4, 18):
        m = ste == snr
        if m.any():
            f = get_features(model, Xte[m], device)
            fig_tsne(f, yte[m], mods, os.path.join(out, f"fig5_tsne_{snr}dB.png"), f"t-SNE of learned features ({snr} dB)")
            if snr == 18:
                fig_complex_plane(f, yte[m], mods, os.path.join(out, "fig9_complex_plane_18dB.png"))


# =============================================================================
# PART 10 - CROSS-DATASET TEST ON RadioML2016.10b  (paper Sec. III-G, Fig. 8)
# =============================================================================
def finetune_10b(path, out, device, seed, quick):
    say("Loading RadioML2016.10b (large file - this can take a few minutes and ~2 GB of memory) ...")
    (tr, va, te), mods, snrs = load_dataset(path, SETTINGS["finetune_10b_split"], seed)
    line("Signals used", f"fine-tune {len(tr[1]):,} | validation {len(va[1]):,} | test {len(te[1]):,} ({len(mods)} types)")
    model = CDSCNN(num_classes=11, num_blocks=SETTINGS["num_cdsc_blocks"]).to(device)
    model.load_state_dict(torch.load(os.path.join(out, "best_model.pt"), map_location=device, weights_only=False)["model"])
    model.freeze_feature_extractor(len(mods))
    say("Feature extractor frozen; only the final classifier is re-trained.")
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=SETTINGS["learning_rate"])
    sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=SETTINGS["cosine_restart_epochs"])
    trl_, val_ = make_loader(*tr[:2], SETTINGS["batch_size"], True), make_loader(*va[:2], SETTINGS["batch_size"], False)
    best, wait, best_state = float("inf"), 0, None
    print(EPOCH_HEADER)
    for ep in range(2 if quick else SETTINGS["max_epochs"]):
        t0 = time.time()
        lr = opt.param_groups[0]["lr"]
        a = run_epoch(model, trl_, device, crit, opt, sch, ep, label=f"Ep {ep + 1:>3} train")
        b = run_epoch(model, val_, device, crit, label=f"Ep {ep + 1:>3} val  ")
        if b[0] < best:
            best, wait, best_state = b[0], 0, {k: v.clone() for k, v in model.state_dict().items()}
            note = "best so far"
        else:
            wait += 1
            note = f"no improvement {wait}/{SETTINGS['patience']}"
        print(f"  {ep + 1:5d} | {lr:.2e} | {a[0]:10.4f} | {a[1] * 100:8.2f}% | {b[0]:8.4f} | {b[1] * 100:6.2f}% "
              f"| {fmt_time(time.time() - t0):>7} | {note}")
        if wait >= SETTINGS["patience"]:
            break
    model.load_state_dict(best_state)
    res = evaluate(model, *te, mods, snrs, device)
    os.makedirs(os.path.join(out, "cross_dataset_10b"), exist_ok=True)
    fig_acc_snr(res["acc_per_snr"], os.path.join(out, "cross_dataset_10b", "fig8_accuracy_vs_snr_10b.png"),
                "Accuracy vs noise level (RadioML2016.10b, frozen extractor)")
    with open(os.path.join(out, "cross_dataset_10b", "results_10b.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res


# =============================================================================
# PART 11 - EASY-TO-READ REPORT (HTML + text) - written for ANY reader
# =============================================================================
MOD_INFO = {
    "8PSK": ("digital", "8 different 'angles' (phases) of the wave = 3 bits per symbol - satellite links"),
    "AM-DSB": ("analog", "classic AM radio: the voice changes the strength of the wave"),
    "AM-SSB": ("analog", "a slimmer AM that uses half the space - aviation / amateur radio"),
    "BPSK": ("digital", "the simplest digital scheme: 2 phases = 1 bit - GPS, deep-space probes"),
    "CPFSK": ("digital", "switches smoothly between frequencies to send bits - low-power links"),
    "GFSK": ("digital", "an extra-smooth frequency-switching scheme - used by Bluetooth"),
    "PAM4": ("digital", "4 strength levels = 2 bits per symbol - also used in fast Ethernet"),
    "QAM16": ("digital", "16 combinations of strength and phase = 4 bits - WiFi, cable modems"),
    "QAM64": ("digital", "64 combinations of strength and phase = 6 bits - WiFi, 4G/LTE"),
    "QPSK": ("digital", "4 phases = 2 bits per symbol - satellite TV, 4G"),
    "WBFM": ("analog", "FM broadcast radio: the voice changes the frequency of the wave"),
}
GLOSSARY = [
    ("Modulation", "The method used to put information (voice, data) onto a radio wave - like the 'language' the wave speaks."),
    ("Automatic Modulation Classification (AMC)", "A receiver working out by itself which modulation an unknown signal uses - like recognising a language without being told."),
    ("I/Q samples", "A receiver records each moment of a signal as two numbers, I (in-phase) and Q (quadrature). Together they describe the wave completely."),
    ("Complex number", "One number with two parts (real + imaginary). I and Q fit into one complex number, which keeps the wave's strength and timing together."),
    ("Amplitude / phase", "Amplitude = how strong the wave is. Phase = where the wave is in its up-and-down cycle."),
    ("Neural network / CNN", "A program that learns patterns from examples instead of being given rules. A CNN slides small pattern detectors along the signal."),
    ("Complex-valued network", "A network whose internal numbers are complex, so it processes I and Q together as the physics intends."),
    ("CDSC (depthwise separable convolution)", "A cheaper convolution: first look at each channel alone, then mix the channels. Similar results with far fewer numbers to learn."),
    ("Parameters", "The numbers a network learns during training. Fewer parameters = smaller, lighter model."),
    ("FLOPs", "The number of basic calculations needed for one signal. Fewer = faster, less power."),
    ("Training / validation / test set", "Study material / practice tests used to pick the best version / the final exam the model has never seen."),
    ("Epoch", "One full pass through all training examples."),
    ("Batch size", "How many examples the model looks at before each correction (here 128)."),
    ("Learning rate", "How big a correction step the model takes each time."),
    ("Loss", "A number measuring how wrong the model is. Lower = better."),
    ("Early stopping", "Stopping training once the validation loss has not improved for 10 epochs in a row."),
    ("Overfitting", "Memorising the training examples instead of learning general rules."),
    ("Overall accuracy (OA)", "Percentage of test signals named correctly."),
    ("Precision", "When the model says 'this is type X', how often it is right (averaged over all types)."),
    ("Recall", "Of all real signals of type X, how many the model found (averaged over all types)."),
    ("Confusion matrix", "A grid: rows = true type, columns = the model's answer. The diagonal holds the correct answers."),
    ("SNR / dB", "Signal-to-noise ratio in decibels: 0 dB = signal as strong as the noise; +10 dB = signal 10x stronger; -10 dB = noise 10x stronger."),
    ("Inference time", "How long the trained model needs to classify one signal."),
    ("t-SNE", "A method that squashes the model's 512 internal numbers per signal into 2, so signals can be drawn as dots. Similar signals land close together."),
    ("Fine-tuning", "Re-using a trained model on new data and re-training only its last part."),
]


def report_blocks(res, hist, info, r10b, out, quick):
    mods = res["mods"]
    sa = {int(k): v for k, v in res["acc_per_snr"].items()}
    snrs = sorted(sa)
    oa, pos, neg = res["overall_accuracy"], res["avg_0_18"], res["avg_m14_m2"]
    tag, vtext = verdict(oa, PAPER["oa"], quick)
    vl = hist.get("val_loss", [])
    best_val = min(vl) if vl else None
    best_ep = int(np.argmin(vl)) + 1 if vl else None
    cm = np.asarray(res["confusion_all"], float)
    cls_acc = [100 * cm[i, i] / max(cm[i].sum(), 1) for i in range(len(mods))]
    F_ = lambda name: os.path.join(out, name)
    B = [("h1", "CDSCNN - Automatic Modulation Classification: Results Report"),
         ("p", "Re-implementation of: C. Xiao, S. Yang, Z. Feng, \"Complex-Valued Depthwise Separable Convolutional "
               "Neural Network for Automatic Modulation Classification\", IEEE Transactions on Instrumentation and "
               "Measurement, vol. 72, 2023.")]
    if quick:
        B.append(("note", "QUICK TRIAL REPORT (10% of the training data, 2 epochs). It only shows that the program "
                          "works. Run  python main.py  (without --quick) for the real results."))

    B += [("h2", "1. The answer in one minute"),
          ("big", "Overall accuracy", f"{oa:.2f} %", f"paper: {PAPER['oa']:.2f} %"),
          ("big", "Accuracy on clear signals (0 to 18 dB)", f"{pos:.2f} %", f"paper: {PAPER['pos']:.2f} %"),
          ("big", "Model size", f"{res['params_M']:.3f} M parameters", f"paper: {PAPER['params']} M"),
          ("verdict", tag, vtext),
          ("p", f"In plain words: we gave the trained model {res['n_test']:,} radio signals it had never seen and asked "
                f"it to name the modulation type of each one (11 possible types). It answered {oa:.1f}% correctly - "
                f"random guessing would give only 9.1%. When the signal is reasonably clear (0 dB or better) it is "
                f"right {pos:.1f}% of the time, with its best score of {sa[res['best_snr']]:.1f}% at "
                f"{res['best_snr']} dB. When the signal is buried in noise it struggles, as the paper reports for "
                f"every method.")]

    B += [("h2", "2. What problem is being solved?"),
          ("p", "Phones, WiFi, radios and satellites send information by changing a radio wave in a particular way, "
                "called the modulation. A smart receiver (spectrum monitoring, cognitive radio, defence) often hears "
                "a signal without knowing how it was sent. Automatic Modulation Classification (AMC) means the "
                "receiver works out the modulation by itself - like recognising which language someone speaks "
                "before trying to understand the words."),
          ("p", "A receiver records the signal as pairs of numbers, I and Q, which together form one complex number "
                "holding the wave's strength (amplitude) and timing (phase). Most earlier AI methods treat I and Q "
                "as two unrelated lists, breaking that link. The paper's idea: a complex-valued network that keeps "
                "I and Q together, plus a lightweight layer (CDSC) that keeps the model small and fast.")]

    B += [("h2", "3. The data"),
          ("p", "RadioML2016.10a: a public benchmark of 220,000 computer-generated radio signals with realistic "
                "problems added (noise, frequency drift, echoes). Each signal is 128 I/Q samples long. There are 11 "
                "modulation types and 20 noise levels from -20 dB (very noisy) to +18 dB (very clean), with 1,000 "
                "signals for every type at every level."),
          ("table", ["Modulation", "Kind", "What it is (simple)"],
           [[pn(m), *MOD_INFO.get(m, ("", ""))] for m in mods]),
          ("p", f"Following the paper, every type and noise level was split 8 : 1 : 1 - {info['n_train']:,} signals "
                f"for training (study material), {info['n_val']:,} for validation (practice tests to pick the best "
                f"version) and {info['n_test']:,} for testing (the final exam, never seen during training)."),
          ("p", "About noise (SNR): 0 dB = signal and noise equally strong. Every +10 dB makes the signal 10x "
                "stronger than the noise, every -10 dB makes the noise 10x stronger. At -20 dB the noise is 100x "
                "stronger (almost hopeless); at +18 dB the signal is about 63x stronger (very clear).")]

    B += [("h2", "4. The model (CDSCNN) in simple terms"),
          ("list", ["Input: the raw I/Q signal goes in directly as complex numbers - no hand-made features.",
                    "Feature extractor: complex convolutions act as pattern detectors sliding along the signal; 7 "
                    "CDSC blocks (the paper's lightweight layer) find deeper patterns; shortcut (residual) "
                    "connections help information flow through the deep network.",
                    "Complex helpers: complex batch normalisation keeps numbers in a healthy range; complex max "
                    "pooling keeps the strongest parts with strength and phase together; complex ReLU is the "
                    "activation.",
                    "Classifier: a complex fully connected layer gives one complex score per type; its size "
                    "(modulus) becomes a probability (Softmax). The highest probability is the answer.",
                    "Training (as in the paper): Adam optimiser, learning rate 0.001, batch size 128, cosine "
                    "learning-rate schedule restarting every 10 epochs, early stopping after 10 epochs without "
                    "improvement, keeping the version with the lowest validation loss."])]

    B += [("h2", "5. How the training went"),
          ("table", ["Item", "Value"],
           [["Computer used", info["device"]], ["Total training time", info["train_time"]],
            ["Epochs run", f"{len(vl)} (maximum {info['max_epochs']})"], ["Why it stopped", info["stop_reason"]],
            ["Best epoch (kept as final model)", str(best_ep)],
            ["Lowest validation loss", f"{best_val:.4f}   (paper: {PAPER['val_loss']})"],
            ["Best validation accuracy", f"{max(hist['val_acc']) * 100:.2f} %   (paper: {PAPER['val_acc']} %)"]]),
          ("img", F_("fig_training_curves.png"),
           "Training curves. Left: loss (lower is better). Right: accuracy (higher is better). Blue = training data, "
           "orange = validation data. Both improving together means the model is learning general rules; if orange "
           "gets worse while blue keeps improving, the model is overfitting - early stopping then keeps the best "
           "earlier version.")]

    def r(name, mine, paper, unit="%", meaning=""):
        if mine is None:
            return None
        ms = f"{mine:.2f} %" if unit == "%" else (f"{mine:.3f} M" if unit == "M" else f"{mine:.4f}")
        ps = "-" if paper is None else (f"{paper:.2f} %" if unit == "%" else f"{paper} {unit}".strip())
        return [name, ms, ps, f"{mine - paper:+.2f}" if (paper is not None and unit == "%") else "-", meaning]
    rows = [x for x in [
        r("Overall accuracy (OA)", oa, PAPER["oa"], "%", "share of all test signals named correctly"),
        r("Precision (average)", res["precision_macro"], PAPER["prec"], "%", "when it names a type, how often it is right"),
        r("Recall (average)", res["recall_macro"], PAPER["rec"], "%", "how many signals of each type it finds"),
        r("Avg accuracy, 0 to 18 dB", pos, PAPER["pos"], "%", "accuracy on reasonably clear signals"),
        r("Avg accuracy, -14 to -2 dB", neg, PAPER["neg"], "%", "accuracy on noisy signals"),
        r("Best accuracy at any SNR", res["max_acc"], PAPER["max"], "%", f"best noise level here: {res['best_snr']} dB"),
        r("Parameters", res["params_M"], PAPER["params"], "M", "size of the model (smaller = lighter)"),
        r("Lowest validation loss", best_val, PAPER["val_loss"], "", "lower is better")] if x]
    trows = [[n, k, f"{a:.2f}", f"{p:.2f}", f"{rc:.2f}", f"{pr:.2f}", f"{t:.2f}", f"{v:.3f}"]
             for n, k, a, p, rc, pr, t, v in PAPER_TABLE]
    trows.append(["CDSCNN (ours)", "this program", f"{oa:.2f}", f"{res['precision_macro']:.2f}",
                  f"{res['recall_macro']:.2f}", f"{res['params_M']:.2f}", f"{res['inference_ms']:.2f}*", f"{best_val:.3f}"])
    B += [("h2", "6. Main results compared with the paper (paper Table II)"),
          ("table", ["Measure", "Our result", "Paper", "Difference", "What it means"], rows),
          ("p", f"Speed: one signal is classified in {res['inference_ms']:.2f} ms on this computer - {info['device']}. "
                f"The paper reports {PAPER['infer']} ms on its own (GPU) hardware, so speeds from different computers "
                f"cannot be compared directly."),
          ("p", "Recall equals overall accuracy because every type has exactly the same number of test signals "
                "(the paper shows the same)."),
          ("p", "Comparison with the other methods in the paper (their numbers are copied from the paper; only the "
                "last row was produced by this program):"),
          ("table", ["Method", "Type", "OA %", "Precision %", "Recall %", "Params (M)", "Time (ms)", "Min val loss"], trows),
          ("p", "* measured on this computer - not comparable with the paper's hardware.")]

    a50 = [s for s in snrs if sa[s] >= 50]
    a80 = [s for s in snrs if sa[s] >= 80]
    txt = ("At -20 to -14 dB the accuracy is close to 9%: the noise completely hides the signal and the model can only "
           "guess (every method in the paper has this problem). ")
    if a50:
        txt += f"From {a50[0]} dB upward the model is right at least half the time. "
    if a80:
        txt += f"From {a80[0]} dB upward it is right at least 80% of the time. "
    txt += (f"Above 0 dB the curve levels off around {pos:.0f}%: the remaining mistakes are not caused by noise but "
            f"by signal types that look almost the same (next section).")
    B += [("h2", "7. Accuracy at each noise level (paper Fig. 6)"),
          ("img", F_("fig6_accuracy_vs_snr.png"), "Accuracy (up) against signal quality (right). Left = very noisy, "
                                                   "right = very clean. Dashed line = random guessing."),
          ("p", txt),
          ("table", ["SNR (dB)", "Accuracy", "Noise vs signal"],
           [[str(s), f"{sa[s]:.2f} %", f"noise {10 ** (-s / 10):.0f}x stronger" if s < 0 else
             ("equally strong" if s == 0 else f"signal {10 ** (s / 10):.0f}x stronger")] for s in snrs])]

    crow = []
    for i in np.argsort(cls_acc)[::-1]:
        off = cm[i].copy(); off[i] = -1
        j = int(off.argmax())
        crow.append([pn(mods[i]), f"{cls_acc[i]:.1f} %", f"{pn(mods[j])} ({100 * cm[i, j] / max(cm[i].sum(), 1):.1f}%)"])
    B += [("h2", "8. Which signal types are easy or hard?"),
          ("table", ["Modulation", "Accuracy (all SNRs)", "Most often mistaken for"], crow)]
    if "confusion_4dB" in res:
        c4 = np.asarray(res["confusion_4dB"], float)
        pairs = sorted(((100 * c4[i, j] / c4[i].sum(), i, j) for i in range(len(mods)) for j in range(len(mods))
                        if i != j and c4[i].sum()), reverse=True)
        B += [("img", F_("fig7_confusion_4dB.png"), "Confusion matrix at 4 dB (paper Fig. 7). Rows = TRUE type, "
               "columns = the model's ANSWER. Dark diagonal squares = correct; dark squares elsewhere = mix-ups.")]
        items = [f"{pn(mods[i])} was called {pn(mods[j])} in {p:.0f}% of cases" for p, i, j in pairs[:4] if p >= 5]
        if items:
            B += [("p", "Biggest mix-ups at 4 dB:"), ("list", items)]
    B.append(("p", "Why (the paper explains the same two): (1) WBFM and AM-DSB are both analog voice signals and the "
                   "recordings contain silent moments - during silence they look identical. (2) 64-QAM is like 16-QAM "
                   "with extra points in between, so with only 128 samples per signal they are hard to tell apart."))

    B += [("h2", "9. What has the model learned? (paper Fig. 5 and Fig. 9)"),
          ("img", F_("fig5_tsne_18dB.png"), "t-SNE map at 18 dB (clean). Each dot is one test signal, coloured by its "
           "TRUE type and placed according to what the model 'thinks' of it. Separate tight colour groups = types "
           "clearly told apart; overlapping colours = types it confuses."),
          ("img", F_("fig5_tsne_-4dB.png"), "The same map at -4 dB (noisy): the groups blur together, matching the "
           "lower accuracy at this noise level."),
          ("img", F_("fig9_complex_plane_18dB.png"), "The 256 complex features the model produces for each type "
           "(averaged), drawn on the complex plane: distance from the centre = strength, colour = phase. Different "
           "types give different patterns - the model really uses complex-valued (strength + phase) information.")]

    N = M = 64
    rc_, cc_, cd_ = (3 * 2 * N + 1) * 2 * M, (3 * N + 1) * M * 2, 4 * 2 * N + (N + 1) * M * 2
    B += [("h2", "10. Why is the model lightweight?"),
          ("p", "CDSC splits one big convolution into two cheap steps. For a typical layer of this model (64 channels "
                "in and out, kernel size 3) the number of values to learn is:"),
          ("table", ["Layer type", "Parameters", "Compared with CDSC"],
           [["Ordinary (real-valued) convolution", f"{rc_:,}", f"{rc_ / cd_:.1f}x more"],
            ["Complex-valued convolution", f"{cc_:,}", f"{cc_ / cd_:.1f}x more"],
            ["CDSC (this paper)", f"{cd_:,}", "-"]]),
          ("p", f"The whole model has {res['params_M'] * 1e6:,.0f} parameters ({res['params_M']:.3f} million) - about "
                f"20% to 75% fewer than the other methods in the paper.")]

    B.append(("h2", "11. Does it work on new data? (cross-dataset test, paper Fig. 8)"))
    if r10b:
        B += [("p", "The trained feature extractor was frozen and only the final classifier was re-trained on just 5% "
                    "of a different, larger dataset (RadioML2016.10b, 10 types), then tested on another 2.5%. A good "
                    "score shows the model learned general features, not dataset-specific tricks."),
              ("table", ["Measure", "Our result", "Paper"],
               [["Overall accuracy on 10b", f"{r10b['overall_accuracy']:.2f} %", f"{PAPER_10B['oa']:.2f} %"],
                ["Avg accuracy 0 to 18 dB", f"{r10b['avg_0_18']:.2f} %", f"{PAPER_10B['pos']:.2f} %"],
                ["Best accuracy", f"{r10b['max_acc']:.2f} % at {r10b['best_snr']} dB", "-"]]),
              ("img", os.path.join(out, "cross_dataset_10b", "fig8_accuracy_vs_snr_10b.png"), "Accuracy vs noise level "
               "on RadioML2016.10b.")]
    else:
        B.append(("p", "Not run: RadioML2016.10b was not found in the data folder. This test is optional. To add it, "
                       "put RML2016.10b.tar.bz2 (or RML2016.10b.dat) in the data folder and run  python main.py  "
                       "again - training will not be repeated."))

    B += [("h2", "12. Conclusion"),
          ("list", [f"Verdict: {tag}. {vtext}",
                    f"The model is small ({res['params_M']:.3f} M parameters, as in the paper) yet accurate on clear "
                    f"signals ({pos:.1f}% from 0 to 18 dB).",
                    "Like every method in the paper it is weak at very low SNR (heavy noise) and mixes up WBFM/AM-DSB "
                    "and 16-QAM/64-QAM - the open problems a new method can try to solve."]),
          ("p", "Not part of this program: training the other comparison models (their numbers are quoted from the "
                "paper), the ResNet/DenseNet backbone study (Table I), the number-of-blocks study (Fig. 4) and the "
                "Grad-CAM++ heat maps (Fig. 10). The paper also averages 10 training runs; this report shows one."),
          ("h2", "13. Glossary - every technical word in plain language"),
          ("table", ["Term", "Meaning"], [list(g) for g in GLOSSARY])]
    return B


def _tbl_text(headers, rows, total=76):
    rows = [[str(c) for c in r] for r in rows]
    w = [max(len(str(h)), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    while sum(w) + 3 * (len(w) - 1) + 2 > total and max(w) > 12:
        w[w.index(max(w))] -= 1
    def lines(r):
        cells = [textwrap.wrap(str(c), w[i]) or [""] for i, c in enumerate(r)]
        return ["  " + " | ".join((cells[i][k] if k < len(cells[i]) else "").ljust(w[i]) for i in range(len(r)))
                for k in range(max(len(c) for c in cells))]
    out = lines(headers) + ["  " + "-+-".join("-" * x for x in w)]
    for r in rows:
        out += lines(r)
    return out


def render_text(B):
    wrap = lambda t, a="", b=None: textwrap.wrap(t, 78, initial_indent=a, subsequent_indent=a if b is None else b) or [""]
    out = []
    for b in B:
        k = b[0]
        if k == "h1":
            out += ["=" * 78, b[1], "=" * 78]
        elif k == "h2":
            out += ["", "", b[1].upper(), "-" * len(b[1])]
        elif k == "p":
            out += wrap(b[1]) + [""]
        elif k == "note":
            out += [""] + wrap("!! " + b[1]) + [""]
        elif k == "big":
            out.append(f"  {b[1]:<40} {b[2]:>20}   ({b[3]})")
        elif k == "verdict":
            out += ["", f"  VERDICT: {b[1]}"] + wrap(b[2], "  ") + [""]
        elif k == "list":
            for it in b[1]:
                out += wrap(it, "  - ", "    ")
            out.append("")
        elif k == "table":
            out += _tbl_text(b[1], b[2]) + [""]
        elif k == "img":
            out += wrap(f"[Figure: {os.path.basename(b[1])}] {b[2]}", "  ") + [""]
    return "\n".join(out) + "\n"


def render_html(B):
    css = ("body{font-family:Segoe UI,Arial,sans-serif;max-width:980px;margin:32px auto;padding:0 20px;color:#1d2530;line-height:1.55}"
           "h1{font-size:26px;border-bottom:3px solid #2b6cb0;padding-bottom:8px}"
           "h2{font-size:20px;margin-top:38px;color:#2b6cb0;border-bottom:1px solid #d5dde8;padding-bottom:4px}"
           "table{border-collapse:collapse;width:100%;margin:12px 0;font-size:14px}th{background:#edf2f7;text-align:left}"
           "th,td{border:1px solid #cbd5e0;padding:6px 9px;vertical-align:top}tr:nth-child(even) td{background:#f9fbfd}"
           ".bigs{display:flex;gap:14px;flex-wrap:wrap;margin:12px 0}"
           ".big{flex:1;min-width:220px;border:1px solid #cbd5e0;border-radius:8px;padding:12px 16px;background:#f7fafc}"
           ".big .l{font-size:13px;color:#4a5568}.big .v{font-size:26px;font-weight:600}.big .s{font-size:13px;color:#718096}"
           ".verdict{border-left:6px solid #2f855a;background:#f0fff4;padding:12px 16px;margin:14px 0}"
           ".verdict.warn{border-color:#c05621;background:#fffaf0}.verdict b{font-size:17px}"
           ".note{border:2px solid #c05621;background:#fffaf0;padding:12px 16px;font-weight:600}"
           "figure{margin:18px 0;text-align:center}figure img{width:100%;max-width:760px;border:1px solid #e2e8f0}"
           "figcaption{font-size:13.5px;color:#4a5568;text-align:left;margin-top:6px}"
           "@media print{h2{page-break-after:avoid}figure{page-break-inside:avoid}}")
    e = html.escape
    out = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>CDSCNN Results Report</title><style>{css}</style></head><body>"]
    i = 0
    while i < len(B):
        b, k = B[i], B[i][0]
        if k == "big":
            out.append("<div class='bigs'>")
            while i < len(B) and B[i][0] == "big":
                _, l, v, s = B[i]
                out.append(f"<div class='big'><div class='l'>{e(l)}</div><div class='v'>{e(v)}</div><div class='s'>{e(s)}</div></div>")
                i += 1
            out.append("</div>")
            continue
        if k in ("h1", "h2"):
            out.append(f"<{k}>{e(b[1])}</{k}>")
        elif k == "p":
            out.append(f"<p>{e(b[1])}</p>")
        elif k == "note":
            out.append(f"<p class='note'>{e(b[1])}</p>")
        elif k == "verdict":
            cls = "verdict" if b[1] in ("REPRODUCED", "ABOVE PAPER") else "verdict warn"
            out.append(f"<div class='{cls}'><b>Verdict: {e(b[1])}</b><br>{e(b[2])}</div>")
        elif k == "list":
            out.append("<ul>" + "".join(f"<li>{e(x)}</li>" for x in b[1]) + "</ul>")
        elif k == "table":
            out.append("<table><tr>" + "".join(f"<th>{e(str(h))}</th>" for h in b[1]) + "</tr>" +
                       "".join("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in r) + "</tr>" for r in b[2]) + "</table>")
        elif k == "img" and os.path.isfile(b[1]):
            with open(b[1], "rb") as f:
                data = base64.b64encode(f.read()).decode()
            out.append(f"<figure><img src='data:image/png;base64,{data}'><figcaption>{e(b[2])}</figcaption></figure>")
        i += 1
    return "\n".join(out + ["</body></html>"])


# =============================================================================
# PART 12 - MAIN PROGRAM
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="CDSCNN - one command runs the whole experiment.")
    ap.add_argument("--quick", action="store_true", help="5-minute trial: 10%% of the data, 2 epochs")
    ap.add_argument("--finish", action="store_true", help="stop training now and make results with the best model")
    ap.add_argument("--retrain", action="store_true", help="delete previous results and start again")
    ap.add_argument("--no-open", action="store_true", help="do not open the report in the browser")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except Exception:
            pass

    quick = args.quick
    out = os.path.join(ROOT, "results_quick" if quick else "results")
    if (args.retrain or quick) and os.path.isdir(out):     # a quick trial always starts fresh
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU ({torch.get_num_threads()} threads)"
    T = 7
    t_all = time.time()

    title_box("CDSCNN - AUTOMATIC MODULATION CLASSIFICATION" + ("  (QUICK TRIAL)" if quick else ""))
    say("Re-implementation of Xiao, Yang & Feng, IEEE Trans. Instrumentation and Measurement, 2023.")
    if quick:
        say("QUICK TRIAL: 10% of the training data and 2 epochs - only to check that everything works. "
            "Accuracy will be low; that is expected.")

    # ---------------- STEP 1
    step(1, T, "Checking the computer and the code")
    v = sys.version_info
    line("Python", f"{v.major}.{v.minor}.{v.micro}", (3, 9) <= (v.major, v.minor) <= (3, 13))
    import sklearn
    for lib, ver in [("PyTorch", torch.__version__), ("NumPy", np.__version__),
                     ("scikit-learn", sklearn.__version__), ("Matplotlib", matplotlib.__version__)]:
        line(lib, ver, True)
    line("Processor used", dev_name, True)
    checks = self_checks()
    for name, ok in checks:
        line(name, "matches the paper" if ok else "DOES NOT MATCH", ok)
    if not all(ok for _, ok in checks):
        say("A self-check failed - the code was changed or the installation is broken. Stopping.")
        sys.exit(1)

    # ---------------- STEP 2
    step(2, T, "Loading the dataset (RadioML2016.10a)")
    path = find_dataset("10a")
    if not path:
        line("Dataset", f"NOT FOUND in {DATA_DIR}", False)
        say("Put RML2016.10a.tar.bz2 (or RML2016.10a_dict.pkl) in the data folder and run again.")
        sys.exit(1)
    (tr, va, te), mods, snrs = load_dataset(path, SETTINGS["split"], args.seed)
    ok = len(mods) == 11 and len(snrs) == 20 and tr[0].shape[1:] == (2, 128)
    line("File", os.path.basename(path), ok)
    line("Signals", f"{len(tr[1]) + len(va[1]) + len(te[1]):,}  (each = 128 complex I/Q samples)", ok)
    line("Modulation types", f"{len(mods)}: " + ", ".join(pn(m) for m in mods), ok)
    line("Noise levels (SNR)", f"{len(snrs)} levels, {snrs[0]} dB to {snrs[-1]} dB", ok)
    if quick:
        keep = np.random.RandomState(args.seed).permutation(len(tr[1]))[:len(tr[1]) // 10]
        tr = tuple(a[keep] for a in tr)
    line("Split (paper 8:1:1)" if not quick else "Split (quick trial)",
         f"train {len(tr[1]):,} | validation {len(va[1]):,} | test {len(te[1]):,}", True)

    # ---------------- STEP 3
    step(3, T, "Training the model")
    model = CDSCNN(len(mods), SETTINGS["num_cdsc_blocks"]).to(device)
    info_path = os.path.join(out, "run_info.json")
    info = json.load(open(info_path)) if os.path.isfile(info_path) else {}
    max_epochs = 2 if quick else SETTINGS["max_epochs"]
    if info.get("finished"):
        say(f"Training was already completed earlier ({info['epochs_run']} epochs, {info['train_time']}) - "
            f"using the saved model. (To train again from zero: python main.py --retrain)")
        hist = json.load(open(os.path.join(out, "history.json")))
    else:
        line("Model", f"CDSCNN, {SETTINGS['num_cdsc_blocks']} CDSC blocks, {n_params(model):,} parameters", True)
        line("Settings (as paper)", "Adam lr 0.001, batch 128, cosine restarts every 10 epochs", True)
        line("Stopping rule", "stop when validation loss has not improved for 10 epochs", True)
        if device.type == "cpu" and not quick:
            say("Running on a CPU: each epoch takes several minutes. You can stop anytime with Ctrl+C and "
                "continue later with  python main.py .")
        hist, best_epoch, spent = train_model(model, make_loader(*tr[:2], SETTINGS["batch_size"], True),
                                              make_loader(*va[:2], SETTINGS["batch_size"], False),
                                              device, out, info, max_epochs, finish_now=args.finish)
        info.update({"finished": True, "epochs_run": len(hist["val_loss"]), "best_epoch": best_epoch,
                     "train_time": fmt_time(spent), "device": dev_name, "max_epochs": max_epochs,
                     "n_train": len(tr[1]), "n_val": len(va[1]), "n_test": len(te[1]), "seed": args.seed,
                     "dataset_file": os.path.basename(path)})
        json.dump(hist, open(os.path.join(out, "history.json"), "w"))
        json.dump(info, open(info_path, "w"), indent=2)
        print()
        line("Training finished", f"{info['epochs_run']} epochs in {info['train_time']} - {info['stop_reason']}")
        line("Best epoch", f"{best_epoch} (validation loss {min(hist['val_loss']):.4f}, paper {PAPER['val_loss']})")
    model.load_state_dict(torch.load(os.path.join(out, "best_model.pt"), map_location=device, weights_only=False)["model"])

    # ---------------- STEP 4
    step(4, T, f"Testing on {len(te[1]):,} signals the model has never seen")
    res = evaluate(model, *te, mods, snrs, device)
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=2)
    with open(os.path.join(out, "accuracy_per_snr.csv"), "w") as f:
        f.write("snr_db,accuracy_percent\n" + "".join(f"{k},{a:.4f}\n" for k, a in res["acc_per_snr"].items()))
    print_results(res, PAPER, quick, "TEST RESULTS vs PAPER" + (" (QUICK TRIAL)" if quick else ""))

    # ---------------- STEP 5
    step(5, T, "Drawing the paper's figures")
    make_figures(model, *te, mods, res, hist, device, out)
    say("Saved: training curves, accuracy vs SNR (Fig. 6), confusion matrices (Fig. 7), t-SNE maps (Fig. 5), "
        "complex-plane features (Fig. 9).")

    # ---------------- STEP 6
    step(6, T, "Cross-dataset test on RadioML2016.10b (optional)")
    r10b = None
    p10b = find_dataset("10b")
    cache = os.path.join(out, "cross_dataset_10b", "results_10b.json")
    if not p10b:
        say("Skipped - RadioML2016.10b not found in the data folder (optional; the report explains how to add it).")
    elif os.path.isfile(cache) and not args.retrain:
        r10b = json.load(open(cache))
        say("Already done earlier - using the saved 10b results.")
    else:
        r10b = finetune_10b(p10b, out, device, args.seed, quick)
        print_results(r10b, PAPER_10B, quick, "CROSS-DATASET RESULTS (RadioML2016.10b) vs PAPER")

    # ---------------- STEP 7
    step(7, T, "Writing the easy-to-read report")
    blocks = report_blocks(res, hist, info, r10b, out, quick)
    html_path = os.path.join(out, "RESULTS_REPORT.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(render_html(blocks))
    with open(os.path.join(out, "RESULTS_REPORT.txt"), "w", encoding="utf-8") as f:
        f.write(render_text(blocks))
    tag, _ = verdict(res["overall_accuracy"], PAPER["oa"], quick)

    title_box("ALL DONE")
    line("Verdict", tag)
    line("Overall accuracy", f"{res['overall_accuracy']:.2f} %   (paper {PAPER['oa']} %)")
    line("Accuracy 0..18 dB", f"{res['avg_0_18']:.2f} %   (paper {PAPER['pos']} %)")
    line("Total time of this run", fmt_time(time.time() - t_all))
    line("Report (open in browser)", html_path)
    line("All results folder", out)
    if quick:
        say("Quick trial finished successfully. Now run the real experiment with:  python main.py")
    print("=" * W)
    if not args.no_open:
        try:
            webbrowser.open("file:///" + html_path.replace("\\", "/"))
        except Exception:
            pass


if __name__ == "__main__":
    main()
