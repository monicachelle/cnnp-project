"""
Optional amplitude branch for PE-CSSMNet (25 Dec 2026, trial only, off in the main model).

A small real CNN reads three phase-INVARIANT signals: |x_t| and the real and imaginary parts of x_t * conj(x_{t-1}).
A global rotation x -> x e^{j phi} leaves all three unchanged, so the class scores stay phase-invariant.
Lagged conjugate products are a known idea: CSPMNet (IEEE WCL 2026) uses them with several lags, next to
phase-dependent real/imaginary inputs. They must not be claimed as new.
Noisy-signal trial (29 Dec 2026), both off by default:
  filters=K : also reads the same three signals from K filtered copies of x (learned complex filters, 9 samples, no
              bias). Filtering first keeps noise out of the product. A complex filter is linear, so it rotates with x.
  lags=(..) : products with samples further back, x_t * conj(x_{t-l}). The rotation cancels for every lag l.
Straightening trial (30 Dec 2026), off by default, needs filters:
  align=True: also reads the I and Q of x itself, turned back by its own reference angle (the angle of the time
              average of the first filtered copy). If x is rotated by phi, that angle also grows by phi, so the
              turned signal does not change. Known method (canonicalization, Kaba et al. 2023): cite it.
CSPMNet already does the first two, so neither may be claimed as new.
Output: mean and standard deviation over time of 48 channels = 96 features, joined before the classifier.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .complex_layers import rms_normalize_input


def invariant_rows(r, i, lags=(1,)):
    """r, i: (B, K, L). Returns |z| and, per lag l, the two parts of z_t * conj(z_{t-l})."""
    rows = [torch.sqrt(r * r + i * i + 1e-8)]
    for k in lags:
        pr, pi = torch.cat([r[..., :k], r[..., :-k]], -1), torch.cat([i[..., :k], i[..., :-k]], -1)
        rows += [r * pr + i * pi, i * pr - r * pi]
    return torch.cat(rows, 1)


def lowpass(k, cutoff):
    """Windowed-sinc low-pass filter of k samples, cutoff in cycles/sample (starting point of the learned filters)."""
    n = torch.arange(k) - (k - 1) / 2
    h = 2 * cutoff * torch.sinc(2 * cutoff * n) * (0.54 + 0.46 * torch.cos(2 * math.pi * n / (k - 1)))
    return h / h.sum()


class CleanFilters(nn.Module):
    """K learned complex filters without bias: y = w * x. They start as low-pass filters."""
    def __init__(self, k_filters, size=9):
        super().__init__()
        cut = [0.15, 0.30] if k_filters == 2 else torch.linspace(0.15, 0.30, k_filters).tolist()
        self.wr = nn.Parameter(torch.stack([lowpass(size, c) for c in cut])[:, None])
        self.wi = nn.Parameter(torch.zeros(k_filters, 1, size))
        self.pad = size // 2

    def forward(self, r, i):
        a = F.conv1d(r, self.wr, padding=self.pad) - F.conv1d(i, self.wi, padding=self.pad)
        b = F.conv1d(r, self.wi, padding=self.pad) + F.conv1d(i, self.wr, padding=self.pad)
        return a, b


def straighten(r, i, fr, fi):
    """x * e^{-j theta}, theta = angle of the time average of the filtered signal (fr, fi). Shapes (B, 1, L).
    theta is treated as a constant in backward: its gradient grows without limit when the average is near 0."""
    with torch.no_grad():
        ur, ui = fr.mean(-1, keepdim=True), fi.mean(-1, keepdim=True)
        n = torch.sqrt(ur * ur + ui * ui + 1e-20)
        ur, ui = ur / n, ui / n
    return r * ur + i * ui, i * ur - r * ui


class DSBlock(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(a, a, 5, stride, 2, groups=a, bias=False), nn.Conv1d(a, b, 1, bias=False),
                               nn.BatchNorm1d(b))
        self.skip = None if a == b and stride == 1 else nn.Sequential(
            nn.AvgPool1d(stride) if stride > 1 else nn.Identity(), nn.Conv1d(a, b, 1, bias=False))

    def forward(self, x):
        return F.relu(self.f(x) + (x if self.skip is None else self.skip(x)))


class AmpBranch(nn.Module):
    dim = 96

    def __init__(self, filters=0, lags=(1,), align=False):
        super().__init__()
        assert filters or not align, "align needs filters"
        self.lags, self.align = tuple(lags), align
        rows = (1 + 2 * len(self.lags)) * (1 + filters) + 2 * align
        self.clean = CleanFilters(filters) if filters else None
        self.net = nn.Sequential(nn.BatchNorm1d(rows), nn.Conv1d(rows, 32, 7, 1, 3, bias=False), nn.BatchNorm1d(32),
                                 nn.ReLU(), DSBlock(32, 32), DSBlock(32, 32, 2), DSBlock(32, 32),
                                 DSBlock(32, 48, 2), DSBlock(48, 48), DSBlock(48, 48))

    def forward(self, x):
        r, i = rms_normalize_input(x[:, 0:1], x[:, 1:2])
        rows = invariant_rows(r, i, self.lags)
        if self.clean is not None:
            fr, fi = self.clean(r, i)
            rows = torch.cat([rows, invariant_rows(fr, fi, self.lags)], 1)
            if self.align:
                rows = torch.cat([rows, *straighten(r, i, fr[:, :1], fi[:, :1])], 1)
        h = self.net(rows)
        return torch.cat([h.mean(2), torch.sqrt(h.var(2, unbiased=False) + 1e-6)], 1)
