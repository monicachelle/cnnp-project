"""
Optional amplitude branch for PE-CSSMNet (25 Dec 2026, trial only, off in the main model).

A small real CNN reads three phase-INVARIANT signals: |x_t| and the real and imaginary parts of x_t * conj(x_{t-1}).
A global rotation x -> x e^{j phi} leaves all three unchanged, so the class scores stay phase-invariant.
Lagged conjugate products are a known idea: CSPMNet (IEEE WCL 2026) uses them with several lags, next to
phase-dependent real/imaginary inputs. They must not be claimed as new.
Output: mean and standard deviation over time of 48 channels = 96 features, joined before the classifier.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .complex_layers import rms_normalize_input


def invariant_inputs(x):
    r, i = rms_normalize_input(x[:, 0:1], x[:, 1:2])
    r, i = r[:, 0], i[:, 0]
    pr, pi = torch.cat([r[:, :1], r[:, :-1]], 1), torch.cat([i[:, :1], i[:, :-1]], 1)
    return torch.stack([torch.sqrt(r * r + i * i + 1e-8), r * pr + i * pi, i * pr - r * pi], 1)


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

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.BatchNorm1d(3), nn.Conv1d(3, 32, 7, 1, 3, bias=False), nn.BatchNorm1d(32),
                                 nn.ReLU(), DSBlock(32, 32), DSBlock(32, 32, 2), DSBlock(32, 32),
                                 DSBlock(32, 48, 2), DSBlock(48, 48), DSBlock(48, 48))

    def forward(self, x):
        h = self.net(invariant_inputs(x))
        return torch.cat([h.mean(2), torch.sqrt(h.var(2, unbiased=False) + 1e-6)], 1)
