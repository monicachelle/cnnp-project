"""
Ordinary replacements for the two phase-safe parts of PE-CSSMNet, for the ablation study only (25 Dec 2026).
The main model never uses this file. Both parts BREAK the phase guarantee on purpose.

  CReLU    replaces ModReLU: ReLU on the real part and ReLU on the imaginary part.
  RealSSM  replaces PECSSM: a standard real-valued selective state-space block (Mamba-style) that sees the
           real and imaginary parts as 2D separate real channels. Differences to PECSSM:
             - selection is computed from the raw channels (phase-sensitive), not from |x| and phase differences
             - A = -exp(log_a) is real (no rotation), started at -(1..N), the usual Mamba choice
           Same state size, rank, step-size start, pre-normalization, gate and residual as PECSSM.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6


class CReLU(nn.Module):
    def forward(self, re, im):
        return F.relu(re), F.relu(im)


class RealSSM(nn.Module):
    def __init__(self, d_model=64, d_state=16, rank=16, dt_min=1e-3, dt_max=1e-1, prenorm=False):
        super().__init__()
        D, N, r = 2 * d_model, d_state, rank                      # real + imaginary parts as real channels
        self.D, self.N, self.prenorm = D, N, prenorm
        if prenorm:
            self.norm_gamma = nn.Parameter(torch.ones(D))
        self.w_u = nn.Linear(D, r, bias=False)
        self.w_delta = nn.Linear(r, D, bias=True)
        self.w_b = nn.Linear(r, N, bias=False)
        self.w_c = nn.Linear(r, N, bias=False)
        self.w_g = nn.Linear(r, D, bias=True)
        self.log_a = nn.Parameter(torch.log(torch.arange(1, N + 1, dtype=torch.float32)).repeat(D, 1))
        self.d_skip = nn.Parameter(torch.ones(D))
        with torch.no_grad():
            dt = torch.exp(torch.rand(D) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
            self.w_delta.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, xr, xi):
        """xr, xi: (B, T, d_model). Returns a pair of the same shape."""
        x0 = x = torch.cat([xr, xi], dim=-1)                      # (B, T, D)
        if self.prenorm:
            # factor 2: same scale as PECSSM, whose rms is the mean of re^2 + im^2 per complex channel
            x = self.norm_gamma * x / torch.sqrt(2 * (x * x).mean(dim=-1, keepdim=True) + EPS)
        q = self.w_u(x)
        delta = F.softplus(self.w_delta(q))                       # (B, T, D)
        Bt, Ct = self.w_b(q), self.w_c(q)                         # (B, T, N)
        g = torch.sigmoid(self.w_g(q))
        a = -torch.exp(self.log_a)                                # (D, N)
        h = x.new_zeros(x.shape[0], self.D, self.N)
        ys = []
        for t in range(x.shape[1]):
            dt = delta[:, t, :, None]                             # (B, D, 1)
            h = torch.exp(dt * a) * h + dt * Bt[:, t, None, :] * x[:, t, :, None]
            ys.append((Ct[:, t, None, :] * h).sum(-1) + self.d_skip * x[:, t])
        return (x0 + g * torch.stack(ys, dim=1)).chunk(2, dim=-1)
