"""
PE-CSSM block: phase-equivariant complex selective state-space memory (handoff section 5).

Input x: complex sequence (B, T, D), given as (re, im).
 1. prev_t = x_{t-1} (prev_0 := x_1);  p_t = x_t * conj(prev_t) / (|x_t| |prev_t| + eps)
 2. u_t = [ |x_t|, Re p_t, Im p_t ] in R^{3D}                      (phase-INVARIANT)
 3. q_t = W_u u_t (3D -> r);  Delta_t = softplus(W_Delta q_t + b_Delta) in R^D;
    B_t = W_B q_t in R^N;  C_t = W_C q_t in R^N;  g_t = sigmoid(W_g q_t) in R^D
 4. A = complex(-exp(log_a), omega), (D, N); init log_a = log 0.5, omega_{d,n} = pi * n (S4D-Lin)
 5. h_t = exp(Delta_t A) h_{t-1} + (Delta_t B_t) x_t;   y_t = sum_n C_t h_t + D_skip x_t
 6. o_t = x_t + g_t * y_t
Every coefficient multiplying x is phase-invariant, so the block is phase-equivariant.
Plain Python loop over T (16 steps for 128-sample signals).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .complex_layers import cmag

EPS = 1e-6


class PECSSM(nn.Module):
    def __init__(self, d_model=64, d_state=16, rank=16, dt_min=1e-3, dt_max=1e-1, prenorm=False):
        super().__init__()
        # prenorm (option, not in the handoff spec): the SSM reads a channel-RMS-normalized copy of x
        # (gamma * x / rms, phase-equivariant); the residual still adds the raw x.
        self.prenorm = prenorm
        if prenorm:
            self.norm_gamma = nn.Parameter(torch.ones(d_model))
        D, N, r = d_model, d_state, rank
        self.D, self.N = D, N
        self.w_u = nn.Linear(3 * D, r, bias=False)
        self.w_delta = nn.Linear(r, D, bias=True)            # bias = b_Delta
        self.w_b = nn.Linear(r, N, bias=False)
        self.w_c = nn.Linear(r, N, bias=False)
        self.w_g = nn.Linear(r, D, bias=True)
        self.log_a = nn.Parameter(torch.full((D, N), math.log(0.5)))
        self.omega = nn.Parameter((math.pi * torch.arange(N, dtype=torch.float32)).repeat(D, 1))
        self.d_skip = nn.Parameter(torch.ones(D))
        # b_Delta init (the handoff does not fix it; we use the standard Mamba choice):
        # softplus(b_Delta) log-uniform in [dt_min, dt_max]
        with torch.no_grad():
            dt = torch.exp(torch.rand(D) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
            self.w_delta.bias.copy_(dt + torch.log(-torch.expm1(-dt)))   # inverse softplus

    def selection_inputs(self, xr, xi):
        """u_t from |x_t| and the normalized phase difference to the previous step (phase-invariant)."""
        pr = torch.cat([xr[:, 1:2], xr[:, :-1]], dim=1)          # prev_0 := x_1, prev_t := x_{t-1}
        pi_ = torch.cat([xi[:, 1:2], xi[:, :-1]], dim=1)
        mag = cmag(xr, xi)
        den = mag * cmag(pr, pi_) + EPS
        p_re = (xr * pr + xi * pi_) / den                         # x * conj(prev)
        p_im = (xi * pr - xr * pi_) / den
        return torch.cat([mag, p_re, p_im], dim=-1)

    def forward(self, xr, xi):
        """xr, xi: (B, T, D). Returns (B, T, D) pair."""
        Bsz, T, D = xr.shape
        x0r, x0i = xr, xi                                         # residual path (raw input)
        if self.prenorm:
            rms = torch.sqrt((xr * xr + xi * xi).mean(dim=-1, keepdim=True) + EPS)
            xr, xi = self.norm_gamma * xr / rms, self.norm_gamma * xi / rms
        u = self.selection_inputs(xr, xi)
        q = self.w_u(u)                                           # (B, T, r)
        delta = F.softplus(self.w_delta(q))                       # (B, T, D)
        Bt = self.w_b(q)                                          # (B, T, N)
        Ct = self.w_c(q)                                          # (B, T, N)
        g = torch.sigmoid(self.w_g(q))                            # (B, T, D)
        a_re = -torch.exp(self.log_a)                             # (D, N)
        a_im = self.omega
        hr = xr.new_zeros(Bsz, D, self.N)
        hi = xr.new_zeros(Bsz, D, self.N)
        ys_r, ys_i = [], []
        for t in range(T):
            dt = delta[:, t, :, None]                             # (B, D, 1)
            decay = torch.exp(dt * a_re)                          # |exp(dt A)|
            ang = dt * a_im
            cr, ci = decay * torch.cos(ang), decay * torch.sin(ang)
            hr, hi = cr * hr - ci * hi, cr * hi + ci * hr         # exp(dt A) * h
            inp = dt * Bt[:, t, None, :]                          # (B, D, N), real
            hr = hr + inp * xr[:, t, :, None]
            hi = hi + inp * xi[:, t, :, None]
            c = Ct[:, t, None, :]                                 # (B, 1, N), real
            ys_r.append((c * hr).sum(-1) + self.d_skip * xr[:, t])
            ys_i.append((c * hi).sum(-1) + self.d_skip * xi[:, t])
        yr = torch.stack(ys_r, dim=1)
        yi = torch.stack(ys_i, dim=1)
        return x0r + g * yr, x0i + g * yi
