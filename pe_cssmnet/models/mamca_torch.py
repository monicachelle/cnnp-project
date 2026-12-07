"""
MAMCA baseline - pure-PyTorch re-implementation (Zhang et al., arXiv 2405.11263).

Follows the authors' official code (github.com/ZhangYezhuo/MAMCA, code/raw_model/MAMCA and the
RML2016 settings in code/raw_model/get_model.py) but WITHOUT the mamba-ssm CUDA package:
the selective scan is a plain PyTorch loop over time, so it runs on CPU and any GPU.

  denoising unit : Conv1d(2, 16, 3) -> BN -> ReLU -> 2 x residual shrinkage block
                   (Conv-BN-ReLU-Conv-BN -> soft thresholding with a learned threshold)
  dropout 0.15
  Mamba backbone : n_layer=1 block, d_model=16, d_state=16, d_conv=4, expand=2;
                   out = RMSNorm(x + Mamba(RMSNorm(x)))
  head           : flatten (16 x L) -> dropout 0.15 -> Linear(16*L, num_classes)

Input: real tensor (B, 2, L) = [I; Q]. MAMCA is real-valued: I and Q are two separate channels.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Shrinkage(nn.Module):
    """Learned soft threshold (Deep Residual Shrinkage Network), as in the official denosing_unit.py."""

    def __init__(self, c):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, c), nn.BatchNorm1d(c), nn.ReLU(inplace=True),
                                nn.Linear(c, c), nn.Sigmoid())

    def forward(self, x):
        x_abs = x.abs()
        avg = x_abs.mean(dim=2)                               # global average pooling of |x|
        tau = (avg.mean(dim=1, keepdim=True) * self.fc(avg)).unsqueeze(2)
        return torch.sign(x) * F.relu(x_abs - tau)


class ShrinkageBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(c, c, 3, padding=1, bias=False), nn.BatchNorm1d(c), nn.ReLU(inplace=True),
                                  nn.Conv1d(c, c, 3, padding=1, bias=False), nn.BatchNorm1d(c), Shrinkage(c))

    def forward(self, x):
        return F.relu(self.body(x) + x)


class DenoisingUnit(nn.Module):
    def __init__(self, cin=2, c=16, n_blocks=2):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv1d(cin, c, 3, padding=1, bias=False), nn.BatchNorm1d(c), nn.ReLU(inplace=True))
        self.blocks = nn.Sequential(*[ShrinkageBlock(c) for _ in range(n_blocks)])

    def forward(self, x):
        return self.blocks(self.conv1(x))


class MambaMixer(nn.Module):
    """Mamba (S6) block as in mamba_ssm.modules.mamba_simple.Mamba, with a sequential selective scan."""

    def __init__(self, d_model=16, d_state=16, d_conv=4, expand=2, dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        d_inner = expand * d_model
        self.d_inner, self.d_state = d_inner, d_state
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(d_inner, 1))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        with torch.no_grad():                                 # mamba_simple initialisation of dt
            std = self.dt_rank ** -0.5
            nn.init.uniform_(self.dt_proj.weight, -std, std)
            dt = torch.exp(torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x):                                     # x: (B, L, D)
        Bsz, L, _ = x.shape
        xz = self.in_proj(x)
        xs, z = xz.chunk(2, dim=-1)                           # (B, L, d_inner) each
        xs = F.silu(self.conv1d(xs.transpose(1, 2))[..., :L].transpose(1, 2))   # causal depthwise conv
        dbc = self.x_proj(xs)
        dt, Bm, Cm = torch.split(dbc, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))                     # (B, L, d_inner)
        A = -torch.exp(self.A_log)                            # (d_inner, N)
        h = x.new_zeros(Bsz, self.d_inner, self.d_state)
        ys = []
        for t in range(L):
            dA = torch.exp(dt[:, t, :, None] * A)             # (B, d_inner, N)
            dBx = dt[:, t, :, None] * Bm[:, t, None, :] * xs[:, t, :, None]
            h = dA * h + dBx
            ys.append((h * Cm[:, t, None, :]).sum(-1))
        y = torch.stack(ys, dim=1) + xs * self.D
        return self.out_proj(y * F.silu(z))


class MAMCA(nn.Module):
    def __init__(self, num_classes=11, length=128, d_model=16, n_layer=1, d_state=16, d_conv=4, expand=2,
                 dropout=0.15):
        super().__init__()
        self.denoise = DenoisingUnit(2, d_model, 2)
        self.drop = nn.Dropout(dropout)
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layer)])
        self.mixers = nn.ModuleList([MambaMixer(d_model, d_state, d_conv, expand) for _ in range(n_layer)])
        self.norm_f = RMSNorm(d_model)
        self.length = length
        self.fc = nn.Linear(d_model * length, num_classes)

    def features(self, x):
        h = self.drop(self.denoise(x)).transpose(1, 2)        # (B, L, D)
        residual = None
        for norm, mixer in zip(self.norms, self.mixers):
            residual = h if residual is None else h + residual
            h = mixer(norm(residual))
        h = self.norm_f(h + residual)
        return h.reshape(h.shape[0], -1)

    def forward(self, x):
        if x.shape[-1] != self.length:
            raise ValueError(f"MAMCA was built for length {self.length}, got {x.shape[-1]}")
        return self.fc(self.drop(self.features(x)))


def build_mamca(num_classes, **kwargs):
    return MAMCA(num_classes=num_classes, **kwargs)
