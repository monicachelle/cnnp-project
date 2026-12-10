"""
Phase-equivariant complex layers (handoff section 5).

A complex feature map is carried as a PAIR of real tensors (re, im), each of shape (B, C, L).
Only real PyTorch operations are used, so the model also exports to ONNX later.

Every layer here is phase-EQUIVARIANT: if the input is multiplied by e^{j*phi}, the output is
multiplied by the same e^{j*phi}. That is why no layer has a bias term, and why the nonlinearity
(ModReLU) and the normalization (CRMSNorm) act only on magnitudes.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6


def cmag(re, im, eps=1e-8):
    """|z|, with eps inside the square root so the gradient at z = 0 stays finite."""
    return torch.sqrt(re * re + im * im + eps)


def rotate(re, im, phi):
    """Multiply (re, im) by e^{j*phi}. phi: float or tensor broadcastable to re."""
    phi = torch.as_tensor(phi, dtype=re.dtype, device=re.device)
    c, s = torch.cos(phi), torch.sin(phi)
    return re * c - im * s, re * s + im * c


class CConv1d(nn.Module):
    """Complex convolution without bias:  (Wr*x - Wi*y) + j(Wi*x + Wr*y),  'same'-style padding k//2."""

    def __init__(self, cin, cout, k, stride=1, groups=1):
        super().__init__()
        self.stride, self.padding, self.groups = stride, k // 2, groups
        self.wr = nn.Parameter(torch.empty(cout, cin // groups, k))
        self.wi = nn.Parameter(torch.empty(cout, cin // groups, k))
        # complex Glorot-style init: variance 1/fan_in split over the real and imaginary parts
        std = 1.0 / math.sqrt(2.0 * (cin // groups) * k)
        nn.init.normal_(self.wr, 0.0, std)
        nn.init.normal_(self.wi, 0.0, std)

    def _conv(self, x, w):
        return F.conv1d(x, w, None, self.stride, self.padding, 1, self.groups)

    def forward(self, re, im):
        return (self._conv(re, self.wr) - self._conv(im, self.wi),
                self._conv(re, self.wi) + self._conv(im, self.wr))


class ModReLU(nn.Module):
    """ModReLU(z) = ReLU(|z| + b) * z / (|z| + eps), b real per channel (init 0)."""

    def __init__(self, c):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(c))

    def forward(self, re, im):
        mag = cmag(re, im)
        scale = F.relu(mag + self.b.view(1, -1, 1)) / (mag + EPS)
        return re * scale, im * scale


class CRMSNorm(nn.Module):
    """gamma_c * z_c / sqrt(mean over channels of |z|^2 + eps), gamma real (init 1). Per time step."""

    def __init__(self, c, eps=EPS):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(c))
        self.eps = eps

    def forward(self, re, im):
        rms = torch.sqrt((re * re + im * im).mean(dim=1, keepdim=True) + self.eps)
        g = self.gamma.view(1, -1, 1)
        return g * re / rms, g * im / rms


class CSeqNorm(nn.Module):
    """gamma_c * z_c / sqrt(mean over channels AND time of |z|^2 + eps), per sample.

    Unlike CRMSNorm (one scale per time step), one scale per SAMPLE keeps the amplitude envelope
    over time (needed e.g. to tell QAM16 from QAM64). Real positive scale -> phase-equivariant.
    """

    def __init__(self, c, eps=EPS):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(c))
        self.eps = eps

    def forward(self, re, im):
        rms = torch.sqrt((re * re + im * im).mean(dim=(1, 2), keepdim=True) + self.eps)
        g = self.gamma.view(1, -1, 1)
        return g * re / rms, g * im / rms


class CMagBatchNorm(nn.Module):
    """Phase-equivariant batch norm: z_c * gamma_c / sqrt(E_{batch,time} |z_c|^2 + eps).

    Per-channel statistics over batch and time (like BatchNorm in the baselines), running average
    for inference. Only a real positive scale is applied, so the layer is phase-equivariant.
    """

    def __init__(self, c, eps=1e-5, momentum=0.1):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(c))
        self.register_buffer("running_ms", torch.ones(c))
        self.eps, self.momentum = eps, momentum

    def forward(self, re, im):
        if self.training:
            ms = (re * re + im * im).mean(dim=(0, 2))
            with torch.no_grad():
                self.running_ms.mul_(1 - self.momentum).add_(self.momentum * ms.detach())
        else:
            ms = self.running_ms
        s = (self.gamma * torch.rsqrt(ms + self.eps)).view(1, -1, 1)
        return re * s, im * s


def make_cnorm(kind, c):
    """kind: "channel" (CRMSNorm, handoff spec), "seq" (CSeqNorm) or "batch" (CMagBatchNorm)."""
    if kind == "channel":
        return CRMSNorm(c)
    if kind == "seq":
        return CSeqNorm(c)
    if kind == "batch":
        return CMagBatchNorm(c)
    raise ValueError(f"unknown norm '{kind}'")


class CAvgPool1d(nn.Module):
    """Complex average pooling (linear, so phase-equivariant)."""

    def __init__(self, k=2):
        super().__init__()
        self.k = k

    def forward(self, re, im):
        return F.avg_pool1d(re, self.k, self.k), F.avg_pool1d(im, self.k, self.k)


def rms_normalize_input(re, im, eps=1e-8):
    """Input normalization r <- r / sqrt(mean_k |r[k]|^2 + eps), per sample. Shapes (B, 1, L)."""
    p = (re * re + im * im).mean(dim=(1, 2), keepdim=True)
    s = torch.rsqrt(p + eps)
    return re * s, im * s
