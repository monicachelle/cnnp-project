"""
PE-CSSMNet v3 (22 Dec 2026): v2b plus multi-scale phase-equivariant blocks at 32 time steps.

Why: on RML2016.10a about 80% of the gap to CDSCNN comes from QAM16 / QAM64 at SNR >= 0 dB. v2b shrinks
the signal to 16 steps in only three blocks, so it has little depth at a fine time resolution.

  stem -> PE-CDSC 1 -> PE-CDSC 2 -> [PE-MS block] x ms_blocks -> PE-CDSC 3 -> PE-CSSM x ssm_blocks -> head
          32 x 64      48 x 32       48 x 32 (new)               64 x 16

PE-MS block (input and output have the same shape):
  main = ModReLU( norm( CPW( sum over d of CDW_d(z) ) ) )
         CDW_d = complex depthwise convolution, kernel k, dilation d (default d = 1, 2, 4)
         CPW   = complex 1x1 convolution
  out  = z + main

Phase: every convolution is linear and has no bias, the norm multiplies by a real scale computed from |z|,
ModReLU changes only the magnitude, and a sum of equivariant terms is equivariant. So
block(z e^{j phi}) = block(z) e^{j phi}, and the class scores stay phase-INVARIANT as in v2b.

The v2b file (pe_cssmnet.py) is not changed. Multi-scale complex depthwise filters were used before by
MDSCNet (Symmetry 2026); cite it for this part.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .complex_layers import CConv1d, ModReLU, make_cnorm
from .pe_cssmnet import PECSSMNet


class CDilatedDW(nn.Module):
    """Complex depthwise convolution with dilation, no bias, output length = input length (odd k)."""

    def __init__(self, c, k, dilation):
        super().__init__()
        assert k % 2 == 1, "kernel size must be odd"
        self.c, self.dilation, self.padding = c, dilation, dilation * (k // 2)
        self.wr = nn.Parameter(torch.empty(c, 1, k))
        self.wi = nn.Parameter(torch.empty(c, 1, k))
        std = 1.0 / math.sqrt(2.0 * k)                 # same rule as CConv1d (fan_in = k for depthwise)
        nn.init.normal_(self.wr, 0.0, std)
        nn.init.normal_(self.wi, 0.0, std)

    def _conv(self, x, w):
        return F.conv1d(x, w, None, 1, self.padding, self.dilation, self.c)

    def forward(self, re, im):
        return (self._conv(re, self.wr) - self._conv(im, self.wi),
                self._conv(re, self.wi) + self._conv(im, self.wr))


class PEMSBlock(nn.Module):
    def __init__(self, c, k=5, dilations=(1, 2, 4), norm="batch", modrelu_bias_init=-0.5):
        super().__init__()
        self.cdw = nn.ModuleList([CDilatedDW(c, k, d) for d in dilations])
        self.cpw = CConv1d(c, c, 1)
        self.norm = make_cnorm(norm, c)
        self.act = ModReLU(c)
        nn.init.constant_(self.act.b, modrelu_bias_init)

    def forward(self, re, im):
        parts = [f(re, im) for f in self.cdw]
        r, i = sum(p[0] for p in parts), sum(p[1] for p in parts)
        r, i = self.act(*self.norm(*self.cpw(r, i)))
        return re + r, im + i


class PECSSMNetV3(PECSSMNet):
    """v2b with ms_blocks PE-MS blocks between PE-CDSC 2 and PE-CDSC 3. ms_blocks=0 is exactly v2b."""

    def __init__(self, num_classes=11, ms_blocks=2, ms_k=5, ms_dilations=(1, 2, 4), channels=(32, 32, 48, 64),
                 norm="batch", pool="stats", head_hidden=64, modrelu_bias_init=-0.5, **kwargs):
        super().__init__(num_classes=num_classes, channels=channels, norm=norm, pool=pool,
                         head_hidden=head_hidden, modrelu_bias_init=modrelu_bias_init, **kwargs)
        new = [PEMSBlock(channels[2], ms_k, tuple(ms_dilations), norm, modrelu_bias_init) for _ in range(ms_blocks)]
        old = list(self.blocks)
        self.blocks = nn.ModuleList(old[:2] + new + old[2:])


def build_pe_cssmnet_v3(num_classes, **kwargs):
    if "channels" in kwargs:
        kwargs["channels"] = tuple(kwargs["channels"])
    return PECSSMNetV3(num_classes=num_classes, **kwargs)
