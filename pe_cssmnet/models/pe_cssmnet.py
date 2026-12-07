"""
PE-CSSMNet: Phase-Equivariant Complex Selective State-Space Network (handoff section 5).

| # | Layer                                              | Output (C x L) |
|---|----------------------------------------------------|----------------|
| 0 | RMS input normalization                            | 1 x 128        |
| 1 | Stem: CConv1d(1, 32, k=7) -> CRMSNorm -> ModReLU   | 32 x 128       |
| 2 | PE-CDSC 32 -> 32, s=2                              | 32 x 64        |
| 3 | PE-CDSC 32 -> 48, s=2 (+1x1 skip projection)       | 48 x 32        |
| 4 | PE-CDSC 48 -> 64, s=2 (+1x1 skip projection)       | 64 x 16        |
| 5-6 | PE-CSSM x 2 (D=64, N=16, rank 16)                | 64 x 16        |
| 7 | Complex mean over time                             | 64             |
| 8 | Modulus                                            | 64 real        |
| 9 | Linear(64, M) (bias allowed here)                  | M              |

Input: real tensor (B, 2, L) = [I; Q] (same format as every other model in this project).
Everything before the modulus is phase-equivariant, so the class scores are phase-INVARIANT.
"""
import torch
import torch.nn as nn

from .complex_layers import CConv1d, CRMSNorm, ModReLU, cmag, rms_normalize_input
from .pe_cdsc import PECDSC
from .pe_cssm import PECSSM


class PECSSMNet(nn.Module):
    def __init__(self, num_classes=11, channels=(32, 32, 48, 64), stem_k=7, block_k=5,
                 ssm_blocks=2, d_state=16, rank=16):
        super().__init__()
        c0, c1, c2, c3 = channels
        self.stem_conv = CConv1d(1, c0, stem_k)
        self.stem_norm = CRMSNorm(c0)
        self.stem_act = ModReLU(c0)
        self.blocks = nn.ModuleList([PECDSC(c0, c1, block_k), PECDSC(c1, c2, block_k), PECDSC(c2, c3, block_k)])
        self.ssm = nn.ModuleList([PECSSM(c3, d_state, rank) for _ in range(ssm_blocks)])
        self.classifier = nn.Linear(c3, num_classes)

    def complex_features(self, x):
        """(B, 2, L) real -> complex features after the time mean, as (re, im) of shape (B, C)."""
        re, im = x[:, 0:1], x[:, 1:2]                             # (B, 1, L) each
        re, im = rms_normalize_input(re, im)
        re, im = self.stem_act(*self.stem_norm(*self.stem_conv(re, im)))
        for blk in self.blocks:
            re, im = blk(re, im)
        re, im = re.transpose(1, 2), im.transpose(1, 2)           # (B, T, C) for the SSM
        for blk in self.ssm:
            re, im = blk(re, im)
        return re.mean(dim=1), im.mean(dim=1)

    def features(self, x):
        """Phase-invariant feature vector (moduli), used for t-SNE plots."""
        return cmag(*self.complex_features(x))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_pe_cssmnet(num_classes, **kwargs):
    if "channels" in kwargs:
        kwargs["channels"] = tuple(kwargs["channels"])
    return PECSSMNet(num_classes=num_classes, **kwargs)
