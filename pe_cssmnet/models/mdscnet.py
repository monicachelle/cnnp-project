"""
MDSCNet baseline - re-implementation from the paper (Ma, Cai, Yin, Symmetry 2026, 18, 1432,
doi 10.3390/sym18091432). No official code was available, so the structure follows the text and
Figs. 4-5 of the paper:

  stem   "global complex embedding": CConv1d(1, 32, k=7) -> CBN -> CReLU
  4 groups of MDSCBlocks, channels growing 32 -> 64, stride-2 downsampling between groups
  MDSCBlock: N parallel COMPLEX depthwise branches (dilations) summed -> complex point-wise conv
             -> CBN ("local complex embedding") -> optional SE -> CReLU
  multi-scale (dilations 1, 2, 4) and SE only in the last two groups
  global average pooling -> Dropout -> fully connected classifier

Details NOT given in the paper (our choices, documented in PROGRESS.md), picked so the parameter
count matches the paper's 47.739k as closely as possible: see DEFAULTS below.
  channels (32, 32, 48, 64), blocks per group (3, 3, 2, 2), depthwise kernel k=5, SE ratio r=16,
  dropout 0.5, no residual connections (none are described), downsampling = stride 2 in the first
  block of groups 2-4.  Result: 47,691 parameters for 11 classes (paper: 47,739); without multi-scale
  43,851 (paper's ablation MDSCNet-B: 43,483) - the closest of 324 configurations on both counts.
Complex tensors use the CDSCNN layout (B, 2C, L) = [real parts; imaginary parts].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cdscnn import ComplexBatchNorm1d, merge_ri, split_ri


class CConvG(nn.Module):
    """Complex convolution with groups / dilation / stride, no bias (paper Eq. for CC; Theta = 2*Cin*Cout*k/groups)."""

    def __init__(self, cin, cout, k, stride=1, groups=1, dilation=1):
        super().__init__()
        pad = dilation * (k // 2)
        self.re = nn.Conv1d(cin, cout, k, stride, pad, dilation, groups, bias=False)
        self.im = nn.Conv1d(cin, cout, k, stride, pad, dilation, groups, bias=False)

    def forward(self, x):
        xr, xi = split_ri(x)
        return merge_ri(self.re(xr) - self.im(xi), self.re(xi) + self.im(xr))


class ComplexSE(nn.Module):
    """Squeeze-and-Excitation on complex features: squeeze = time-mean of |z|, real channel gate (Theta = 2C^2/r)."""

    def __init__(self, c, r):
        super().__init__()
        self.fc1 = nn.Linear(c, max(1, c // r), bias=False)
        self.fc2 = nn.Linear(max(1, c // r), c, bias=False)

    def forward(self, x):
        xr, xi = split_ri(x)
        s = torch.sqrt(xr * xr + xi * xi + 1e-8).mean(dim=2)
        g = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))[:, :, None]
        return merge_ri(xr * g, xi * g)


class MDSCBlock(nn.Module):
    def __init__(self, cin, cout, k, dilations=(1,), stride=1, se_ratio=None):
        super().__init__()
        self.branches = nn.ModuleList([CConvG(cin, cin, k, stride, groups=cin, dilation=d) for d in dilations])
        self.pw = CConvG(cin, cout, 1)
        self.bn = ComplexBatchNorm1d(cout)
        self.se = ComplexSE(cout, se_ratio) if se_ratio else None

    def forward(self, x):
        z = self.branches[0](x)
        for b in self.branches[1:]:
            z = z + b(x)
        z = self.bn(self.pw(z))
        if self.se is not None:
            z = self.se(z)
        return F.relu(z)                     # CReLU on (real, imag)


DEFAULTS = dict(channels=(32, 32, 48, 64), blocks=(3, 3, 2, 2), k=5, se_ratio=16, dropout=0.5,
                dilations_ms=(1, 2, 4))


class MDSCNet(nn.Module):
    def __init__(self, num_classes=11, channels=DEFAULTS["channels"], blocks=DEFAULTS["blocks"],
                 k=DEFAULTS["k"], se_ratio=DEFAULTS["se_ratio"], dropout=DEFAULTS["dropout"],
                 dilations_ms=DEFAULTS["dilations_ms"], stem_k=7):
        super().__init__()
        c0 = channels[0]
        self.stem = nn.Sequential(CConvG(1, c0, stem_k), ComplexBatchNorm1d(c0))
        layers, cin = [], c0
        for g, (c, n) in enumerate(zip(channels, blocks)):
            ms = g >= len(channels) - 2                  # multi-scale + SE only in the last two groups
            for j in range(n):
                stride = 2 if (g > 0 and j == 0) else 1  # stride-2 downsampling between groups
                layers.append(MDSCBlock(cin, c, k, dilations_ms if ms else (1,), stride, se_ratio if ms else None))
                cin = c
        self.blocks = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * cin, num_classes)

    def features(self, x):
        x = F.relu(self.stem(x))
        x = self.blocks(x)
        return x.mean(dim=2)                              # global average pooling -> (B, 2C)

    def forward(self, x):
        return self.fc(self.drop(self.features(x)))


def build_mdscnet(num_classes, **kwargs):
    for key in ("channels", "blocks", "dilations_ms"):
        if key in kwargs:
            kwargs[key] = tuple(kwargs[key])
    return MDSCNet(num_classes=num_classes, **kwargs)


# --------------------------------------------------------------------------------------------------------------
# Corrected version (25 Dec 2026), config name "mdscnet_v2". The first version above missed that the paper gives
# the channel sizes [32, 40, 48, 56, 64] (Sec. 5.2, ablation MDSCNet-B) and draws three separate "Down" modules
# between the four groups (Fig. 5). Still not given in the paper: blocks per group, kernel size, SE details, Down
# details, dropout rate. They were chosen by a search so that BOTH printed parameter counts are matched EXACTLY
# (11 classes): 47,739 for the full model and 43,483 without multi-scale. Other choices reach the same counts.
#   stem CConv1d(1, 32, k=7) -> groups of (2, 3, 2, 1) MDSCBlocks, depthwise k=7, the last block of a group widens
#   Down = complex depthwise convolution, k=2, stride 2; SE on the 2C real channels, ratio 32; FC on 2C features
class RealSE(nn.Module):
    def __init__(self, c2, r):
        super().__init__()
        self.fc1 = nn.Linear(c2, c2 // r, bias=False)
        self.fc2 = nn.Linear(c2 // r, c2, bias=False)

    def forward(self, x):
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(x.mean(dim=2)))))[:, :, None]


class MDSCNetV2(nn.Module):
    def __init__(self, num_classes=11, channels=(32, 40, 48, 56, 64), blocks=(2, 3, 2, 1), k=7, se_ratio=32,
                 dropout=0.5, dilations_ms=(1, 2, 4)):
        super().__init__()
        c0 = channels[0]
        self.stem = CConvG(1, c0, 7)
        self.stem_bias = nn.Parameter(torch.zeros(1, 2 * c0, 1))
        self.stem_bn = ComplexBatchNorm1d(c0)
        layers, cin = [], c0
        for g, (c, n) in enumerate(zip(channels[1:], blocks)):
            ms = g >= len(blocks) - 2
            for j in range(n):
                cout = c if j == n - 1 else cin
                b = MDSCBlock(cin, cout, k, dilations_ms if ms else (1,))
                if ms:
                    b.se = RealSE(2 * cout, se_ratio)
                layers.append(b)
                cin = cout
            if g < len(blocks) - 1:
                layers.append(CDown(cin))
        self.blocks = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * cin, num_classes)

    def features(self, x):
        x = F.relu(self.stem_bn(self.stem(x) + self.stem_bias))
        return self.blocks(x).mean(dim=2)

    def forward(self, x):
        return self.fc(self.drop(self.features(x)))


class CDown(nn.Module):
    """Complex depthwise convolution, kernel 2, stride 2, no padding (halves the length)."""

    def __init__(self, c):
        super().__init__()
        self.re = nn.Conv1d(c, c, 2, 2, groups=c, bias=False)
        self.im = nn.Conv1d(c, c, 2, 2, groups=c, bias=False)

    def forward(self, x):
        xr, xi = split_ri(x)
        return merge_ri(self.re(xr) - self.im(xi), self.re(xi) + self.im(xr))


def build_mdscnet_v2(num_classes, **kwargs):
    for key in ("channels", "blocks", "dilations_ms"):
        if key in kwargs:
            kwargs[key] = tuple(kwargs[key])
    return MDSCNetV2(num_classes=num_classes, **kwargs)
