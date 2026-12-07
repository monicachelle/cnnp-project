"""
CDSCNN - the base-paper baseline (Xiao, Yang, Feng, IEEE TIM vol. 72, 2023).

The layer and model code below is copied UNCHANGED from cdscnn_baseline/main.py
(PART 3 "complex-valued layers" and PART 4 "the CDSCNN model"); only this header and the
`build_cdscnn` helper at the bottom were added. Do not edit the copied part.

Input: real tensor (B, 2, L) = [I; Q]  ->  output: (B, num_classes) class scores (moduli).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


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


# ----------------------------------------------------------------------------- added
def build_cdscnn(num_classes, num_blocks=7, **_):
    """Builder used by models.build_model (same settings as the base paper)."""
    return CDSCNN(num_classes=num_classes, num_blocks=num_blocks)
