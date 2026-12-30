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
|   | (option pool="both": also mean over time of |z|, concatenated -> 128 real) |
| 9 | Linear(64, M) (bias allowed here)                  | M              |

Approved changes to the handoff spec (7 Dec 2026, see PROGRESS.md):
  - ssm_prenorm=True: phase-equivariant channel-RMS normalization of the PE-CSSM input (fixes instability)
  - modrelu_bias_init=-0.5: ModReLU starts as a real nonlinearity (with b=0 it is the identity)
  (training: gradient clipping 1.0 for every model, set in train.py)
The exact handoff spec is ssm_prenorm=False, modrelu_bias_init=0.0.

Input: real tensor (B, 2, L) = [I; Q] (same format as every other model in this project).
Everything before the modulus is phase-equivariant, so the class scores are phase-INVARIANT.
"""
import torch
import torch.nn as nn

from .amp_branch import AmpBranch
from .complex_layers import CConv1d, ModReLU, cmag, make_cnorm, rms_normalize_input
from .pe_ablation import CReLU, RealSSM
from .pe_cdsc import PECDSC
from .pe_cssm import PECSSM


class PECSSMNet(nn.Module):
    def __init__(self, num_classes=11, channels=(32, 32, 48, 64), stem_k=7, block_k=5,
                 ssm_blocks=2, d_state=16, rank=16, pool="complex_mean",
                 ssm_prenorm=True, modrelu_bias_init=-0.5, norm="channel", head_hidden=0,
                 head_dropout=0.3, act="modrelu", memory="complex", rotation=True,
                 amp_branch=False, pool_window=0, amp_filters=0, amp_lags=(1,),
                 amp_align=False):
        super().__init__()
        # act="crelu" and memory="real" are for the ablation study only (pe_ablation.py); they break the
        # phase guarantee. The defaults are the main model.
        # rotation=False (ablation): omega fixed at 0, the memory only decays. Still phase-equivariant.
        # amp_branch=True (trial): extra phase-invariant amplitude branch, see amp_branch.py.
        # amp_filters, amp_lags: noisy-signal trial (29 Dec 2026), see amp_branch.py; the defaults change nothing.
        # amp_align=True: straightening trial (30 Dec 2026), see amp_branch.py.
        # pool_window=W (27 Dec 2026, drift fix): the two coherent averages of pool="stats" are taken over windows
        # of W time steps and their moduli averaged. 0 = whole signal. No extra parameters, still phase-invariant.
        assert act in ("modrelu", "crelu") and memory in ("complex", "real")
        # pool: "complex_mean" = |mean_t z| (handoff spec), "mag_mean" = mean_t |z|, "both" = concat of the two.
        # All three are phase-invariant.
        # "stats" (10 Dec 2026): 5 phase-invariant statistics per channel (see features()).
        # norm: "channel" = CRMSNorm per time step (handoff spec), "seq" or "batch" keep the amplitude envelope.
        # head_hidden > 0: 2-layer classifier Linear -> ReLU -> Dropout -> Linear instead of one Linear.
        assert pool in ("complex_mean", "mag_mean", "both", "stats")
        self.pool, self.pool_window = pool, pool_window
        c0, c1, c2, c3 = channels
        self.stem_conv = CConv1d(1, c0, stem_k)
        self.stem_norm = make_cnorm(norm, c0)
        self.stem_act = ModReLU(c0)
        self.blocks = nn.ModuleList([PECDSC(c0, c1, block_k, norm=norm), PECDSC(c1, c2, block_k, norm=norm),
                                     PECDSC(c2, c3, block_k, norm=norm)])
        SSM = PECSSM if memory == "complex" else RealSSM
        self.ssm = nn.ModuleList([SSM(c3, d_state, rank, prenorm=ssm_prenorm) for _ in range(ssm_blocks)])
        if not rotation:
            assert memory == "complex"
            for blk in self.ssm:
                nn.init.zeros_(blk.omega)
                blk.omega.requires_grad_(False)
        n_feat = {"both": 2 * c3, "stats": 5 * c3}.get(pool, c3)
        self.amp = AmpBranch(amp_filters, amp_lags, amp_align) if amp_branch else None
        if amp_branch:
            n_feat += AmpBranch.dim
        if head_hidden:
            self.classifier = nn.Sequential(nn.Linear(n_feat, head_hidden), nn.ReLU(),
                                            nn.Dropout(head_dropout), nn.Linear(head_hidden, num_classes))
        else:
            self.classifier = nn.Linear(n_feat, num_classes)
        if modrelu_bias_init:                                     # option: start ModReLU as a real nonlinearity
            for m in self.modules():
                if isinstance(m, ModReLU):
                    nn.init.constant_(m.b, modrelu_bias_init)
        if act == "crelu":
            self.stem_act = CReLU()
            for blk in self.blocks:
                blk.act = CReLU()

    def sequence(self, x):
        """(B, 2, L) real -> complex feature sequence (re, im), each (B, T, C)."""
        re, im = x[:, 0:1], x[:, 1:2]                             # (B, 1, L) each
        re, im = rms_normalize_input(re, im)
        re, im = self.stem_act(*self.stem_norm(*self.stem_conv(re, im)))
        for blk in self.blocks:
            re, im = blk(re, im)
        re, im = re.transpose(1, 2), im.transpose(1, 2)           # (B, T, C) for the SSM
        for blk in self.ssm:
            re, im = blk(re, im)
        return re, im

    def features(self, x):
        """Phase-invariant feature vector fed to the classifier (also used for t-SNE plots)."""
        f = self.main_features(x)
        return f if self.amp is None else torch.cat([f, self.amp(x)], dim=1)

    def main_features(self, x):
        re, im = self.sequence(x)
        if self.pool == "stats":
            return self.stats_features(re, im, window=self.pool_window)
        f_cm = cmag(re.mean(dim=1), im.mean(dim=1))           # |mean_t z|
        if self.pool == "complex_mean":
            return f_cm
        f_mm = cmag(re, im).mean(dim=1)                      # mean_t |z|
        return f_mm if self.pool == "mag_mean" else torch.cat([f_cm, f_mm], dim=1)

    @staticmethod
    def stats_features(re, im, eps=1e-6, window=0):
        """Per channel, over time: mean|z|, std|z|, |mean z|, |mean z^2| / mean|z|^2, mean|z|^4 / (mean|z|^2)^2.

        All five are phase-INVARIANT (z -> z e^{j phi} leaves them unchanged; z^2 picks up e^{j 2 phi},
        removed by the modulus). The last two are normalized 2nd/4th-order moments, the classical
        cumulant-type features that separate dense constellations such as QAM16 and QAM64.

        window > 0: |mean z| and |mean z^2| are computed per window of that many steps, then averaged over the
        windows. A slow carrier drift turns the signal over time, so a whole-signal average cancels out while a
        short-window average does not. Signals with T <= window give exactly the original features.
        """
        m2 = re * re + im * im                                     # |z|^2, (B, T, C)
        mag = torch.sqrt(m2 + 1e-8)
        mean_mag = mag.mean(dim=1)
        std_mag = torch.sqrt(mag.var(dim=1, unbiased=False) + eps)
        T = re.shape[1]

        def coherent(a, b):                                        # |mean over time|, whole signal or per window
            if not window or T <= window:
                return cmag(a.mean(dim=1), b.mean(dim=1))
            k = T // window
            a, b = (v[:, :k * window].reshape(v.shape[0], k, window, -1).mean(dim=2) for v in (a, b))
            return cmag(a, b).mean(dim=1)

        abs_mean = coherent(re, im)
        mean_m2 = m2.mean(dim=1)
        z2r, z2i = re * re - im * im, 2 * re * im                  # z^2
        abs_mean_z2 = coherent(z2r, z2i) / (mean_m2 + eps)
        kurt = (m2 * m2).mean(dim=1) / (mean_m2 * mean_m2 + eps)
        return torch.cat([mean_mag, std_mag, abs_mean, abs_mean_z2, kurt], dim=1)

    def forward(self, x):
        return self.classifier(self.features(x))


def build_pe_cssmnet(num_classes, **kwargs):
    if "channels" in kwargs:
        kwargs["channels"] = tuple(kwargs["channels"])
    return PECSSMNet(num_classes=num_classes, **kwargs)
