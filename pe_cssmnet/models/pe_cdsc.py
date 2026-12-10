"""
PE-CDSC block: phase-equivariant complex depthwise separable convolution (handoff section 5).

  main = ModReLU( CRMSNorm( CPW( CDW(x) ) ) )
         CDW = CConv1d(cin, cin, k, stride=s, groups=cin)    complex depthwise
         CPW = CConv1d(cin, cout, 1)                         complex pointwise
  skip = complex avg-pool stride 2          if cin == cout
         CConv1d(cin, cout, 1, stride=2)    otherwise
  out  = main + skip
"""
import torch.nn as nn

from .complex_layers import CAvgPool1d, CConv1d, ModReLU, make_cnorm


class PECDSC(nn.Module):
    def __init__(self, cin, cout, k=5, stride=2, norm="channel"):
        super().__init__()
        self.cdw = CConv1d(cin, cin, k, stride=stride, groups=cin)
        self.cpw = CConv1d(cin, cout, 1)
        self.norm = make_cnorm(norm, cout)
        self.act = ModReLU(cout)
        if cin == cout:
            self.skip = CAvgPool1d(stride)
        else:
            self.skip = CConv1d(cin, cout, 1, stride=stride)

    def forward(self, re, im):
        r, i = self.cdw(re, im)
        r, i = self.cpw(r, i)
        r, i = self.norm(r, i)
        r, i = self.act(r, i)
        sr, si = self.skip(re, im)
        return r + sr, i + si
