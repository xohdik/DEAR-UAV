"""Restoration networks. Layer names are compatible with the experiment checkpoints."""
import torch
from torch import nn
from torch.nn import functional as F


class Restorer(nn.Module):
    """13,060 parameters. Returns restored RGB and the learned spatial gate."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.SiLU())
        self.context = nn.Sequential(
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1),
        )
        self.delta = nn.Conv2d(16, 3, 3, padding=1)
        self.gate = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, x):
        local = self.local(x)
        context = F.interpolate(self.context(local), size=x.shape[-2:], mode="bilinear",
                                align_corners=False)
        features = F.silu(local + context)
        gate = self.gate(features).sigmoid()
        return (x + gate * self.delta(features).tanh()).clamp(0, 1), gate


class AOD(nn.Module):
    """Adapted five-layer baseline. Clip only during inference."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Conv2d(c, 3, k, padding=k // 2)
            for c, k in [(3, 1), (3, 3), (6, 5), (6, 7), (12, 3)]
        )
        nn.init.ones_(self.layers[-1].bias)

    def forward(self, x):
        a, b, c, d, e = self.layers
        u = a(x).relu()
        v = b(u).relu()
        w = c(torch.cat([u, v], 1)).relu()
        z = d(torch.cat([v, w], 1)).relu()
        k = e(torch.cat([u, v, w, z], 1)).relu()
        return 1 + k * (x - 1)
