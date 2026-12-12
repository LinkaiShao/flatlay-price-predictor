"""Frozen classifier and patch-localizer definitions."""

from torch import nn
from torch.nn import functional as F


class Cosine(nn.Module):
    def __init__(self, width, k):
        super().__init__()
        self.hidden = nn.Linear(width, 512)
        self.last = nn.Linear(512, k, bias=False)

    def forward(self, x):
        h = F.normalize(self.hidden(x).relu())
        return 24 * F.linear(h, F.normalize(self.last.weight)), h


class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1152, 32, 1),
            nn.GELU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, x):
        z = x.reshape(-1, 27, 27, 1152).permute(0, 3, 1, 2)
        return self.layers(z.float())[:, 0]
