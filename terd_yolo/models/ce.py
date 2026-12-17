"""CenterEffect (CE) attention module and its shuffle-attention unit.

CE re-weights the stride-8 backbone features: a 3x3 and a 1x1 convolution
(64 output channels, no bias) followed by a grouped channel/spatial attention
unit with G groups. With C=64 and G=16 the module holds
36,864 + 4,096 + 12 = 40,972 learnable parameters.
"""

from __future__ import annotations

import torch
from torch import nn


def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    """Interleave channels across ``groups`` so information mixes between groups."""
    b, c, h, w = x.shape
    x = x.reshape(b, groups, c // groups, h, w).transpose(1, 2)
    return x.reshape(b, c, h, w)


class ShuffleAttention(nn.Module):
    """Grouped channel and spatial attention unit (3C/G learnable parameters).

    The input is split into ``groups`` groups along the channel axis; each group
    is halved into a channel branch (Eqs. (1)-(2)) and a spatial branch (Eq. (3)).
    """

    def __init__(self, channels: int, groups: int = 16):
        super().__init__()
        if channels % (2 * groups) != 0:
            raise ValueError(f"channels ({channels}) must be divisible by 2 * groups ({2 * groups})")
        self.groups = groups
        c_half = channels // (2 * groups)  # C' = C / (2G)
        # Eq. (2): channel weights w_c, b_c.
        self.cweight = nn.Parameter(torch.zeros(1, c_half, 1, 1))
        self.cbias = nn.Parameter(torch.ones(1, c_half, 1, 1))
        # Eq. (3): spatial weights w_s, b_s and group normalization (one channel per group, affine).
        self.sweight = nn.Parameter(torch.zeros(1, c_half, 1, 1))
        self.sbias = nn.Parameter(torch.ones(1, c_half, 1, 1))
        self.gn = nn.GroupNorm(c_half, c_half)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = x.reshape(b * self.groups, c // self.groups, h, w)
        x_c, x_s = x.chunk(2, dim=1)

        # Channel branch. Eq. (1): global average pooling; Eq. (2): sigmoid(w_c * z + b_c) * X_c.
        z = x_c.mean(dim=(2, 3), keepdim=True)
        y_c = x_c * self.sigmoid(self.cweight * z + self.cbias)

        # Spatial branch. Eq. (3): sigmoid(w_s * GN(X_s) + b_s) * X_s.
        y_s = x_s * self.sigmoid(self.sweight * self.gn(x_s) + self.sbias)

        y = torch.cat((y_c, y_s), dim=1).reshape(b, c, h, w)
        return channel_shuffle(y, 2)


class CenterEffect(nn.Module):
    """CE module: 3x3 conv -> SiLU -> 1x1 conv -> shuffle-attention unit.

    Both convolutions have ``c2`` output channels and no bias and are not followed
    by normalization, which keeps the parameter count at 9*c1*c2 + c2*c2 + 3*c2/G.
    """

    def __init__(self, c1: int, c2: int, groups: int = 16):
        super().__init__()
        self.cv1 = nn.Conv2d(c1, c2, 3, 1, 1, bias=False)
        self.act = nn.SiLU()  # default; not specified by the reference method
        self.cv2 = nn.Conv2d(c2, c2, 1, 1, 0, bias=False)
        self.att = ShuffleAttention(c2, groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.att(self.cv2(self.act(self.cv1(x))))
