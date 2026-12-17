"""Alternative attention modules used for comparison: SA, CA, and the C3 block with CA."""

from __future__ import annotations

import torch
from torch import nn

from .ce import ShuffleAttention
from .common import Bottleneck, Conv


class SA(nn.Module):
    """Shuffle attention alone (no preceding convolutions); 3C/G parameters."""

    def __init__(self, channels: int, groups: int = 16):
        super().__init__()
        self.att = ShuffleAttention(channels, groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.att(x)


class HardSwish(nn.Module):
    """x * ReLU6(x + 3) / 6."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * nn.functional.relu6(x + 3.0) / 6.0


class CA(nn.Module):
    """Coordinate attention with reduction ratio ``reduction`` (hidden width max(8, C / reduction))."""

    def __init__(self, channels: int, reduction: int = 32):
        super().__init__()
        mip = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mip, 1, 1, 0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = HardSwish()
        self.conv_h = nn.Conv2d(mip, channels, 1, 1, 0)
        self.conv_w = nn.Conv2d(mip, channels, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)  # N, C, H, 1
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # N, C, W, 1
        y = self.act(self.bn1(self.conv1(torch.cat((x_h, x_w), dim=2))))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        a_h = self.conv_h(y_h).sigmoid()
        a_w = self.conv_w(y_w.permute(0, 1, 3, 2)).sigmoid()
        return x * a_h * a_w


class C3CA(nn.Module):
    """C3 block followed by coordinate attention on its output."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))
        self.ca = CA(c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ca(self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1)))
