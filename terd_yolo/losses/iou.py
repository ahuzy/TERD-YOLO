"""IoU-based box regression terms: CIoU and Wise-IoU (v1, v2, v3).

All boxes are (x_center, y_center, width, height) in a common unit (grid cells or pixels);
the Wise-IoU terms are scale-invariant ratios, so the unit does not matter.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

EPS = 1e-7


def _corners(b: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    x, y, w, h = b.unbind(-1)
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def box_iou_xywh(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """Element-wise IoU of two aligned sets of xywh boxes."""
    b1x1, b1y1, b1x2, b1y2 = _corners(b1)
    b2x1, b2y1, b2x2, b2y2 = _corners(b2)
    inter = (torch.min(b1x2, b2x2) - torch.max(b1x1, b2x1)).clamp(0) * (
        torch.min(b1y2, b2y2) - torch.max(b1y1, b2y1)
    ).clamp(0)
    union = b1[..., 2] * b1[..., 3] + b2[..., 2] * b2[..., 3] - inter + EPS
    return inter / union


def enclosing_wh(b1: torch.Tensor, b2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Width and height (W_g, H_g) of the smallest box enclosing both boxes."""
    b1x1, b1y1, b1x2, b1y2 = _corners(b1)
    b2x1, b2y1, b2x2, b2y2 = _corners(b2)
    return torch.max(b1x2, b2x2) - torch.min(b1x1, b2x1), torch.max(b1y2, b2y2) - torch.min(b1y1, b2y1)


def ciou(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """Complete IoU: IoU minus normalized center distance and aspect-ratio consistency terms."""
    iou = box_iou_xywh(b1, b2)
    cw, ch = enclosing_wh(b1, b2)
    c2 = cw**2 + ch**2 + EPS
    rho2 = (b1[..., 0] - b2[..., 0]) ** 2 + (b1[..., 1] - b2[..., 1]) ** 2
    v = (4 / math.pi**2) * (
        torch.atan(b2[..., 2] / (b2[..., 3] + EPS)) - torch.atan(b1[..., 2] / (b1[..., 3] + EPS))
    ) ** 2
    with torch.no_grad():
        alpha = v / (v - iou + (1 + EPS))
    return iou - (rho2 / c2 + v * alpha)


class WiseIoU:
    """Wise-IoU box loss with a running mean of the IoU loss.

    ``version='v3'`` gives the dynamic non-monotonic focusing used by TERD-YOLO:
    beta = L_IoU* / mean(L_IoU), r = beta / (delta * alpha**(beta - delta)),
    L_v3 = r * L_v1, with L_v1 = R_WIoU * L_IoU.

    The running mean is updated once per training batch through :meth:`update`, using the
    batch mean of the detached IoU loss of all matched boxes.
    """

    def __init__(
        self,
        version: str = "v3",
        alpha: float = 1.7,
        delta: float = 2.7,
        momentum: float = 0.01,
        gamma: float = 0.5,
        init_mean: float = 1.0,
    ):
        if version not in ("v1", "v2", "v3"):
            raise ValueError(f"unknown Wise-IoU version: {version}")
        self.version = version
        self.alpha = alpha
        self.delta = delta
        self.momentum = momentum
        self.gamma = gamma
        self.iou_mean = float(init_mean)

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the per-box loss and the IoU (for objectness targets)."""
        iou = box_iou_xywh(pred, target)
        l_iou = 1.0 - iou
        wg, hg = enclosing_wh(pred, target)
        dist2 = (pred[..., 0] - target[..., 0]) ** 2 + (pred[..., 1] - target[..., 1]) ** 2
        r_wiou = torch.exp(dist2 / (wg**2 + hg**2 + EPS).detach())  # Distance attention with a detached enclosing-box denominator.
        loss = r_wiou * l_iou  # Wise-IoU v1.
        if self.version == "v2":
            loss = (l_iou.detach() / self.iou_mean) ** self.gamma * loss  # Monotonic focusing.
        elif self.version == "v3":
            beta = l_iou.detach() / self.iou_mean  # Detached outlier degree.
            r = beta / (self.delta * torch.pow(torch.as_tensor(self.alpha, device=beta.device), beta - self.delta))  # Non-monotonic focusing gain.
            loss = r * loss  # Wise-IoU v3.
        return loss, iou

    def gain(self, beta: torch.Tensor) -> torch.Tensor:
        """Non-monotonic gradient gain r(beta); maximal at beta = 1 / ln(alpha)."""
        return beta / (self.delta * torch.pow(torch.as_tensor(self.alpha), beta - self.delta))

    def update(self, l_iou_batch_mean: float) -> None:
        """Running-mean update: mean <- (1 - m) * mean + m * <L_IoU*>."""
        self.iou_mean = (1.0 - self.momentum) * self.iou_mean + self.momentum * float(l_iou_batch_mean)
