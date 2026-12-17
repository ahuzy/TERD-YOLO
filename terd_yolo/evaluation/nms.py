"""Post-processing: confidence = objectness x class probability, then class-aware non-maximum suppression."""

from __future__ import annotations

from typing import List

import torch
import torchvision


def xywh2xyxy(x: torch.Tensor) -> torch.Tensor:
    """Center/size boxes to corner boxes."""
    y = x.clone()
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def non_max_suppression(
    prediction: torch.Tensor,
    conf_thres: float = 0.001,
    iou_thres: float = 0.6,
    max_det: int = 300,
    multi_label: bool = True,
    max_wh: int = 7680,
    max_nms: int = 30000,
) -> List[torch.Tensor]:
    """Return, per image, an (n, 6) tensor of x1, y1, x2, y2, confidence, class.

    ``prediction`` is (bs, N, 5 + nc) with decoded xywh, objectness, and class probabilities.
    """
    nc = prediction.shape[2] - 5
    out = [torch.zeros((0, 6), device=prediction.device)] * prediction.shape[0]
    for xi, x in enumerate(prediction):
        x = x[x[:, 4] > conf_thres]
        if not x.shape[0]:
            continue
        x[:, 5:] *= x[:, 4:5]
        box = xywh2xyxy(x[:, :4])
        if multi_label and nc > 1:
            i, j = (x[:, 5:] > conf_thres).nonzero(as_tuple=False).T
            x = torch.cat((box[i], x[i, j + 5, None], j[:, None].float()), 1)
        else:
            conf, j = x[:, 5:].max(1, keepdim=True)
            x = torch.cat((box, conf, j.float()), 1)[conf.view(-1) > conf_thres]
        if not x.shape[0]:
            continue
        x = x[x[:, 4].argsort(descending=True)[:max_nms]]
        offsets = x[:, 5:6] * max_wh
        keep = torchvision.ops.nms(x[:, :4] + offsets, x[:, 4], iou_thres)[:max_det]
        out[xi] = x[keep]
    return out
