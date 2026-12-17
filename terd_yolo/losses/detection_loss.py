"""Composite detection loss (Eq. (total)): box + objectness + classification, YOLOv5 target assignment."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
from torch import nn

from .iou import WiseIoU, ciou


class DetectionLoss:
    """L = lambda_box * L_box + lambda_obj * L_obj + lambda_cls * L_cls.

    ``box_loss`` selects the box term: ``"ciou"`` (YOLOv5 default) or ``"wiou"`` (Wise-IoU,
    version from ``hyp['wiou_version']``). Objectness losses of the detection scales are
    weighted by ``balance`` (4.0, 1.0, 0.4 for strides 8, 16, 32). The gains follow the
    YOLOv5 convention of scaling by the number of layers, classes, and the input size.
    """

    def __init__(self, model: nn.Module, hyp: Dict[str, Any], box_loss: str = "ciou", imgsz: int = 640):
        det = model.detect
        self.device = next(model.parameters()).device
        self.na, self.nc, self.nl = det.na, det.nc, det.nl
        self.anchors = det.anchors.detach().clone()  # in grid units, shape (nl, na, 2)
        self.hyp = hyp
        self.box_loss = box_loss.lower()
        if self.box_loss not in ("ciou", "wiou"):
            raise ValueError(f"box_loss must be 'ciou' or 'wiou', got {box_loss}")
        self.balance = {3: [4.0, 1.0, 0.4]}.get(self.nl, [4.0, 1.0, 0.25, 0.06, 0.02])[: self.nl]
        self.bce_cls = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([hyp.get("cls_pw", 1.0)], device=self.device))
        self.bce_obj = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([hyp.get("obj_pw", 1.0)], device=self.device))
        self.gain_box = hyp["box"] * 3 / self.nl
        self.gain_cls = hyp["cls"] * self.nc / 80 * 3 / self.nl
        self.gain_obj = hyp["obj"] * (imgsz / 640) ** 2 * 3 / self.nl
        self.anchor_t = hyp.get("anchor_t", 4.0)
        self.wiou = (
            WiseIoU(
                version=hyp.get("wiou_version", "v3"),
                alpha=hyp.get("wiou_alpha", 1.7),
                delta=hyp.get("wiou_delta", 2.7),
                momentum=hyp.get("wiou_momentum", 0.01),
                gamma=hyp.get("wiou_gamma", 0.5),
                init_mean=hyp.get("wiou_init_mean", 1.0),
            )
            if self.box_loss == "wiou"
            else None
        )

    def __call__(self, preds: List[torch.Tensor], targets: torch.Tensor, update_stats: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute the loss for raw head outputs ``preds`` and targets (image, class, x, y, w, h) normalized."""
        dev = targets.device
        lcls, lbox, lobj = torch.zeros(1, device=dev), torch.zeros(1, device=dev), torch.zeros(1, device=dev)
        tcls, tbox, indices, anch = self.build_targets(preds, targets)
        l_iou_all = []
        for i, pi in enumerate(preds):
            b, a, gj, gi = indices[i]
            tobj = torch.zeros(pi.shape[:4], dtype=pi.dtype, device=dev)
            n = b.shape[0]
            if n:
                pxy, pwh, _, pcls = pi[b, a, gj, gi].split((2, 2, 1, self.nc), 1)
                pxy = pxy.sigmoid() * 2 - 0.5
                pwh = (pwh.sigmoid() * 2) ** 2 * anch[i]
                pbox = torch.cat((pxy, pwh), 1)
                if self.box_loss == "ciou":
                    iou = ciou(pbox, tbox[i])
                    lbox += (1.0 - iou).mean()
                else:
                    loss_i, iou = self.wiou(pbox, tbox[i])
                    lbox += loss_i.mean()
                    l_iou_all.append((1.0 - iou).detach())
                tobj[b, a, gj, gi] = iou.detach().clamp(0).type(tobj.dtype)
                if self.nc > 1:
                    t = torch.zeros_like(pcls)
                    t[range(n), tcls[i]] = 1.0
                    lcls += self.bce_cls(pcls, t)
            lobj += self.bce_obj(pi[..., 4], tobj) * self.balance[i]

        if self.wiou is not None and update_stats and l_iou_all:
            self.wiou.update(torch.cat(l_iou_all).mean().item())

        lbox *= self.gain_box
        lobj *= self.gain_obj
        lcls *= self.gain_cls
        bs = preds[0].shape[0]
        return (lbox + lobj + lcls) * bs, torch.cat((lbox, lobj, lcls)).detach()

    def build_targets(self, preds: List[torch.Tensor], targets: torch.Tensor):
        """Assign each target to anchors whose shape ratio is within ``anchor_t`` and to up to two neighbor cells."""
        na, nt = self.na, targets.shape[0]
        dev = targets.device
        tcls, tbox, indices, anch = [], [], [], []
        gain = torch.ones(7, device=dev)
        ai = torch.arange(na, device=dev).float().view(na, 1).repeat(1, nt)
        targets = torch.cat((targets.repeat(na, 1, 1), ai[..., None]), 2)  # (na, nt, 7)
        g = 0.5
        off = torch.tensor([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]], device=dev).float() * g
        anchors_all = self.anchors.to(dev)
        for i in range(self.nl):
            anchors, shape = anchors_all[i], preds[i].shape
            gain[2:6] = torch.tensor(shape)[[3, 2, 3, 2]]
            t = targets * gain
            if nt:
                r = t[..., 4:6] / anchors[:, None]
                j = torch.max(r, 1 / r).max(2)[0] < self.anchor_t
                t = t[j]
                gxy = t[:, 2:4]
                gxi = gain[[2, 3]] - gxy
                j, k = ((gxy % 1 < g) & (gxy > 1)).T
                l, m = ((gxi % 1 < g) & (gxi > 1)).T
                j = torch.stack((torch.ones_like(j), j, k, l, m))
                t = t.repeat((5, 1, 1))[j]
                offsets = (torch.zeros_like(gxy)[None] + off[:, None])[j]
            else:
                t = targets[0]
                offsets = 0
            bc, gxy, gwh, a = t.split((2, 2, 2, 1), 1)
            a, (b, c) = a.long().view(-1), bc.long().T
            gij = (gxy - offsets).long()
            gi = gij[:, 0].clamp_(0, int(shape[3]) - 1)
            gj = gij[:, 1].clamp_(0, int(shape[2]) - 1)
            indices.append((b, a, gj, gi))
            tbox.append(torch.cat((gxy - torch.stack((gi, gj), 1), gwh), 1))
            anch.append(anchors[a])
            tcls.append(c)
        return tcls, tbox, indices, anch
