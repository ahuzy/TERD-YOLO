"""Anchor fitness check and k-means re-estimation (applied before training when recall is low)."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import torch
from scipy.cluster.vq import kmeans2

LOGGER = logging.getLogger(__name__)


def label_wh(labels: Sequence[np.ndarray], shapes: Sequence[Sequence[int]], imgsz: int) -> np.ndarray:
    """Box widths and heights in pixels at the network input for all labels (long side scaled to ``imgsz``)."""
    wh = []
    for lab, (h, w) in zip(labels, shapes):
        if len(lab):
            r = imgsz / max(h, w)
            wh.append(lab[:, 3:5] * np.array([w * r, h * r]))
    return np.concatenate(wh, 0) if wh else np.zeros((0, 2))


def best_possible_recall(anchors_px: np.ndarray, wh: np.ndarray, thr: float = 4.0) -> float:
    """Fraction of boxes with at least one anchor whose width and height ratios are within ``thr``."""
    if len(wh) == 0:
        return 1.0
    r = wh[:, None] / anchors_px[None]
    x = np.minimum(r, 1 / r).min(2)
    return float((x.max(1) > 1 / thr).mean())


def kmean_anchors(wh: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """k-means on box sizes (whitened), sorted by area; boxes smaller than 2 px are dropped."""
    wh = wh[(wh >= 2.0).any(1)]
    s = wh.std(0)
    k, _ = kmeans2(wh / s, n, iter=30, minit="++", seed=seed)
    k = k * s
    return k[np.argsort(k.prod(1))]


def check_anchors(model, labels, shapes, imgsz: int, thr: float = 4.0, min_bpr: float = 0.98, seed: int = 0) -> float:
    """Recompute the head anchors with k-means if the best possible recall is below ``min_bpr``."""
    det = model.detect
    wh = label_wh(labels, shapes, imgsz)
    anchors_px = (det.anchors.clone().cpu() * det.stride.cpu().view(-1, 1, 1)).view(-1, 2).numpy()
    bpr = best_possible_recall(anchors_px, wh, thr)
    LOGGER.info("Anchor check: best possible recall %.4f", bpr)
    if bpr >= min_bpr or len(wh) < det.na * det.nl:
        return bpr
    new = kmean_anchors(wh, det.na * det.nl, seed=seed)
    new_bpr = best_possible_recall(new, wh, thr)
    if new_bpr > bpr:
        t = torch.tensor(new, dtype=det.anchors.dtype).view(det.nl, det.na, 2)
        det.anchors[:] = t.to(det.anchors.device) / det.stride.view(-1, 1, 1).to(det.anchors.device)
        model._check_anchor_order()
        LOGGER.info("Anchors re-estimated with k-means: best possible recall %.4f -> %.4f", bpr, new_bpr)
        return new_bpr
    return bpr
