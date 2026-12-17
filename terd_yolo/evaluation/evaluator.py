"""Single-pass evaluation: one inference run yields P, R, mAP@0.5, mAP@0.5:0.95, per-class AP,
and COCO-style AP / AP_S / AP_M / AP_L, all written to one JSON file plus raw per-class CSV.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from torch import nn

from ..data.categories import CATEGORIES, SIZE_RANGES
from ..data.dataset import create_dataloader
from .metrics import IOU_THRESHOLDS, ap_per_class, coco_style_ap, match_predictions, summarize_yolo
from .nms import non_max_suppression, xywh2xyxy

LOGGER = logging.getLogger(__name__)

Predictor = Callable[[torch.Tensor], torch.Tensor]


def default_predictor(model: nn.Module) -> Predictor:
    """Wrap a DetectionModel so that it returns decoded (bs, N, 5 + nc) predictions."""

    def _predict(x: torch.Tensor) -> torch.Tensor:
        out = model(x)
        return out[0] if isinstance(out, (tuple, list)) else out

    return _predict


@torch.no_grad()
def evaluate(
    model: Union[nn.Module, Predictor],
    img_dir: Union[str, Path],
    imgsz: int = 640,
    batch_size: int = 16,
    conf_thres: float = 0.001,
    iou_thres: float = 0.6,
    max_det: int = 300,
    names: Sequence[str] = CATEGORIES,
    device: str = "cpu",
    workers: int = 0,
    out_dir: Optional[Union[str, Path]] = None,
    exclude: Optional[Sequence[str]] = None,
    tag: str = "",
) -> Dict[str, Any]:
    """Evaluate a detector on letterboxed square inputs and return (and optionally save) all metrics.

    ``exclude`` lists image paths or file names to drop before scoring (e.g. near-duplicates).
    """
    nc = len(names)
    if isinstance(model, nn.Module):
        model.eval().to(device)
        predictor = default_predictor(model)
    else:
        predictor = model
    loader, ds = create_dataloader(img_dir, imgsz, batch_size, augment=False, workers=workers)
    excl = {Path(e).name for e in (exclude or [])}

    tp_list, conf_list, pcls_list, tcls_list = [], [], [], []
    preds_np: List[np.ndarray] = []
    gts_np: List[np.ndarray] = []
    n_images = 0
    t0 = time.time()
    for imgs, targets, paths in loader:
        imgs = imgs.to(device).float() / 255.0
        out = non_max_suppression(predictor(imgs), conf_thres, iou_thres, max_det=max_det)
        for si, pred in enumerate(out):
            if Path(paths[si]).name in excl:
                continue
            n_images += 1
            t = targets[targets[:, 0] == si]
            gt = np.zeros((len(t), 5))
            if len(t):
                gt[:, 0] = t[:, 1].numpy()
                gt[:, 1:5] = (xywh2xyxy(t[:, 2:6]) * imgsz).numpy()
            p = pred.cpu().numpy()
            tp_list.append(match_predictions(p, gt))
            conf_list.append(p[:, 4])
            pcls_list.append(p[:, 5])
            tcls_list.append(gt[:, 0])
            preds_np.append(p)
            gts_np.append(gt)
    elapsed = time.time() - t0

    tp = np.concatenate(tp_list, 0) if tp_list else np.zeros((0, len(IOU_THRESHOLDS)), bool)
    stats = ap_per_class(tp, np.concatenate(conf_list) if conf_list else np.zeros(0),
                         np.concatenate(pcls_list) if pcls_list else np.zeros(0),
                         np.concatenate(tcls_list) if tcls_list else np.zeros(0), nc)
    summary = summarize_yolo(stats)
    coco = coco_style_ap(preds_np, gts_np, nc, SIZE_RANGES, max_dets=100)

    per_class = []
    for c, name in enumerate(names):
        per_class.append({
            "class_id": c,
            "category": name,
            "n_gt": int(stats["n_gt"][c]),
            "precision": float(stats["p"][c]),
            "recall": float(stats["r"][c]),
            "AP50": float(stats["ap"][c, 0]) if not np.isnan(stats["ap"][c, 0]) else None,
            "AP50_95": float(np.nanmean(stats["ap"][c])) if not np.isnan(stats["ap"][c]).all() else None,
        })

    result: Dict[str, Any] = {
        "tag": tag,
        "n_images": n_images,
        "n_instances": int(sum(len(g) for g in gts_np)),
        "imgsz": imgsz,
        "conf_thres": conf_thres,
        "iou_thres": iou_thres,
        "summary": summary,
        "coco": coco,
        "size_counts": {k: v["n_gt"] for k, v in coco.items()},
        "per_class": per_class,
        "eval_seconds": elapsed,
    }
    LOGGER.info(
        "%s P=%.4f R=%.4f mAP50=%.4f mAP50-95=%.4f | COCO AP=%.4f AP_S=%.4f AP_M=%.4f AP_L=%.4f",
        tag, summary["precision"], summary["recall"], summary["mAP50"], summary["mAP50_95"],
        coco["all"]["AP"], coco["small"]["AP"], coco["medium"]["AP"], coco["large"]["AP"],
    )
    if out_dir is not None:
        save_results(result, out_dir)
    return result


def save_results(result: Dict[str, Any], out_dir: Union[str, Path]) -> None:
    """Write metrics.json and per_class.csv (raw per-category values) to ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    with open(out / "per_class.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(result["per_class"][0].keys()))
        w.writeheader()
        w.writerows(result["per_class"])
