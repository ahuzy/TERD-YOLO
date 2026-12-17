"""Detection metrics: P, R (Eqs. (10)-(11)), AP (Eq. (13), 101-point interpolation), mAP (Eq. (12)),
and COCO-style AP by object size from the same set of detections.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (n, 4) and (m, 4) xyxy arrays."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


def match_predictions(pred: np.ndarray, gt: np.ndarray, iouv: np.ndarray = IOU_THRESHOLDS) -> np.ndarray:
    """True-positive matrix (n_pred, n_iou) for one image.

    ``pred`` is (n, 6): x1, y1, x2, y2, conf, cls; ``gt`` is (m, 5): cls, x1, y1, x2, y2.
    At each IoU threshold, prediction-ground-truth pairs of the same class are matched
    one-to-one in order of decreasing IoU.
    """
    correct = np.zeros((len(pred), len(iouv)), dtype=bool)
    if len(pred) == 0 or len(gt) == 0:
        return correct
    iou = box_iou_xyxy(gt[:, 1:5], pred[:, :4])
    same = gt[:, 0:1] == pred[:, 5]
    for k, thr in enumerate(iouv):
        x = np.nonzero((iou >= thr) & same)
        if x[0].shape[0]:
            m = np.concatenate((np.stack(x, 1), iou[x[0], x[1]][:, None]), 1)
            if x[0].shape[0] > 1:
                m = m[m[:, 2].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), k] = True
    return correct


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Area under the precision envelope, Eq. (13), sampled at 101 recall points."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x)) if hasattr(np, "trapezoid") else float(np.trapz(np.interp(x, mrec, mpre), x))


def _smooth(y: np.ndarray, f: float = 0.1) -> np.ndarray:
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


def ap_per_class(
    tp: np.ndarray, conf: np.ndarray, pred_cls: np.ndarray, target_cls: np.ndarray, nc: int
) -> Dict[str, np.ndarray]:
    """Per-class AP at each IoU threshold, and P/R/F1 at the confidence that maximizes the mean F1.

    Returns arrays indexed by class id (classes without ground truth get NaN AP and are
    excluded from the means): ``ap`` (nc, n_iou), ``p``, ``r``, ``f1`` (nc,), ``n_gt`` (nc,), ``conf_threshold``.
    """
    order = np.argsort(-conf)
    tp, conf, pred_cls = tp[order], conf[order], pred_cls[order]
    px = np.linspace(0, 1, 1000)
    n_iou = tp.shape[1] if tp.ndim == 2 else len(IOU_THRESHOLDS)
    ap = np.full((nc, n_iou), np.nan)
    p_curve = np.zeros((nc, 1000))
    r_curve = np.zeros((nc, 1000))
    n_gt = np.array([(target_cls == c).sum() for c in range(nc)])
    for c in range(nc):
        i = pred_cls == c
        n_l, n_p = n_gt[c], int(i.sum())
        if n_l == 0:
            continue
        ap[c] = 0.0
        if n_p == 0:
            continue
        fpc = (1 - tp[i]).cumsum(0)
        tpc = tp[i].cumsum(0)
        recall = tpc / (n_l + 1e-16)
        precision = tpc / (tpc + fpc)
        r_curve[c] = np.interp(-px, -conf[i], recall[:, 0], left=0)
        p_curve[c] = np.interp(-px, -conf[i], precision[:, 0], left=1)
        for j in range(n_iou):
            ap[c, j] = compute_ap(recall[:, j], precision[:, j])
    f1 = 2 * p_curve * r_curve / (p_curve + r_curve + 1e-16)
    valid = n_gt > 0
    k = int(_smooth(f1[valid].mean(0), 0.1).argmax()) if valid.any() else 0
    return {
        "ap": ap,
        "p": p_curve[:, k],
        "r": r_curve[:, k],
        "f1": f1[:, k],
        "n_gt": n_gt,
        "conf_threshold": float(px[k]),
    }


def summarize_yolo(stats: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Mean P, R, mAP@0.5 and mAP@0.5:0.95 over classes with ground truth (Eq. (12))."""
    valid = stats["n_gt"] > 0
    ap = stats["ap"][valid]
    return {
        "precision": float(stats["p"][valid].mean()) if valid.any() else 0.0,
        "recall": float(stats["r"][valid].mean()) if valid.any() else 0.0,
        "mAP50": float(ap[:, 0].mean()) if valid.any() else 0.0,
        "mAP50_95": float(ap.mean()) if valid.any() else 0.0,
        "conf_threshold": stats["conf_threshold"],
    }


def coco_style_ap(
    preds: Sequence[np.ndarray],
    gts: Sequence[np.ndarray],
    nc: int,
    area_ranges: Dict[str, Tuple[float, float]],
    max_dets: int = 100,
    iouv: np.ndarray = IOU_THRESHOLDS,
) -> Dict[str, Dict[str, float]]:
    """COCO-protocol AP (101 recall points) for each area range, computed from one set of detections.

    Ground truth outside an area range is ignored; a detection matched to an ignored ground
    truth, or unmatched with an area outside the range, is also ignored. Returns
    ``{range: {"AP": AP@0.5:0.95, "AP50": AP@0.5, "AP75": AP@0.75, "n_gt": count}}``.
    """
    rec_thrs = np.linspace(0, 1, 101)
    results: Dict[str, Dict[str, float]] = {}
    for rng_name, (amin, amax) in area_ranges.items():
        precision = -np.ones((len(iouv), len(rec_thrs), nc))
        n_gt_total = 0
        for c in range(nc):
            scores_all, matched_all, ignored_all = [], [], []
            npig = 0
            for pred, gt in zip(preds, gts):
                g = gt[gt[:, 0] == c]
                d = pred[pred[:, 5] == c]
                d = d[np.argsort(-d[:, 4], kind="mergesort")][:max_dets]
                g_area = (g[:, 3] - g[:, 1]) * (g[:, 4] - g[:, 2])
                g_ign = (g_area < amin) | (g_area > amax)
                g_order = np.argsort(g_ign, kind="mergesort")
                g, g_ign = g[g_order], g_ign[g_order]
                npig += int((~g_ign).sum())
                ious = box_iou_xyxy(d[:, :4], g[:, 1:5]) if len(d) and len(g) else np.zeros((len(d), len(g)))
                dt_m = np.zeros((len(iouv), len(d)), dtype=bool)
                dt_ig = np.zeros((len(iouv), len(d)), dtype=bool)
                for t, thr in enumerate(iouv):
                    gt_used = np.zeros(len(g), dtype=bool)
                    for di in range(len(d)):
                        best, m = min(thr, 1 - 1e-10), -1
                        for gi in range(len(g)):
                            if gt_used[gi]:
                                continue
                            if m > -1 and not g_ign[m] and g_ign[gi]:
                                break
                            if ious[di, gi] < best:
                                continue
                            best, m = ious[di, gi], gi
                        if m == -1:
                            continue
                        dt_ig[t, di] = g_ign[m]
                        dt_m[t, di] = True
                        gt_used[m] = True
                d_area = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]) if len(d) else np.zeros(0)
                out_rng = (d_area < amin) | (d_area > amax)
                dt_ig = dt_ig | (~dt_m & out_rng[None, :])
                scores_all.append(d[:, 4] if len(d) else np.zeros(0))
                matched_all.append(dt_m)
                ignored_all.append(dt_ig)
            n_gt_total += npig
            if npig == 0:
                continue
            scores = np.concatenate(scores_all)
            order = np.argsort(-scores, kind="mergesort")
            dtm = np.concatenate(matched_all, 1)[:, order]
            dtig = np.concatenate(ignored_all, 1)[:, order]
            tps = np.logical_and(dtm, ~dtig).cumsum(1).astype(float)
            fps = np.logical_and(~dtm, ~dtig).cumsum(1).astype(float)
            for t in range(len(iouv)):
                tp, fp = tps[t], fps[t]
                rc = tp / npig
                pr = tp / (tp + fp + np.spacing(1))
                pr = np.maximum.accumulate(pr[::-1])[::-1] if len(pr) else pr
                q = np.zeros(len(rec_thrs))
                inds = np.searchsorted(rc, rec_thrs, side="left")
                for ri, pi in enumerate(inds):
                    if pi < len(pr):
                        q[ri] = pr[pi]
                precision[t, :, c] = q
        def _mean(p: np.ndarray) -> float:
            v = p[p > -1]
            return float(v.mean()) if v.size else float("nan")
        results[rng_name] = {
            "AP": _mean(precision),
            "AP50": _mean(precision[0]),
            "AP75": _mean(precision[5]),
            "n_gt": int(n_gt_total),
        }
    return results
