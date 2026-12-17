"""Image and box augmentation: letterbox, HSV jitter, random affine, flips, and 4-image mosaic.

Labels are arrays of shape (n, 5): class, x1, y1, x2, y2 in pixels of the current image.
"""

from __future__ import annotations

import math
import random
from typing import Callable, List, Tuple

import cv2
import numpy as np

PAD_VALUE = 114


def letterbox(
    img: np.ndarray, new_shape: int = 640, color: Tuple[int, int, int] = (PAD_VALUE,) * 3, scaleup: bool = True
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize keeping aspect ratio and pad to a square ``new_shape``; return image, ratio, and (pad_w, pad_h)."""
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    if not scaleup:
        r = min(r, 1.0)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (new_shape - nw) / 2, (new_shape - nh) / 2
    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def augment_hsv(img: np.ndarray, hgain: float = 0.5, sgain: float = 0.5, vgain: float = 0.5) -> None:
    """Random hue, saturation, and value gains applied in place (BGR uint8)."""
    if not (hgain or sgain or vgain):
        return
    r = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain] + 1
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    x = np.arange(0, 256, dtype=r.dtype)
    lut_hue = ((x * r[0]) % 180).astype(np.uint8)
    lut_sat = np.clip(x * r[1], 0, 255).astype(np.uint8)
    lut_val = np.clip(x * r[2], 0, 255).astype(np.uint8)
    im_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    cv2.cvtColor(im_hsv, cv2.COLOR_HSV2BGR, dst=img)


def box_candidates(box1: np.ndarray, box2: np.ndarray, wh_thr: float = 2, ar_thr: float = 100, area_thr: float = 0.1) -> np.ndarray:
    """Keep boxes that stay at least ``wh_thr`` pixels wide/high and keep ``area_thr`` of their area after warping."""
    w1, h1 = box1[2] - box1[0], box1[3] - box1[1]
    w2, h2 = box2[2] - box2[0], box2[3] - box2[1]
    ar = np.maximum(w2 / (h2 + 1e-16), h2 / (w2 + 1e-16))
    return (w2 > wh_thr) & (h2 > wh_thr) & (w2 * h2 / (w1 * h1 + 1e-16) > area_thr) & (ar < ar_thr)


def random_perspective(
    img: np.ndarray,
    labels: np.ndarray,
    degrees: float = 0.0,
    translate: float = 0.1,
    scale: float = 0.5,
    shear: float = 0.0,
    perspective: float = 0.0,
    border: Tuple[int, int] = (0, 0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Random rotation, scale, shear, translation, and perspective; boxes are warped through their corners."""
    height = img.shape[0] + border[0] * 2
    width = img.shape[1] + border[1] * 2

    c_mat = np.eye(3)
    c_mat[0, 2] = -img.shape[1] / 2
    c_mat[1, 2] = -img.shape[0] / 2
    p_mat = np.eye(3)
    p_mat[2, 0] = random.uniform(-perspective, perspective)
    p_mat[2, 1] = random.uniform(-perspective, perspective)
    r_mat = np.eye(3)
    a = random.uniform(-degrees, degrees)
    s = random.uniform(1 - scale, 1 + scale)
    r_mat[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s)
    s_mat = np.eye(3)
    s_mat[0, 1] = math.tan(random.uniform(-shear, shear) * math.pi / 180)
    s_mat[1, 0] = math.tan(random.uniform(-shear, shear) * math.pi / 180)
    t_mat = np.eye(3)
    t_mat[0, 2] = random.uniform(0.5 - translate, 0.5 + translate) * width
    t_mat[1, 2] = random.uniform(0.5 - translate, 0.5 + translate) * height
    m_mat = t_mat @ s_mat @ r_mat @ p_mat @ c_mat

    if (border[0] != 0) or (border[1] != 0) or (m_mat != np.eye(3)).any():
        if perspective:
            img = cv2.warpPerspective(img, m_mat, dsize=(width, height), borderValue=(PAD_VALUE,) * 3)
        else:
            img = cv2.warpAffine(img, m_mat[:2], dsize=(width, height), borderValue=(PAD_VALUE,) * 3)

    n = len(labels)
    if n:
        xy = np.ones((n * 4, 3))
        xy[:, :2] = labels[:, [1, 2, 3, 4, 1, 4, 3, 2]].reshape(n * 4, 2)
        xy = xy @ m_mat.T
        xy = (xy[:, :2] / xy[:, 2:3] if perspective else xy[:, :2]).reshape(n, 8)
        x, y = xy[:, [0, 2, 4, 6]], xy[:, [1, 3, 5, 7]]
        new = np.concatenate((x.min(1), y.min(1), x.max(1), y.max(1))).reshape(4, n).T
        new[:, [0, 2]] = new[:, [0, 2]].clip(0, width)
        new[:, [1, 3]] = new[:, [1, 3]].clip(0, height)
        keep = box_candidates(labels[:, 1:5].T * s, new.T, area_thr=0.10)
        labels = labels[keep]
        labels[:, 1:5] = new[keep]
    return img, labels


def flip_lr(img: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Horizontal flip of image and boxes."""
    w = img.shape[1]
    img = np.ascontiguousarray(img[:, ::-1])
    if len(labels):
        x1 = w - labels[:, 3]
        x2 = w - labels[:, 1]
        labels[:, 1], labels[:, 3] = x1, x2
    return img, labels


def flip_ud(img: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vertical flip of image and boxes."""
    h = img.shape[0]
    img = np.ascontiguousarray(img[::-1])
    if len(labels):
        y1 = h - labels[:, 4]
        y2 = h - labels[:, 2]
        labels[:, 2], labels[:, 4] = y1, y2
    return img, labels


def load_mosaic(
    index: int,
    n_images: int,
    load_fn: Callable[[int], Tuple[np.ndarray, np.ndarray]],
    imgsz: int,
    hyp: dict,
) -> Tuple[np.ndarray, np.ndarray]:
    """Place four images around a random center on a 2*imgsz canvas, then random-affine back to imgsz."""
    s = imgsz
    yc, xc = (int(random.uniform(s // 2, 3 * s // 2)) for _ in range(2))
    indices = [index] + random.choices(range(n_images), k=3)
    canvas = np.full((s * 2, s * 2, 3), PAD_VALUE, dtype=np.uint8)
    all_labels: List[np.ndarray] = []
    for k, idx in enumerate(indices):
        img, labels = load_fn(idx)
        h, w = img.shape[:2]
        if k == 0:
            x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
            x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
        elif k == 1:
            x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s * 2), yc
            x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
        elif k == 2:
            x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s * 2, yc + h)
            x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
        else:
            x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)
            x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)
        canvas[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
        padw, padh = x1a - x1b, y1a - y1b
        labels = labels.copy()
        if len(labels):
            labels[:, [1, 3]] += padw
            labels[:, [2, 4]] += padh
        all_labels.append(labels)
    labels = np.concatenate(all_labels, 0) if all_labels else np.zeros((0, 5))
    labels[:, 1:] = labels[:, 1:].clip(0, 2 * s)
    canvas, labels = random_perspective(
        canvas,
        labels,
        degrees=hyp.get("degrees", 0.0),
        translate=hyp.get("translate", 0.1),
        scale=hyp.get("scale", 0.5),
        shear=hyp.get("shear", 0.0),
        perspective=hyp.get("perspective", 0.0),
        border=(-s // 2, -s // 2),
    )
    return canvas, labels
