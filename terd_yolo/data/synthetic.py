"""Synthetic stand-in for the prohibition sign benchmark, in the same YOLO directory layout.

Each image is a cluttered street-like background with 1-4 circular prohibition signs drawn
from the 12 categories. Sign sizes follow a log-normal distribution so that most signs are
small at the network input, and each category has a distinct pictogram. Mirrored pictogram
pairs (No Left Turn / No Right Turn) are kept, as in real signs.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import cv2
import numpy as np
import yaml

from .categories import CATEGORIES

LOGGER = logging.getLogger(__name__)

RED = (40, 40, 210)
WHITE = (245, 245, 245)
BLACK = (25, 25, 25)
BLUE = (190, 90, 20)


def _arrow(img: np.ndarray, c: Tuple[int, int], r: int, direction: str, color=BLACK, t: int = 1) -> None:
    cx, cy = c
    if direction == "left":
        cv2.line(img, (cx + r // 3, cy + r // 2), (cx + r // 3, cy - r // 6), color, t)
        cv2.arrowedLine(img, (cx + r // 3, cy - r // 6), (cx - r // 2, cy - r // 6), color, t, tipLength=0.5)
    elif direction == "right":
        cv2.line(img, (cx - r // 3, cy + r // 2), (cx - r // 3, cy - r // 6), color, t)
        cv2.arrowedLine(img, (cx - r // 3, cy - r // 6), (cx + r // 2, cy - r // 6), color, t, tipLength=0.5)
    else:  # u-turn
        cv2.ellipse(img, (cx, cy - r // 6), (r // 4, r // 4), 0, 180, 360, color, t)
        cv2.line(img, (cx + r // 4, cy - r // 6), (cx + r // 4, cy + r // 2), color, t)
        cv2.arrowedLine(img, (cx - r // 4, cy - r // 6), (cx - r // 4, cy + r // 2), color, t, tipLength=0.4)


def draw_sign(img: np.ndarray, cls: int, cx: int, cy: int, r: int) -> None:
    """Draw a prohibition sign of category ``cls`` with radius ``r`` centered at (cx, cy)."""
    t = max(1, r // 5)
    lw = max(1, r // 7)
    slash = True
    if cls in (6, 7):  # blue disk with red ring (parking / stopping)
        cv2.circle(img, (cx, cy), r, BLUE, -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, RED, t, cv2.LINE_AA)
        d = int(r * 0.62)
        cv2.line(img, (cx - d, cy - d), (cx + d, cy + d), RED, t, cv2.LINE_AA)
        if cls == 7:
            cv2.line(img, (cx - d, cy + d), (cx + d, cy - d), RED, t, cv2.LINE_AA)
        return
    if cls == 0:  # red disk with white bar
        cv2.circle(img, (cx, cy), r, RED, -1, cv2.LINE_AA)
        cv2.rectangle(img, (cx - int(0.65 * r), cy - max(1, r // 5)), (cx + int(0.65 * r), cy + max(1, r // 5)), WHITE, -1)
        return
    cv2.circle(img, (cx, cy), r, WHITE, -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r, RED, t, cv2.LINE_AA)
    s = max(2, r // 2)
    if cls == 1:  # car
        cv2.rectangle(img, (cx - s, cy - s // 3), (cx + s, cy + s // 3), BLACK, -1)
        cv2.rectangle(img, (cx - s // 2, cy - 2 * s // 3), (cx + s // 2, cy - s // 3), BLACK, -1)
        slash = False
    elif cls == 2:  # truck: cab + long box
        cv2.rectangle(img, (cx - s, cy - s // 2), (cx + s // 3, cy + s // 3), BLACK, -1)
        cv2.rectangle(img, (cx + s // 2, cy - s // 4), (cx + s, cy + s // 3), BLACK, -1)
    elif cls == 3:  # bus with windows
        cv2.rectangle(img, (cx - s, cy - s // 2), (cx + s, cy + s // 3), BLACK, -1)
        for k in range(3):
            x0 = cx - s + 2 + k * (2 * s // 3)
            cv2.rectangle(img, (x0, cy - s // 3), (x0 + max(1, s // 4), cy - s // 8), WHITE, -1)
    elif cls == 4:  # motorcycle: two wheels
        cv2.circle(img, (cx - s // 2, cy + s // 4), max(1, s // 3), BLACK, lw)
        cv2.circle(img, (cx + s // 2, cy + s // 4), max(1, s // 3), BLACK, lw)
        cv2.line(img, (cx - s // 2, cy + s // 4), (cx + s // 4, cy - s // 3), BLACK, lw)
    elif cls == 5:  # horn
        pts = np.array([[cx - s, cy - s // 4], [cx - s, cy + s // 4], [cx + s // 2, cy + s // 2], [cx + s // 2, cy - s // 2]], np.int32)
        cv2.fillPoly(img, [pts], BLACK)
    elif cls == 8:  # speed limit digits
        scale = max(0.2, r / 22.0)
        (tw, th), _ = cv2.getTextSize("40", cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, r // 8))
        cv2.putText(img, "40", (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, max(1, r // 8), cv2.LINE_AA)
        slash = False
    elif cls == 9:
        _arrow(img, (cx, cy), r, "uturn", t=lw)
    elif cls == 10:
        _arrow(img, (cx, cy), r, "left", t=lw)
    elif cls == 11:
        _arrow(img, (cx, cy), r, "right", t=lw)
    if slash:
        d = int(r * 0.68)
        cv2.line(img, (cx - d, cy - d), (cx + d, cy + d), RED, max(1, t - 1), cv2.LINE_AA)


def _background(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    top = rng.uniform(140, 230, 3)
    bottom = rng.uniform(50, 130, 3)
    ramp = np.linspace(0, 1, h)[:, None, None]
    img = (top * (1 - ramp) + bottom * ramp).repeat(w, axis=1).astype(np.float32)
    for _ in range(rng.integers(6, 16)):  # buildings, vehicles, foliage
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x1, y1 = x0 + int(rng.integers(10, w // 2)), y0 + int(rng.integers(10, h // 2))
        color = rng.uniform(30, 220, 3)
        if rng.random() < 0.3:  # reddish distractors
            color = np.array([rng.uniform(20, 80), rng.uniform(20, 80), rng.uniform(140, 220)])
        if rng.random() < 0.5:
            cv2.rectangle(img, (x0, y0), (x1, y1), color.tolist(), -1)
        else:
            cv2.ellipse(img, (x0, y0), ((x1 - x0) // 2, (y1 - y0) // 3), float(rng.uniform(0, 180)), 0, 360, color.tolist(), -1)
    img += rng.normal(0, 8, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def synth_image(rng: np.random.Generator, h: int, w: int, size_median: float, max_signs: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """One image and its YOLO labels (class, xc, yc, w, h normalized)."""
    img = _background(rng, h, w)
    labels: List[List[float]] = []
    boxes: List[Tuple[int, int, int, int]] = []
    for _ in range(int(rng.integers(1, max_signs + 1))):
        if rng.random() < 0.12:  # occasional close-up sign
            r = int(rng.uniform(0.3, 0.42) * min(h, w))
        else:
            r = int(np.clip(rng.lognormal(math.log(size_median / 2), 0.55), 4, min(h, w) / 4))
        y_hi = max(r + 2, int(h * 0.75))
        for _attempt in range(20):
            cx, cy = int(rng.integers(r + 1, w - r - 1)), int(rng.integers(r + 1, min(y_hi, h - r - 1)))
            box = (cx - r, cy - r, cx + r, cy + r)
            if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in boxes):
                break
        else:
            continue
        cls = int(rng.integers(0, len(CATEGORIES)))
        cv2.line(img, (cx, cy + r), (cx, min(h - 1, cy + r + int(rng.integers(r, 4 * r)))), (90, 90, 90), max(1, r // 6))
        draw_sign(img, cls, cx, cy, r)
        boxes.append(box)
        labels.append([cls, cx / w, cy / h, 2 * r / w, 2 * r / h])
    img = cv2.GaussianBlur(img, (3, 3), float(rng.uniform(0.1, 0.8)))
    return img, np.array(labels, dtype=np.float32).reshape(-1, 5)


def generate_synthetic_dataset(
    root: Union[str, Path],
    n_train: int = 96,
    n_test: int = 32,
    seed: int = 0,
    shapes: Sequence[Tuple[int, int]] = ((320, 320), (216, 384)),
    size_median: float = 30.0,
    video_groups: int = 8,
    n_near_duplicates: int = 2,
) -> Dict[str, int]:
    """Write images/{train,test} and labels/{train,test} plus ``data.yaml`` and ``sources.csv`` under ``root``.

    ``sources.csv`` records a source tag per image (synthetic "video" ids) so that grouped
    splitting can be exercised. ``n_near_duplicates`` test images are slightly re-exposed copies
    of training images, so that near-duplicate screening has something to find.
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    counts = {}
    rows = ["image,source,group"]
    for split, n in (("train", n_train), ("test", n_test)):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for k in range(n):
            h, w = shapes[k % len(shapes)]
            img, lab = synth_image(rng, h, w, size_median)
            name = f"syn_{split}_{k:04d}"
            cv2.imwrite(str(root / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            lines = [f"{int(c)} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}" for c, x, y, bw, bh in lab]
            (root / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            rows.append(f"images/{split}/{name}.jpg,synthetic,video_{k % video_groups:02d}")
        counts[split] = n
    for k in range(min(n_near_duplicates, n_train)):
        src = root / "images" / "train" / f"syn_train_{k:04d}.jpg"
        img = cv2.imread(str(src)).astype(np.float32) * float(rng.uniform(0.95, 1.05))
        name = f"syn_test_dup_{k:02d}"
        cv2.imwrite(str(root / "images" / "test" / f"{name}.jpg"), np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
        (root / "labels" / "test" / f"{name}.txt").write_text((root / "labels" / "train" / f"syn_train_{k:04d}.txt").read_text())
        rows.append(f"images/test/{name}.jpg,synthetic,video_{k % video_groups:02d}")
        counts["test"] += 1
    (root / "sources.csv").write_text("\n".join(rows) + "\n")
    data_yaml = {"path": str(root.resolve()), "train": "images/train", "test": "images/test", "names": list(CATEGORIES)}
    with open(root / "data.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(data_yaml, fh, sort_keys=False)
    LOGGER.info("Synthetic dataset written to %s (%s)", root, counts)
    return counts
