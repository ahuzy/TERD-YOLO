"""YOLO-format detection dataset (images/<split>/*.jpg with labels/<split>/*.txt)."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from .augment import augment_hsv, flip_lr, flip_ud, letterbox, load_mosaic, random_perspective

LOGGER = logging.getLogger(__name__)
IMG_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


class DataNotFoundError(FileNotFoundError):
    """Raised when a dataset directory is missing; the message points to data/README.md."""


def load_data_config(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a dataset YAML (keys: path, train, test, names) and resolve split directories."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        d = yaml.safe_load(fh)
    root = Path(d.get("path", "."))
    if not root.is_absolute():
        from ..utils.config import REPO_ROOT

        root = (Path.cwd() / root).resolve() if (Path.cwd() / root).exists() else (REPO_ROOT / root).resolve()
    d["root"] = root
    for split in ("train", "test"):
        if split in d and d[split] is not None:
            p = Path(d[split])
            d[split] = p if p.is_absolute() else root / p
    d["nc"] = len(d["names"])
    return d


def img_to_label_path(img_path: Path) -> Path:
    """Map .../images/<split>/name.jpg to .../labels/<split>/name.txt."""
    parts = list(img_path.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_labels(label_path: Path) -> np.ndarray:
    """Read YOLO labels (class, xc, yc, w, h normalized); empty array if the file is missing."""
    if not label_path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = [line.split() for line in label_path.read_text().strip().splitlines() if line.strip()]
    arr = np.array(rows, dtype=np.float32).reshape(-1, 5) if rows else np.zeros((0, 5), dtype=np.float32)
    return arr


def list_images(img_dir: Path) -> List[Path]:
    """Sorted image files in a directory, or images listed in a .txt file."""
    if img_dir.suffix == ".txt":
        base = img_dir.parent
        files = [Path(x.strip()) for x in img_dir.read_text().splitlines() if x.strip()]
        return [f if f.is_absolute() else base / f for f in files]
    if not img_dir.exists():
        raise DataNotFoundError(
            f"Image directory not found: {img_dir}. See data/README.md for how to obtain and convert the data, "
            "or run with --data synthetic."
        )
    return sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_SUFFIXES)


class YoloDataset(Dataset):
    """Detection dataset returning letterboxed (optionally augmented) images and normalized targets."""

    def __init__(self, img_dir: Union[str, Path], imgsz: int = 640, augment: bool = False, hyp: Optional[Dict[str, Any]] = None, cache: bool = False):
        self.img_files = list_images(Path(img_dir))
        if not self.img_files:
            raise DataNotFoundError(f"No images found in {img_dir}")
        self.label_files = [img_to_label_path(p) for p in self.img_files]
        self.labels = [read_labels(p) for p in self.label_files]
        self.imgsz = imgsz
        self.augment = augment
        self.hyp = hyp or {}
        self._cache: Dict[int, Tuple[np.ndarray, Tuple[int, int]]] = {}
        self.cache = cache

    def __len__(self) -> int:
        return len(self.img_files)

    def load_image(self, i: int) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Load image ``i`` resized so that its long side equals ``imgsz``; return image and original (h, w)."""
        if i in self._cache:
            return self._cache[i]
        img = cv2.imread(str(self.img_files[i]))
        if img is None:
            raise FileNotFoundError(f"Cannot read image {self.img_files[i]}")
        h0, w0 = img.shape[:2]
        r = self.imgsz / max(h0, w0)
        if r != 1:
            img = cv2.resize(img, (int(round(w0 * r)), int(round(h0 * r))), interpolation=cv2.INTER_LINEAR if r > 1 or self.augment else cv2.INTER_AREA)
        out = (img, (h0, w0))
        if self.cache:
            self._cache[i] = out
        return out

    def _pixel_labels(self, i: int, w: int, h: int, padw: float = 0.0, padh: float = 0.0) -> np.ndarray:
        lab = self.labels[i].copy()
        out = np.zeros((len(lab), 5), dtype=np.float32)
        if len(lab):
            out[:, 0] = lab[:, 0]
            out[:, 1] = w * (lab[:, 1] - lab[:, 3] / 2) + padw
            out[:, 2] = h * (lab[:, 2] - lab[:, 4] / 2) + padh
            out[:, 3] = w * (lab[:, 1] + lab[:, 3] / 2) + padw
            out[:, 4] = h * (lab[:, 2] + lab[:, 4] / 2) + padh
        return out

    def _load_resized_with_labels(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        img, _ = self.load_image(i)
        h, w = img.shape[:2]
        return img, self._pixel_labels(i, w, h)

    def __getitem__(self, index: int):
        hyp = self.hyp
        if self.augment and random.random() < hyp.get("mosaic", 0.0):
            img, labels = load_mosaic(index, len(self), self._load_resized_with_labels, self.imgsz, hyp)
        else:
            img0, _ = self.load_image(index)
            h, w = img0.shape[:2]
            img, ratio, (padw, padh) = letterbox(img0, self.imgsz, scaleup=self.augment)
            labels = self._pixel_labels(index, w * ratio, h * ratio, padw, padh)
            if self.augment:
                img, labels = random_perspective(
                    img, labels, degrees=hyp.get("degrees", 0.0), translate=hyp.get("translate", 0.1),
                    scale=hyp.get("scale", 0.5), shear=hyp.get("shear", 0.0), perspective=hyp.get("perspective", 0.0),
                )
        if self.augment:
            augment_hsv(img, hyp.get("hsv_h", 0.015), hyp.get("hsv_s", 0.7), hyp.get("hsv_v", 0.4))
            if random.random() < hyp.get("flipud", 0.0):
                img, labels = flip_ud(img, labels)
            if random.random() < hyp.get("fliplr", 0.5):
                img, labels = flip_lr(img, labels)

        nl = len(labels)
        targets = torch.zeros((nl, 6))
        if nl:
            s = float(self.imgsz)
            xyxy = labels[:, 1:5]
            targets[:, 1] = torch.from_numpy(labels[:, 0])
            targets[:, 2] = torch.from_numpy((xyxy[:, 0] + xyxy[:, 2]) / 2 / s)
            targets[:, 3] = torch.from_numpy((xyxy[:, 1] + xyxy[:, 3]) / 2 / s)
            targets[:, 4] = torch.from_numpy((xyxy[:, 2] - xyxy[:, 0]) / s)
            targets[:, 5] = torch.from_numpy((xyxy[:, 3] - xyxy[:, 1]) / s)
        img = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))  # BGR HWC -> RGB CHW
        return torch.from_numpy(img), targets, str(self.img_files[index])

    @staticmethod
    def collate_fn(batch):
        imgs, targets, paths = zip(*batch)
        for i, t in enumerate(targets):
            t[:, 0] = i
        return torch.stack(imgs, 0), torch.cat(targets, 0), list(paths)


def seed_worker(worker_id: int) -> None:
    """Seed numpy and random in dataloader workers from the torch seed."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def create_dataloader(
    img_dir: Union[str, Path], imgsz: int, batch_size: int, augment: bool, hyp: Optional[Dict[str, Any]] = None,
    workers: int = 4, shuffle: bool = False, seed: int = 0, cache: bool = False,
) -> Tuple[DataLoader, YoloDataset]:
    """Build a dataset and its DataLoader with a seeded generator."""
    ds = YoloDataset(img_dir, imgsz=imgsz, augment=augment, hyp=hyp, cache=cache)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(
        ds, batch_size=min(batch_size, len(ds)), shuffle=shuffle, num_workers=workers,
        collate_fn=YoloDataset.collate_fn, worker_init_fn=seed_worker, generator=g, pin_memory=False,
        persistent_workers=False,
    )
    return loader, ds
