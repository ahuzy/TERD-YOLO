"""Annotation conversion to YOLO format.

* TT100K annotations (one JSON file) -> per-image YOLO label files, keeping only categories
  listed in the category map.
* LabelImg Pascal VOC XML files (used for the re-annotated CCTSDB2021 images and video frames)
  -> YOLO label files.
"""

from __future__ import annotations

import json
import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import yaml

from .categories import CATEGORIES

LOGGER = logging.getLogger(__name__)


def load_category_map(path: Union[str, Path]) -> Dict[str, Dict[str, int]]:
    """Load ``{source: {source_label: target_index}}`` from a YAML file whose values are category names."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    name_to_idx = {n: i for i, n in enumerate(CATEGORIES)}
    out: Dict[str, Dict[str, int]] = {}
    for source, mapping in raw.items():
        out[source] = {}
        for src_label, target in (mapping or {}).items():
            if target not in name_to_idx:
                raise ValueError(f"Unknown target category '{target}' for {source}:{src_label}")
            out[source][str(src_label)] = name_to_idx[target]
    return out


def match_label(label: str, mapping: Dict[str, int]) -> Optional[int]:
    """Exact match first, then prefix patterns written as ``pl*`` (e.g. all speed limit codes)."""
    if label in mapping:
        return mapping[label]
    for key, idx in mapping.items():
        if key.endswith("*") and label.startswith(key[:-1]):
            return idx
    return None


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, w: float, h: float) -> Tuple[float, float, float, float]:
    """Pixel corners to normalized center/size, clipped to the image."""
    x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
    y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
    return (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h


def convert_tt100k(
    annotation_json: Union[str, Path], out_label_dir: Union[str, Path], mapping: Dict[str, int],
    image_size: Tuple[int, int] = (2048, 2048), image_ids: Optional[Iterable[str]] = None,
) -> Dict[str, int]:
    """Write one YOLO label file per TT100K image that contains at least one mapped sign; return per-image counts."""
    with open(annotation_json, "r", encoding="utf-8") as fh:
        ann = json.load(fh)
    out_dir = Path(out_label_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = set(image_ids) if image_ids is not None else None
    w, h = image_size
    written: Dict[str, int] = {}
    for img_id, item in ann["imgs"].items():
        if keep is not None and img_id not in keep:
            continue
        lines: List[str] = []
        for obj in item.get("objects", []):
            idx = match_label(obj["category"], mapping)
            if idx is None:
                continue
            b = obj["bbox"]
            xc, yc, bw, bh = xyxy_to_yolo(b["xmin"], b["ymin"], b["xmax"], b["ymax"], w, h)
            if bw > 0 and bh > 0:
                lines.append(f"{idx} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        if lines:
            (out_dir / f"{Path(item['path']).stem}.txt").write_text("\n".join(lines) + "\n")
            written[Path(item["path"]).stem] = len(lines)
    LOGGER.info("TT100K: wrote %d label files to %s", len(written), out_dir)
    return written


def convert_voc_xml(xml_path: Union[str, Path], mapping: Dict[str, int]) -> List[str]:
    """Convert one LabelImg VOC XML file to YOLO label lines (unmapped names are dropped)."""
    root = ET.parse(str(xml_path)).getroot()
    size = root.find("size")
    w = float(size.find("width").text)
    h = float(size.find("height").text)
    lines: List[str] = []
    for obj in root.iter("object"):
        idx = match_label(obj.find("name").text.strip(), mapping)
        if idx is None:
            continue
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        xc, yc, bw, bh = xyxy_to_yolo(x1, y1, x2, y2, w, h)
        if bw > 0 and bh > 0:
            lines.append(f"{idx} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines


def convert_voc_dir(xml_dir: Union[str, Path], out_label_dir: Union[str, Path], mapping: Dict[str, int]) -> Dict[str, int]:
    """Convert every XML in ``xml_dir``; files without mapped objects are skipped."""
    out_dir = Path(out_label_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, int] = {}
    for xml in sorted(Path(xml_dir).glob("*.xml")):
        lines = convert_voc_xml(xml, mapping)
        if lines:
            (out_dir / f"{xml.stem}.txt").write_text("\n".join(lines) + "\n")
            written[xml.stem] = len(lines)
    LOGGER.info("VOC: wrote %d label files to %s", len(written), out_dir)
    return written


def category_map_table(path: Union[str, Path]) -> List[Tuple[str, str, str]]:
    """Rows (source, source label, target category) for exporting the mapping as a table."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return [(src, str(k), v) for src, m in raw.items() for k, v in (m or {}).items()]
