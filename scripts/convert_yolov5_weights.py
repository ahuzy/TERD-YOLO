"""Convert official COCO-pretrained YOLOv5-family checkpoints into plain state dicts under weights/.

The resulting files are used for initialization: tensors whose names and shapes match are
transferred, and the remaining layers (new modules, the 12-category head) start from random
initialization.

Example:
    python scripts/convert_yolov5_weights.py --download yolov5n yolov5s yolov3-tiny
    python scripts/convert_yolov5_weights.py --input path/to/yolov5n.pt --name yolov5n
"""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
import urllib.request
from pathlib import Path

import torch

from _common import ROOT

from terd_yolo.utils import setup_logging
from terd_yolo.utils.weights import load_yolov5_state_dict

RELEASES = {
    "yolov5n": "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.pt",
    "yolov5s": "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt",
    "yolov3-tiny": "https://github.com/ultralytics/yolov3/releases/download/v9.6.0/yolov3-tiny.pt",
}


def convert(src: Path, name: str, out_dir: Path) -> Path:
    sd = load_yolov5_state_dict(src)
    out = out_dir / f"{name}_coco_state_dict.pt"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(sd, out)
    logging.info("Wrote %s (%d tensors)", out, len(sd))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--download", nargs="*", default=None, choices=sorted(RELEASES), help="download and convert")
    p.add_argument("--input", default=None, help="local official checkpoint (.pt)")
    p.add_argument("--name", default=None, help="output name for --input, e.g. yolov5n")
    p.add_argument("--out-dir", default=str(ROOT / "weights"))
    p.add_argument("--force", action="store_true", help="overwrite existing files")
    a = p.parse_args()
    setup_logging()
    out_dir = Path(a.out_dir)
    if a.input:
        convert(Path(a.input), a.name or Path(a.input).stem, out_dir)
    for name in a.download or []:
        target = out_dir / f"{name}_coco_state_dict.pt"
        if target.exists() and not a.force:
            logging.info("%s exists; skipping", target)
            continue
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / f"{name}.pt"
            logging.info("Downloading %s", RELEASES[name])
            with urllib.request.urlopen(RELEASES[name], timeout=120) as r, open(dst, "wb") as fh:
                shutil.copyfileobj(r, fh)
            convert(dst, name, out_dir)


if __name__ == "__main__":
    main()
