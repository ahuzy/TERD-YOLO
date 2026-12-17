"""Tools for weights trained with YOLOv5 v7.0, the ETSR-YOLO code, or Ultralytics.

coco     Run pycocotools COCOeval on a predictions JSON written by YOLOv5 ``val.py --save-json`` or
         Ultralytics ``val save_json=True``. Ground truth is built from the YOLO label files of the
         listed test images. AP, AP_S, AP_M, and AP_L all come from this one evaluation. By default
         box areas are measured at the network input (long side scaled to --imgsz), so the COCO
         small/medium/large ranges refer to the 640x640 input; ``--area-at original`` keeps
         original-image pixels. IoU, and therefore AP over all sizes, does not depend on this choice.

summary  Print the model summary line ("... layers, ... parameters, ... GFLOPs") of a trained
         checkpoint, unfused (as printed when training starts) and fused (as printed by val.py),
         using the code base that trained it.

Examples:
    # in the YOLOv5 v7.0 folder (Ultralytics: yolo val model=last.pt data=data_dedup.yaml split=test save_json=True)
    python val.py --weights last.pt --data data_dedup.yaml --task test --img 640 --conf-thres 0.001 --iou-thres 0.6 --save-json
    python scripts/external_eval.py coco --images data/prohibition12/test_dedup.txt \
        --pred runs/val/exp/last_predictions.json --out coco_eval/terd_seed0

    python scripts/external_eval.py summary --repo /path/to/yolov5 --weights /path/to/last.pt
    python scripts/external_eval.py summary --ultralytics --weights /path/to/yolo11n/last.pt
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2

from _common import ROOT  # noqa: F401  (puts the package on sys.path)

from terd_yolo.data.dataset import img_to_label_path, list_images, read_labels

SUMMARY_KEYS = ["AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L", "AR1", "AR10", "AR100", "AR_S", "AR_M", "AR_L"]


def image_key(path: Path) -> str:
    """Image id as written by YOLOv5 / Ultralytics (numeric stems become ints there); compared as strings here."""
    return str(int(path.stem)) if path.stem.isnumeric() else path.stem


def build_coco_gt(images: List[Path], imgsz: int, area_at: str) -> Tuple[Dict, Dict[str, float]]:
    """COCO ground truth from YOLO labels; returns the GT dict and the per-image box scale factor."""
    gt = {"images": [], "annotations": [], "categories": []}
    scale: Dict[str, float] = {}
    nc = 0
    for img in images:
        im = cv2.imread(str(img))
        if im is None:
            raise FileNotFoundError(f"Cannot read {img}")
        h, w = im.shape[:2]
        key = image_key(img)
        r = imgsz / max(h, w) if area_at == "input" else 1.0
        scale[key] = r
        gt["images"].append({"id": key, "file_name": img.name, "height": h, "width": w})
        for c, xc, yc, bw, bh in read_labels(img_to_label_path(img)):
            x, y, ww, hh = (xc - bw / 2) * w * r, (yc - bh / 2) * h * r, bw * w * r, bh * h * r
            gt["annotations"].append({"id": len(gt["annotations"]) + 1, "image_id": key, "category_id": int(c),
                                      "bbox": [float(x), float(y), float(ww), float(hh)], "area": float(ww * hh), "iscrowd": 0})
            nc = max(nc, int(c) + 1)
    gt["categories"] = [{"id": i, "name": str(i)} for i in range(nc)]
    return gt, scale


def load_predictions(pred_json: Path, scale: Dict[str, float], nc: int, base: str) -> List[Dict]:
    """Predictions mapped to string image ids, 0-based categories, and the GT box scale."""
    preds = json.loads(Path(pred_json).read_text())
    cats = {int(p["category_id"]) for p in preds}
    if base == "auto":
        base = "0" if (0 in cats or not cats) else ("1" if max(cats) == nc else "0")
    off = int(base)
    out = []
    for p in preds:
        key = str(p["image_id"])
        if key not in scale:
            continue  # image not in the evaluated list (e.g. removed near-duplicate)
        r = scale[key]
        x, y, w, h = p["bbox"]
        out.append({"image_id": key, "category_id": int(p["category_id"]) - off, "bbox": [x * r, y * r, w * r, h * r],
                    "score": float(p["score"])})
    return out, base


def cmd_coco(a: argparse.Namespace) -> None:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images = list_images(Path(a.images))
    gt, scale = build_coco_gt(images, a.imgsz, a.area_at)
    nc = a.nc or len(gt["categories"])
    gt["categories"] = [{"id": i, "name": str(i)} for i in range(nc)]
    preds, base = load_predictions(Path(a.pred), scale, nc, a.pred_category_base)
    coco_gt = COCO()
    coco_gt.dataset = gt
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(preds) if preds else COCO()
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    text = buf.getvalue()
    header = (f"# COCOeval (pycocotools) | images: {len(images)} | GT instances: {len(gt['annotations'])} | "
              f"predictions: {len(preds)} | areas at: {a.area_at} ({a.imgsz} px long side) | "
              f"prediction category base: {base}\n# predictions file: {a.pred}\n")
    print(header + text, end="")
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "cocoeval_summary.txt").write_text(header + text)
        (out / "cocoeval_stats.json").write_text(json.dumps(dict(zip(SUMMARY_KEYS, map(float, ev.stats))), indent=2))


def cmd_summary(a: argparse.Namespace) -> None:
    import torch

    if a.ultralytics:
        from ultralytics import YOLO

        m = YOLO(a.weights)
        print("# unfused:")
        m.info(detailed=False, verbose=True)
        print("# fused:")
        m.fuse()
        m.info(detailed=False, verbose=True)
        return
    sys.path.insert(0, str(Path(a.repo).resolve()))
    try:
        ckpt = torch.load(a.weights, map_location="cpu", weights_only=False)
    except TypeError:  # torch < 1.13
        ckpt = torch.load(a.weights, map_location="cpu")
    model = (ckpt.get("ema") or ckpt["model"]).float().eval()
    from utils.torch_utils import model_info  # from the code base that trained the weights

    def info(m):
        try:
            model_info(m, False, imgsz=a.imgsz)  # YOLOv5 v7.0
        except TypeError:
            model_info(m, False, img_size=a.imgsz)  # older YOLOv5 forks (e.g. the ETSR-YOLO code)
        print(f"# parameter count: {sum(p.numel() for p in m.parameters()):,}")

    print("# unfused (as printed when training starts):")
    info(model)
    print("# fused (as printed by val.py):")
    info(copy.deepcopy(model).fuse())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("coco", help="COCOeval on a predictions JSON")
    c.add_argument("--images", required=True, help="evaluated test images (folder or .txt list, e.g. test_dedup.txt)")
    c.add_argument("--pred", required=True, help="predictions JSON from val.py --save-json / Ultralytics save_json")
    c.add_argument("--imgsz", type=int, default=640)
    c.add_argument("--area-at", choices=["input", "original"], default="input")
    c.add_argument("--nc", type=int, default=12)
    c.add_argument("--pred-category-base", choices=["auto", "0", "1"], default="auto",
                   help="YOLOv5 val.py writes 0-based ids; Ultralytics 8.x writes 1-based ids for custom data")
    c.add_argument("--out", default=None)
    s = sub.add_parser("summary", help="model summary line of a trained checkpoint")
    s.add_argument("--weights", required=True)
    s.add_argument("--repo", default=".", help="YOLOv5 / ETSR-YOLO folder whose code trained the weights")
    s.add_argument("--ultralytics", action="store_true", help="weights trained with Ultralytics")
    s.add_argument("--imgsz", type=int, default=640)
    a = p.parse_args()
    {"coco": cmd_coco, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
