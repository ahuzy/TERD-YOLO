"""YOLOv8n and YOLO11n baselines trained with the Ultralytics package (optional dependency).

Training uses Ultralytics' own trainer with the shared epochs, batch size, input size, and seed.
Evaluation and cost measurement reuse this package's evaluator: the anchor-free head output
(bs, 4 + nc, N) is converted to (bs, N, 5 + nc) with objectness 1, so post-processing and
metrics are identical to those of the native detectors.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any, Dict

import torch
import yaml

from ..data.dataset import list_images, load_data_config
from ..evaluation.complexity import count_gflops, count_parameters, measure_fps
from ..evaluation.evaluator import evaluate

LOGGER = logging.getLogger(__name__)


def _require_ultralytics():
    try:
        import ultralytics  # noqa: F401
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - exercised only without the optional dependency
        raise ImportError(
            "YOLOv8n / YOLO11n baselines need the optional dependency: pip install -e '.[ultralytics]'"
        ) from exc
    return YOLO


def ultralytics_available() -> bool:
    """True when the Ultralytics package can be imported."""
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return False
    return True


def fetch_pretrained(name: str) -> str:
    """Path of COCO weights such as ``yolov8n.pt``; bare names are downloaded into ``weights/``."""
    from ..utils.config import REPO_ROOT

    p = Path(name)
    if p.exists():
        return str(p)
    target = REPO_ROOT / "weights" / p.name
    if not target.exists():
        from ultralytics.utils.downloads import attempt_download_asset

        target.parent.mkdir(parents=True, exist_ok=True)
        attempt_download_asset(str(target))
    return str(target)


class AnchorFreeAdapter(torch.nn.Module):
    """Wrap an Ultralytics detection network so that it returns (bs, N, 5 + nc) decoded predictions."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        y = out[0] if isinstance(out, (tuple, list)) else out  # (bs, 4 + nc, N): xywh pixels + class probabilities
        y = y.transpose(1, 2)
        obj = torch.ones_like(y[..., :1])
        return torch.cat((y[..., :4], obj, y[..., 4:]), -1)


def build_ultralytics_net(model_yaml: str, nc: int) -> torch.nn.Module:
    """Untrained Ultralytics DetectionModel with ``nc`` classes (e.g. ``yolov8n.yaml``, ``yolo11n.yaml``)."""
    _require_ultralytics()
    from ultralytics.nn.tasks import DetectionModel

    return DetectionModel(model_yaml, nc=nc, verbose=False)


def write_ultralytics_data_yaml(data_cfg_path: str, out_path: Path) -> Path:
    """Ultralytics data file pointing at the same train/test folders (test is also given as 'val')."""
    d = load_data_config(data_cfg_path)
    payload = {"path": str(d["root"]), "train": str(d["train"]), "val": str(d["test"]), "test": str(d["test"]), "names": {i: n for i, n in enumerate(d["names"])}}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)
    return out_path


class UltralyticsRunner:
    """Runner with the same train / evaluate / cost interface as ``NativeRunner``."""

    def train(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        YOLO = _require_ultralytics()
        out = Path(cfg["out_dir"])
        data_yaml = write_ultralytics_data_yaml(cfg["data"], out / "ultralytics_data.yaml")
        t = cfg["train"]
        model = YOLO(cfg["model"])
        if cfg.get("pretrained"):
            model = model.load(fetch_pretrained(cfg["pretrained"]))
        extra = dict(cfg.get("ultralytics_args", {}) or {})
        model.train(
            data=str(data_yaml), epochs=int(t["epochs"]), imgsz=int(t["imgsz"]), batch=int(t["batch"]),
            workers=int(t.get("workers", 4)), seed=int(cfg.get("seed", 0)), device=t.get("device", "cpu"),
            project=str(out), name="ultralytics", exist_ok=True, plots=False, verbose=False, **extra,
        )
        last = out / "ultralytics" / "weights" / "last.pt"
        shutil.copy(last, out / "last.pt")
        return {"weights": str(out / "last.pt")}

    def load(self, weights: Path, device: str) -> AnchorFreeAdapter:
        YOLO = _require_ultralytics()
        net = YOLO(str(weights)).model.float().to(device).eval()
        return AnchorFreeAdapter(net).eval()

    def evaluate(self, cfg: Dict[str, Any], weights: Path) -> Dict[str, Any]:
        from ..experiment import exclusion_list

        e = cfg.get("eval", {})
        device = cfg["train"].get("device", "cpu")
        model = self.load(weights, device)
        data = load_data_config(cfg["data"])
        return evaluate(
            model, data["test"], imgsz=int(cfg["train"]["imgsz"]), batch_size=int(e.get("batch", 16)),
            conf_thres=e.get("conf_thres", 0.001), iou_thres=e.get("iou_thres", 0.6), names=data["names"],
            device=device, workers=int(e.get("workers", 0)), out_dir=Path(cfg["out_dir"]) / "eval",
            exclude=exclusion_list(cfg), tag=f"{cfg['name']}/seed{cfg.get('seed', 0)}",
        )

    def cost(self, cfg: Dict[str, Any], weights: Path) -> Dict[str, Any]:
        b = cfg.get("benchmark", {})
        device = cfg["train"].get("device", "cpu")
        model = self.load(weights, device)
        out = {"params": count_parameters(model.net), "gflops": count_gflops(model.net, int(b.get("gflops_imgsz", 640)))}
        if b.get("fps", True):
            imgs = list_images(load_data_config(cfg["data"])["test"])
            out.update(measure_fps(model, imgs, imgsz=int(cfg["train"]["imgsz"]), warmup=int(b.get("warmup", 100)),
                                   runs=int(b.get("runs", 3)), device=device, max_images=b.get("max_images")))
            out["device"] = device
        return out
