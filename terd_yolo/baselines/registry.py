"""Uniform runner interface (train / evaluate / cost) for every detector in the comparison.

* ``NativeRunner`` covers all detectors defined by a bundled model YAML: TERD-YOLO and its
  ablations, YOLOv5n/s, YOLOv3-tiny, YOLOv5n+SA, YOLOv5n+CA, and the ETSR-YOLO-style model.
* ``UltralyticsRunner`` (in ``ultralytics_models``) trains YOLOv8n and YOLO11n with the
  Ultralytics package and evaluates them with the same evaluator and post-processing.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from ..data.dataset import list_images, load_data_config
from ..evaluation.complexity import count_gflops, count_parameters, measure_fps
from ..evaluation.evaluator import default_predictor, evaluate
from ..utils.weights import load_checkpoint

LOGGER = logging.getLogger(__name__)

# Display names used in tables and figures.
DISPLAY_NAMES = {
    "yolov5n": "YOLOv5n",
    "yolov5s": "YOLOv5s",
    "yolov3-tiny": "YOLOv3-tiny",
    "yolov5n-cneb": "YOLOv5n + CNeB",
    "yolov5n-ce": "YOLOv5n + CE",
    "yolov5n-sa": "YOLOv5n + SA",
    "yolov5n-ca": "YOLOv5n + CA",
    "terd-yolo": "TERD-YOLO",
    "etsr-yolo": "ETSR-YOLO",
    "yolov8n": "YOLOv8n",
    "yolo11n": "YOLO11n",
}


class NativeRunner:
    """Runner for detectors built from this package's model configs."""

    def train(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        from ..train import train

        return train(cfg)

    def load(self, weights: Path, device: str):
        model, _ = load_checkpoint(weights, device)
        return model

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
        out = {"params": count_parameters(model), "gflops": count_gflops(model, int(b.get("gflops_imgsz", 640)))}
        if b.get("fps", True):
            imgs = list_images(load_data_config(cfg["data"])["test"])
            out.update(measure_fps(default_predictor(model), imgs, imgsz=int(cfg["train"]["imgsz"]),
                                   warmup=int(b.get("warmup", 100)), runs=int(b.get("runs", 3)), device=device,
                                   max_images=b.get("max_images")))
            out["device"] = device
        return out


def get_runner(cfg: Dict[str, Any]):
    """Pick the runner from ``cfg['framework']`` (``native`` by default, or ``ultralytics``)."""
    framework = cfg.get("framework", "native")
    if framework == "native":
        return NativeRunner()
    if framework == "ultralytics":
        from .ultralytics_models import UltralyticsRunner

        return UltralyticsRunner()
    raise ValueError(f"Unknown framework: {framework}")
