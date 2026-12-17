"""Detector architectures: YOLOv5-style blocks, CE attention, CNeB, and the config-driven model."""

from .attention import CA, SA, C3CA
from .ce import CenterEffect, ShuffleAttention
from .cneb import CNeB, ConvNeXtBlock
from .yolo import Detect, DetectionModel, available_models, build_model

__all__ = [
    "CA", "SA", "C3CA", "CenterEffect", "ShuffleAttention", "CNeB", "ConvNeXtBlock",
    "Detect", "DetectionModel", "available_models", "build_model",
]
