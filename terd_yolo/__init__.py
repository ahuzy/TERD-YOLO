"""TERD-YOLO: a lightweight YOLOv5n-based detector for small traffic prohibition signs."""

__version__ = "0.1.1"

from .models import build_model  # noqa: E402

__all__ = ["__version__", "build_model"]
