"""Shared figure style and color palette (one color, one meaning, across all figures).

* TERD-YOLO: sage green (emphasis: stronger green, dark outline)
* YOLOv5n baseline / compared items: neutral gray
* YOLOv8n: clear blue; YOLO11n: bright amber; other detectors: soft violet
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {
    "terd": "#45A57F",
    "terd_strong": "#22875F",
    "terd_fill": "#D9EEE5",
    "yolov8n": "#4D85C4",
    "yolo11n": "#E59A38",
    "other": "#9480BD",
    "danger": "#CC5A50",
    "baseline": "#8C8C8C",
    "outline": "#1E3D31",
}

MODEL_COLORS = {
    "TERD-YOLO": PALETTE["terd"],
    "YOLOv5n": PALETTE["baseline"],
    "YOLOv8n": PALETTE["yolov8n"],
    "YOLO11n": PALETTE["yolo11n"],
}

DOUBLE_COLUMN_IN = 6.9  # figure width for \linewidth figures
SINGLE_COLUMN_IN = 3.35


def model_color(name: str) -> str:
    """Color bound to a model name; unlisted models share the 'other' color."""
    return MODEL_COLORS.get(name, PALETTE["other"])


def apply_style() -> None:
    """Serif fonts (Times New Roman when installed), no top/right spines, no grid, 9 pt text."""
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.linewidth": 0.8,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })
