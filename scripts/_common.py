"""Shared argument handling for the entry scripts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SYNTHETIC_NOTE = "Synthetic demo data; numbers are illustrative only."


def add_config_args(p: argparse.ArgumentParser) -> None:
    """--config, --overlay, --data, --seed, --set."""
    p.add_argument("--config", default="configs/experiments/terd_yolo.yaml", help="experiment config")
    p.add_argument("--overlay", action="append", default=[], help="extra YAML merged on top (repeatable)")
    p.add_argument("--data", choices=["synthetic", "real"], default=None, help="dataset to use")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="dotted overrides, e.g. train.epochs=5")


def is_synthetic(cfg: dict) -> bool:
    return "synthetic" in str(cfg.get("data", ""))
