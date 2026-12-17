"""Configuration, seeding, logging, EMA, anchors, checkpoint, and plotting-style helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

from .config import load_config, parse_overrides
from .seed import set_seed

__all__ = ["load_config", "parse_overrides", "set_seed", "setup_logging"]


def setup_logging(log_file: Optional[Union[str, Path]] = None, level: int = logging.INFO) -> None:
    """Log to stderr and, if given, to ``log_file``."""
    handlers = [logging.StreamHandler()]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(str(log_file), mode="a", encoding="utf-8"))
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", handlers=handlers, force=True)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
