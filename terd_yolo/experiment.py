"""Experiment orchestration: resolve a config, train, evaluate, and measure cost for one (model, seed) run."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import torch
import yaml

from .baselines.registry import get_runner
from .data.dataset import list_images, load_data_config
from .utils.config import REPO_ROOT, deep_update, load_config, resolve_path

LOGGER = logging.getLogger(__name__)


def prepare_config(
    path: Union[str, Path], overlays: Iterable[Union[str, Path]] = (), overrides: Optional[Dict[str, Any]] = None,
    data: Optional[str] = None,
) -> Dict[str, Any]:
    """Load an experiment config, merge overlays and overrides, attach the hyperparameter file, resolve paths.

    ``data`` may be ``"synthetic"`` or ``"real"`` to pick ``data_synthetic`` / ``data_real`` from the config.
    """
    cfg = load_config(path, overlays)
    if overrides:
        cfg = deep_update(cfg, overrides)
    if data is not None:
        key = {"synthetic": "data_synthetic", "real": "data_real"}[data]
        cfg["data"] = cfg[key]
    cfg["data"] = str(resolve_path(cfg["data"]))
    hyp = load_config(cfg["hyp_file"]) if cfg.get("hyp_file") else {}
    hyp.pop("config_path", None)
    cfg["hyp"] = deep_update(hyp, cfg.get("hyp_overrides", {}) or {})
    if cfg.get("pretrained") and cfg.get("framework", "native") == "native":
        cfg["pretrained"] = str(resolve_path(cfg["pretrained"]))  # Ultralytics resolves its own weight names
    cfg["out_root"] = str(resolve_path(cfg.get("out_root", "outputs/runs")))
    return cfg


def run_dir(cfg: Dict[str, Any], seed: int) -> Path:
    """outputs/runs/<name>/seed<k>."""
    return Path(cfg["out_root"]) / cfg["name"] / f"seed{seed}"


def run_experiment(cfg: Dict[str, Any], seed: int = 0, skip_existing: bool = False, benchmark: bool = True) -> Dict[str, Any]:
    """Train (unless weights exist and ``skip_existing``), evaluate on the test split, and record cost."""
    cfg = dict(cfg, seed=seed)
    out = run_dir(cfg, seed)
    cfg["out_dir"] = str(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    if cfg.get("framework", "native") == "native" and cfg.get("pretrained") and not Path(cfg["pretrained"]).exists():
        raise FileNotFoundError(
            f"Pretrained weights not found: {cfg['pretrained']}. Run scripts/convert_yolov5_weights.py "
            "(see README, 'Pretrained weights') or set pretrained: null."
        )
    runner = get_runner(cfg)
    weights = out / "last.pt"
    if not (skip_existing and weights.exists()):
        runner.train(cfg)
    result = runner.evaluate(cfg, weights)
    if benchmark:
        result["cost"] = runner.cost(cfg, weights)
        with open(out / "eval" / "metrics.json", "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
    return result


def test_image_list(cfg: Dict[str, Any]) -> List[Path]:
    """Test images of the configured dataset."""
    return list_images(load_data_config(cfg["data"])["test"])


def exclusion_list(cfg: Dict[str, Any]) -> List[str]:
    """Image names listed in ``eval.exclude_file`` (near-duplicates removed before scoring)."""
    f = cfg.get("eval", {}).get("exclude_file")
    if not f:
        return []
    p = resolve_path(f)
    if not p.exists():
        LOGGER.warning("Exclusion file %s not found; evaluating on all test images", p)
        return []
    return [line.split(",")[0].strip() for line in p.read_text().splitlines() if line.strip() and not line.startswith("test_image")]
