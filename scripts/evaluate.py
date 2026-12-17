"""Evaluate trained weights on the test split: P, R, mAP@0.5, mAP@0.5:0.95, per-class AP, and COCO AP/AP_S/AP_M/AP_L
from one inference pass, written to <run>/eval/metrics.json and per_class.csv.

Example:
    python scripts/evaluate.py --config configs/experiments/terd_yolo.yaml --seed 0
    python scripts/evaluate.py --config configs/experiments/terd_yolo.yaml --weights path/to/last.pt
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from _common import SYNTHETIC_NOTE, add_config_args, is_synthetic

from terd_yolo.baselines.registry import get_runner
from terd_yolo.experiment import prepare_config, run_dir
from terd_yolo.utils.config import parse_overrides
from terd_yolo.utils import setup_logging


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weights", default=None, help="weights file (default: <run dir>/last.pt)")
    p.add_argument("--no-cost", action="store_true", help="skip Params/GFLOPs/FPS")
    a = p.parse_args()
    cfg = prepare_config(a.config, a.overlay, parse_overrides(a.set), data=a.data)
    out = run_dir(cfg, a.seed)
    cfg = dict(cfg, seed=a.seed, out_dir=str(out))
    setup_logging(out / "eval" / "eval.log")
    if is_synthetic(cfg):
        logging.info(SYNTHETIC_NOTE)
    weights = Path(a.weights) if a.weights else out / "last.pt"
    runner = get_runner(cfg)
    result = runner.evaluate(cfg, weights)
    if not a.no_cost:
        result["cost"] = runner.cost(cfg, weights)
        with open(out / "eval" / "metrics.json", "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
    s = result["summary"]
    print(json.dumps({"precision": s["precision"], "recall": s["recall"], "mAP50": s["mAP50"], "mAP50_95": s["mAP50_95"],
                      "AP_small": result["coco"]["small"]["AP"], "AP_medium": result["coco"]["medium"]["AP"],
                      "AP_large": result["coco"]["large"]["AP"]}, indent=2))


if __name__ == "__main__":
    main()
