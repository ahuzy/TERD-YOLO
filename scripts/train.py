"""Train one experiment config for one or more seeds.

Example:
    python scripts/train.py --config configs/experiments/terd_yolo.yaml --seed 0
"""

from __future__ import annotations

import argparse
import logging

from _common import SYNTHETIC_NOTE, add_config_args, is_synthetic

from terd_yolo.experiment import prepare_config, run_dir
from terd_yolo.train import train
from terd_yolo.utils.config import parse_overrides
from terd_yolo.utils import setup_logging


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--seed", type=int, nargs="*", default=None, help="seeds (default: the config's seeds)")
    a = p.parse_args()
    cfg = prepare_config(a.config, a.overlay, parse_overrides(a.set), data=a.data)
    for seed in a.seed if a.seed is not None else cfg.get("seeds", [0]):
        out = run_dir(cfg, seed)
        setup_logging(out / "train.log")
        if is_synthetic(cfg):
            logging.info(SYNTHETIC_NOTE)
        from terd_yolo.baselines.registry import get_runner

        get_runner(cfg).train(dict(cfg, seed=seed, out_dir=str(out)))


if __name__ == "__main__":
    main()
