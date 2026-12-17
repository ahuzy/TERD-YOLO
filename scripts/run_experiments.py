"""Train and evaluate every experiment of a group (ablation, attention, compare, or all), for each configured seed.

Example:
    python scripts/run_experiments.py --group all
    python scripts/run_experiments.py --group ablation --overlay configs/demo.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from _common import ROOT, SYNTHETIC_NOTE, is_synthetic

from terd_yolo.baselines.ultralytics_models import ultralytics_available
from terd_yolo.experiment import prepare_config, run_dir, run_experiment
from terd_yolo.utils.config import parse_overrides
from terd_yolo.utils import setup_logging


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", default="all", help="ablation | attention | compare | all | comma-separated list")
    p.add_argument("--groups-file", default="configs/groups.yaml")
    p.add_argument("--only", nargs="*", default=None, help="restrict to these experiment names")
    p.add_argument("--overlay", action="append", default=[])
    p.add_argument("--data", choices=["synthetic", "real"], default=None)
    p.add_argument("--seeds", type=int, nargs="*", default=None, help="override the seeds of every experiment")
    p.add_argument("--max-seeds", type=int, default=None, help="use at most this many seeds per experiment")
    p.add_argument("--skip-existing", action="store_true", help="reuse weights that already exist")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()

    with open(ROOT / a.groups_file, encoding="utf-8") as fh:
        groups = yaml.safe_load(fh)
    names = list(groups) if a.group == "all" else a.group.split(",")
    configs = []
    for g in names:
        for c in groups[g]:
            if c not in configs:
                configs.append(c)
    for c in configs:
        cfg = prepare_config(ROOT / c, a.overlay, parse_overrides(a.set), data=a.data)
        if a.only and cfg["name"] not in a.only:
            continue
        if cfg.get("framework") == "ultralytics" and not ultralytics_available():
            logging.warning("Skipping %s: install the optional dependency with pip install -e '.[ultralytics]'", cfg["name"])
            continue
        seeds = a.seeds if a.seeds is not None else cfg.get("seeds", [0])
        if a.max_seeds:
            seeds = seeds[: a.max_seeds]
        for seed in seeds:
            setup_logging(run_dir(cfg, seed) / "run.log")
            if is_synthetic(cfg):
                logging.info(SYNTHETIC_NOTE)
            run_experiment(cfg, seed, skip_existing=a.skip_existing)


if __name__ == "__main__":
    main()
