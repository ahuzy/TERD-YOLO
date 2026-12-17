"""Parameter count (Eq. (15)) and GFLOPs (Eq. (14)) for every bundled model with 12 classes, and
optionally FPS (Eq. (16)) of trained weights on the current device (e.g. a Raspberry Pi 4B CPU).

Examples:
    python scripts/benchmark.py                       # cost table for all bundled models
    python scripts/benchmark.py --weights outputs/runs/terd_yolo/seed0/last.pt \
        --images data/prohibition12/images/test --n-images 200 --threads 4 --warmup 10 --runs 1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from _common import ROOT

from terd_yolo.baselines.registry import DISPLAY_NAMES
from terd_yolo.data.dataset import list_images
from terd_yolo.evaluation.complexity import count_gflops, count_parameters, measure_fps
from terd_yolo.evaluation.evaluator import default_predictor
from terd_yolo.models import available_models, build_model
from terd_yolo.utils.weights import load_checkpoint


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--nc", type=int, default=12)
    p.add_argument("--weights", default=None)
    p.add_argument("--images", default=None, help="image folder for FPS")
    p.add_argument("--n-images", type=int, default=None)
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="outputs/benchmark.json")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    result = {"models": {}}
    for name in available_models():
        m = build_model(name, nc=a.nc)
        result["models"][DISPLAY_NAMES.get(name, name)] = {"params": count_parameters(m), "gflops": round(count_gflops(m, a.imgsz), 3)}
    if a.weights:
        model, _ = load_checkpoint(a.weights, a.device)
        imgs = list_images(Path(a.images))
        result["fps"] = measure_fps(default_predictor(model), imgs, imgsz=a.imgsz, warmup=a.warmup, runs=a.runs,
                                    device=a.device, max_images=a.n_images)
        result["fps"]["weights_mb"] = round(Path(a.weights).stat().st_size / 2**20, 2)
        result["fps"]["threads"] = torch.get_num_threads()
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"{'Model':<16}{'Params':>12}{'GFLOPs':>9}")
    for k, v in result["models"].items():
        print(f"{k:<16}{v['params']:>12,}{v['gflops']:>9.2f}")
    if "fps" in result:
        print(json.dumps(result["fps"], indent=2))


if __name__ == "__main__":
    main()
