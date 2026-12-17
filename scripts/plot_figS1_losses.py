"""Supplemental Fig. S1: training losses (box, objectness, classification) of TERD-YOLO per epoch.

Reads <runs>/terd_yolo/seed0/results.csv and writes <out>/figures/figS1.pdf and .png.
"""

from __future__ import annotations

import argparse

import pandas as pd

from _common import ROOT

from terd_yolo.experiment import prepare_config, run_dir
from terd_yolo.utils.style import DOUBLE_COLUMN_IN, PALETTE, apply_style, plt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiments/terd_yolo.yaml")
    p.add_argument("--overlay", action="append", default=[])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    cfg = prepare_config(ROOT / a.config, a.overlay)
    df = pd.read_csv(run_dir(cfg, a.seed) / "results.csv")
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN_IN, 2.2))
    for ax, col, label in zip(axes, ["box_loss", "obj_loss", "cls_loss"], ["Box loss", "Objectness loss", "Classification loss"]):
        ax.plot(df["epoch"] + 1, df[col], color=PALETTE["terd_strong"], lw=1.4)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
    fig.tight_layout()
    out = ROOT / a.out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figS1.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
