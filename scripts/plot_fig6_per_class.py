"""Fig. 6: per-category AP@0.5 of YOLOv5n (gray) and TERD-YOLO (green), from the raw per-class evaluation output.

Reads <out>/tables/fig6_per_class_ap50.csv and writes <out>/figures/fig6.pdf and .png.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _common import ROOT

from terd_yolo.utils.style import DOUBLE_COLUMN_IN, PALETTE, apply_style, model_color, plt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    out = ROOT / a.out
    df = pd.read_csv(out / "tables" / "fig6_per_class_ap50.csv")
    apply_style()
    cats = list(dict.fromkeys(df["category"]))
    models = list(dict.fromkeys(df["model"]))
    x = np.arange(len(cats))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_IN, 2.9))
    for k, m in enumerate(models):
        sub = df[df["model"] == m].set_index("category").reindex(cats)
        vals = 100 * sub["AP50"].fillna(0).to_numpy()
        is_main = m == "TERD-YOLO"
        ax.bar(x - 0.4 + width * (k + 0.5), vals, width * 0.92, color=model_color(m), label=m,
               edgecolor=PALETTE["outline"] if is_main else "none", linewidth=1.0 if is_main else 0)
    ax.set_xticks(x, cats, rotation=35, ha="right")
    ax.set_ylabel("AP@0.5 (%)")
    ax.legend(ncol=len(models), loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / "figures" / f"fig6.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
