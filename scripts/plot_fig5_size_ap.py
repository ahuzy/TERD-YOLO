"""Fig. 5: AP@0.5:0.95 for small, medium, and large objects (COCO area ranges at the input resolution).

All bars come from the same evaluation output as the overall AP (one inference pass per model,
seed-0 weights). Reads <out>/tables/fig5_size_ap.csv and writes <out>/figures/fig5.pdf and .png.
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd

from _common import ROOT

from terd_yolo.utils.style import DOUBLE_COLUMN_IN, PALETTE, apply_style, model_color, plt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    out = ROOT / a.out
    df = pd.read_csv(out / "tables" / "fig5_size_ap.csv")
    apply_style()
    sizes = [("AP_S", "Small"), ("AP_M", "Medium"), ("AP_L", "Large")]
    n = len(df)
    width = 0.8 / max(n, 1)
    x = np.arange(len(sizes))
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_IN, 2.8))
    for k, (_, r) in enumerate(df.iterrows()):
        is_main = r["model"] == "TERD-YOLO"
        vals = [100 * r[c] if not (isinstance(r[c], float) and math.isnan(r[c])) else 0.0 for c, _ in sizes]
        pos = x - 0.4 + width * (k + 0.5)
        bars = ax.bar(pos, vals, width * 0.92, color=model_color(r["model"]), label=r["model"],
                      edgecolor=PALETTE["outline"] if is_main else "none", linewidth=1.2 if is_main else 0)
        for b, (c, _), v in zip(bars, sizes, vals):
            missing = isinstance(r[c], float) and math.isnan(r[c])
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, "n/a" if missing else f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    counts = df.iloc[0] if n else None
    labels = [f"{name}\n(n = {int(counts['n_' + name.lower()])})" if counts is not None else name for _, name in sizes]
    ax.set_xticks(x, labels)
    ax.set_ylabel("AP@0.5:0.95 (%)")
    ax.legend(ncol=max(n, 1), loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.set_ylim(0, max(5.0, ax.get_ylim()[1] * 1.12))
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / "figures" / f"fig5.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
