"""Fig. 4: mAP@0.5 versus GFLOPs; marker area proportional to parameters; dashed accuracy-cost frontier.

Reads <out>/tables/fig4_tradeoff.csv (written by make_tables.py) and writes <out>/figures/fig4.pdf and .png.
"""

from __future__ import annotations

import argparse

import pandas as pd

from _common import ROOT

from terd_yolo.utils.style import DOUBLE_COLUMN_IN, PALETTE, apply_style, model_color, plt


def pareto_front(df: pd.DataFrame) -> pd.DataFrame:
    """Models for which no other model has a higher mAP@0.5 at a lower GFLOPs."""
    keep = []
    for i, r in df.iterrows():
        dominated = ((df["gflops"] < r["gflops"]) & (df["mAP50"] > r["mAP50"])).any()
        if not dominated:
            keep.append(i)
    return df.loc[keep].sort_values("gflops")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    out = ROOT / a.out
    df = pd.read_csv(out / "tables" / "fig4_tradeoff.csv")
    apply_style()
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_IN, 3.0))
    front = pareto_front(df)
    ax.plot(front["gflops"], 100 * front["mAP50"], ls="--", lw=1.0, color=PALETTE["baseline"], zorder=1)
    pmax = df["params"].max()
    for _, r in df.iterrows():
        is_main = r["model"] == "TERD-YOLO"
        size = 40 + 560 * r["params"] / pmax  # marker area in pt^2
        ax.scatter(r["gflops"], 100 * r["mAP50"], s=size, color=model_color(r["model"]),
                   alpha=0.85, edgecolor=PALETTE["outline"] if is_main else "white", linewidth=1.6 if is_main else 0.6, zorder=3)
        ax.annotate(r["model"], (r["gflops"], 100 * r["mAP50"]), xytext=(size**0.5 / 2 + 4, 0), textcoords="offset points",
                    va="center", fontsize=8, fontweight="bold" if is_main else "normal", zorder=2,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel("GFLOPs")
    ax.set_ylabel("mAP@0.5 (%)")
    ax.margins(x=0.12, y=0.18)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / "figures" / f"fig4.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
