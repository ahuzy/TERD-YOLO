"""Build the 12-category prohibition sign benchmark, or generate the synthetic stand-in.

Synthetic (same layout, used by the demo and tests):
    python scripts/prepare_data.py synthetic --out data/synthetic

Real data (see data/README.md for obtaining the sources):
    python scripts/prepare_data.py build \
        --tt100k-root /path/to/tt100k --tt100k-ids data/lists/tt100k_ids.txt \
        --labelimg-images /path/to/relabeled/images --labelimg-xml /path/to/relabeled/xml \
        --sources data/lists/sources.csv --out data/prohibition12 [--group-by-video]

The build step converts annotations to YOLO format, keeps only the 12 categories, splits the
images 90/10 (image-level random split by default, or grouped by source video), copies them
into images/{train,test} and labels/{train,test}, and writes the image lists.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

from _common import ROOT

from terd_yolo.data.convert import convert_tt100k, convert_voc_dir, load_category_map
from terd_yolo.data.split import grouped_split, random_split, read_groups
from terd_yolo.data.synthetic import generate_synthetic_dataset
from terd_yolo.utils import setup_logging


def cmd_synthetic(a: argparse.Namespace) -> None:
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    if out.exists() and a.force:
        shutil.rmtree(out)
    counts = generate_synthetic_dataset(out, n_train=a.n_train, n_test=a.n_test, seed=a.seed, size_median=a.size_median)
    print(json.dumps(counts))


def cmd_build(a: argparse.Namespace) -> None:
    out = Path(a.out)
    staging = out / "_staging"
    (staging / "labels").mkdir(parents=True, exist_ok=True)
    cmap = load_category_map(a.category_map)
    images = {}
    if a.tt100k_root:
        ids = Path(a.tt100k_ids).read_text().split() if a.tt100k_ids else None
        tt = Path(a.tt100k_root)
        written = convert_tt100k(tt / "annotations.json" if (tt / "annotations.json").exists() else tt / "annotations_all.json",
                                 staging / "labels", cmap["tt100k"], image_ids=ids)
        for stem in written:
            hits = list(tt.glob(f"*/{stem}.jpg"))
            if hits:
                images[stem] = hits[0]
    if a.labelimg_xml:
        written = convert_voc_dir(a.labelimg_xml, staging / "labels", cmap["labelimg"])
        for stem in written:
            for suf in (".jpg", ".png", ".jpeg"):
                f = Path(a.labelimg_images) / f"{stem}{suf}"
                if f.exists():
                    images[stem] = f
                    break
    stems = sorted(images)
    if a.group_by_video:
        if not a.sources:
            raise SystemExit("--group-by-video needs --sources (image,source,group CSV)")
        groups = {Path(k).stem: v for k, v in read_groups(a.sources).items()}
        train, test = grouped_split(stems, groups, a.test_fraction, a.seed)
    else:
        train, test = random_split(stems, a.test_fraction, a.seed)
    for split, items in (("train", train), ("test", test)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for s in items:
            shutil.copy(images[s], out / "images" / split / images[s].name)
            shutil.copy(staging / "labels" / f"{s}.txt", out / "labels" / split / f"{s}.txt")
        (out / f"{split}_images.txt").write_text("\n".join(images[s].name for s in items) + "\n")
    shutil.rmtree(staging)
    summary = {"images": len(stems), "train": len(train), "test": len(test), "grouped": bool(a.group_by_video)}
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synthetic", help="generate the synthetic dataset")
    s.add_argument("--out", default="data/synthetic")
    s.add_argument("--n-train", type=int, default=96)
    s.add_argument("--n-test", type=int, default=32)
    s.add_argument("--size-median", type=float, default=30.0, help="median sign diameter in source pixels")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--force", action="store_true", help="delete an existing output folder first")
    b = sub.add_parser("build", help="convert and split the real sources")
    b.add_argument("--tt100k-root", default=None)
    b.add_argument("--tt100k-ids", default=None, help="text file of TT100K image ids to include")
    b.add_argument("--labelimg-images", default=None, help="CCTSDB2021 images and video frames")
    b.add_argument("--labelimg-xml", default=None, help="LabelImg VOC XML annotations of those images")
    b.add_argument("--category-map", default=str(ROOT / "configs/data/category_map.yaml"))
    b.add_argument("--sources", default=None, help="image,source,group CSV (group = video id for frames)")
    b.add_argument("--group-by-video", action="store_true", help="keep each source video in one split")
    b.add_argument("--test-fraction", type=float, default=0.1)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", default=str(ROOT / "data/prohibition12"))
    a = p.parse_args()
    setup_logging()
    {"synthetic": cmd_synthetic, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
