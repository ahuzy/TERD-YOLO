"""Screen the test split for near-duplicates with a 64-bit pHash (Hamming distance <= --max-distance, default 6).

Reports, on the actual file lists:
  1. test images that are near-duplicates of any training image (removed before evaluation);
  2. near-duplicate groups inside the test split (connected components of near-duplicate pairs);
  3. the size of the deduplicated test split (images and instances).

Writes, next to the dataset: near_duplicates.csv (removed test images, nearest training image, distance),
near_duplicates_within_test.csv (pairs, with group id), near_duplicates_summary.json, test_dedup.txt (remaining
test images, one path per line), and data_dedup.yaml (the same dataset with test/val pointing to test_dedup.txt,
usable by this package, YOLOv5 val.py, and Ultralytics val).

Examples:
    python scripts/dedup_test.py --data configs/data/prohibition12.yaml
    python scripts/dedup_test.py --train-list lists/train.txt --test-list lists/test.txt --out dedup/ --backend imagehash
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import yaml

from _common import ROOT

from terd_yolo.data.dataset import img_to_label_path, list_images, load_data_config, read_labels
from terd_yolo.data.phash import duplicate_groups, find_near_duplicates, hash_files, within_set_duplicates
from terd_yolo.utils import setup_logging


def n_instances(paths) -> int:
    return int(sum(len(read_labels(img_to_label_path(Path(p)))) for p in paths))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="configs/data/prohibition12.yaml", help="dataset YAML (train/test folders or .txt lists)")
    p.add_argument("--train-list", default=None, help="override: training images (folder or .txt list)")
    p.add_argument("--test-list", default=None, help="override: test images (folder or .txt list)")
    p.add_argument("--out", default=None, help="output folder (default: dataset root)")
    p.add_argument("--max-distance", type=int, default=6)
    p.add_argument("--backend", choices=["builtin", "imagehash"], default="builtin", help="pHash implementation")
    a = p.parse_args()
    setup_logging()
    d = load_data_config(ROOT / a.data if not Path(a.data).is_absolute() else a.data)
    train_imgs = list_images(Path(a.train_list) if a.train_list else d["train"])
    test_imgs = list_images(Path(a.test_list) if a.test_list else d["test"])
    out_dir = Path(a.out) if a.out else d["root"]
    out_dir.mkdir(parents=True, exist_ok=True)

    th, sh = hash_files(train_imgs, a.backend), hash_files(test_imgs, a.backend)
    dups = find_near_duplicates(sh, th, a.max_distance)
    removed = {t for t, _, _ in dups}
    (out_dir / "near_duplicates.csv").write_text(
        "\n".join(["test_image,nearest_train_image,hamming_distance"] + [f"{Path(t).name},{Path(n).name},{dist}" for t, n, dist in dups]) + "\n")

    within = within_set_duplicates(sh, a.max_distance)
    groups = duplicate_groups(within)
    gid = {img: k for k, g in enumerate(groups) for img in g}
    (out_dir / "near_duplicates_within_test.csv").write_text(
        "\n".join(["group,test_image_a,test_image_b,hamming_distance"]
                  + [f"{gid[x]},{Path(x).name},{Path(y).name},{dist}" for x, y, dist in within]) + "\n")

    remaining = [str(t) for t in test_imgs if str(t) not in removed]
    (out_dir / "test_dedup.txt").write_text("\n".join(str(Path(t).resolve()) for t in remaining) + "\n")
    in_groups = sorted({img for g in groups for img in g})
    summary = {
        "backend": a.backend,
        "max_distance": a.max_distance,
        "train_images": len(train_imgs),
        "test_images": len(test_imgs),
        "test_instances": n_instances(test_imgs),
        "1_test_images_near_duplicate_of_train": len(dups),
        "1_instances_in_those_images": n_instances(removed),
        "2_within_test_groups": len(groups),
        "2_within_test_images_in_groups": len(in_groups),
        "2_within_test_pairs": len(within),
        "2_within_test_images_in_groups_after_removal": len([i for i in in_groups if i not in removed]),
        "dedup_test_images": len(remaining),
        "dedup_test_instances": n_instances(remaining),
    }
    (out_dir / "near_duplicates_summary.json").write_text(json.dumps(summary, indent=2))
    data_dedup = {"path": str(d["root"]), "train": str(Path(a.train_list).resolve()) if a.train_list else str(d["train"]),
                  "val": str((out_dir / "test_dedup.txt").resolve()), "test": str((out_dir / "test_dedup.txt").resolve()),
                  "nc": len(d["names"]), "names": list(d["names"])}
    with open(out_dir / "data_dedup.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(data_dedup, fh, sort_keys=False)
    logging.info("Near-duplicate screening: %s", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
