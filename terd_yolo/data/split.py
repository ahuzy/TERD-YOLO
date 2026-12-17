"""Train/test splitting: random image-level split (default) or grouped split that keeps each video together."""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union


def random_split(images: List[str], test_fraction: float = 0.1, seed: int = 0) -> Tuple[List[str], List[str]]:
    """Image-level random split; returns (train, test)."""
    rng = random.Random(seed)
    items = sorted(images)
    rng.shuffle(items)
    n_test = int(round(len(items) * test_fraction))
    return sorted(items[n_test:]), sorted(items[:n_test])


def grouped_split(
    images: List[str], groups: Dict[str, str], test_fraction: float = 0.1, seed: int = 0
) -> Tuple[List[str], List[str]]:
    """Split by group id (e.g. source video) so that no group appears in both sets.

    Images without a group entry are treated as singleton groups. Groups are shuffled and
    assigned to the test set until it holds about ``test_fraction`` of the images.
    """
    by_group: Dict[str, List[str]] = defaultdict(list)
    for img in images:
        by_group[groups.get(img, f"__single__{img}")].append(img)
    keys = sorted(by_group)
    random.Random(seed).shuffle(keys)
    target = test_fraction * len(images)
    test: List[str] = []
    for k in keys:
        if len(test) >= target:
            break
        test.extend(by_group[k])
    test_set = set(test)
    return sorted(i for i in images if i not in test_set), sorted(test)


def read_groups(sources_csv: Union[str, Path], key: str = "image", group_col: str = "group") -> Dict[str, str]:
    """Read an ``image,source,group`` CSV into ``{image: group}``; empty groups are skipped."""
    out: Dict[str, str] = {}
    with open(sources_csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            g: Optional[str] = row.get(group_col)
            if g:
                out[row[key]] = g
    return out
