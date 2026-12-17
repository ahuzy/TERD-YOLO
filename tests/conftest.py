"""Shared fixtures: a tiny synthetic dataset and a minimal experiment config."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from terd_yolo.data.categories import CATEGORIES
from terd_yolo.data.synthetic import generate_synthetic_dataset


@pytest.fixture(scope="session")
def tiny_data(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("synthetic")
    generate_synthetic_dataset(root, n_train=8, n_test=6, seed=1, n_near_duplicates=1)
    return root


@pytest.fixture(scope="session")
def tiny_data_yaml(tiny_data) -> Path:
    return tiny_data / "data.yaml"


@pytest.fixture()
def tiny_cfg(tiny_data_yaml, tmp_path):
    from terd_yolo.experiment import prepare_config

    cfg = prepare_config(
        "configs/experiments/terd_yolo.yaml",
        overrides={
            "pretrained": None,
            "train": {"epochs": 1, "batch": 4, "imgsz": 64, "workers": 0, "cache": True, "min_warmup_iters": 1, "nominal_batch": 4},
            "eval": {"exclude_file": None, "batch": 4},
            "benchmark": {"warmup": 1, "runs": 1, "max_images": 2},
            "out_root": str(tmp_path / "runs"),
        },
    )
    cfg["data"] = str(tiny_data_yaml)
    return cfg


@pytest.fixture(scope="session")
def names():
    return list(CATEGORIES)
