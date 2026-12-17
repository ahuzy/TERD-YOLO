"""Data layer: synthetic generator, dataset, augmentation, conversion, splitting, and pHash screening."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import pytest
import yaml

from terd_yolo.data import augment as aug
from terd_yolo.data.categories import CATEGORIES, NUM_CLASSES
from terd_yolo.data.convert import (category_map_table, convert_tt100k, convert_voc_dir, load_category_map,
                                    match_label, xyxy_to_yolo)
from terd_yolo.data.dataset import DataNotFoundError, YoloDataset, create_dataloader, list_images, load_data_config
from terd_yolo.data.phash import duplicate_groups, find_near_duplicates, hamming, hash_files, phash, within_set_duplicates
from terd_yolo.data.split import grouped_split, random_split, read_groups
from terd_yolo.data.synthetic import draw_sign


def test_synthetic_layout(tiny_data):
    d = load_data_config(tiny_data / "data.yaml")
    assert d["nc"] == NUM_CLASSES == 12
    train, test = list_images(d["train"]), list_images(d["test"])
    assert len(train) == 8 and len(test) == 7  # 6 + 1 near-duplicate copy
    for img in train + test:
        lab = img.parent.parent.parent / "labels" / img.parent.name / f"{img.stem}.txt"
        rows = np.loadtxt(lab, ndmin=2)
        assert rows.shape[1] == 5
        assert ((rows[:, 1:] >= 0) & (rows[:, 1:] <= 1)).all()
        assert set(rows[:, 0].astype(int)) <= set(range(12))
    assert (tiny_data / "sources.csv").exists()


def test_draw_every_category():
    for c in range(NUM_CLASSES):
        img = np.full((64, 64, 3), 128, np.uint8)
        draw_sign(img, c, 32, 32, 20)
        assert (img != 128).any()


@pytest.mark.parametrize("augment", [False, True])
def test_dataset_items(tiny_data, augment):
    hyp = {"mosaic": 1.0 if augment else 0.0, "fliplr": 0.5, "flipud": 0.5, "degrees": 5.0, "shear": 2.0}
    ds = YoloDataset(tiny_data / "images" / "train", imgsz=96, augment=augment, hyp=hyp, cache=True)
    for i in range(len(ds)):
        img, t, path = ds[i]
        assert img.shape == (3, 96, 96) and img.dtype == torch.uint8
        assert t.shape[1] == 6
        if len(t):
            assert (t[:, 2:] >= 0).all() and (t[:, 2:] <= 1.0001).all()
    loader, _ = create_dataloader(tiny_data / "images" / "train", 96, 4, augment, hyp, workers=0)
    imgs, targets, paths = next(iter(loader))
    assert imgs.shape == (4, 3, 96, 96) and len(paths) == 4
    assert targets[:, 0].max() < 4


def test_missing_data_message(tmp_path):
    with pytest.raises(DataNotFoundError, match="data/README.md"):
        list_images(tmp_path / "nope" / "images" / "train")


def test_letterbox_and_flips():
    img = np.zeros((50, 100, 3), np.uint8)
    out, r, (pw, ph) = aug.letterbox(img, 64)
    assert out.shape == (64, 64, 3) and r == pytest.approx(0.64) and ph > 0
    labels = np.array([[1, 10, 5, 30, 25]], np.float32)
    _, lr = aug.flip_lr(img.copy(), labels.copy())
    assert lr[0, 1] == 70 and lr[0, 3] == 90
    _, ud = aug.flip_ud(img.copy(), labels.copy())
    assert ud[0, 2] == 25 and ud[0, 4] == 45
    hsv = np.full((8, 8, 3), 100, np.uint8)
    aug.augment_hsv(hsv, 0.5, 0.5, 0.5)
    aug.augment_hsv(hsv, 0, 0, 0)


def test_random_perspective_keeps_boxes_inside():
    img = np.zeros((64, 64, 3), np.uint8)
    labels = np.array([[0, 20, 20, 40, 40]], np.float32)
    out, lab = aug.random_perspective(img, labels, degrees=10, translate=0.1, scale=0.2, shear=5, perspective=0.0005)
    assert out.shape == (64, 64, 3)
    if len(lab):
        assert (lab[:, 1:] >= 0).all() and (lab[:, [1, 3]] <= 64).all()


def test_category_map_and_conversion(tmp_path):
    cmap = load_category_map("configs/data/category_map.yaml")
    assert match_label("pl40", cmap["tt100k"]) == CATEGORIES.index("Speed Limit")
    assert match_label("pne", cmap["tt100k"]) == CATEGORIES.index("No Entry")
    assert match_label("w13", cmap["tt100k"]) is None
    assert len(category_map_table("configs/data/category_map.yaml")) == 24
    assert xyxy_to_yolo(0, 0, 50, 100, 100, 100) == (0.25, 0.5, 0.5, 1.0)

    ann = {"imgs": {"1": {"path": "train/1.jpg", "objects": [
        {"category": "pl60", "bbox": {"xmin": 100, "ymin": 200, "xmax": 130, "ymax": 230}},
        {"category": "w13", "bbox": {"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10}}]},
        "2": {"path": "train/2.jpg", "objects": [{"category": "w13", "bbox": {"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10}}]}}}
    (tmp_path / "ann.json").write_text(json.dumps(ann))
    written = convert_tt100k(tmp_path / "ann.json", tmp_path / "labels", cmap["tt100k"])
    assert written == {"1": 1}
    line = (tmp_path / "labels" / "1.txt").read_text().split()
    assert int(line[0]) == CATEGORIES.index("Speed Limit")

    xml = """<annotation><size><width>200</width><height>100</height></size>
    <object><name>No U-turn</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>30</xmax><ymax>30</ymax></bndbox></object>
    <object><name>other</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>3</xmax><ymax>3</ymax></bndbox></object></annotation>"""
    (tmp_path / "xml").mkdir()
    (tmp_path / "xml" / "a.xml").write_text(xml)
    (tmp_path / "xml" / "b.xml").write_text(xml.replace("No U-turn", "other"))
    out = convert_voc_dir(tmp_path / "xml", tmp_path / "voc_labels", cmap["labelimg"])
    assert out == {"a": 1}


def test_unknown_target_category(tmp_path):
    (tmp_path / "m.yaml").write_text(yaml.safe_dump({"tt100k": {"p1": "No Overtaking"}}))
    with pytest.raises(ValueError):
        load_category_map(tmp_path / "m.yaml")


def test_splits(tiny_data):
    imgs = [f"img{i}" for i in range(20)]
    tr, te = random_split(imgs, 0.1, seed=0)
    assert len(te) == 2 and not set(tr) & set(te)
    groups = {f"img{i}": f"video{i // 5}" for i in range(20)}
    tr, te = grouped_split(imgs, groups, 0.2, seed=0)
    assert {groups[i] for i in tr}.isdisjoint({groups[i] for i in te})
    g = read_groups(tiny_data / "sources.csv")
    assert len(g) == 15 and all(v.startswith("video_") for v in g.values())


def test_phash_screening(tiny_data):
    train = list_images(tiny_data / "images" / "train")
    test = list_images(tiny_data / "images" / "test")
    th, sh = hash_files(train), hash_files(test)
    assert all(0 <= h < 2**64 for h in th.values())
    dups = find_near_duplicates(sh, th, max_distance=6)
    assert [Path(t).name for t, _, _ in dups] == ["syn_test_dup_00.jpg"]
    assert hamming(5, 6) == 2
    assert within_set_duplicates({"a": 0, "b": 1, "c": 2**63 - 1}, 2) == [("a", "b", 1)]
    import cv2
    img = cv2.imread(str(train[0]))
    assert phash(img) == phash(train[0])


def test_duplicate_groups_and_backends(tiny_data):
    pairs = [("a", "b", 1), ("b", "c", 2), ("x", "y", 0)]
    assert duplicate_groups(pairs) == [["a", "b", "c"], ["x", "y"]]
    assert duplicate_groups([]) == []
    pytest.importorskip("imagehash")
    imgs = list_images(tiny_data / "images" / "test")[:2]
    h = hash_files(imgs, backend="imagehash")
    assert all(0 <= v < 2**64 for v in h.values())
