"""Metrics, NMS, cost measurement, and seed statistics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from terd_yolo.data.categories import SIZE_RANGES
from terd_yolo.evaluation import (ap_per_class, coco_style_ap, compute_ap, count_parameters, match_predictions,
                                  mean_std, measure_fps, non_max_suppression, welch_t_test)
from terd_yolo.evaluation.metrics import box_iou_xyxy, summarize_yolo


def test_compute_ap_bounds():
    # Trapezoidal integration over 101 recall points: a perfect detector scores 0.995.
    assert compute_ap(np.array([1.0]), np.array([1.0])) == pytest.approx(0.995)
    # The envelope falls linearly from the last recall point to the sentinel (1, 0).
    assert compute_ap(np.array([0.5]), np.array([1.0])) == pytest.approx(0.75, abs=0.01)


def test_match_predictions_one_to_one():
    gt = np.array([[0, 0, 0, 10, 10]], float)
    pred = np.array([[0, 0, 10, 10, 0.9, 0], [1, 1, 10, 10, 0.8, 0], [0, 0, 10, 10, 0.7, 1]], float)
    tp = match_predictions(pred, gt)
    assert tp[:, 0].tolist() == [True, False, False]
    assert match_predictions(np.zeros((0, 6)), gt).shape == (0, 10)
    assert box_iou_xyxy(np.zeros((0, 4)), gt[:, 1:]).shape == (0, 1)


def test_ap_per_class_perfect_and_missing():
    tp = np.ones((3, 10), bool)
    stats = ap_per_class(tp, np.array([0.9, 0.8, 0.7]), np.array([0, 0, 1]), np.array([0, 0, 1]), nc=3)
    s = summarize_yolo(stats)
    assert s["mAP50"] == pytest.approx(0.995) and s["mAP50_95"] == pytest.approx(0.995)
    assert np.isnan(stats["ap"][2]).all()  # class without ground truth excluded
    stats = ap_per_class(np.zeros((0, 10), bool), np.zeros(0), np.zeros(0), np.array([0]), nc=1)
    assert summarize_yolo(stats)["mAP50"] == 0.0


def test_coco_style_ap_by_size():
    gts = [np.array([[0, 0, 0, 20, 20], [0, 100, 100, 200, 200]], float)]
    perfect = [np.array([[0, 0, 20, 20, 0.9, 0], [100, 100, 200, 200, 0.8, 0]], float)]
    r = coco_style_ap(perfect, gts, nc=1, area_ranges=SIZE_RANGES)
    assert r["all"]["AP"] == pytest.approx(1.0) and r["small"]["AP"] == pytest.approx(1.0)
    assert r["large"]["AP"] == pytest.approx(1.0) and np.isnan(r["medium"]["AP"])
    assert r["small"]["n_gt"] == 1 and r["large"]["n_gt"] == 1
    only_large = [perfect[0][1:]]
    r = coco_style_ap(only_large, gts, nc=1, area_ranges=SIZE_RANGES)
    assert r["small"]["AP"] == pytest.approx(0.0) and r["large"]["AP"] == pytest.approx(1.0)


def test_nms():
    pred = torch.zeros(1, 3, 5 + 2)
    pred[0, :, :4] = torch.tensor([[10, 10, 10, 10], [10.5, 10, 10, 10], [50, 50, 10, 10]], dtype=torch.float)
    pred[0, :, 4] = torch.tensor([0.9, 0.8, 0.7])
    pred[0, :, 5] = 1.0
    out = non_max_suppression(pred, conf_thres=0.1, iou_thres=0.5, multi_label=False)[0]
    assert out.shape == (2, 6)
    assert non_max_suppression(torch.zeros(1, 3, 7))[0].shape == (0, 6)


def test_stats():
    ms = mean_std([1.0, 2.0, 3.0])
    assert ms["mean"] == 2.0 and ms["std"] == pytest.approx(1.0)
    assert mean_std([4.0])["std"] == 0.0
    w = welch_t_test([72.3, 73.5, 73.0], [70.8, 71.0, 71.4])
    assert w["diff"] > 0 and 0 < w["p"] < 0.05
    assert np.isnan(welch_t_test([1.0], [2.0])["p"])


def test_measure_fps(tiny_data):
    from terd_yolo.data.dataset import list_images
    from terd_yolo.evaluation.evaluator import default_predictor
    from terd_yolo.models import build_model

    m = build_model("yolov5n").eval()
    r = measure_fps(default_predictor(m), list_images(tiny_data / "images" / "test"), imgsz=64, warmup=1, runs=2, max_images=2)
    assert r["fps"] > 0 and len(r["fps_runs"]) == 2
    with pytest.raises(ValueError):
        measure_fps(default_predictor(m), [], imgsz=64)
    assert count_parameters(m) == 1_780_153
    for p in m.parameters():
        p.requires_grad_(False)
    assert count_parameters(m) == 1_780_153
