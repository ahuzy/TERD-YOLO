"""Box regression terms (CIoU, Wise-IoU v1-v3) and the composite detection loss."""

from __future__ import annotations

import math

import pytest
import torch

from terd_yolo.losses import DetectionLoss, WiseIoU, box_iou_xywh, ciou, enclosing_wh
from terd_yolo.models import build_model

HYP = {"box": 0.05, "cls": 0.5, "obj": 1.0, "anchor_t": 4.0}


def test_iou_and_enclosing():
    a = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
    assert box_iou_xywh(a, a).item() == pytest.approx(1.0)
    b = torch.tensor([[1.0, 0.0, 2.0, 2.0]])
    assert box_iou_xywh(a, b).item() == pytest.approx(2 / 6, rel=1e-5)
    wg, hg = enclosing_wh(a, b)
    assert wg.item() == pytest.approx(3.0) and hg.item() == pytest.approx(2.0)
    assert ciou(a, a).item() == pytest.approx(1.0, abs=1e-5)
    assert ciou(a, b).item() < box_iou_xywh(a, b).item()


def test_wiou_v1_equals_formula():
    pred = torch.tensor([[1.0, 0.5, 2.0, 2.0]])
    gt = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
    loss, iou = WiseIoU("v1")(pred, gt)
    wg, hg = enclosing_wh(pred, gt)
    r = math.exp((1.0**2 + 0.5**2) / (wg.item() ** 2 + hg.item() ** 2))
    assert loss.item() == pytest.approx(r * (1 - iou.item()), rel=1e-5)
    assert r >= 1.0


def test_wiou_v2_v3_and_running_mean():
    pred = torch.tensor([[0.3, 0.2, 2.0, 2.5]], requires_grad=True)
    gt = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
    w3 = WiseIoU("v3", alpha=1.7, delta=2.7, momentum=0.01)
    loss, iou = w3(pred, gt)
    beta = (1 - iou.item()) / 1.0
    r = beta / (2.7 * 1.7 ** (beta - 2.7))
    l1, _ = WiseIoU("v1")(pred, gt)
    assert loss.item() == pytest.approx(r * l1.item(), rel=1e-5)
    loss.sum().backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    w3.update(0.5)
    assert w3.iou_mean == pytest.approx(0.99 * 1.0 + 0.01 * 0.5)
    l2, _ = WiseIoU("v2", gamma=0.5)(pred.detach(), gt)
    assert l2.item() > 0
    with pytest.raises(ValueError):
        WiseIoU("v4")


def test_wiou_gain_peaks_at_inverse_log_alpha():
    w = WiseIoU("v3", alpha=1.7, delta=2.7)
    betas = torch.linspace(0.05, 8, 4000)
    peak = betas[w.gain(betas).argmax()].item()
    assert peak == pytest.approx(1 / math.log(1.7), abs=0.01)


@pytest.mark.parametrize("box", ["ciou", "wiou"])
def test_detection_loss_backward(box):
    torch.manual_seed(0)
    m = build_model("terd-yolo").train()
    crit = DetectionLoss(m, HYP, box, imgsz=64)
    preds = m(torch.rand(2, 3, 64, 64))
    targets = torch.tensor([[0, 3, 0.5, 0.5, 0.2, 0.2], [1, 11, 0.3, 0.6, 0.1, 0.15]])
    loss, items = crit(preds, targets)
    loss.backward()
    assert torch.isfinite(loss) and items.shape == (3,)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.model[5].parameters())  # CE receives gradients
    if box == "wiou":
        assert crit.wiou.iou_mean < 1.0
    empty_loss, _ = crit(m(torch.rand(1, 3, 64, 64)), torch.zeros((0, 6)))
    assert torch.isfinite(empty_loss)
    with pytest.raises(ValueError):
        DetectionLoss(m, HYP, "giou")


def test_four_scale_balance():
    m = build_model("etsr-yolo")
    crit = DetectionLoss(m, HYP, "ciou", imgsz=64)
    assert crit.nl == 4 and crit.balance == [4.0, 1.0, 0.25, 0.06]
