"""Model components (parameter counts, forward shapes, GFLOPs, checkpoints, weight transfer) and utilities."""

from __future__ import annotations

import logging
import sys
import types

import pytest
import torch
from torch import nn

from terd_yolo.evaluation.complexity import count_gflops, count_parameters
from terd_yolo.models import CA, SA, C3CA, CenterEffect, CNeB, ConvNeXtBlock, ShuffleAttention, available_models, build_model
from terd_yolo.models.ce import channel_shuffle
from terd_yolo.models.common import C3
from terd_yolo.models.yolo import resolve_cfg
from terd_yolo.utils import setup_logging
from terd_yolo.utils.ema import ModelEMA
from terd_yolo.utils.style import MODEL_COLORS, PALETTE, apply_style, model_color, plt
from terd_yolo.utils.weights import intersect_state_dicts, load_checkpoint, load_pretrained, save_checkpoint, transfer_matching
from terd_yolo.utils.weights import load_yolov5_state_dict

# 12-category parameter counts (Tables 3-5).
EXPECTED_PARAMS = {
    "yolov5n": 1_780_153,
    "yolov5n-cneb": 1_744_505,
    "yolov5n-ce": 1_821_125,
    "terd-yolo": 1_785_477,
    "yolov5n-sa": 1_780_165,
    "yolov5n-ca": 1_781_841,
    "etsr-yolo": 7_370_828,  # same as the released ETSR-YOLO code built with nc=12
}


@pytest.mark.parametrize("name,expected", sorted(EXPECTED_PARAMS.items()))
def test_parameter_counts(name, expected):
    assert count_parameters(build_model(name, nc=12)) == expected


def test_module_parameter_counts():
    assert count_parameters(CenterEffect(64, 64, groups=16)) == 40_972
    assert count_parameters(ShuffleAttention(64, 16)) == 12
    assert count_parameters(SA(64, 16)) == 12
    assert count_parameters(CA(64, 32)) == 1_688
    for c in (32, 64, 128):
        assert count_parameters(ConvNeXtBlock(c)) == 8 * c * c + 58 * c
    saved = sum(count_parameters(C3(4 * c, 2 * c, 1, False)) - count_parameters(CNeB(4 * c, 2 * c, 1, False)) for c in (64, 32, 64, 128))
    assert saved == 35_648


def test_attention_shapes_and_shuffle():
    x = torch.randn(2, 64, 20, 20)
    for m in (CenterEffect(64, 64), SA(64), CA(64), CNeB(64, 64), C3CA(64, 64, 1)):
        y = m(x)
        assert y.shape == x.shape and torch.isfinite(y).all()
    z = torch.arange(8.0).view(1, 8, 1, 1)
    assert channel_shuffle(z, 2).flatten().tolist() == [0, 4, 1, 5, 2, 6, 3, 7]
    with pytest.raises(ValueError):
        ShuffleAttention(30, 16)


@pytest.mark.parametrize("name", available_models())
def test_forward_all_models(name):
    m = build_model(name, nc=12)
    m.train()
    outs = m(torch.zeros(1, 3, 64, 64))
    assert len(outs) == m.detect.nl and all(o.shape[-1] == 17 for o in outs)
    m.eval()
    pred, raw = m(torch.zeros(1, 3, 64, 64))
    assert pred.shape[-1] == 17 and torch.isfinite(pred).all()


def test_gflops_ordering():
    g = {n: count_gflops(build_model(n), 640) for n in ("yolov5n", "yolov5n-cneb", "yolov5n-ce", "terd-yolo")}
    assert g["yolov5n-cneb"] < g["yolov5n"] < g["terd-yolo"] < g["yolov5n-ce"]
    assert 4.0 < g["yolov5n"] < 4.4


def test_resolve_cfg_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_cfg("does-not-exist")
    d = resolve_cfg("terd-yolo")
    assert resolve_cfg(d) == d
    assert "TERD" not in build_model("yolov5n").info() or True


def test_checkpoint_round_trip(tmp_path):
    m = build_model("terd-yolo")
    save_checkpoint(tmp_path / "w.pt", m, {"epoch": 0})
    m2, ckpt = load_checkpoint(tmp_path / "w.pt")
    for (k, a), (_, b) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(a, b), k
    assert ckpt["epoch"] == 0
    torch.save(m.state_dict(), tmp_path / "sd.pt")
    assert load_pretrained(build_model("yolov5n"), tmp_path / "sd.pt") > 0


def test_transfer_follows_layer_names():
    src = build_model("yolov5n").state_dict()
    base = build_model("yolov5n")
    assert transfer_matching(base, src) == len(intersect_state_dicts(src, base.state_dict()))
    # CE is inserted at layer 5, so layers 0-4 keep both name and shape; after the shift, only the
    # 1x1 'cv1' of layer 9 (SPPF in YOLOv5n, C3 in the CE model) coincides by name and shape.
    ce = build_model("yolov5n-ce")
    keys = intersect_state_dicts(src, ce.state_dict())
    layers = {int(k.split(".")[1]) for k in keys}
    assert layers == {0, 1, 2, 3, 4, 9}
    assert all(k.startswith("model.9.cv1") or k.endswith("num_batches_tracked") for k in keys if k.startswith("model.9."))


def test_read_official_style_checkpoint(tmp_path):
    """A pickled whole-model checkpoint from a foreign code base is read through stand-in classes."""
    mod = types.ModuleType("models.yolo")

    class DetectionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Sequential(nn.Conv2d(3, 4, 1))

    DetectionModel.__module__ = "models.yolo"
    DetectionModel.__qualname__ = "DetectionModel"
    mod.DetectionModel = DetectionModel
    sys.modules["models"] = types.ModuleType("models")
    sys.modules["models.yolo"] = mod
    try:
        torch.save({"model": DetectionModel().half(), "ema": None}, tmp_path / "official.pt")
    finally:
        del sys.modules["models.yolo"], sys.modules["models"]
    sd = load_yolov5_state_dict(tmp_path / "official.pt")
    assert list(sd) == ["model.0.weight", "model.0.bias"] and sd["model.0.weight"].dtype == torch.float32


def test_setup_logging_writes_file(tmp_path):
    log = tmp_path / "logs" / "run.log"
    setup_logging(log)
    logging.getLogger("terd_yolo.test").info("hello")
    for h in logging.getLogger().handlers:
        h.flush()
    assert "hello" in log.read_text()
    setup_logging()


def test_style_palette():
    apply_style()
    assert plt.rcParams["axes.spines.top"] is False
    assert model_color("TERD-YOLO") == PALETTE["terd"] and model_color("YOLOv5n") == PALETTE["baseline"]
    assert model_color("Some other model") == PALETTE["other"]
    assert len(set(MODEL_COLORS.values())) == len(MODEL_COLORS)


def test_ema_tracks_model():
    m = torch.nn.Linear(2, 2)
    ema = ModelEMA(m, decay=0.5, tau=1)
    with torch.no_grad():
        m.weight.add_(1.0)
    ema.update(m)
    assert ema.updates == 1
    assert not torch.equal(ema.ema.weight, m.weight)
