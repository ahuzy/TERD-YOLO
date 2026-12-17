"""Training loop for the config-driven detectors (SGD, linear LR decay, warm-up, EMA, gradient accumulation)."""

from __future__ import annotations

import csv
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import nn

from .data.dataset import create_dataloader, load_data_config
from .losses import DetectionLoss
from .models import build_model
from .utils.anchors import check_anchors
from .utils.ema import ModelEMA
from .utils.seed import set_seed
from .utils.weights import load_pretrained, save_checkpoint

LOGGER = logging.getLogger(__name__)
NOMINAL_BATCH = 64


def build_optimizer(model: nn.Module, lr: float, momentum: float, weight_decay: float) -> torch.optim.Optimizer:
    """SGD (Nesterov) with three groups, following the YOLOv5 rule.

    Parameters whose name contains 'bias' get no decay; 'weight' of torch normalization layers
    gets no decay; everything else (conv/linear weights, attention scales, layer scale) is decayed.
    """
    g_bn, g_w, g_b = [], [], []
    norm_types = tuple(v for k, v in nn.__dict__.items() if "Norm" in k and isinstance(v, type))
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            if "bias" in name:
                g_b.append(p)
            elif name == "weight" and isinstance(module, norm_types):
                g_bn.append(p)
            else:
                g_w.append(p)
    opt = torch.optim.SGD(g_bn, lr=lr, momentum=momentum, nesterov=True)
    opt.add_param_group({"params": g_w, "weight_decay": weight_decay})
    opt.add_param_group({"params": g_b, "weight_decay": 0.0})
    return opt


def train(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Train one model described by ``cfg`` and save ``last.pt`` (EMA weights of the final epoch).

    Required keys: ``model``, ``data`` (dataset YAML path), ``hyp`` (dict), ``train`` (epochs, batch,
    imgsz, workers), ``loss`` (box), ``seed``, ``out_dir``. Optional: ``pretrained`` (state-dict path).
    """
    tcfg, hyp = cfg["train"], dict(cfg["hyp"])
    seed = int(cfg.get("seed", 0))
    set_seed(seed, deterministic=tcfg.get("deterministic", False))
    device = tcfg.get("device", "cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_data_config(cfg["data"])
    epochs, batch, imgsz = int(tcfg["epochs"]), int(tcfg["batch"]), int(tcfg["imgsz"])
    workers = int(tcfg.get("workers", 4))

    model = build_model(cfg["model"], nc=data["nc"]).to(device)
    model.names = list(data["names"])
    if cfg.get("pretrained"):
        load_pretrained(model, cfg["pretrained"])

    loader, ds = create_dataloader(
        data["train"], imgsz, batch, augment=True, hyp=hyp, workers=workers, shuffle=True, seed=seed,
        cache=tcfg.get("cache", False),
    )
    if hyp.get("autoanchor", True):
        shapes = [ds.load_image(i)[1] for i in range(len(ds))] if tcfg.get("cache", False) else _image_shapes(ds)
        check_anchors(model, ds.labels, shapes, imgsz, thr=hyp.get("anchor_t", 4.0), seed=seed)

    nbs = int(tcfg.get("nominal_batch", NOMINAL_BATCH))
    accumulate = max(round(nbs / batch), 1)
    weight_decay = hyp["weight_decay"] * batch * accumulate / nbs
    optimizer = build_optimizer(model, hyp["lr0"], hyp["momentum"], weight_decay)
    lrf = hyp["lrf"]
    lf = lambda x: (1 - x / epochs) * (1.0 - lrf) + lrf  # noqa: E731
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    ema = ModelEMA(model)
    criterion = DetectionLoss(model, hyp, box_loss=cfg.get("loss", {}).get("box", "ciou"), imgsz=imgsz)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    nb = len(loader)
    nw = max(round(hyp.get("warmup_epochs", 3.0) * nb), int(tcfg.get("min_warmup_iters", 100)))
    last_opt_step = -1
    history = []
    t_start = time.time()
    LOGGER.info("%s | %d train images | %d epochs | batch %d | imgsz %d | box loss %s | device %s",
                model.info(), len(ds), epochs, batch, imgsz, criterion.box_loss, device)
    for epoch in range(epochs):
        model.train()
        mloss = torch.zeros(3, device=device)
        optimizer.zero_grad()
        for i, (imgs, targets, _) in enumerate(loader):
            ni = i + nb * epoch
            imgs = imgs.to(device, non_blocking=True).float() / 255.0
            if ni <= nw:
                xi = [0, nw]
                accumulate = max(1, int(np.interp(ni, xi, [1, nbs / batch]).round()))
                for j, x in enumerate(optimizer.param_groups):
                    x["lr"] = np.interp(ni, xi, [hyp.get("warmup_bias_lr", 0.1) if j == 2 else 0.0, x["initial_lr"] * lf(epoch)])
                    if "momentum" in x:
                        x["momentum"] = np.interp(ni, xi, [hyp.get("warmup_momentum", 0.8), hyp["momentum"]])
            with torch.autocast(device_type="cuda", enabled=use_amp):
                pred = model(imgs)
                loss, items = criterion(pred, targets.to(device))
            scaler.scale(loss).backward()
            if ni - last_opt_step >= accumulate:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                ema.update(model)
                last_opt_step = ni
            mloss = (mloss * i + items) / (i + 1)
        scheduler.step()
        row = {
            "epoch": epoch, "box_loss": float(mloss[0]), "obj_loss": float(mloss[1]), "cls_loss": float(mloss[2]),
            "lr": float(optimizer.param_groups[1]["lr"]),
            "wiou_mean": float(criterion.wiou.iou_mean) if criterion.wiou is not None else float("nan"),
        }
        history.append(row)
        if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
            LOGGER.info("epoch %d/%d box %.4f obj %.4f cls %.4f", epoch + 1, epochs, row["box_loss"], row["obj_loss"], row["cls_loss"])

    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    ema.ema.names = model.names
    meta = {"epoch": epochs - 1, "config": _plain(cfg), "train_seconds": time.time() - t_start}
    save_checkpoint(out_dir / "last.pt", ema.ema, meta)
    LOGGER.info("Saved final-epoch EMA weights to %s (%.1f s)", out_dir / "last.pt", meta["train_seconds"])
    return {"weights": str(out_dir / "last.pt"), "history": history, "train_seconds": meta["train_seconds"]}


def _image_shapes(ds) -> list:
    import cv2

    shapes = []
    for p in ds.img_files:
        im = cv2.imread(str(p))
        shapes.append(im.shape[:2])
    return shapes


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    return x
