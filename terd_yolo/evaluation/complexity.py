"""Model cost: parameter count (Eq. (15)), GFLOPs (Eq. (14)), and FPS (Eq. (16))."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

import cv2
import numpy as np
import torch
from torch import nn

from ..data.augment import letterbox
from .nms import non_max_suppression


def count_parameters(model: nn.Module) -> int:
    """Eq. (15) numerator: number of learnable parameters summed over all layers.

    Every ``nn.Parameter`` counts, including those of loaded checkpoints whose
    ``requires_grad`` flag is switched off for inference.
    """
    return int(sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def count_gflops(model: nn.Module, imgsz: int = 640, ch: int = 3) -> float:
    """Eq. (14) summed over all convolution and linear layers for one ``imgsz`` x ``imgsz`` input.

    Conv: 2 * H_out * W_out * C_out * C_in * K_h * K_w / g. Linear layers (the 1x1 projections
    inside ConvNeXt blocks) are counted as 2 * tokens * in * out.
    """
    total = [0.0]

    def conv_hook(m: nn.Conv2d, _inp, out):
        kh, kw = m.kernel_size
        total[0] += 2.0 * out.shape[2] * out.shape[3] * m.out_channels * m.in_channels * kh * kw / m.groups

    def linear_hook(m: nn.Linear, inp, _out):
        tokens = inp[0].numel() / inp[0].shape[-1]
        total[0] += 2.0 * tokens * m.in_features * m.out_features

    hooks = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    was_training = model.training
    model.eval()
    p = next(model.parameters())
    model(torch.zeros(1, ch, imgsz, imgsz, device=p.device, dtype=p.dtype))
    for h in hooks:
        h.remove()
    model.train(was_training)
    return total[0] / 1e9


@torch.no_grad()
def measure_fps(
    predictor: Callable[[torch.Tensor], torch.Tensor],
    image_paths: Sequence[Union[str, Path]],
    imgsz: int = 640,
    warmup: int = 100,
    runs: int = 3,
    device: str = "cpu",
    max_images: Optional[int] = None,
) -> Dict[str, float]:
    """Eq. (16): FPS = N_img / T, timing preprocessing, inference, and NMS at batch size 1 in FP32.

    Images are read before timing; ``warmup`` images are processed first and excluded.
    Returns the FPS averaged over ``runs`` passes and the per-run values.
    """
    imgs = [cv2.imread(str(p)) for p in image_paths]
    imgs = [im for im in imgs if im is not None]
    if max_images:
        imgs = imgs[:max_images]
    if not imgs:
        raise ValueError("No readable images for FPS measurement")

    def run_one(im: np.ndarray) -> None:
        x, _, _ = letterbox(im, imgsz, scaleup=True)
        x = torch.from_numpy(np.ascontiguousarray(x[:, :, ::-1].transpose(2, 0, 1))).to(device).float()[None] / 255.0
        non_max_suppression(predictor(x), 0.25, 0.45)
        if device.startswith("cuda"):
            torch.cuda.synchronize()

    for k in range(warmup):
        run_one(imgs[k % len(imgs)])
    fps_runs: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        for im in imgs:
            run_one(im)
        fps_runs.append(len(imgs) / (time.perf_counter() - t0))
    return {"fps": float(np.mean(fps_runs)), "fps_runs": fps_runs, "n_images": len(imgs), "warmup": warmup}
