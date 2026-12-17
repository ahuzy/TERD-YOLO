"""Config-driven detector: parses a model YAML into a YOLOv5-style network with an anchor-based Detect head.

State-dict keys follow the ``model.<layer index>.<submodule>`` convention, so weights
whose names and shapes match can be transferred from standard YOLOv5 checkpoints.
"""

from __future__ import annotations

import copy
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import yaml
from torch import nn

from .attention import CA, SA, C3CA
from .ce import CenterEffect
from .cneb import CNeB
from .common import C3, SPPF, Bottleneck, Concat, Conv

LOGGER = logging.getLogger(__name__)
CFG_DIR = Path(__file__).resolve().parent / "cfg"

MODULES: Dict[str, Any] = {
    "Conv": Conv,
    "Bottleneck": Bottleneck,
    "C3": C3,
    "SPPF": SPPF,
    "Concat": Concat,
    "CE": CenterEffect,
    "CNeB": CNeB,
    "SA": SA,
    "CA": CA,
    "C3CA": C3CA,
    "Upsample": nn.Upsample,
    "MaxPool2d": nn.MaxPool2d,
    "ZeroPad2d": nn.ZeroPad2d,
}


def make_divisible(x: float, divisor: int = 8) -> int:
    """Round ``x`` up to the nearest multiple of ``divisor``."""
    return int(math.ceil(x / divisor) * divisor)


class Detect(nn.Module):
    """Anchor-based detection head: per cell and anchor, 4 box offsets, 1 objectness logit, nc class logits."""

    def __init__(self, nc: int, anchors: List[List[float]], ch: Tuple[int, ...]):
        super().__init__()
        self.nc = nc
        self.no = nc + 5
        self.nl = len(anchors)
        self.na = len(anchors[0]) // 2
        # Anchors are stored in pixels at build time and divided by the stride in DetectionModel.
        self.register_buffer("anchors", torch.tensor(anchors, dtype=torch.float32).view(self.nl, -1, 2))
        self.register_buffer("stride", torch.zeros(self.nl))
        self.m = nn.ModuleList(nn.Conv2d(c, self.no * self.na, 1) for c in ch)
        self._grid_cache: Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _make_grid(self, nx: int, ny: int, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        d, t = self.anchors.device, self.anchors.dtype
        yv, xv = torch.meshgrid(torch.arange(ny, device=d, dtype=t), torch.arange(nx, device=d, dtype=t), indexing="ij")
        grid = torch.stack((xv, yv), 2).expand(1, self.na, ny, nx, 2) - 0.5
        anchor_grid = (self.anchors[i] * self.stride[i]).view(1, self.na, 1, 1, 2).expand(1, self.na, ny, nx, 2)
        return grid, anchor_grid

    def forward(self, x: List[torch.Tensor]):
        z = []
        for i in range(self.nl):
            x[i] = self.m[i](x[i])
            bs, _, ny, nx = x[i].shape
            x[i] = x[i].view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
            if not self.training:
                key = (i, ny, nx)
                if key not in self._grid_cache or self._grid_cache[key][0].device != x[i].device:
                    self._grid_cache[key] = self._make_grid(nx, ny, i)
                grid, anchor_grid = self._grid_cache[key]
                y = x[i].sigmoid()
                xy = (y[..., 0:2] * 2 + grid) * self.stride[i]
                wh = (y[..., 2:4] * 2) ** 2 * anchor_grid
                z.append(torch.cat((xy, wh, y[..., 4:]), -1).view(bs, -1, self.no))
        return x if self.training else (torch.cat(z, 1), x)


def parse_model(d: Dict[str, Any], ch: List[int]) -> Tuple[nn.Sequential, List[int]]:
    """Build the layer list described by model dict ``d`` with input channels ``ch``."""
    anchors, nc, gd, gw = d["anchors"], d["nc"], d["depth_multiple"], d["width_multiple"]
    na = len(anchors[0]) // 2
    no = na * (nc + 5)
    layers, save, c2 = [], [], ch[-1]
    for i, (f, n, m_name, args) in enumerate(d["backbone"] + d["head"]):
        args = list(args)
        m = Detect if m_name == "Detect" else MODULES[m_name]
        n = max(round(n * gd), 1) if n > 1 else n
        if m in (Conv, Bottleneck, C3, SPPF, CNeB, C3CA, CenterEffect):
            c1, c2 = ch[f], args[0]
            if c2 != no:
                c2 = make_divisible(c2 * gw, 8)
            args = [c1, c2, *args[1:]]
            if m in (C3, CNeB):
                args.insert(2, n)
                n = 1
            # C3CA is repeated as whole blocks (each with its own CA), as in the released ETSR-YOLO code.
        elif m in (SA, CA):
            c2 = ch[f]
            args = [c2, *args]
        elif m is Concat:
            c2 = sum(ch[x] for x in f)
        elif m is Detect:
            args = [nc, anchors, tuple(ch[x] for x in f)]
        else:
            c2 = ch[f]
        if m is nn.Upsample and args and args[0] in ("None", None):
            args[0] = None
        module = nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)
        module.f, module.i, module.type = f, i, m_name
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(module)
        if i == 0:
            ch = []
        ch.append(c2)
    return nn.Sequential(*layers), sorted(set(save))


def resolve_cfg(cfg: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    """Load a model config from a dict, a YAML path, or a bundled name such as ``terd-yolo``."""
    if isinstance(cfg, dict):
        return copy.deepcopy(cfg)
    path = Path(cfg)
    if not path.suffix:
        path = CFG_DIR / f"{cfg}.yaml"
    elif not path.exists() and (CFG_DIR / path.name).exists():
        path = CFG_DIR / path.name
    if not path.exists():
        raise FileNotFoundError(f"Model config not found: {cfg}. Bundled configs: {available_models()}")
    with open(path, "r", encoding="utf-8") as fh:
        d = yaml.safe_load(fh)
    d.setdefault("name", path.stem)
    return d


def available_models() -> List[str]:
    """Names of the model configs bundled with the package."""
    return sorted(p.stem for p in CFG_DIR.glob("*.yaml"))


class DetectionModel(nn.Module):
    """Detector assembled from a YAML config."""

    def __init__(self, cfg: Union[str, Path, Dict[str, Any]] = "terd-yolo", ch: int = 3, nc: Optional[int] = None):
        super().__init__()
        self.yaml = resolve_cfg(cfg)
        if nc is not None:
            self.yaml["nc"] = nc
        self.model, self.save = parse_model(self.yaml, ch=[ch])
        self.names = [str(i) for i in range(self.yaml["nc"])]
        det = self.detect
        s = 256
        det.training = True
        with torch.no_grad():
            det.stride = torch.tensor([s / x.shape[-2] for x in self._forward_once(torch.zeros(1, ch, s, s))])
        det.anchors /= det.stride.view(-1, 1, 1)
        self._check_anchor_order()
        self._initialize_biases()
        self._initialize_weights()
        self.stride = det.stride

    @property
    def detect(self) -> Detect:
        return self.model[-1]

    @property
    def nc(self) -> int:
        return self.yaml["nc"]

    def _forward_once(self, x: torch.Tensor):
        y: List[Optional[torch.Tensor]] = []
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        return x

    def forward(self, x: torch.Tensor):
        return self._forward_once(x)

    def _check_anchor_order(self) -> None:
        det = self.detect
        a = det.anchors.prod(-1).mean(-1).view(-1)
        da, ds = a[-1] - a[0], det.stride[-1] - det.stride[0]
        if da and (da.sign() != ds.sign()):
            det.anchors[:] = det.anchors.flip(0)

    def _initialize_biases(self) -> None:
        det = self.detect
        for mi, s in zip(det.m, det.stride):
            b = mi.bias.view(det.na, -1)
            b.data[:, 4] += math.log(8 / (640 / s) ** 2)  # about 8 objects per 640 image
            b.data[:, 5:] += math.log(0.6 / (det.nc - 0.99999))
            mi.bias = nn.Parameter(b.view(-1), requires_grad=True)

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps, m.momentum = 1e-3, 0.03
            elif isinstance(m, (nn.SiLU, nn.ReLU, nn.LeakyReLU)):
                m.inplace = True

    def info(self) -> str:
        n_p = sum(p.numel() for p in self.parameters())
        return f"{self.yaml.get('name', 'model')}: {len(self.model)} layers, {n_p:,} parameters"


def build_model(cfg: Union[str, Path, Dict[str, Any]] = "terd-yolo", nc: int = 12, ch: int = 3) -> DetectionModel:
    """Build a detector from a bundled name or a YAML path."""
    return DetectionModel(cfg, ch=ch, nc=nc)
