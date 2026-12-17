"""Checkpoint helpers: name-and-shape matching transfer, save/load, and reading official YOLOv5 checkpoints.

Official YOLOv5 ``.pt`` files pickle whole model objects. A restricted unpickler maps every class
from the YOLOv5 code base to a stand-in ``nn.Module`` that only restores attributes, which is
enough to recover the state dict (keys ``model.<i>.<submodule>...``) without the YOLOv5 code.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, Mapping, Union

import torch
from torch import nn

LOGGER = logging.getLogger(__name__)


def intersect_state_dicts(src: Mapping[str, torch.Tensor], dst: Mapping[str, torch.Tensor], exclude=("anchor",)) -> Dict[str, torch.Tensor]:
    """Entries of ``src`` whose key and shape both match ``dst`` (keys containing ``exclude`` are skipped)."""
    return {k: v for k, v in src.items() if k in dst and not any(x in k for x in exclude) and v.shape == dst[k].shape}


def transfer_matching(model: nn.Module, state_dict: Mapping[str, torch.Tensor]) -> int:
    """Load every tensor whose name and shape match; unmatched layers keep their random initialization."""
    csd = intersect_state_dicts(state_dict, model.state_dict())
    model.load_state_dict(csd, strict=False)
    LOGGER.info("Transferred %d/%d tensors from pretrained weights", len(csd), len(model.state_dict()))
    return len(csd)


def load_pretrained(model: nn.Module, path: Union[str, Path]) -> int:
    """Load a plain state-dict file (``.pt``) and transfer matching tensors."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    if isinstance(sd, nn.Module):
        sd = sd.float().state_dict()
    return transfer_matching(model, sd)


def save_checkpoint(path: Union[str, Path], model: nn.Module, meta: Dict[str, Any]) -> None:
    """Save weights as a state dict together with the model config and metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "model_cfg": getattr(model, "yaml", None), **meta}, str(path))


def load_checkpoint(path: Union[str, Path], device: str = "cpu"):
    """Rebuild a DetectionModel from a checkpoint written by :func:`save_checkpoint`."""
    from ..models.yolo import DetectionModel

    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    model = DetectionModel(ckpt["model_cfg"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


_YOLOV5_PREFIXES = ("models.", "utils.")


class _StandIn(nn.Module):
    """Stand-in for a YOLOv5 class; nn.Module.__setstate__ restores its attributes."""

    def forward(self, *args, **kwargs):  # pragma: no cover - never called
        raise RuntimeError("stand-in module is not executable")


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.startswith(_YOLOV5_PREFIXES) or module in ("models", "utils"):
            return type(name, (_StandIn,), {})
        return super().find_class(module, name)


class _PickleModule:
    Unpickler = _Unpickler
    load = pickle.load
    __name__ = "yolov5_checkpoint_pickle"


def load_yolov5_state_dict(path: Union[str, Path]) -> Dict[str, torch.Tensor]:
    """Return the float32 state dict stored in an official YOLOv5 checkpoint (EMA weights if present)."""
    ckpt = torch.load(str(path), map_location="cpu", pickle_module=_PickleModule, weights_only=False)
    model = ckpt.get("ema") or ckpt["model"] if isinstance(ckpt, dict) else ckpt
    return {k: v.float() if v.is_floating_point() else v for k, v in model.state_dict().items()}
