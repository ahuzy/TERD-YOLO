"""YAML configuration loading with ``_base_`` inheritance and dotted command-line overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def deep_update(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``new`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_path(p: Union[str, Path], relative_to: Optional[Path] = None) -> Path:
    """Resolve ``p`` against ``relative_to``, then the repository root."""
    p = Path(p)
    if p.is_absolute():
        return p
    if relative_to is not None and (relative_to / p).exists():
        return (relative_to / p).resolve()
    return (REPO_ROOT / p).resolve()


def load_config(path: Union[str, Path], overlays: Iterable[Union[str, Path]] = ()) -> Dict[str, Any]:
    """Load a YAML config; ``_base_`` (str or list) files are merged first, then ``overlays`` in order."""
    path = resolve_path(path)
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    bases = cfg.pop("_base_", [])
    bases = [bases] if isinstance(bases, str) else bases
    merged: Dict[str, Any] = {}
    for b in bases:
        merged = deep_update(merged, load_config(resolve_path(b, path.parent)))
    merged = deep_update(merged, cfg)
    for ov in overlays:
        merged = deep_update(merged, load_config(ov))
    merged.setdefault("config_path", str(path))
    return merged


def parse_overrides(items: Optional[List[str]]) -> Dict[str, Any]:
    """Turn ``["train.epochs=5", "seed=1"]`` into a nested dict with YAML-typed values."""
    out: Dict[str, Any] = {}
    for item in items or []:
        key, _, val = item.partition("=")
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out
