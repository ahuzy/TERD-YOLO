"""Collect run results and build the result tables (markdown and CSV) with the same headers as the tables they correspond to."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import yaml

from .baselines.registry import DISPLAY_NAMES
from .data.categories import CATEGORIES
from .data.dataset import img_to_label_path, list_images, load_data_config, read_labels
from .evaluation.stats import mean_std, welch_t_test
from .utils.config import load_config, resolve_path

LOGGER = logging.getLogger(__name__)
NOT_RUN = "not run"


def display_name(cfg: Dict[str, Any]) -> str:
    """Table label of an experiment, e.g. 'YOLOv5n + SA' or 'TERD-YOLO'."""
    return cfg.get("display_name") or DISPLAY_NAMES.get(Path(str(cfg["model"])).stem, str(cfg["model"]))


def load_runs(config_path: Union[str, Path], out_root: Union[str, Path], overlays: Sequence[str] = ()) -> Dict[str, Any]:
    """Results of every seed of one experiment found under ``out_root``."""
    cfg = load_config(config_path, overlays)
    base = Path(out_root) / cfg["name"]
    runs = []
    for seed in cfg.get("seeds", [0]):
        f = base / f"seed{seed}" / "eval" / "metrics.json"
        if f.exists():
            with open(f, encoding="utf-8") as fh:
                runs.append(dict(json.load(fh), seed=seed, run_dir=str(f.parent.parent)))
    return {"cfg": cfg, "name": cfg["name"], "label": display_name(cfg), "runs": runs}


def load_group(group: str, out_root: Union[str, Path], groups_file: Union[str, Path] = "configs/groups.yaml", overlays: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """Results of every experiment listed under ``group`` in the groups file."""
    with open(resolve_path(groups_file), encoding="utf-8") as fh:
        groups = yaml.safe_load(fh)
    return [load_runs(resolve_path(c), out_root, overlays) for c in groups[group]]


def _pct(x: float) -> str:
    return f"{100 * x:.2f}"


def _metric_values(exp: Dict[str, Any], key: str) -> List[float]:
    out = []
    for r in exp["runs"]:
        if key in r["summary"]:
            out.append(r["summary"][key])
        elif key in r.get("cost", {}):
            out.append(r["cost"][key])
    return out


def _fmt(exp: Dict[str, Any], key: str, pct: bool = True, digits: int = 2, seed0_only: bool = False) -> str:
    vals = _metric_values(exp, key)
    if seed0_only:
        vals = [r["summary"][key] for r in exp["runs"] if r["seed"] == 0][:1]
    if not vals:
        return NOT_RUN
    scale = 100.0 if pct else 1.0
    if len(vals) == 1:
        return f"{scale * vals[0]:.{digits}f}"
    ms = mean_std([scale * v for v in vals])
    return f"{ms['mean']:.{digits}f} ± {ms['std']:.{digits}f}"


def _cost(exp: Dict[str, Any], key: str, fmt: str) -> str:
    for r in exp["runs"]:
        if key in r.get("cost", {}):
            v = r["cost"][key]
            return fmt.format(v / 1e6 if key == "params" else v)
    return NOT_RUN


def write_table(rows: List[List[str]], header: List[str], out_stem: Union[str, Path], note: str = "") -> Path:
    """Write ``<stem>.md`` and ``<stem>.csv``."""
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    md = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    if note:
        md += ["", note]
    out_stem.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(out_stem.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return out_stem.with_suffix(".md")


def table_dataset(data_cfg: Union[str, Path], exclude: Sequence[str] = ()) -> Tuple[List[str], List[List[str]]]:
    """Table 1: instances per category in the training set and the (deduplicated) test set."""
    d = load_data_config(data_cfg)
    excl = {Path(e).name for e in exclude}
    counts = {}
    for split in ("train", "test"):
        c = np.zeros(len(d["names"]), dtype=int)
        for img in list_images(d[split]):
            if split == "test" and img.name in excl:
                continue
            lab = read_labels(img_to_label_path(img))
            for k in lab[:, 0].astype(int):
                c[k] += 1
        counts[split] = c
    rows = [[n, f"{counts['train'][i]:,}", f"{counts['test'][i]:,}"] for i, n in enumerate(d["names"])]
    rows.append(["Total", f"{counts['train'].sum():,}", f"{counts['test'].sum():,}"])
    return ["Category", "Training instances", "Test instances"], rows


def table_hyperparameters(cfg: Dict[str, Any]) -> Tuple[List[str], List[List[str]]]:
    """Table 2: training hyperparameters of an experiment config."""
    h, t = cfg["hyp"], cfg["train"]
    rows = [
        ["Initial learning rate", f"{h['lr0']}"],
        ["Final learning-rate factor", f"{h['lrf']}"],
        ["Momentum coefficient", f"{h['momentum']}"],
        ["Optimization algorithm", "Stochastic gradient descent"],
        ["Training epochs", f"{t['epochs']}"],
        ["Batch size", f"{t['batch']}"],
        ["Data-loading workers", f"{t['workers']}"],
        ["Input resolution (px)", f"{t['imgsz']}x{t['imgsz']}"],
    ]
    return ["Training setting", "Value"], rows


def table_ablation(exps: List[Dict[str, Any]]) -> Tuple[List[str], List[List[str]]]:
    """Table 3: ablation of CNeB, CE, and WIoU."""
    header = ["No.", "CNeB", "CE", "WIoU", "Precision (%)", "Recall (%)", "mAP@0.5 (%)", "Params (M)", "GFLOPs"]
    rows = []
    for i, e in enumerate(exps, 1):
        model = Path(str(e["cfg"]["model"])).stem
        cneb = "✓" if model in ("yolov5n-cneb", "terd-yolo") else ""
        ce = "✓" if model in ("yolov5n-ce", "terd-yolo") else ""
        wiou = "✓" if e["cfg"].get("loss", {}).get("box") == "wiou" else ""
        rows.append([str(i), cneb, ce, wiou, _fmt(e, "precision", seed0_only=True), _fmt(e, "recall", seed0_only=True),
                     _fmt(e, "mAP50", seed0_only=True), _cost(e, "params", "{:.6f}"), _cost(e, "gflops", "{:.1f}")])
    return header, rows


def table_attention(exps: List[Dict[str, Any]]) -> Tuple[List[str], List[List[str]]]:
    """Table 4: attention modules at the same position."""
    header = ["Model", "Precision (%)", "Recall (%)", "mAP@0.5 (%)", "mAP@0.5:0.95 (%)", "Params (M)", "GFLOPs"]
    rows = [[e["label"], _fmt(e, "precision", seed0_only=True), _fmt(e, "recall", seed0_only=True),
             _fmt(e, "mAP50", seed0_only=True), _fmt(e, "mAP50_95", seed0_only=True),
             _cost(e, "params", "{:.6f}"), _cost(e, "gflops", "{:.1f}")] for e in exps]
    return header, rows


def table_compare(exps: List[Dict[str, Any]]) -> Tuple[List[str], List[List[str]]]:
    """Table 5: comparison with other detectors (mean ± std where several seeds exist)."""
    header = ["Model", "Precision (%)", "Recall (%)", "mAP@0.5 (%)", "mAP@0.5:0.95 (%)", "Params (M)", "GFLOPs", "FPS"]
    rows = [[e["label"], _fmt(e, "precision"), _fmt(e, "recall"), _fmt(e, "mAP50"), _fmt(e, "mAP50_95"),
             _cost(e, "params", "{:.6f}"), _cost(e, "gflops", "{:.1f}"), _fmt(e, "fps", pct=False, digits=1)] for e in exps]
    return header, rows


def table_seeds(exps: List[Dict[str, Any]]) -> Tuple[List[str], List[List[str]]]:
    """Supplemental Table S2: per-seed values of every experiment run with more than one seed."""
    header = ["Model", "Seed", "Precision (%)", "Recall (%)", "mAP@0.5 (%)", "mAP@0.5:0.95 (%)"]
    rows = []
    for e in exps:
        if len(e["cfg"].get("seeds", [0])) < 2:
            continue
        for r in e["runs"]:
            s = r["summary"]
            rows.append([e["label"], str(r["seed"]), _pct(s["precision"]), _pct(s["recall"]), _pct(s["mAP50"]), _pct(s["mAP50_95"])])
    return header, rows


def significance(exps: List[Dict[str, Any]], a: str = "TERD-YOLO", b: str = "YOLO11n") -> Dict[str, Any]:
    """Welch's t-test of ``a`` against ``b`` for mAP@0.5 and mAP@0.5:0.95 (percentage points)."""
    by = {e["label"]: e for e in exps}
    out: Dict[str, Any] = {"a": a, "b": b}
    if a not in by or b not in by:
        return out
    for key in ("mAP50", "mAP50_95"):
        va = [100 * v for v in _metric_values(by[a], key)]
        vb = [100 * v for v in _metric_values(by[b], key)]
        if va and vb:
            out[key] = welch_t_test(va, vb)
    return out


def size_ap_rows(exps: List[Dict[str, Any]], models: Sequence[str]) -> List[Dict[str, Any]]:
    """COCO AP / AP_S / AP_M / AP_L of the seed-0 run of each listed model, from the same evaluation output."""
    rows = []
    by = {e["label"]: e for e in exps}
    for m in models:
        e = by.get(m)
        r0 = next((r for r in (e or {}).get("runs", []) if r["seed"] == 0), None)
        if r0 is None:
            continue
        c = r0["coco"]
        rows.append({"model": m, "AP": c["all"]["AP"], "AP_S": c["small"]["AP"], "AP_M": c["medium"]["AP"],
                     "AP_L": c["large"]["AP"], "n_small": c["small"]["n_gt"], "n_medium": c["medium"]["n_gt"],
                     "n_large": c["large"]["n_gt"], "source": str(Path(r0["run_dir"]) / "eval" / "metrics.json")})
    return rows


def per_class_rows(exps: List[Dict[str, Any]], models: Sequence[str]) -> List[Dict[str, Any]]:
    """Raw per-category AP@0.5 of the seed-0 run of each listed model (from per_class.csv)."""
    by = {e["label"]: e for e in exps}
    rows = []
    for m in models:
        e = by.get(m)
        r0 = next((r for r in (e or {}).get("runs", []) if r["seed"] == 0), None)
        if r0 is None:
            continue
        for pc in r0["per_class"]:
            rows.append({"model": m, "category": pc["category"], "AP50": pc["AP50"], "n_gt": pc["n_gt"],
                         "source": str(Path(r0["run_dir"]) / "eval" / "per_class.csv")})
    return rows


def write_dict_rows(rows: List[Dict[str, Any]], path: Union[str, Path]) -> Optional[Path]:
    """CSV with the keys of the first row as header (no file when ``rows`` is empty)."""
    if not rows:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def category_map_rows(path: Union[str, Path]) -> Tuple[List[str], List[List[str]]]:
    """Supplemental Table S1: source label to target category."""
    from .data.convert import category_map_table

    return ["Source", "Source label", "Target category"], [list(r) for r in category_map_table(path)]
