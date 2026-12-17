"""End-to-end: config resolution, training, evaluation, cost, tables, figures, and the real-data layout."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from terd_yolo import reporting as rp
from terd_yolo.baselines import AnchorFreeAdapter, get_runner, ultralytics_available
from terd_yolo.experiment import exclusion_list, prepare_config, run_dir, run_experiment
from terd_yolo.experiment import test_image_list as list_test_images
from terd_yolo.utils.anchors import best_possible_recall, check_anchors, kmean_anchors, label_wh
from terd_yolo.utils.config import load_config, parse_overrides
from terd_yolo.utils.seed import set_seed

ROOT = Path(__file__).resolve().parents[1]


def test_all_configs_load():
    for p in sorted((ROOT / "configs" / "experiments").rglob("*.yaml")):
        cfg = prepare_config(p)
        assert {"name", "model", "train", "hyp"} <= set(cfg) or p.name == "_default.yaml"
    groups = yaml.safe_load((ROOT / "configs" / "groups.yaml").read_text())
    assert len(groups["ablation"]) == 8 and len(groups["attention"]) == 4 and len(groups["compare"]) == 7
    hyp = load_config("configs/hyp/terd.yaml")
    assert hyp["lrf"] == 0.17 and hyp["lr0"] == 0.01 and hyp["momentum"] == 0.937
    assert parse_overrides(["train.epochs=5", "pretrained=null"]) == {"train": {"epochs": 5}, "pretrained": None}
    cfg = prepare_config("configs/experiments/terd_yolo.yaml", data="synthetic")
    assert cfg["data"].endswith("synthetic.yaml")


def test_train_evaluate_tables_and_figures(tiny_cfg, tmp_path):
    set_seed(0, deterministic=True)
    res = run_experiment(tiny_cfg, seed=0)
    out = run_dir(tiny_cfg, 0)
    assert (out / "last.pt").exists() and (out / "results.csv").exists()
    m = json.loads((out / "eval" / "metrics.json").read_text())
    assert set(m["coco"]) == {"all", "small", "medium", "large"}
    assert m["cost"]["params"] == 1_785_477 and m["cost"]["fps"] > 0
    assert len(m["per_class"]) == 12 and (out / "eval" / "per_class.csv").exists()
    # reuse weights
    run_experiment(tiny_cfg, seed=0, skip_existing=True, benchmark=False)

    exps = [rp.load_runs("configs/experiments/terd_yolo.yaml", tiny_cfg["out_root"])]
    exps[0]["cfg"]["seeds"] = [0, 1]
    for builder in (rp.table_compare, rp.table_attention, rp.table_ablation, rp.table_seeds):
        h, rows = builder(exps)
        assert rows and len(rows[0]) == len(h)
        rp.write_table(rows, h, tmp_path / "tables" / builder.__name__, "note")
    h, rows = rp.table_dataset(tiny_cfg["data"], ["syn_test_dup_00.jpg"])
    assert rows[-1][0] == "Total"
    h, rows = rp.table_hyperparameters(tiny_cfg)
    assert rows[1] == ["Final learning-rate factor", "0.17"]
    h, rows = rp.category_map_rows("configs/data/category_map.yaml")
    assert len(rows) == 24
    assert rp.significance(exps)["a"] == "TERD-YOLO"

    tables = tmp_path / "out" / "tables"
    rp.write_dict_rows(rp.size_ap_rows(exps, ["TERD-YOLO"]), tables / "fig5_size_ap.csv")
    rp.write_dict_rows(rp.per_class_rows(exps, ["TERD-YOLO"]), tables / "fig6_per_class_ap50.csv")
    rp.write_dict_rows([{"model": "TERD-YOLO", "mAP50": 0.5, "gflops": 4.6, "params": 1785477, "n_seeds": 1},
                        {"model": "YOLOv5n", "mAP50": 0.4, "gflops": 4.2, "params": 1780153, "n_seeds": 1}], tables / "fig4_tradeoff.csv")
    assert rp.write_dict_rows([], tables / "empty.csv") is None
    rel = tmp_path / "out"
    for script in ("plot_fig4_tradeoff.py", "plot_fig5_size_ap.py", "plot_fig6_per_class.py"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--out", str(rel)], check=True, cwd=ROOT)
    for n in (4, 5, 6):
        assert (rel / "figures" / f"fig{n}.pdf").exists()


def test_exclusion_and_image_list(tiny_cfg, tiny_data):
    (tiny_data / "excl.csv").write_text("test_image,nearest_train_image,hamming_distance\nsyn_test_dup_00.jpg,a.jpg,0\n")
    cfg = dict(tiny_cfg, eval={"exclude_file": str(tiny_data / "excl.csv")})
    assert exclusion_list(cfg) == ["syn_test_dup_00.jpg"]
    assert exclusion_list(dict(tiny_cfg, eval={"exclude_file": str(tiny_data / "missing.csv")})) == []
    assert len(list_test_images(tiny_cfg)) == 7


def test_real_data_layout(tiny_data, tmp_path):
    """Synthetic files saved under the real-data folder name train and evaluate through --data real."""
    real = tmp_path / "prohibition12"
    shutil.copytree(tiny_data / "images", real / "images")
    shutil.copytree(tiny_data / "labels", real / "labels")
    data_yaml = yaml.safe_load((ROOT / "configs/data/prohibition12.yaml").read_text())
    data_yaml["path"] = str(real)
    (tmp_path / "real.yaml").write_text(yaml.safe_dump(data_yaml))
    cfg = prepare_config("configs/experiments/ablation/01_baseline.yaml", data="real", overrides={
        "data_real": str(tmp_path / "real.yaml"), "pretrained": None, "out_root": str(tmp_path / "runs"),
        "train": {"epochs": 1, "batch": 4, "imgsz": 64, "workers": 0, "min_warmup_iters": 1},
        "eval": {"exclude_file": None}, "benchmark": {"fps": False}})
    res = run_experiment(cfg, 0)
    assert res["n_images"] == 7 and res["cost"]["params"] == 1_780_153


def test_missing_pretrained_message(tiny_cfg):
    cfg = dict(tiny_cfg, pretrained="weights/not_there.pt")
    with pytest.raises(FileNotFoundError, match="convert_yolov5_weights"):
        run_experiment(cfg, 0)


def test_anchor_check():
    import numpy as np
    from terd_yolo.models import build_model

    m = build_model("yolov5n")
    labels = [np.array([[0, 0.5, 0.5, 0.01, 0.01]] * 3, np.float32)] * 20
    wh = label_wh(labels, [(320, 320)] * 20, 160)
    assert wh.shape == (60, 2)
    rng = np.random.default_rng(0)
    wide = np.abs(rng.normal(3, 1, (200, 2))) + 2
    assert kmean_anchors(wide, 9).shape == (9, 2)
    assert 0 <= best_possible_recall(np.array([[100.0, 100.0]]), wide) < 0.5
    labels = [np.c_[np.zeros(10), rng.uniform(0.2, 0.8, (10, 2)), rng.uniform(0.01, 0.04, (10, 2))].astype(np.float32) for _ in range(20)]
    bpr = check_anchors(m, labels, [(640, 640)] * 20, 640)
    assert bpr > 0.9


def test_anchor_free_adapter():
    class Dummy(torch.nn.Module):
        def forward(self, x):
            return (torch.rand(x.shape[0], 4 + 12, 10), None)

    out = AnchorFreeAdapter(Dummy())(torch.zeros(2, 3, 32, 32))
    assert out.shape == (2, 10, 17) and torch.all(out[..., 4] == 1)
    assert get_runner({"framework": "native"}).__class__.__name__ == "NativeRunner"
    with pytest.raises(ValueError):
        get_runner({"framework": "other"})


@pytest.mark.skipif(not ultralytics_available(), reason="optional dependency 'ultralytics' not installed")
def test_ultralytics_models(tmp_path, tiny_data_yaml):
    from terd_yolo.baselines.ultralytics_models import build_ultralytics_net, write_ultralytics_data_yaml

    for name, expected in (("yolov8n.yaml", 3_013_188), ("yolo11n.yaml", 2_592_180)):
        net = build_ultralytics_net(name, nc=12).eval()
        assert sum(p.numel() for p in net.parameters()) == expected
        out = AnchorFreeAdapter(net)(torch.zeros(1, 3, 64, 64))
        assert out.shape[-1] == 17
    y = yaml.safe_load(write_ultralytics_data_yaml(str(tiny_data_yaml), tmp_path / "u.yaml").read_text())
    assert y["val"] == y["test"] and len(y["names"]) == 12
    assert get_runner({"framework": "ultralytics"}).__class__.__name__ == "UltralyticsRunner"


def test_dedup_and_coco_scripts(tiny_data, tmp_path):
    """dedup_test.py writes the deduplicated list; external_eval.py coco scores perfect predictions as 1.0."""
    pytest.importorskip("pycocotools")
    import cv2
    from terd_yolo.data.dataset import img_to_label_path, read_labels

    out = tmp_path / "dedup"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "dedup_test.py"), "--data", str(tiny_data / "data.yaml"), "--out", str(out)],
                   check=True, cwd=ROOT, capture_output=True)
    summary = json.loads((out / "near_duplicates_summary.json").read_text())
    assert summary["1_test_images_near_duplicate_of_train"] == 1 and summary["dedup_test_images"] == 6
    assert yaml.safe_load((out / "data_dedup.yaml").read_text())["test"].endswith("test_dedup.txt")
    preds = []
    for line in (out / "test_dedup.txt").read_text().split():
        img = Path(line)
        h, w = cv2.imread(line).shape[:2]
        for c, xc, yc, bw, bh in read_labels(img_to_label_path(img)):
            preds.append({"image_id": img.stem, "category_id": int(c) + 1, "score": 0.9,
                          "bbox": [float((xc - bw / 2) * w), float((yc - bh / 2) * h), float(bw * w), float(bh * h)]})
    (tmp_path / "pred.json").write_text(json.dumps(preds))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "external_eval.py"), "coco", "--images", str(out / "test_dedup.txt"),
                        "--pred", str(tmp_path / "pred.json"), "--out", str(tmp_path / "coco")], check=True, cwd=ROOT,
                       capture_output=True, text=True)
    assert "prediction category base: 1" in r.stdout and "Average Precision" in r.stdout
    stats = json.loads((tmp_path / "coco" / "cocoeval_stats.json").read_text())
    assert stats["AP"] == pytest.approx(1.0) and stats["AP50"] == pytest.approx(1.0)
