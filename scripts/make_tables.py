"""Build all result tables from the run outputs (markdown + CSV in <out>/tables).

Tables: dataset (Table 1), hyperparameters (Table 2), ablation (Table 3), attention modules
(Table 4), detector comparison (Table 5), per-seed values and Welch's t-test (Table S2), and
the category mapping (Table S1). Also writes the data behind Figs. 5 and 6.

Example:
    python scripts/make_tables.py
    python scripts/make_tables.py --overlay configs/demo.yaml --out outputs/demo
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from _common import ROOT, SYNTHETIC_NOTE, is_synthetic

from terd_yolo import reporting as rp
from terd_yolo.experiment import exclusion_list, prepare_config
from terd_yolo.utils import setup_logging

SIZE_MODELS = ["YOLOv5n", "YOLOv8n", "YOLO11n", "TERD-YOLO"]
CLASS_MODELS = ["YOLOv5n", "TERD-YOLO"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--overlay", action="append", default=[])
    p.add_argument("--data", choices=["synthetic", "real"], default=None)
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    setup_logging()
    main_cfg = prepare_config(ROOT / "configs/experiments/terd_yolo.yaml", a.overlay, data=a.data)
    out = ROOT / a.out / "tables"
    runs_root = main_cfg["out_root"]
    note = SYNTHETIC_NOTE if is_synthetic(main_cfg) else ""

    h, r = rp.table_dataset(main_cfg["data"], exclusion_list(main_cfg))
    rp.write_table(r, h, out / "table1_dataset", note)
    h, r = rp.table_hyperparameters(main_cfg)
    rp.write_table(r, h, out / "table2_hyperparameters")
    abl = rp.load_group("ablation", runs_root, overlays=a.overlay)
    h, r = rp.table_ablation(abl)
    rp.write_table(r, h, out / "table3_ablation", note + " Single training run (seed 0).")
    att = rp.load_group("attention", runs_root, overlays=a.overlay)
    h, r = rp.table_attention(att)
    rp.write_table(r, h, out / "table4_attention", note + " Single training run (seed 0).")
    cmp_ = rp.load_group("compare", runs_root, overlays=a.overlay)
    h, r = rp.table_compare(cmp_)
    rp.write_table(r, h, out / "table5_compare", note + " Mean ± sample std where several seeds were run.")
    h, r = rp.table_seeds(cmp_)
    rp.write_table(r, h, out / "tableS2_seeds", note)
    sig = rp.significance(cmp_)
    (out / "tableS2_welch_test.json").write_text(json.dumps(sig, indent=2))
    h, r = rp.category_map_rows(ROOT / "configs/data/category_map.yaml")
    rp.write_table(r, h, out / "tableS1_category_map")

    rp.write_dict_rows(rp.size_ap_rows(cmp_, SIZE_MODELS), out / "fig5_size_ap.csv")
    rp.write_dict_rows(rp.per_class_rows(cmp_, CLASS_MODELS), out / "fig6_per_class_ap50.csv")
    tradeoff = []
    for e in cmp_:
        if not e["runs"] or "cost" not in e["runs"][0]:
            continue
        m50 = [x["summary"]["mAP50"] for x in e["runs"]]
        tradeoff.append({"model": e["label"], "mAP50": sum(m50) / len(m50), "gflops": e["runs"][0]["cost"]["gflops"],
                         "params": e["runs"][0]["cost"]["params"], "n_seeds": len(m50)})
    rp.write_dict_rows(tradeoff, out / "fig4_tradeoff.csv")
    if note:
        logging.info(SYNTHETIC_NOTE)
    logging.info("Tables written to %s", out)


if __name__ == "__main__":
    main()
