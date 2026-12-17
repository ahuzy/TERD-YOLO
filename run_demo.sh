#!/usr/bin/env bash
# One-command demo on synthetic data (CPU, about two minutes).
#   bash run_demo.sh          quick demo: YOLOv5n vs TERD-YOLO, all tables and figures
#   bash run_demo.sh full     every experiment of every table (longer)
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-quick}"
PY="${PYTHON:-python}"
OUT=outputs/demo
EXTRA=()

echo "== Synthetic demo data; numbers are illustrative only. =="
$PY scripts/prepare_data.py synthetic --out data/synthetic --force
$PY scripts/dedup_test.py --data configs/data/synthetic.yaml

WEIGHTS=(yolov5n)
[ "$MODE" = "full" ] && WEIGHTS=(yolov5n yolov5s yolov3-tiny)
if ! $PY scripts/convert_yolov5_weights.py --download "${WEIGHTS[@]}"; then
  echo "Pretrained weights unavailable (offline?); training from random initialization." >&2
  EXTRA=(--set pretrained=null)
fi

if [ "$MODE" = "full" ]; then
  $PY scripts/run_experiments.py --group all --overlay configs/demo.yaml "${EXTRA[@]}"
else
  $PY scripts/run_experiments.py --group compare --only ablation_01_baseline terd_yolo --overlay configs/demo.yaml "${EXTRA[@]}"
fi

$PY scripts/make_tables.py --overlay configs/demo.yaml --out "$OUT"
$PY scripts/plot_fig4_tradeoff.py --out "$OUT"
$PY scripts/plot_fig5_size_ap.py --out "$OUT"
$PY scripts/plot_fig6_per_class.py --out "$OUT"
$PY scripts/plot_figS1_losses.py --overlay configs/demo.yaml --out "$OUT"
echo
cat "$OUT/tables/table5_compare.md"
echo
echo "Tables: $OUT/tables   Figures: $OUT/figures"
echo "Synthetic demo data; numbers are illustrative only."
