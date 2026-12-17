# Component and test index

Use this index to locate model components, training and evaluation utilities, experiment configurations, and their associated tests. Research equation, figure, and table references are retained alongside technical descriptions where applicable.

The test column identifies related checks. Run `make test` to execute the test suite.


## Model architecture and inference

| Component or workflow | Implementation | Related test |
|---|---|---|
| Task: 12-category prohibition sign detection | `terd_yolo/data/categories.py`, `configs/data/prohibition12.yaml` | `tests/test_data.py::test_synthetic_layout` |
| YOLOv5n backbone / neck / 3 heads (strides 8, 16, 32) | `terd_yolo/models/common.py`, `terd_yolo/models/yolo.py` (`Detect`, `parse_model`), `terd_yolo/models/cfg/yolov5n.yaml` | `tests/test_model.py::test_parameter_counts` |
| Box decoding, confidence = objectness x class prob., NMS | `terd_yolo/models/yolo.py::Detect.forward`, `terd_yolo/evaluation/nms.py::non_max_suppression` | `tests/test_metrics.py::test_nms` |
| TERD-YOLO architecture (Fig. 1) | `terd_yolo/models/cfg/terd-yolo.yaml` | `tests/test_model.py::test_parameter_counts[terd-yolo]` |
| CenterEffect (CE) module, 40,972 params (Fig. 2) | `terd_yolo/models/ce.py::CenterEffect` | `tests/test_model.py::test_module_parameter_counts` |
| SA-style attention unit (grouping, G = 16, 3C/G params) | `terd_yolo/models/ce.py::ShuffleAttention`, `channel_shuffle` | `tests/test_model.py::test_attention_shapes_and_shuffle` |
| Eq. (1) channel global average pooling | `ShuffleAttention.forward` (channel branch) | `tests/test_model.py::test_attention_shapes_and_shuffle` |
| Eq. (2) channel weights sigma(w_c z + b_c) | `ShuffleAttention.forward` (`cweight`, `cbias`) | same |
| Eq. (3) spatial weights sigma(w_s GN(X_s) + b_s) | `ShuffleAttention.forward` (`gn`, `sweight`, `sbias`) | same |
| CNeB module (Fig. 3), -35,648 params | `terd_yolo/models/cneb.py::CNeB` | `tests/test_model.py::test_module_parameter_counts` |
| ConvNeXt block (7x7 DW, LN, 4c MLP, GELU, layer scale, residual) | `terd_yolo/models/cneb.py::ConvNeXtBlock`, `LayerNormChannelsLast` | same |

## Loss functions and target assignment

| Component or workflow | Implementation | Related test |
|---|---|---|
| Wise-IoU v1, Eq. (4) | `terd_yolo/losses/iou.py::WiseIoU.__call__` | `tests/test_loss.py::test_wiou_v1_equals_formula` |
| R_WIoU with detached denominator, Eq. (5) | `WiseIoU.__call__` (`r_wiou`) | same |
| Wise-IoU v2, Eq. (6); running mean update | `WiseIoU` (`version='v2'`), `WiseIoU.update` | `tests/test_loss.py::test_wiou_v2_v3_and_running_mean` |
| Outlier degree beta, Eq. (7) | `WiseIoU.__call__` (`beta`) | same |
| Gradient gain r, Eq. (8); maximum at beta = 1/ln(alpha) | `WiseIoU.__call__`, `WiseIoU.gain` | `tests/test_loss.py::test_wiou_gain_peaks_at_inverse_log_alpha` |
| L_box = L_v3, Eq. (9); alpha 1.7, delta 2.7, m 0.01, init 1 | `WiseIoU`, `configs/hyp/terd.yaml` | `tests/test_loss.py::test_wiou_v2_v3_and_running_mean` |
| CIoU (baseline box loss) | `terd_yolo/losses/iou.py::ciou` | `tests/test_loss.py::test_iou_and_enclosing` |
| Composite loss, Eq. (total); obj balance 4.0/1.0/0.4; gains 0.05/1.0/0.5 | `terd_yolo/losses/detection_loss.py::DetectionLoss` | `tests/test_loss.py::test_detection_loss_backward` |
| YOLOv5 target assignment (anchor ratio < 4, neighbor cells) | `DetectionLoss.build_targets` | same |

## Data preparation and training

| Component or workflow | Implementation | Related test |
|---|---|---|
| Dataset: CCTSDB2021 + TT100K + video frames; 9,738 images | `data/README.md`, `scripts/prepare_data.py build` | `tests/test_data.py::test_category_map_and_conversion` |
| Annotation conversion (TT100K JSON, LabelImg XML -> YOLO) | `terd_yolo/data/convert.py` | same |
| Category mapping (Supplemental Table S1) | `configs/data/category_map.yaml`, `terd_yolo/reporting.py::category_map_rows` | `tests/test_pipeline.py::test_train_evaluate_tables_and_figures` |
| 90/10 random split (optionally grouped by video) | `terd_yolo/data/split.py` | `tests/test_data.py::test_splits` |
| pHash near-duplicate removal, Hamming <= 6 | `terd_yolo/data/phash.py`, `scripts/dedup_test.py` | `tests/test_data.py::test_phash_screening` |
| Letterbox to 640x640, scratch-low augmentation | `terd_yolo/data/augment.py`, `terd_yolo/data/dataset.py` | `tests/test_data.py::test_dataset_items` |
| COCO-pretrained init, name/shape transfer | `terd_yolo/utils/weights.py::transfer_matching`, `load_yolov5_state_dict`, `scripts/convert_yolov5_weights.py` | `tests/test_model.py::test_transfer_follows_layer_names` |
| Training hyperparameters (Table 2) | `configs/hyp/terd.yaml`, `configs/experiments/_default.yaml`, `terd_yolo/train.py` | `tests/test_pipeline.py::test_all_configs_load` |
| Final-epoch weights, no validation set | `terd_yolo/train.py` (saves EMA `last.pt`) | `tests/test_pipeline.py::test_train_evaluate_tables_and_figures` |

## Evaluation and benchmarking

| Component or workflow | Implementation | Related test |
|---|---|---|
| Eqs. (10)-(11) precision and recall at max mean-F1 confidence | `terd_yolo/evaluation/metrics.py::ap_per_class`, `summarize_yolo` | `tests/test_metrics.py::test_ap_per_class_perfect_and_missing` |
| Eq. (12) mAP over N_cls = 12 | `summarize_yolo` | same |
| Eq. (13) AP, 101-point interpolation | `terd_yolo/evaluation/metrics.py::compute_ap` | `tests/test_metrics.py::test_compute_ap_bounds` |
| TP matching at IoU thresholds 0.5:0.95 | `match_predictions` | `tests/test_metrics.py::test_match_predictions_one_to_one` |
| AP by object size (COCO area ranges at input res.) | `terd_yolo/evaluation/metrics.py::coco_style_ap`, `terd_yolo/data/categories.py::SIZE_RANGES` | `tests/test_metrics.py::test_coco_style_ap_by_size` |
| Eq. (14) GFLOPs | `terd_yolo/evaluation/complexity.py::count_gflops` | `tests/test_model.py::test_gflops_ordering` |
| Eq. (15) parameter count | `count_parameters` | `tests/test_model.py::test_parameter_counts` |
| Eq. (16) FPS (preprocessing + inference + NMS, warm-up 100, 3 runs) | `measure_fps`, `scripts/benchmark.py` | `tests/test_metrics.py::test_measure_fps` |

## Reporting and experiment analysis

| Component or workflow | Implementation | Related test |
|---|---|---|
| Table 1 dataset counts | `terd_yolo/reporting.py::table_dataset`, `scripts/make_tables.py` | `tests/test_pipeline.py::test_train_evaluate_tables_and_figures` |
| Table 3 ablation (8 rows) | `configs/experiments/ablation/*.yaml`, `reporting.table_ablation` | same |
| Table 4 attention comparison (SA, CA, CE) | `configs/experiments/attention/*.yaml`, `models/cfg/yolov5n-sa.yaml`, `yolov5n-ca.yaml`, `reporting.table_attention` | same |
| Table 5 detector comparison (mean +/- std over seeds) | `configs/experiments/compare/*.yaml`, `configs/experiments/terd_yolo.yaml`, `reporting.table_compare` | same |
| Welch's t-test TERD-YOLO vs YOLO11n | `terd_yolo/evaluation/stats.py::welch_t_test`, `reporting.significance` | `tests/test_metrics.py::test_stats` |
| Supplemental Table S2 per-seed values | `reporting.table_seeds` | `tests/test_pipeline.py::test_train_evaluate_tables_and_figures` |
| Fig. 4 accuracy vs GFLOPs, frontier | `scripts/plot_fig4_tradeoff.py` | same |
| Fig. 5 AP by object size | `scripts/plot_fig5_size_ap.py` (reads one evaluation output) | same |
| Fig. 6 per-category AP@0.5 | `scripts/plot_fig6_per_class.py` (reads raw per_class.csv) | same |
| Supplemental Fig. S1 training losses | `scripts/plot_figS1_losses.py` (reads results.csv) | demo |
| Raspberry Pi 4B speed test | `scripts/benchmark.py --threads 4 --n-images 200` | `tests/test_metrics.py::test_measure_fps` |

## Baseline models and runner integration

| Component or workflow | Implementation | Related test |
|---|---|---|
| Baseline YOLOv5n | `models/cfg/yolov5n.yaml`, `configs/experiments/ablation/01_baseline.yaml` | `tests/test_model.py::test_parameter_counts` |
| Baseline YOLOv5s | `models/cfg/yolov5s.yaml`, `configs/experiments/compare/yolov5s.yaml` | `tests/test_model.py::test_forward_all_models` |
| Baseline YOLOv3-tiny | `models/cfg/yolov3-tiny.yaml`, `configs/experiments/compare/yolov3_tiny.yaml` | same |
| Baseline YOLOv8n (Ultralytics) | `terd_yolo/baselines/ultralytics_models.py`, `configs/experiments/compare/yolov8n.yaml` | `tests/test_pipeline.py::test_ultralytics_models` |
| Baseline YOLO11n (Ultralytics, 3 seeds) | same, `configs/experiments/compare/yolo11n.yaml` | same |
| Baseline ETSR-YOLO | `models/cfg/etsr-yolo.yaml`, `models/attention.py::C3CA`, `configs/experiments/compare/etsr_yolo.yaml` | `tests/test_loss.py::test_four_scale_balance` |
| Uniform runner interface for all detectors | `terd_yolo/baselines/registry.py`, `terd_yolo/experiment.py` | `tests/test_pipeline.py::test_anchor_free_adapter` |

## External evaluation and data diagnostics

| Component or workflow | Implementation | Related test |
|---|---|---|
| Near-duplicate groups inside the test split, deduplicated list and data file | `terd_yolo/data/phash.py::duplicate_groups`, `scripts/dedup_test.py` | `tests/test_pipeline.py::test_dedup_and_coco_scripts` |
| COCOeval (pycocotools) on val.py / Ultralytics predictions JSON; model summary of trained checkpoints | `scripts/external_eval.py` | `tests/test_pipeline.py::test_dedup_and_coco_scripts` |
