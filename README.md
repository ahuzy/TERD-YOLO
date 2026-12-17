# TERD-YOLO

A lightweight YOLOv5n-based detector for small traffic prohibition signs. It re-weights the stride-8 backbone features with CenterEffect (CE) attention, enlarges the receptive field of the neck with ConvNeXt-based CNeB blocks, and trains box regression with the Wise-IoU v3 loss. The changes add 5,324 parameters to YOLOv5n (1,785,477 in total for 12 categories).

## Overview

TERD-YOLO keeps the backbone, neck, and three anchor-based detection heads of YOLOv5n (strides 8, 16, 32) and changes three components:

1. **CE attention** after the second C3 block of the backbone (stride 8, 64 channels): a 3×3 and a 1×1 convolution followed by a grouped channel/spatial attention unit with G = 16 groups (40,972 parameters).
2. **CNeB blocks** replace the four C3 blocks of the neck: the C3 bottleneck becomes one ConvNeXt block (7×7 depthwise conv, LayerNorm, 4× inverted bottleneck with GELU, layer scale, residual). This saves 35,648 parameters.
3. **Wise-IoU v3** replaces CIoU as the box term of the YOLOv5 composite loss (α = 1.7, δ = 2.7, running-mean momentum 0.01). It is used only during training.

Inference, box decoding, and NMS are unchanged.

| Component | Module |
|---|---|
| CE attention (grouped channel + spatial attention unit) | `terd_yolo/models/ce.py` (`CenterEffect`, `ShuffleAttention`) |
| CNeB block (C3 + ConvNeXt block) | `terd_yolo/models/cneb.py` (`CNeB`, `ConvNeXtBlock`) |
| Wise-IoU v1 / v2 / v3 | `terd_yolo/losses/iou.py` (`WiseIoU`) |
| Composite loss and target assignment | `terd_yolo/losses/detection_loss.py` (`DetectionLoss`) |
| Network definitions (TERD-YOLO, ablations, baselines) | `terd_yolo/models/cfg/*.yaml`, parsed by `terd_yolo/models/yolo.py` |
| Alternative attention (SA, CA) | `terd_yolo/models/attention.py` |
| Metrics (P, R, mAP, COCO AP by size) | `terd_yolo/evaluation/metrics.py`, `evaluator.py` |
| Params / GFLOPs / FPS | `terd_yolo/evaluation/complexity.py` |

For development and testing, see the [component and test index](docs/mapping.md), organized by subsystem. The index also retains equation, figure, and table cross-references for research documentation.

## Data

The benchmark has 9,738 images and 19,326 instances in 12 prohibition sign categories (No Entry, No Motor Vehicles, No Trucks, No Buses, No Motorcycles, No Honking, No Parking, No Stopping, Speed Limit, No U-turn, No Left Turn, No Right Turn). The images come from three sources:

| Source | Images | Original source | License / access |
|---|---|---|---|
| CCTSDB2021 | 3,600 | Zhang et al., 2022; https://github.com/csust7zhangjm/CCTSDB2021 | Download from the dataset repository; cite the dataset publications |
| TT100K | 5,000 | Zhu et al., 2016; https://cg.cs.tsinghua.edu.cn/traffic-sign/ | CC BY-NC 2.0 (non-commercial) |
| Driving-video frames | 1,138 | 4K front-facing vehicle cameras, frames at 1920×1080 | Not redistributed; see the sampling protocol in `data/README.md` |

CCTSDB2021 images and video frames were re-annotated in the 12 categories with LabelImg; TT100K annotations are mapped with `configs/data/category_map.yaml`. The split is a 90/10 image-level random split (8,764 / 974 images). Test images within a pHash Hamming distance of 6 of any training image are dropped before evaluation (`scripts/dedup_test.py`). Step-by-step instructions and the expected folder layout are in [`data/README.md`](data/README.md).

Without the real data, everything runs on a synthetic dataset with the same layout and categories (`scripts/prepare_data.py synthetic`).

## Repository layout

```
TERD-YOLO/
├── terd_yolo/                 # Python package
│   ├── models/                # Conv/C3/SPPF blocks, CE, CNeB, SA/CA, Detect head, YAML parser
│   │   └── cfg/               # network definitions (terd-yolo, ablations, baselines)
│   ├── losses/                # CIoU, Wise-IoU v1-v3, composite detection loss
│   ├── data/                  # YOLO dataset, augmentation, synthetic data, conversion, split, pHash
│   ├── evaluation/            # NMS, metrics, single-pass evaluator, Params/GFLOPs/FPS, statistics
│   ├── baselines/             # uniform runners (native configs, Ultralytics YOLOv8n/YOLO11n)
│   ├── utils/                 # config loading, seeding, EMA, anchors, checkpoints, plot style
│   ├── train.py               # training loop
│   ├── experiment.py          # train -> evaluate -> cost for one (config, seed)
│   └── reporting.py           # result tables
├── configs/
│   ├── hyp/                   # scratch-low and the TERD-YOLO hyperparameters
│   ├── data/                  # dataset files and the category mapping
│   ├── experiments/           # main model, ablations, attention comparison, detector comparison
│   ├── groups.yaml            # which experiments feed which table
│   └── demo.yaml              # overlay for the CPU demo
├── scripts/                   # entry points: data, weights, training, evaluation, tables, figures
├── data/                      # dataset instructions; synthetic data is generated here
├── docs/mapping.md            # component and test index
├── outputs/                   # run outputs, tables, figures (created on first run)
├── tests/                     # unit and end-to-end tests
├── run_demo.sh, Makefile      # one-command demo and common tasks
└── pyproject.toml, requirements.txt, LICENSE, CITATION.cff
```

## Usage

### Quick demo

```bash
pip install -e .
bash run_demo.sh          # or: make demo
```

This generates the synthetic dataset, screens it for near-duplicates, downloads and converts the COCO-pretrained YOLOv5n weights (if offline, it trains from random initialization instead), trains YOLOv5n and TERD-YOLO for 25 epochs at 160×160 on the CPU (about two minutes in total), and writes every table to `outputs/demo/tables/` and every figure to `outputs/demo/figures/`. Experiments that were not run appear as "not run". `bash run_demo.sh full` runs every experiment of every table on the synthetic data (much longer; YOLOv8n/YOLO11n need the `ultralytics` extra).

The demo numbers come from a few minutes of training on synthetic images. They show that the pipeline works; they say nothing about relative accuracy.

### Full pipeline

```bash
# 1. data (see data/README.md), then near-duplicate screening
python scripts/prepare_data.py build --tt100k-root ... --tt100k-ids ... \
    --labelimg-images ... --labelimg-xml ... --out data/prohibition12
python scripts/dedup_test.py --data configs/data/prohibition12.yaml

# 2. COCO-pretrained weights for initialization (YOLOv5n, YOLOv5s, YOLOv3-tiny)
python scripts/convert_yolov5_weights.py --download yolov5n yolov5s yolov3-tiny

# 3. train and evaluate (use train.device=cuda:0 on a GPU)
python scripts/train.py --config configs/experiments/terd_yolo.yaml --seed 0 --set train.device=cuda:0
python scripts/evaluate.py --config configs/experiments/terd_yolo.yaml --seed 0 --set train.device=cuda:0
#    or every experiment of every table:
python scripts/run_experiments.py --group all --set train.device=cuda:0

# 4. tables and figures
python scripts/make_tables.py
python scripts/plot_fig4_tradeoff.py && python scripts/plot_fig5_size_ap.py
python scripts/plot_fig6_per_class.py && python scripts/plot_figS1_losses.py
```

`scripts/evaluate.py` runs inference once and writes, to `outputs/runs/<experiment>/seed<k>/eval/`, both `metrics.json` (P, R, mAP@0.5, mAP@0.5:0.95, COCO AP / AP_S / AP_M / AP_L, per-class AP, Params, GFLOPs, FPS) and `per_class.csv` (raw per-category values). The size and per-category figures read these files directly.

Embedded speed test (for example on a Raspberry Pi 4B CPU, FP32, four threads, 200 test images):

```bash
python scripts/benchmark.py --weights outputs/runs/terd_yolo/seed0/last.pt \
    --images data/prohibition12/images/test --n-images 200 --threads 4 --warmup 10 --runs 1
```

### Weights trained with YOLOv5 v7.0, the ETSR-YOLO code, or Ultralytics

`pip install -e ".[external]"` adds pycocotools and imagehash.

```bash
# near-duplicate screening on the actual file lists (writes test_dedup.txt and data_dedup.yaml)
python scripts/dedup_test.py --train-list lists/train.txt --test-list lists/test.txt --out dedup/

# predictions JSON (in the YOLOv5 v7.0 folder; per-class lines are printed for nc < 50)
python val.py --weights last.pt --data dedup/data_dedup.yaml --task test --img 640 \
    --conf-thres 0.001 --iou-thres 0.6 --save-json | tee val_log.txt
#   Ultralytics: yolo val model=last.pt data=dedup/data_dedup.yaml split=test imgsz=640 conf=0.001 iou=0.6 save_json=True

# COCOeval on that JSON: AP, AP_S, AP_M, AP_L from one evaluation (areas at the 640 input)
python scripts/external_eval.py coco --images dedup/test_dedup.txt --pred runs/val/exp/last_predictions.json --out coco_eval/

# model summary line of a trained checkpoint (unfused, as at training start, and fused)
python scripts/external_eval.py summary --repo /path/to/yolov5 --weights last.pt
```

### Configs

Experiment configs inherit from `configs/experiments/_default.yaml` through `_base_` and change only what differs:

| Config | Model | Box loss | Seeds |
|---|---|---|---|
| `experiments/terd_yolo.yaml` | `terd-yolo` | Wise-IoU v3 | 0, 1, 2 |
| `experiments/ablation/01_baseline.yaml` … `08_full.yaml` | YOLOv5n ± CNeB ± CE | CIoU / Wise-IoU v3 | 0 |
| `experiments/attention/yolov5n_sa.yaml`, `yolov5n_ca.yaml` | SA or CA at the CE position | CIoU | 0 |
| `experiments/compare/*.yaml` | YOLOv3-tiny, YOLOv5s, YOLOv8n, YOLO11n, ETSR-YOLO-style | as released | 0 (YOLO11n: 0, 1, 2) |

Any value can be overridden from the command line, for example `--set train.epochs=50 train.device=cuda:0`, or with an overlay file (`--overlay configs/demo.yaml`). `--data synthetic|real` switches the dataset. Training uses SGD (lr0 0.01, final factor 0.17, momentum 0.937), 150 epochs, batch size 16, 640×640 letterboxed inputs, and the scratch-low augmentation. There is no validation set, and the weights of the final epoch (EMA) are evaluated.

YOLOv8n and YOLO11n are trained with the Ultralytics package (`pip install -e ".[ultralytics]"`) and evaluated with the same evaluator and NMS as the other detectors. The published ETSR-YOLO code is at https://github.com/cbrook16/ETSR-YOLO (GPL-3.0). `compare/etsr_yolo.yaml` builds an ETSR-YOLO-style network from this package's modules, and weights trained with the released code can be scored with `scripts/evaluate.py --weights`.

### Pretrained weights

Initialization uses the COCO-pretrained YOLOv5 checkpoints published by Ultralytics (AGPL-3.0). These checkpoints are not redistributed here. `scripts/convert_yolov5_weights.py` downloads them and stores plain state dicts under `weights/`. Tensors whose names and shapes match are transferred, and new modules and the 12-category head start from random initialization.

## Dependencies

- Python ≥ 3.9, PyTorch ≥ 1.12, torchvision, NumPy, SciPy, OpenCV, PyYAML, pandas, Matplotlib
- `pip install -e .` (or `pip install -r requirements.txt`); `pip install -e ".[dev]"` adds pytest and coverage; `pip install -e ".[ultralytics]"` adds the YOLOv8n/YOLO11n baselines (Ultralytics 8.3.x; 8.4 keeps the 80-class head width when fine-tuning from COCO weights, which changes the parameter count)
- The demo and tests run on a CPU. Full training at 640×640 expects a CUDA GPU; the documented benchmark environment was PyTorch 1.12.1, CUDA 11.3, and an RTX 3060.
- `make test` runs the test suite.

## Results

Reported results on the 12-category prohibition sign benchmark (deduplicated test set: 950 images, 1,874 instances); numbers depend on data access and hardware. Values for YOLO11n and TERD-YOLO are reported as mean ± standard deviation over three seeds; the other models were trained once. FPS is reported on an RTX 3060 at batch size 1, FP32.

| Model | Precision (%) | Recall (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) | Params (M) | GFLOPs | FPS |
|---|---|---|---|---|---|---|---|
| YOLOv5n | 74.31 | 48.76 | 61.82 | 36.42 | 1.780153 | 4.1 | 118.4 |
| YOLOv8n | 81.34 | 64.73 | 69.58 | 42.36 | 3.013188 | 8.2 | 121.3 |
| YOLO11n | 83.25 ± 0.36 | 67.13 ± 0.31 | 71.06 ± 0.30 | 44.41 ± 0.26 | 2.592180 | 6.5 | 125.6 |
| TERD-YOLO | 85.83 ± 0.66 | 68.83 ± 0.54 | 72.94 ± 0.64 | 45.43 ± 0.45 | 1.785477 | 4.4 | 108.7 |

Reported speed on a Raspberry Pi 4B CPU (FP32 PyTorch, 640×640, four threads, preprocessing to NMS, 200 test images): 2.1 FPS for TERD-YOLO and 2.4 FPS for YOLOv5n.

## License

MIT (see `LICENSE`). Third-party datasets and pretrained weights keep their own licenses.

## Citation

See `CITATION.cff`.
