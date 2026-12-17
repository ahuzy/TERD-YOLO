# Data

## Expected layout

```
data/prohibition12/
├── images/train/*.jpg      labels/train/*.txt
├── images/test/*.jpg       labels/test/*.txt
├── train_images.txt, test_images.txt      # written by scripts/prepare_data.py build
├── near_duplicates.csv                    # written by scripts/dedup_test.py
└── near_duplicates_summary.json
```

Labels use the YOLO format: one line per sign, `class x_center y_center width height`, normalized to [0, 1]. Class ids follow `configs/data/prohibition12.yaml`:

| id | Category | id | Category |
|---|---|---|---|
| 0 | No Entry | 6 | No Parking |
| 1 | No Motor Vehicles | 7 | No Stopping |
| 2 | No Trucks | 8 | Speed Limit |
| 3 | No Buses | 9 | No U-turn |
| 4 | No Motorcycles | 10 | No Left Turn |
| 5 | No Honking | 11 | No Right Turn |

Speed limit signs are counted as prohibition signs, following the Chinese road sign standard.

## Sources

### CCTSDB2021 (3,600 images)

- Original source: J. Zhang et al., "CCTSDB 2021: a more comprehensive traffic sign detection benchmark", *Human-centric Computing and Information Sciences*, 2022.
- Download: https://github.com/csust7zhangjm/CCTSDB2021 (Google Drive and Baidu links on that page).
- Terms: the repository asks users to cite the dataset publications; it does not state a separate license.
- CCTSDB2021 groups all prohibition signs into one "prohibitory" class, so the selected images were re-annotated in the 12 categories with LabelImg (Pascal VOC XML). A second annotator independently checked 20% of the annotations, and disagreements in category or box were resolved jointly.

### TT100K (5,000 images, 2048×2048)

- Original source: Z. Zhu, D. Liang, S. Zhang, X. Huang, B. Li, S. Hu, "Traffic-sign detection and classification in the wild", CVPR 2016.
- Download: https://cg.cs.tsinghua.edu.cn/traffic-sign/ (`data.zip` with `annotations.json`).
- License: CC BY-NC 2.0 (non-commercial use).
- TT100K annotates individual sign types. The codes of the 12 categories are mapped in `configs/data/category_map.yaml`; `pl*` collects all speed limit codes. Check the mapping against your copy of the annotations.

### Driving-video frames (1,138 images, 1920×1080)

- Frames extracted from footage recorded by 4K front-facing vehicle cameras during normal driving and shared on Chinese video platforms. The footage covers different road types, cities, and regions.
- The frames are not redistributed. Sampling protocol: keep frames that contain at least one prohibition sign, save them at 1920×1080, annotate them in the 12 categories with LabelImg (same procedure as CCTSDB2021), and record the source video of every frame in `sources.csv` (`image,source,group`, with the video id as `group`).
- Adjacent frames can be nearly identical. The default split is image-level, as for the other sources; `--group-by-video` keeps every video in a single split, and `scripts/dedup_test.py` removes test frames that are near-duplicates of training images.

## Building the dataset

```bash
python scripts/prepare_data.py build \
    --tt100k-root /path/to/tt100k --tt100k-ids data/lists/tt100k_ids.txt \
    --labelimg-images /path/to/cctsdb_and_video_images --labelimg-xml /path/to/labelimg_xml \
    --sources data/lists/sources.csv --out data/prohibition12
python scripts/dedup_test.py --data configs/data/prohibition12.yaml
```

The build step converts annotations, keeps only the 12 categories and only images with at least one sign, splits 90/10 with seed 0, and copies files into the layout above. `dedup_test.py` computes a 64-bit pHash for every image and lists the test images within a Hamming distance of 6 of any training image in `near_duplicates.csv`. Evaluation drops these images (`eval.exclude_file` in `configs/experiments/_default.yaml`). It also reports near-duplicate pairs inside the test split (`near_duplicates_within_test.csv`) and the counts (`near_duplicates_summary.json`).

## Image lists of the compiled subset

Put these files in `data/lists/`; they are read by `scripts/prepare_data.py build`.
Files read by `scripts/prepare_data.py build`:

| File | Format | Content |
|---|---|---|
| `tt100k_ids.txt` | one TT100K image id per line | the 5,000 TT100K images that were kept |
| `cctsdb2021_images.txt` | one file name per line | the 3,600 CCTSDB2021 images that were kept |
| `sources.csv` | `image,source,group` | source of every image (`tt100k`, `cctsdb2021`, `video`) and, for video frames, the video id |

The build step writes `train_images.txt` and `test_images.txt` next to the dataset; copy them here to fix the split.

## Synthetic data

`python scripts/prepare_data.py synthetic` writes `data/synthetic/` with the same layout, categories, and file formats: street-like backgrounds with 1–4 circular signs per image, sizes drawn so that most signs are small at the network input, a `sources.csv` with synthetic video ids, and two test images that are near-copies of training images. It is used by the demo and the tests and is not committed to version control.
