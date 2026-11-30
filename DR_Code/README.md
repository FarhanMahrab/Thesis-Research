# LA-DRNet-Lite

**A Lightweight Lesion-Aware Framework for Diabetic Retinopathy Grading with Cross-Dataset External Validation**

Code for our BSc (CSE) thesis at American International University-Bangladesh (AIUB), Fall 2026-2027.

LA-DRNet-Lite grades diabetic retinopathy (DR) from colour fundus photographs with about **6.9 million parameters**. It works in two stages:

1. **Lesion detector (2.93 M parameters).** YOLOv8n with an extra stride-4 (P2) head. It runs on overlapping 1024-pixel tiles of a retina that has been scaled to 2048 pixels, and it finds microaneurysms (MA), haemorrhages (HE), hard exudates (EX) and soft exudates (SE).
2. **Grader (4.01 M parameters).** An EfficientNet-B0 photo grader (G0) is averaged at the decision level with an XGBoost model (G3) that reads 24 lesion-count features from the detector. The result is the final model, G2.

```mermaid
flowchart LR
    A[Fundus photo] --> B[Retina crop,<br/>scale to 2048 px]
    B --> C[Up to 9 tiles<br/>1024 px]
    C --> D[YOLOv8n + P2<br/>lesion detector]
    D --> E[24 lesion-count<br/>features]
    E --> F[G3: XGBoost]
    B --> G[512 px image]
    G --> H[G0: EfficientNet-B0]
    F --> I[G2 = average of<br/>G0 and G3]
    H --> I
    I --> J[DR grade 0-4<br/>+ referral score]
```

## Main results

Every number is the mean of three training seeds.

**Lesion detection (mAP50 on whole test images)**

| Detector | Parameters | DDR test | IDRiD test |
| --- | --- | --- | --- |
| YOLOv8n, whole image, 640 px (baseline) | 3.14 M | 0.126 | 0.263 |
| + 1024-px tiles | 3.14 M | 0.168 | 0.467 |
| **+ tiles + P2 head (final)** | **2.93 M** | **0.182** | **0.497** |
| + tiles + P2 head + SimAM | 2.93 M | 0.172 | 0.458 |
| YOLOv8l, whole image, 768 px (compute-matched) | 43.6 M | 0.144 | 0.316 |

**Referable-DR AUC: photo-only grader (G0) vs final model (G2)**

| Trained on → tested on | G0 | G2 |
| --- | --- | --- |
| DDR → DDR-test (in-domain) | 0.943 | **0.961** |
| DDR → IDRiD | 0.909 | **0.965** |
| DDR → APTOS | 0.935 | **0.958** |
| DDR → Messidor-2 | 0.943 | **0.958** |
| DDR → DeepDRiD | 0.918 | **0.957** |
| APTOS → Messidor-2 | 0.802 | **0.912** |
| APTOS → DeepDRiD | 0.916 | **0.956** |
| APTOS → IDRiD | 0.924 | **0.968** |
| APTOS → DDR-test | 0.836 | **0.914** |

G2 is significantly better than G0 in all nine conditions (paired bootstrap, 2,000 resamples, Holm correction). Trained on APTOS and tested on Messidor-2, G2 reaches a quadratic weighted kappa of 0.702. The full tables are in the `results/` folder and in Chapter 4 of the thesis.

## Repository structure

```
code/
  01_prepare_data.py      splits, duplicate and leakage checks, lesion boxes, YOLO dataset
  02_eval_detector.py     first evaluation of the whole-image baseline
  03_make_tiles.py        retina crop, scale to 2048 px, 1024-px tiles
  04_sliced_eval.py       scores every detector on the same whole test images
  05_train.py             trains a detector variant for 3 seeds (auto-resume)
  06_detect_grading.py    leakage check for grading images, runs the detector on them
  07_train_grader.py      trains G0, G1 (CNN) and G3 (XGBoost), 3 seeds (auto-resume)
  08_fusion.py            builds G2 by averaging saved probabilities, scores all models
  09_explain_figures.py   lesion boxes, heat maps, Grad-CAM, confusion matrices
  10_bootstrap_ci.py      bootstrap confidence intervals and paired tests (Holm)
  messidor2_from_hf.py    unpacks a public copy of Messidor-2 and checks its grades
  drgrading.py            shared geometry, sliced detection, heat-map and feature code
  drmodules.py            SimAM and CBAM layers for Ultralytics
  models/                 YOLOv8n-P2 model files with SimAM / CBAM
results/                  result tables (CSV) produced by the scripts
```

## Setup

1. Create an environment with Python 3.11 (for example with Anaconda).
2. Install PyTorch with CUDA from https://pytorch.org/get-started/locally/
3. Install the other packages:
   ```
   pip install -r requirements.txt
   ```

All experiments were run on one PC with an NVIDIA RTX 3060 (12 GB), a Ryzen 7 7800X3D and 32 GB of RAM, under Windows.

## Data

The datasets are **not included**. Download them from their official sources and follow each dataset's licence:

| Dataset | Source | Folder in the project |
| --- | --- | --- |
| DDR | https://github.com/nkicsl/DDR-dataset | `DDR/DDR-dataset/DDR-dataset/` |
| IDRiD | https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid | `IDRID/` (with `A. Segmentation` and `B. Disease Grading`) |
| APTOS 2019 | https://www.kaggle.com/c/aptos2019-blindness-detection | `APTOS/aptos2019-blindness-detection/` |
| Messidor-2 | https://www.adcis.net/en/third-party/messidor2/ (adjudicated grades by Krause et al., 2018) | `MESSIDOR2/` |
| DeepDRiD | https://github.com/deepdrdoc/DeepDRiD (regular fundus images) | `DEEPDRID/` |

The scripts look for the data in a project folder. By default this is `F:/drthesis`; to use another folder, set the environment variable `DRTHESIS_ROOT`. The easiest layout is to clone this repository and put the dataset folders next to `code/`. The `.gitignore` keeps them out of Git.

## How to run

Run the commands from the project folder in the order below. Scripts 01–04 can also be run in Jupyter with `%run code/<script>.py <arguments>`.

```
# 1. Data preparation and tiles
python code/01_prepare_data.py
python code/03_make_tiles.py

# 2. Detectors (3 seeds each). The baseline, tiling, P2 and YOLOv8l runs use the
#    settings of 05_train.py with Ultralytics' yolov8n / yolov8n-p2 / yolov8l models;
#    05_train.py trains the attention variants directly:
python code/05_train.py p2_simam_1024 yolov8n-p2-simam.yaml

# 3. Score every detector on the same whole test images
python code/04_sliced_eval.py baseline640 full 640
python code/04_sliced_eval.py tile1024 tiled 1024
python code/04_sliced_eval.py p2_1024 tiled 1024
python code/04_sliced_eval.py p2_simam_1024 tiled 1024
python code/04_sliced_eval.py v8l768 full 768

# 4. Run the chosen detector on all grading images
#    (optional, first: python code/messidor2_from_hf.py)
python code/06_detect_grading.py

# 5. Graders, DDR experiment and APTOS experiment
python code/07_train_grader.py ddr G0
python code/07_train_grader.py ddr G1
python code/07_train_grader.py ddr G3
python code/07_train_grader.py aptos G0
python code/07_train_grader.py aptos G3

# 6. Late fusion (G2), figures and statistics
python code/08_fusion.py
python code/08_fusion.py aptos
python code/09_explain_figures.py
python code/10_bootstrap_ci.py
```

Training scripts save a checkpoint after every epoch. If a run is interrupted (for example by a power cut), run the same command again and it continues where it stopped.

## Authors

- Mahrab Farhan (22-46983-1)
- Swapnil Kuri (22-46944-1)
- Shishir Mallik (22-49643-3)
- Abdullah Al Noman Jibon (22-46120-1)

Supervisor: Mahamodul Hasan Mahadi, Lecturer, Department of Computer Science, AIUB.

## Citation

If you use this code, please cite the thesis:

> M. Farhan, S. Kuri, S. Mallik, and A. A. N. Jibon, "LA-DRNet-Lite: A Lightweight Lesion-Aware Framework for Diabetic Retinopathy Grading with Cross-Dataset External Validation," BSc thesis, Department of Computer Science, American International University-Bangladesh, 2026.
