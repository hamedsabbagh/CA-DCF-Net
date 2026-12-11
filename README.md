# CA-DCF-Net: A Dual-Stream Dynamic Framework for Resolving Small and Subtle Thoracic Abnormalities

Official reference implementation of **CA-DCF-Net** — a dual-stream chest radiograph object detection framework combining a structure-preserving **YOLOv11s** baseline (**Stream I / M1**) with a texture-aware **Context-Aware Dynamic Compositional Filter (CA-DCF)** expert (**Stream II / M2**) fused via calibrated Class-Aware Global Non-Maximum Suppression (**M3**).

---

## Repository Structure

```text
CA-DCF-Net/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── ultralytics/
│   └── nn/
│       ├── tasks.py                             # Patched Ultralytics v8.3.162 model parser (CADCF registered)
│       └── modules/
│           ├── __init__.py                      # Exports CADCF in ultralytics.nn.modules
│           └── ca_dcf.py                        # CoordinateAttention, AttentionGeneratorWithCA, CADCF (Gabor init)
├── configs/
│   ├── yolo11s_New_CADCF_four_concat.yaml       # CA-DCF-Net architecture (195 layers, 8.49M unfused / 8.48M fused, K=8)
│   ├── vindr_dataset.yaml                       # VinDr-CXR 14-class dataset configuration
│   ├── stream1_m1_args.yaml                     # Stream I (M1) training hyperparameters (150 epochs)
│   └── stream2_m2_args.yaml                     # Stream II (M2) training hyperparameters (200 epochs)
├── data/
│   ├── preprocess_vindr_clahe.py                # CLAHE enhancement (Section 4.1) & width/height DS.csv builder
│   └── prepare_vindr_splits.py                  # Disjoint image-level split (10,500/1,500/3,000) & YOLO label export
├── scripts/
│   ├── train_m1_baseline.py                     # Multi-seed Stream I (M1) training script
│   └── train_m2_cadcf.py                        # Multi-seed Stream II (M2) training script
├── eval/
│   ├── dual_stream_inference.py                 # Dual-stream late fusion (M3: multi_label=True, tau_iou=0.60, s_conf=0.13)
│   ├── chestxdet_label_mapping.json             # 13-class ChestX-Det <-> 14-class VinDr-CXR 9-category mapping
│   ├── chestxdet_harmonized_eval.py             # Nine-category zero-shot ChestX-Det & VinDr-CXR AP@0.5 evaluator
│   └── paired_bootstrap_ci.py                   # Paired image-level percentile bootstrap 95% CIs (B=1,000, seed=0)
└── tests/
    ├── test_m1_m2_smoke.py                      # Architecture, parameter count (8.49M/8.48M), Gabor gradient & seed checks
    └── test_eval_ultralytics_parity.py          # Direct numerical parity checks against Ultralytics v8.3.162
```

---

## 1. Environment Setup

Create a Python environment (Python 3.10+ with CUDA-enabled PyTorch) and install the pinned dependencies:

```bash
pip install -r requirements.txt
```

### Applying the CA-DCF Module Patch to Ultralytics `v8.3.162`

Copy the three custom module/registration files into your installed `ultralytics==8.3.162` package (or run from a local editable clone of Ultralytics `v8.3.162`):

```bash
ULTRA_DIR=$(python -c "import ultralytics, pathlib; print(pathlib.Path(ultralytics.__file__).parent)")
cp ultralytics/nn/modules/ca_dcf.py     "$ULTRA_DIR/nn/modules/ca_dcf.py"
cp ultralytics/nn/modules/__init__.py   "$ULTRA_DIR/nn/modules/__init__.py"
cp ultralytics/nn/tasks.py              "$ULTRA_DIR/nn/tasks.py"
```

Verify the installation, exact parameter count (`8,488,498` unfused / `8.49M`, corresponding to `8.48M` after Conv+BN fusion as reported in Tables 3 and 5), trainable Gabor-initialized basis filters, and Ultralytics `v8.3.162` evaluation parity:

```bash
python tests/test_m1_m2_smoke.py
python tests/test_eval_ultralytics_parity.py
```

---

## 2. Dataset Preparation

### Internal Benchmark: VinDr-CXR (14 Classes + Explicit `No finding`)

1. Obtain the VinDr-CXR dataset directly from PhysioNet under the **PhysioNet Credentialed Health Data License 1.5.0** (Nguyen et al., *Scientific Data*, 2022) and convert the 15,000 DICOM radiographs to PNG.
2. Apply CLAHE contrast enhancement (`clipLimit=2.0`, `tileGridSize=(8, 8)`, Section 4.1) and enrich the raw PhysioNet `train.csv` (which omits image pixel dimensions) with extracted `width` and `height` columns to produce `DS.csv`:

```bash
python data/preprocess_vindr_clahe.py \
  --input-images /path/to/raw_vindr_pngs \
  --output-images data/VinDr-CXR/images \
  --raw-csv /path/to/physionet_train.csv \
  --output-csv data/VinDr-CXR/DS.csv
```

*(CLAHE is computed deterministically and independently on each radiograph, introducing zero cross-image or cross-split data leakage when applied offline prior to partitioning. If your PNG radiographs are already preprocessed or if you prefer to apply CLAHE only during training, pass `--skip-clahe` to extract `width` and `height` into `DS.csv` without modifying images. Explicit `No finding` rows with `class_id = 14` must be preserved.)*

3. Generate the strictly disjoint image-level splits (`10,500` train / `1,500` validation / `3,000` held-out test) and unmerged YOLO `.txt` labels:

```bash
python data/prepare_vindr_splits.py --csv data/VinDr-CXR/DS.csv --seed 0
```

4. Configure Ultralytics `DATASETS_DIR` from the repository root so `configs/vindr_dataset.yaml` resolves `./data/VinDr-CXR` cleanly (or set an absolute `path:` in `configs/vindr_dataset.yaml`):

```bash
yolo settings datasets_dir=$(pwd)
```

### External Zero-Shot Benchmark: ChestX-Det (13 Classes, `N = 553` Test Radiographs)

Obtain the official 13-class **ChestX-Det** test images and `ChestX_Det_test.json` (`file_name`, `syms`, `boxes`) from the official Deepwise AI Lab repository. The harmonization taxonomy mapping 13 ChestX-Det categories and 14 VinDr-CXR categories onto 9 compatible evaluation categories (retaining all 553 test radiographs without merging remapped `Nodule/Mass` boxes) is defined in `eval/chestxdet_label_mapping.json`.

---

## 3. Training Stream I (M1) and Stream II (M2)

Both streams train at `1024 x 1024` with `AdamW` (`lr0=0.0005`, `lrf=0.01`, `batch=12`, `patience=60`, `box=7.5`, `cls=1.5`, `dfl=1.5`).

**Primary reference run (`seed = 0`):**

```bash
python scripts/train_m1_baseline.py
python scripts/train_m2_cadcf.py
```

**Three-seed replication (`seed ∈ {0, 42, 123}`):**

```bash
python scripts/train_m1_baseline.py --seeds 0 42 123
python scripts/train_m2_cadcf.py    --seeds 0 42 123
```

---

## 4. Dual-Stream Inference (M3) & Evaluation

### Step 1 — Run Dual-Stream Inference (M1, M2, and Fused M3)

Stage 1 executes per-stream multi-label inference (`multi_label=True`, matching Ultralytics `DetectionValidator` for multi-label thoracic radiographs; `conf=0.001`, `iou=0.70`, `max_det=300`). Stage 2 applies Class-Aware Global NMS at `tau_iou = 0.60` (Algorithm 2). Confidence-ranked predictions down to `conf_floor = 0.001` are exported for AP/mAP evaluation (`m3_predictions_for_map.json`), while the calibrated operating threshold `s_conf = 0.13` is applied exclusively for operating-point Precision, Recall, F1-Score, and final detections (`m3_predictions_operating_point.json`):

```bash
python eval/dual_stream_inference.py \
  --m1-weights runs/ca_dcf_net/M1_YOLOv11s_Baseline_1024_seed0/weights/best.pt \
  --m2-weights runs/ca_dcf_net/M2_CADCF_TextureExpert_1024_seed0/weights/best.pt \
  --images /path/to/chestxdet_test_images \
  --output-dir eval_outputs/chestxdet \
  --tau-iou 0.60 \
  --conf-floor 0.001 \
  --sconf 0.13 \
  --key-by-filename
```

### Step 2 — Nine-Category Harmonized External Evaluation (ChestX-Det)

```bash
python eval/chestxdet_harmonized_eval.py \
  --gt-json /path/to/ChestX_Det_test.json \
  --predictions-json eval_outputs/chestxdet/m3_predictions_for_map.json \
  --mapping eval/chestxdet_label_mapping.json \
  --output-json eval_outputs/chestxdet/m3_harmonized_metrics.json
```

### Step 3 — Paired Image-Level Percentile Bootstrap 95% CIs (`B = 1,000`, `seed = 0`)

`eval/paired_bootstrap_ci.py` reproduces the paired external ChestX-Det bootstrap CIs (Table 8) and also supports `--dataset vindr` for computing paired internal CIs when re-running the full training and inference pipeline.

```bash
# External ChestX-Det (9 harmonized categories, N = 553)
python eval/paired_bootstrap_ci.py \
  --dataset chestxdet \
  --gt-json /path/to/ChestX_Det_test.json \
  --m1-preds eval_outputs/chestxdet/m1_predictions.json \
  --m3-preds eval_outputs/chestxdet/m3_predictions_for_map.json \
  --replicates 1000 --seed 0 \
  --output-json eval_outputs/chestxdet/paired_bootstrap_m3_vs_m1.json

# Internal VinDr-CXR (14 categories, N = 3,000)
python eval/paired_bootstrap_ci.py \
  --dataset vindr \
  --vindr-csv data/VinDr-CXR/DS.csv \
  --vindr-test-ids splits/test_ids.txt \
  --m1-preds eval_outputs/vindr/m1_predictions.json \
  --m3-preds eval_outputs/vindr/m3_predictions_for_map.json \
  --replicates 1000 --seed 0 \
  --output-json eval_outputs/vindr/paired_bootstrap_m3_vs_m1.json
```

---

## 5. Pretrained Weights & Clinical Safety Policy

This software is intended strictly for **academic research and methodological reproducibility**. To prevent unvalidated clinical or diagnostic deployment, pretrained binary model weights (`.pt` checkpoints) are **not** redistributed in this repository. All custom architectural definitions, Gabor filter initialization routines, training hyperparameter configurations, dual-stream late-fusion code, label harmonization rules, and statistical evaluation scripts are openly archived to support independent reimplementation, retraining, and methodological evaluation from publicly accessible datasets.

---

## 6. Data Availability & License

- **VinDr-CXR** radiographs and annotations are governed by the PhysioNet Credentialed Health Data License 1.5.0 and are not redistributed here.
- **ChestX-Det** radiographs and annotations are governed by the license of the official Deepwise AI Lab release and are not redistributed here.
- **Code License:** Released under the **GNU Affero General Public License v3.0 (AGPL-3.0)** for compatibility with Ultralytics `v8.3.162`.

---

## 7. Citation

If you use this codebase in your research, please cite our paper and the archived Zenodo release:

```bibtex
@article{ghasemi2026cadcfnet,
  title   = {CA-DCF-Net: A Dual-Stream Dynamic Framework for Resolving Small and Subtle Thoracic Abnormalities},
  author  = {Ghasemi, Melika and Ghaffari, Hamid Reza and SabbaghGol, Hamed},
  journal = {Computer Methods and Programs in Biomedicine},
  year    = {2026},
  note    = {Archived on Zenodo (v1.0.0)}
}
```
