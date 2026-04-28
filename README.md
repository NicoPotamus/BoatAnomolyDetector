# Water Surface Anomaly Detector

Autoencoder-based anomaly detection for USV (unmanned surface vehicle) camera feeds. The model learns to reconstruct normal water images and flags frames where reconstruction error is high as potential obstacles.

---

## Datasets

Three datasets are combined for training and evaluation. Download them all before running anything.

### 1. MaSTr1325
European coastal USV footage with pixel-level obstacle masks.

- **Images:** Download `MaSTr1325_images_512x384.zip` from http://box.vicos.si/borja/mastr1325_dataset/
- **Masks:** Run the download script (handles this automatically):
  ```
  python scripts/download_dataset.py
  ```
- Extract the images zip into `data/photos/`
- Masks are extracted automatically by the script into `data/labels/`

### 2. LaRS
Maritime obstacle detection dataset with semantic segmentation masks.

- Download from https://github.com/lojzezust/lars-dataset
- Place images into `data/lars_images/` with the structure:
  ```
  data/lars_images/{train,val,test}/images/*.jpg
  ```
- Place annotations into `data/lars_annotations/` with the structure:
  ```
  data/lars_annotations/{train,val,test}/semantic_masks/*.png
  data/lars_annotations/{train,val,test}/image_annotations.json
  ```

### 3. MU-SID
Open-sea images with no obstacle masks (used as normal-class training data).

- Downloaded automatically via `kagglehub` when you first run the pipeline
- Requires a Kaggle account and `kagglehub` installed (`pip install kagglehub`)
- Dataset: `umairatwork/manzoorumair-sea-image-dataset-musid`

---

## Setup

```bash
pip install -r requirements.txt
pip install kagglehub  # for MU-SID download
```

---

## Command Order

Run these from the project root directory in order.

### Step 1 — Download MaSTr1325 masks
```bash
python scripts/download_dataset.py
```
Downloads and extracts the mask PNGs into `data/labels/`. Then manually extract the images zip into `data/photos/`.

### Step 2 — Pair MaSTr1325 images with masks
```bash
python src/utils/cleanData.py
```
Matches each photo to its mask by filename and writes `data/paired_data/pairs.csv`.

### Step 3 — Filter MU-SID (remove boats and bad images)
Choose one:

```bash
# Automatic — uses ResNet50 classifier to flag boats (~10 min, downloads ~100 MB of weights)
python src/utils/filter_musid.py

# Manual — opens a GUI to page through thumbnails and click to reject
python scripts/inspect_musid.py
```
Both write `data/musid_rejected.txt`. The automatic filter is faster; the manual one gives more control.

### Step 4 — Build the combined dataset
```bash
python src/utils/build_combined_dataset.py
```
Merges MaSTr1325, LaRS, and MU-SID into `data/combined_data/pairs.csv`.

### Step 5 — Train
```bash
# Train on all conditions
python -m src.train

# Train separate calm and choppy models (recommended for best GUI performance)
python -m src.train --condition calm
python -m src.train --condition choppy
```
Checkpoints are saved to `checkpoints/`. Key options:
- `--model ae` (default) or `--model vae`
- `--epochs 50` (default)
- `--lr 1e-3` (default)
- `--batch 32` (default)

### Step 6 — Evaluate
```bash
python -m src.evaluate --checkpoint checkpoints/ae_all_best.pt
```
Prints a threshold sweep table, computes metrics, and saves plots to `outputs/`. Key options:
- `--checkpoint` path to the `.pt` file to evaluate
- `--threshold-pct 20` (default) — lower = more sensitive, more false positives
- `--patch-size 16` (default) — smaller patches catch smaller obstacles

### Step 7 — Run the GUI
```bash
python gui.py
```
Opens a desktop app. Load calm and choppy model checkpoints, browse to an image, and click Analyze.

---

## Project Structure

```
├── data/                        # all datasets and annotations
│   ├── photos/                  # MaSTr1325 raw images
│   ├── labels/                  # MaSTr1325 mask PNGs
│   ├── paired_data/             # output of cleanData.py
│   ├── lars_images/             # LaRS images
│   ├── lars_annotations/        # LaRS masks and JSON annotations
│   ├── combined_data/pairs.csv  # merged dataset index
│   └── musid_rejected.txt       # MU-SID images excluded from training
├── checkpoints/                 # saved model weights (.pt files)
├── outputs/                     # evaluation plots and reports
├── src/
│   ├── dataset.py               # WaterDataset — data loading and splitting
│   ├── model.py                 # ConvAutoencoder and VAE architectures
│   ├── train.py                 # training loop
│   ├── evaluate.py              # metrics, threshold sweep, plots
│   └── utils/
│       ├── cleanData.py         # pairs MaSTr1325 images with masks
│       ├── build_combined_dataset.py  # merges all three datasets
│       └── filter_musid.py      # auto-filters MU-SID using ResNet50
├── scripts/
│   ├── download_dataset.py      # downloads MaSTr1325 masks
│   └── inspect_musid.py         # manual GUI for reviewing MU-SID images
└── gui.py                       # desktop inference app
```
