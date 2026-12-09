# PulmoScan AI

Two-stage pipeline for pulmonary nodule malignancy risk (LIDC-IDRI):

1. **Stage 1** — 3D U-Net detects / segments candidate nodules → VOI centroids  
2. **Stage 2** — Hybrid **3D CNN + Swin Transformer** scores each VOI

> Research use only. Not a medical diagnosis.

## What this repo includes

| Piece | Role |
|-------|------|
| `src/pulmoscan/detection/` | Stage-1 3D U-Net, Dice+BCE, sliding-window infer → candidates |
| `src/pulmoscan/classification/` | Stage-2 CNN → Swin3D → sigmoid malignancy risk |
| `src/pulmoscan/data/` | LIDC preprocess/loaders + synthetic smoke data |
| `src/pulmoscan/evaluation/` | AUC, sensitivity/specificity, Brier, confusion counts |
| `src/pulmoscan/xai/` | CLS-attention overlay helpers |
| `src/pulmoscan/inference/demo_app.py` | Local Gradio demo |
| `notebooks/PulmoScan_Colab_Train.ipynb` | **GPU training on Google Colab** (recommended) |

## Defaults chosen

- **Architecture:** hybrid CNN backbone + Swin Transformer (not pure Swin, not ViT)
- **Labels:** physical nodules; mean LIDC malignancy ≥4 = malignant, ≤2 = benign; score 3 excluded
- **VOI:** 48³ at 1 mm (default preset, used for the reported results); the 4GB preset uses 32³ with lazy mmap load (`num_workers=0`) for small GPUs
- **Training:** GPU for real data; local CPU for synthetic smoke tests

### Configuration behind the reported results

The paper's checkpoint (test AUC 0.914 on 29 nodules) used the **default** preset, not the 4GB one:
`configs/model/hybrid_cnn_swin.yaml` (12,159,273 parameters, 48³ VOI), `configs/train/default.yaml`
with `--batch-size 2` (grad accumulation 2), `configs/data/lidc_processed.yaml` (`min_confidence: low`,
so single-reader nodules are kept), seed 42, on one NVIDIA A100 MIG 3g.20gb slice with PyTorch 2.1.2.

```bash
python -m pulmoscan.classification.train --preset default --data-root "$DATA_ROOT" \
  --device cuda --batch-size 2 --output-dir ./artifacts/checkpoints
```

`swin.masked_windows` is `false` in that config, which reproduces the checkpoint: windows are cyclically
shifted without Swin's attention mask, and zero-padding tokens (the 3³ CNN grid is padded to 4³) are
attended to. Set it to `true` for Swin-style masked windows in new runs; this adds no parameters, so old
checkpoints still load, but their scores change. Verification scripts and results for the paper are in
[`verification/`](verification/README.md).

## Data

Point `PULMOSCAN_DATA_ROOT` at your processed tree, matching `PREPROCESSING_README.md`:

```text
data/processed/
  volumes/<SeriesInstanceUID>.nii.gz
  metadata/physical_nodules/<SeriesInstanceUID>.json
  manifests/dataset_manifest.json
  manifests/patient_splits.json
```

### Preprocess from TCIA (CPU, no GPU)

After downloading a LIDC-IDRI batch with TCIA Data Retriever + the annotations ZIP:

```bash
pip install -e ".[preprocess]"
python -m pulmoscan.data.preprocess_lidc \
  --raw-root /path/to/TCIA_LIDC-IDRI_... \
  --xml-root /path/to/lidc_annotations \
  --out /path/to/processed \
  --max-series 100
```

Full steps: [`docs/PREPROCESS_GUIDE.md`](docs/PREPROCESS_GUIDE.md).

## Local setup (CPU smoke + demo)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# synthetic data + 1-epoch smoke trains
python -m pulmoscan.data.synthetic --out ./data/synthetic

# Stage 1 — detect
python -m pulmoscan.detection.train \
  --data-root ./data/synthetic \
  --epochs 1 --batch-size 1 --device cpu \
  --output-dir ./artifacts/detection
python -m pulmoscan.detection.infer \
  --data-root ./data/synthetic \
  --checkpoint ./artifacts/detection/best.pt \
  --split test --device cpu \
  --output-dir ./artifacts/detections

# Stage 2 — classify (uses physical-nodule centroids; or detections above)
python -m pulmoscan.classification.train \
  --data-root ./data/synthetic \
  --epochs 1 --batch-size 2 --device cpu \
  --output-dir ./artifacts/checkpoints

# Gradio demo (VOI-only)
python -m pulmoscan.inference.demo_app --port 7865

# Review demo: CT → lung+nodule seg → malignancy
python -m pulmoscan.classification.train \
  --data-root ./data/synthetic --epochs 1 --batch-size 2 --device cpu \
  --output-dir ./artifacts/checkpoints
python -m pulmoscan.inference.demo_pipeline \
  --data-root ./data/synthetic \
  --checkpoint ./artifacts/checkpoints/best.pt \
  --port 7867 --device cpu
```

Or: `make smoke-detect` / `make smoke-train` / `make demo-pipeline`.

### Review pipeline demo (recommended)

Shows **input CT**, **lung (teal) + nodule (red) segmentation**, nodule close-up, and **Stage-2 malignancy score** using cases under your data root:

```bash
# synthetic (bundled smoke data)
python -m pulmoscan.inference.demo_pipeline \
  --data-root ./data/synthetic \
  --checkpoint ./artifacts/checkpoints/best.pt \
  --port 7867

# your real processed LIDC + Colab Stage-2 weights
export PULMOSCAN_DATA_ROOT=/path/to/processed
export PULMOSCAN_CHECKPOINT=/path/to/best.pt
python -m pulmoscan.inference.demo_pipeline --port 7867
```

Open `http://127.0.0.1:7867`, pick a case, click **Run pipeline**.

## Train on Colab (4GB-safe preset)

Optimized for ≤4GB VRAM / Colab: lazy NIfTI mmap, no DataLoader workers, small model, AMP, grad accum 8, batch size 1.

1. Upload `data/processed/` to Google Drive (~3 GB).
2. Open [`notebooks/PulmoScan_Colab_Train.ipynb`](notebooks/PulmoScan_Colab_Train.ipynb) in Colab (**GPU runtime**).
3. Clone/upload this repo, set `DATA_ROOT`, run train + eval cells.
4. Download `best.pt` and run the local Gradio demo with that checkpoint.

```bash
# after pip install -e . and setting DATA_ROOT to your processed tree
python -m pulmoscan.classification.train \
  --preset 4gb \
  --data-root "$DATA_ROOT" \
  --device cuda \
  --output-dir ./artifacts/checkpoints_4gb
```

```bash
PULMOSCAN_CHECKPOINT=./best.pt python -m pulmoscan.inference.demo_app --port 7865
```

## Evaluate

```bash
python -m pulmoscan.evaluation.evaluate \
  --data-root "$PULMOSCAN_DATA_ROOT" \
  --checkpoint ./artifacts/checkpoints/best.pt \
  --split test
```

## Stage 1 on real processed LIDC

Consensus masks are built automatically (reader-session union if `masks/<series>/` exists; otherwise spheres around physical-nodule centroids):

```bash
python -m pulmoscan.detection.masks --data-root "$PULMOSCAN_DATA_ROOT"
python -m pulmoscan.detection.train --preset 4gb --data-root "$PULMOSCAN_DATA_ROOT" --device cuda
python -m pulmoscan.detection.infer \
  --data-root "$PULMOSCAN_DATA_ROOT" \
  --checkpoint ./artifacts/detection/best.pt \
  --split test --device cuda
```

Detections land in `artifacts/detections/` (`detections_manifest.json`, per-series candidates, Stage-2-shaped `detected_nodules/`).

## Configs

| Stage | Preset | Model | Data | Train |
|-------|--------|-------|------|-------|
| 2 | **4gb** (default CLI) | `configs/model/hybrid_cnn_swin_4gb.yaml` | `configs/data/lidc_4gb.yaml` | `configs/train/colab_4gb.yaml` |
| 2 | default | `configs/model/hybrid_cnn_swin.yaml` | `configs/data/lidc_processed.yaml` | `configs/train/default.yaml` |
| 1 | **4gb** | `configs/model/unet3d_4gb.yaml` | `configs/data/detection_4gb.yaml` | `configs/train/detection_4gb.yaml` |
| 1 | default | `configs/model/unet3d.yaml` | `configs/data/detection.yaml` | `configs/train/detection.yaml` |

Use `--preset default` for larger patches / capacity when you have more VRAM.

## Tests

```bash
pytest -q
```

## Docs

- `docs/PRD_LungNoduleAI.md` — full product/engineering PRD
- `docs/PREPROCESSING_README.md` — processed dataset contract
