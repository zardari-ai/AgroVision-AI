# AgroVision AI — Deep Learning-Based Plant Disease Detection and Explainable AI System

AgroVision AI is an end-to-end academic project for automated plant-leaf disease detection from images.
It trains and compares three PyTorch convolutional architectures on the PlantVillage colour dataset,
selects the best model using **validation** macro F1 only, reports held-out **test** performance for that
selected model, explains every prediction with **Grad-CAM**, and exposes the whole workflow through a
modular **FastAPI** backend, a **SQLite** database and a professional 7-page **Streamlit** application.

> **Educational decision-support prototype.** PlantVillage images were largely captured under controlled
> conditions (single detached leaf, uniform background, steady lighting), so predictions on real-world farm
> photographs may be less reliable. The system does not replace professional agricultural diagnosis.

---

## Table of contents

1. [Introduction and problem statement](#1-introduction-and-problem-statement)
2. [Objectives](#2-objectives)
3. [Dataset](#3-dataset)
4. [Project structure](#4-project-structure)
5. [Deep learning methodology](#5-deep-learning-methodology)
6. [Model evaluation results (actual)](#6-model-evaluation-results-actual)
7. [Installation and running](#7-installation-and-running)
8. [Hardware requirements](#8-hardware-requirements)
9. [API documentation](#9-api-documentation)
10. [Frontend pages](#10-frontend-pages)
11. [Automated tests](#11-automated-tests)
12. [Limitations](#12-limitations)
13. [Future improvements](#13-future-improvements)

---

## 1. Introduction and problem statement

Plant diseases reduce crop yield and quality. Manual diagnosis requires expert knowledge and does not
scale to smallholder farms, while classic image-processing pipelines struggle with the visual diversity
of symptoms. Deep convolutional networks can learn disease-specific patterns directly from labelled leaf
images, but they are opaque: a farmer or advisor cannot see *why* a model predicted a disease. Grad-CAM
addresses this by highlighting the image regions that contributed most to a prediction.

AgroVision AI demonstrates the complete pipeline — data acquisition, leakage-free splitting, training,
evaluation, explainability, persistence and user-facing application — in a reproducible academic project.

## 2. Objectives

- Programmatically acquire and verify the PlantVillage colour dataset (no manual downloads, no Kaggle key).
- Preserve the official PlantVillage train/test split and carve a validation split that **never splits a
  physical leaf across train/validation/test** (`leaf_id` grouping).
- Train three independent models: a Custom CNN from scratch, ImageNet-pretrained MobileNetV3-Large and
  ImageNet-pretrained EfficientNet-B0.
- Provide reliable training: hardware detection, progress tracking, checkpointing, resume, early stopping,
  cosine LR schedule, AdamW, OOM-safe batch fallback.
- Evaluate objectively: select the best model by **validation macro F1**, then evaluate that model **once**
  on the untouched held-out test split. Never fabricate results; never present subset results as
  full-dataset benchmarks.
- Explain predictions with Grad-CAM (heatmap, overlay, side-by-side original/highlighted, region summary).
- Serve predictions, history, statistics, training control and the Leaderboard via a documented REST API
  backed by SQLite.
- Offer a polished Streamlit application with light/dark themes, diagnosis report download, live training
  monitor, model comparison, dataset explorer and documentation.
- Flag low-confidence predictions instead of forcing a diagnosis.

## 3. Dataset

| Property | Value |
|---|---|
| Source | [`mohanty/PlantVillage`](https://huggingface.co/datasets/mohanty/PlantVillage), config `color` |
| License | CC BY-SA 3.0 |
| Acquisition | Programmatic, cache-aware. Default provider `hf_archive` streams the colour images out of `data.zip` with HTTP-range requests (disk-safe, resumable, retries with backoff). Optional providers: `datasets` (Hugging Face `datasets`) and documented `tfds` fallback (`tensorflow_datasets` `plant_village`). |
| Total images | **54,305** |
| Classes | **38** (14 plant species, 12 healthy classes, 26 diseased classes covering 20 distinct diseases) |
| Official split | **43,596 train / 10,709 test** (preserved exactly; never modified) |
| Leaf grouping map | 40,328 entries from `leaf_grouping/leaf-map.json` |
| Image checks | 54,305 checked, **0 corrupted** (54,304 RGB + 1 RGBA, all 256×256) |
| Preprocessing | RGB, 224×224, ImageNet normalisation (mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`) |
| Augmentation (training only) | `RandomResizedCrop` (scale 0.7–1.0), `RandomHorizontalFlip(0.5)`, `RandomRotation(15°)`, `ColorJitter(0.2, 0.2, 0.2, 0.02)` |
| Validation / test transforms | deterministic `Resize(224×224)` + normalise |

### Leaf-group leakage cleanup

The official PlantVillage split places copy variants of some physical leaves (`... copy.jpg`,
`..._final_masked.jpg`) in both the train and test lists. To guarantee that no physical leaf spans
partitions while keeping the official test split untouched, `resolve_splits` removes training images whose
`(class_name, leaf_id)` also appears in the official test split:

- shared leaf groups found in the official split: **227**
- train images excluded: **290**
- official train pool after cleanup: **43,306**
- official test set: **10,709** (unchanged)

A stratified, leaf-group-aware validation split (15 %) is then carved out of the cleaned train pool:
**36,717 train / 6,589 validation**. A runtime assertion fails if any `(class_name, leaf_id)` pair appears
in more than one partition.

### Training profiles

| Profile | Train | Validation | Test | Purpose |
|---|---|---|---|---|
| `quick` | 1,273 (32/class) | 361 (8/class) | 495 (12/class) | CPU development subset: verifies the complete pipeline on a laptop without a GPU. **Not a full-dataset benchmark.** |
| `full` | 36,717 | 6,589 | 10,709 | Complete leaf-grouped dataset for the final benchmark. |

Both profiles select **whole leaf groups** per class, so the quick profile is also leakage-free
(`leaf_id_overlap = 0`). Quick-profile results are labelled as subset results in the API, leaderboard,
UI banners and this README.

### Metadata and EDA outputs

`python train.py --prepare-data` writes to `data/metadata/`:

- `dataset_metadata.json` — splits, per-class counts, plant distribution, disease list, image stats
- `class_distribution.csv`
- `samples_index.csv` — one row per image: relative path, class, label index, split, leaf_id
- `eda_summary.json` and EDA plots in `artifacts/plots/`: class distribution, plant distribution, healthy
  vs diseased summary, dataset sample grid, healthy vs diseased examples, train vs test examples,
  original vs augmented examples.

## 4. Project structure

```
AgroVision-AI/
├── config.yaml                  # master configuration (paths, dataset, models, profiles, inference, API)
├── train.py                     # CLI: download/prepare, train, resume, evaluate-only
├── run.py                       # launches FastAPI backend + Streamlit frontend together
├── requirements.txt
├── .env.example
├── .streamlit/config.toml
├── .github/workflows/ci.yml   # tests on every push; manual benchmark dispatch
├── backend/
│   ├── config.py                # config loader, .env overrides, path helpers
│   ├── labels.py                # class name parsing, leaf-id derivation, metadata loading
│   ├── knowledge/               # disease knowledge base (symptoms, management) + disclaimer constants
│   ├── dataset/
│   │   ├── download.py          # cache-aware programmatic download, verification, metadata builder
│   │   ├── preprocessing.py     # sample index, leaf-grouped splits, transforms, LeafDataset
│   │   └── exploration.py       # EDA plots
│   ├── models/
│   │   ├── custom_cnn.py        # 5-block CNN trained from scratch
│   │   ├── mobilenet.py         # MobileNetV3-Large (frozen backbone head warm-up → fine-tune)
│   │   ├── efficientnet.py      # EfficientNet-B0 (end-to-end fine-tuning, discriminative LRs)
│   │   └── factory.py           # registry, builders, param counters, Grad-CAM target layer
│   ├── training/
│   │   ├── configuration.py     # TrainConfig, profile/epoch resolution, device detection
│   │   ├── callbacks.py         # EarlyStopping, EpochTimer, TrainingHistory, checkpoints
│   │   ├── trainer.py           # train/val loop, resume, OOM batch fallback, history, status callback
│   │   ├── train_all.py         # orchestration: models → DB experiments → evaluation/leaderboard
│   │   └── status.py            # shared status JSON written by the training process
│   ├── evaluation/
│   │   ├── metrics.py           # accuracy, precision/recall/F1, top-k, confusion matrix, latency, size
│   │   ├── comparison.py        # leaderboard, validation selection, single test evaluation
│   │   └── visualizations.py    # confusion matrices, per-class F1, training curves, comparison charts
│   ├── inference/
│   │   ├── gradcam.py           # Grad-CAM, overlay, side-by-side, region summary
│   │   └── predictor.py         # upload validation, prediction, top-5, HTML report, DB record
│   ├── database/
│   │   ├── db.py                # SQLite schema + session helpers
│   │   └── models.py            # predictions / models / training_experiments data access
│   └── api/
│       ├── main.py              # FastAPI app, logging, CORS, static mounts, error handling
│       └── routes.py            # REST endpoints
├── frontend/
│   ├── app.py                   # Streamlit shell: sidebar navigation, theme toggle, API status
│   ├── components/{api,charts,theme,ui}.py
│   └── pages/{dashboard,disease_detection,model_training,model_comparison,
│              dataset_explorer,prediction_history,about}.py
├── tests/                       # pytest suite (dataset, preprocessing, models, Grad-CAM, DB, API)
├── data/                        # downloaded dataset, metadata, SQLite DB, uploads (git-ignored where large)
├── artifacts/                   # checkpoints, reports (JSON/CSV), plots (PNG)
└── logs/                        # download / training / API logs
```

## 5. Deep learning methodology

### Models

| Model | Type | Backbone / head | Training strategy |
|---|---|---|---|
| **Custom CNN** | From scratch (not pretrained) | 5 × [Conv → BatchNorm → ReLU → MaxPool], dropout, 2 FC layers → 38 classes | AdamW (lr 1e-3), cosine schedule, 10 epochs (full) |
| **MobileNetV3-Large** | Transfer learning | ImageNet MobileNetV3-Large backbone, new 38-class head | Phase 1: backbone frozen, train head at lr 1e-3 (4 epochs). Phase 2: unfreeze last 3 feature stages, fine-tune at lr 1e-4 (4 epochs). Cosine schedule per phase. |
| **EfficientNet-B0** | Transfer learning | ImageNet EfficientNet-B0 backbone, new 38-class head | End-to-end fine-tune with discriminative LRs: backbone 5e-5, head 3e-4 (6 epochs). AdamW, cosine schedule. |

Quick-profile runs keep the two-phase MobileNetV3 schedule (warm-up 2 + fine-tune 2 epochs) within the
4-epoch CPU cap.

### Training engine

- Device selection: CUDA → Apple MPS → CPU (`device: auto`), hardware info reported in API/UI.
- Loss: `CrossEntropyLoss`; optimiser: `AdamW(weight_decay=1e-4)`; scheduler: `CosineAnnealingLR`.
- Tracked metrics per epoch: train/val loss, accuracy, macro F1, learning rate, epoch time.
- **Checkpointing**: `*_best.pt` (best validation macro F1) and `*_last.pt` (every epoch) with model,
  optimiser, scheduler, history, config and class names; JSON history written incrementally.
- **Resume**: `--resume` restores the `_last.pt` weights, optimiser/scheduler state, early-stopping state
  and continues from the next epoch.
- **Early stopping**: on validation macro F1 (patience from config; 3 quick / 4 full).
- **OOM-safe fallback**: on a CPU/CUDA out-of-memory `RuntimeError` the trainer halves the training batch
  size (16 → 8 → 4) and retries the epoch; memory is released between epochs and between models.
- All random seeds are fixed (`seed: 42`). Augmentation is applied to training images only.

### Evaluation protocol

1. Every trained model is evaluated on the **validation** split.
2. The best model is selected by **validation macro F1** (ties broken by validation accuracy).
3. The selected model is evaluated **once** on the held-out **test** split.
4. Test data is never used for model or hyper-parameter selection.

Per model the system records accuracy, macro/weighted precision, recall and F1, top-3/top-5 accuracy,
per-class metrics, confusion matrix (raw + normalised), parameter count, model size, single-image and
batched inference latency.

### Explainability (Grad-CAM)

Grad-CAM weights the feature maps of the last convolutional layer by the gradients of the predicted class
score. Supported architectures resolve their target layer automatically:

- Custom CNN → last convolutional block
- MobileNetV3-Large → last convolutional feature layer before pooling
- EfficientNet-B0 → last `Conv2dNormActivation` feature block

For each prediction the system produces a heatmap, an overlay on the original image, a side-by-side
original/highlighted figure, a plain-language region summary (peak 3×3 grid cell, hot-area percentage,
heat centroid) and an HTML diagnosis report that can be downloaded from the UI.

### Reliability behaviour

- Upload validation: extension (`.jpg`, `.jpeg`, `.png`), non-empty, ≤ 10 MB, real JPEG/PNG, minimum side
  32 px, aspect ratio ≤ 4:1, not blank/low-detail.
- If the top-1 probability is below `confidence_threshold` (default **0.65**), the API and UI do not force
  a diagnosis: they show the exact message
  **"Low-confidence prediction. Please upload a clearer image or consult an agricultural expert."**,
  withhold disease-specific advice, and still store the prediction in history (flagged).
- Every result carries the PlantVillage controlled-conditions disclaimer.

## 6. Model evaluation results (actual)

> **These are QUICK-PROFILE results.** They come from a small per-class subset of PlantVillage
> (1,273 train / 361 validation / 495 test images, grouped by `leaf_id`) trained for 4 epochs on a
> CPU-only laptop with 8 GB RAM. They verify that the whole pipeline works end to end and are
> **NOT** full-dataset benchmark results. Full-dataset numbers are in section 6.3.

### 6.1 Leaderboard (quick profile, measured 2026-12-18)

Selection used **validation macro F1 only**. The test split was touched **once**, for the selected
model. Source: [artifacts/reports/leaderboard.json](artifacts/reports/leaderboard.json)

| Model | Parameters | Checkpoint | Trainable | Val acc | Val macro F1 | Val weighted F1 | Test acc | Test macro F1 | ms/image (CPU) |
|---|---|---|---|---|---|---|---|---|---|
| **MobileNetV3-Large** | 4,250,710 | 39.54 MB | 3,028,998 (fine-tuned last 3 blocks) | **0.7895** | **0.7716** | **0.7756** | **0.8667** | **0.8565** | 51.2 single / 32.1 batched |
| EfficientNet-B0 | 4,056,226 | 46.87 MB | 4,056,226 (full fine-tune) | 0.7784 | 0.7556 | 0.7551 | not used¹ | not used¹ | 69.2 single / 48.8 batched |
| Custom CNN (from scratch) | 1,017,030 | 11.67 MB | 1,017,030 | 0.3712 | 0.2773 | 0.3019 | not used¹ | not used¹ | 16.1 single / 29.7 batched |

¹ Held out by protocol: only the validation-selected best model is evaluated on test, so the test
split cannot influence model choice.

**Selected model: MobileNetV3-Large** (best validation macro F1, 0.7716).

### 6.2 Selected model in detail — MobileNetV3-Large

| Metric | Validation (361 images) | Held-out test (495 images) |
|---|---|---|
| Accuracy | 0.7895 | 0.8667 |
| Precision (macro) | 0.8136 | 0.8862 |
| Recall (macro) | 0.7916 | 0.8639 |
| **F1 (macro)** | **0.7716** | **0.8565** |
| Precision (weighted) | 0.8307 | 0.8855 |
| Recall (weighted) | 0.7895 | 0.8667 |
| F1 (weighted) | 0.7756 | 0.8565 |
| Top-3 accuracy | 0.9141 | 0.9616 |
| Top-5 accuracy | 0.9418 | 0.9778 |

The test split is slightly easier than validation on this subset (different class composition and a
different leaf-group partition), which is why test accuracy exceeds validation accuracy. Both numbers
are reported as measured; nothing is averaged between them or cherry-picked.

Training behaviour (4 epochs, early-stopping patience 3 on validation macro F1, never triggered —
every epoch improved):

| Phase | Epoch | Train loss | Train acc | Val loss | Val acc | Val macro F1 |
|---|---|---|---|---|---|---|
| frozen head | 1 | 1.9046 | 0.5397 | 1.7892 | 0.5374 | 0.4859 |
| frozen head | 2 | 0.4844 | 0.8696 | 1.1109 | 0.6842 | 0.6511 |
| fine-tune (last 3 blocks) | 3 | 0.2621 | 0.9230 | 0.9364 | 0.7396 | 0.7154 |
| fine-tune (last 3 blocks) | 4 | 0.1624 | 0.9482 | 0.7302 | 0.7895 | 0.7716 |

Per-class behaviour on the held-out test split (all 38 classes had support; full table in
[classification_report_mobilenetv3_test.csv](artifacts/reports/classification_report_mobilenetv3_test.csv)):

- Perfect (F1 = 1.000) on 8 of 38 classes, including `Squash___Powdery_mildew`,
  `Strawberry___Leaf_scorch` and `Strawberry___healthy`.
- Weakest: `Apple___Apple_scab` F1 0.235 (recall 0.133 — 15 test leaves, most of them misread as the
  other Apple classes), `Corn_(maize)___Northern_Leaf_Blight` F1 0.556,
  `Tomato___Septoria_leaf_spot` F1 0.600.
- The confusion pattern is almost entirely **within-plant**, i.e. the network localises the crop but
  confuses visually similar lesion types on it — exactly the failure mode more data should reduce.

Generated plots: [model_comparison.png](artifacts/plots/model_comparison.png),
[confusion_matrix_mobilenetv3_test.png](artifacts/plots/confusion_matrix_mobilenetv3_test.png),
[per_class_f1_mobilenetv3_test.png](artifacts/plots/per_class_f1_mobilenetv3_test.png),
and the training curves in `artifacts/plots/`.

### 6.3 Full-dataset profile (planned, not yet run on this machine)

`--profile full` uses the leak-free split derived from the official PlantVillage partition:
**36,717 train / 6,589 validation / 10,709 test** images (43,306 usable train images after removing
290 images from 227 `leaf_id` groups that also appear in the official test split). On the 8 GB CPU
laptop used for development this profile needs roughly 30–60 hours per model and is out of reach, so
no full-dataset accuracy is claimed anywhere in this repository. To produce it:

```bash
python train.py --profile full --models mobilenetv3 --epochs 15
```

The evaluation protocol then rewrites `leaderboard.json` with `is_full_dataset: true`, and the UI and
API drop the "quick profile" warning banner automatically.

## 7. Installation and running

### 1. Install dependencies

```bash
cd AgroVision-AI
python -m venv .venv
# Windows:  .venv\Scripts\activate      (Git Bash: source .venv/Scripts/activate)
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The requirements install CPU PyTorch wheels by default (see the CUDA note inside `requirements.txt`).
Optional extras for alternative dataset providers: `pip install "datasets<4.0"` or
`pip install tensorflow tensorflow-datasets` (only needed if Hugging Face is unreachable).

### 2. Configure (optional)

Copy `.env.example` to `.env` and edit as needed:

| Variable | Default | Meaning |
|---|---|---|
| `AGROVISION_CONFIDENCE_THRESHOLD` | `0.65` | Below this top-1 probability predictions are flagged low-confidence |
| `AGROVISION_ADMIN_TOKEN` | `agrovision-admin` | Token required by `POST /api/train` (`X-Admin-Token` header) |
| `AGROVISION_API_URL` | `http://127.0.0.1:8000` | URL the Streamlit frontend uses to reach the API |
| `AGROVISION_API_PORT` | `8000` | Backend port |
| `AGROVISION_DEVICE` | `auto` | `auto`, `cpu`, `cuda` or `mps` |

Model hyper-parameters, paths, thresholds and profile sizes live in `config.yaml`.

### 3. Prepare the dataset (download + verify + EDA plots)

```bash
python train.py --prepare-data
```

- Downloads `mohanty/PlantVillage` (colour) programmatically on first run; subsequent runs use the local
  cache without network access.
- Verifies every image, builds metadata, and writes EDA plots to `artifacts/plots/`.
- If the streaming extraction encounters transient network errors it resumes automatically (already
  extracted images are skipped). If Hugging Face is unreachable it falls back to the documented
  `tensorflow_datasets` provider when installed; otherwise it reports a clear error.

### 4. Train and evaluate

```bash
# Quick CPU profile (subset, pipeline verification — not a benchmark)
python train.py --profile quick

# Resume an interrupted run
python train.py --profile quick --resume

# Train a single architecture
python train.py --profile quick --models mobilenetv3

# Full-dataset training (GPU strongly recommended)
python train.py --profile full

# Re-run evaluation / leaderboard without training
python train.py --evaluate-only --profile quick
```

`train.py` options: `--models` (all or comma-separated `custom_cnn,mobilenetv3,efficientnet_b0`),
`--profile {quick,full}`, `--epochs`, `--batch-size`, `--resume`, `--run-id`, `--prepare-data`,
`--evaluate-only`.

Outputs:

- checkpoints → `artifacts/checkpoints/{model}_best.pt`, `{model}_last.pt`
- histories → `artifacts/reports/history_{model}.json`
- evaluation reports → `artifacts/reports/eval_{model}_{split}.json`,
  `classification_report_{model}_{split}.csv`
- leaderboard → `artifacts/reports/leaderboard.json`
- plots → `artifacts/plots/` (confusion matrices, per-class F1, training curves, `model_comparison.png`)
- SQLite → `data/agrovision.db` (models, experiments, predictions)

### 5. Start the complete application

```bash
python run.py
```

This starts the FastAPI backend (default `http://127.0.0.1:8000`) and the Streamlit frontend (default
`http://127.0.0.1:8501`) and opens the app in the default browser. Options:
`--backend-only`, `--frontend-only`, `--no-browser`, `--host`, `--port`, `--frontend-port`.

The services can also be started separately:

```bash
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
streamlit run frontend/app.py --server.port 8501
```

- App: `http://127.0.0.1:8501`
- API docs (Swagger): `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/api/health`

## 8. Hardware requirements

| | Minimum (quick profile) | Recommended (full profile) |
|---|---|---|
| CPU | 4 cores, x86-64 / ARM64 | 8+ cores |
| RAM | 8 GB (quick profile was verified on an ~8 GB Windows machine with batch 16 and OOM batch fallback) | 16 GB |
| GPU | Not required (CPU-only PyTorch works) | NVIDIA CUDA GPU with ≥ 6 GB VRAM |
| Disk | ~1.5 GB free for the dataset, artifacts and a Python environment | ~2 GB |

Notes:

- The dataset itself is ~0.8 GB (54,305 small JPEGs). The downloader streams images from the archive and
  never stores the full zip.
- On CPU-only machines without a GPU, the `quick` profile is intentionally small (1,273 train images,
  4 epochs per model) so that the whole pipeline trains in a reasonable time. Full-dataset training on CPU
  is possible but slow; use a GPU for the full profile.
- The trainer automatically halves the batch size (down to 4) when the host runs out of memory.

## 9. API documentation

Base URL: `http://127.0.0.1:8000` — interactive docs at `/docs` (Swagger UI) and `/redoc`.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Service, database, device, trained models, best model, whether a training job is running |
| GET | `/api/models` | The three architectures with configs, training status, val/test metrics, plots, profiles, thresholds |
| GET | `/api/statistics` | Dataset statistics, class/plant categories, EDA plot URLs, prediction counts, recent predictions, best model |
| GET | `/api/dataset/samples?class_name=&n=&split=` | Random verified images of a class (as data URLs) for the Dataset Explorer |
| GET | `/api/dataset/augmentation?class_name=&seed=` | Original + 5 training-style augmentations for a class |
| POST | `/api/predict` | Multipart upload (`file`, optional `model_name`, `generate_gradcam`) → prediction, top-5, Grad-CAM, disease info, HTML report |
| GET | `/api/history?limit=&offset=` | Paginated prediction history (newest first) |
| GET | `/api/history/{id}` | One prediction record |
| DELETE | `/api/history/{id}` | Delete a prediction record and its saved images |
| POST | `/api/train` | Start a controlled background training job. Requires header `X-Admin-Token`. Body: `{models, profile, epochs?, batch_size?, resume?}`. Returns `409` if a job is already running, `422` for invalid input, `403` for missing/wrong token. |
| GET | `/api/training/status` | Live job status (state, phase, current epoch, metric history, log tail, hardware, profiles) |
| GET | `/api/training/history` | Training experiments from SQLite, per-model epoch histories, current status, leaderboard |
| GET | `/api/leaderboard` | Full leaderboard JSON (all models, selection metric, dataset block, plot names, available splits) |
| GET | `/api/analytics/overview?days=` | Prediction telemetry: confidence histogram and percentiles, latency p50/p90/p99, per-model / per-crop / per-class breakdowns, daily series, best-model summary, hardware |
| GET | `/api/analytics/training/{model}` | One architecture's epoch history with training-phase segments, config, checkpoint size and live-job flag |
| GET | `/api/analytics/evaluation?model=&split=` | Confusion matrix (raw and row-normalised), per-class metrics, inference timings for a stored evaluation report |


Static mounts: `/media/*` (uploaded images and Grad-CAM outputs), `/plots/*` (EDA, confusion matrices,
curves, comparisons), `/reports/*` (JSON evaluation reports).

Example prediction:

```bash
curl -X POST "http://127.0.0.1:8000/api/predict" \
     -F "file=@leaf.jpg" \
     -F "model_name=custom_cnn" \
     -F "generate_gradcam=true"
```

Example training start (admin token required):

```bash
curl -X POST "http://127.0.0.1:8000/api/train" \
     -H "Content-Type: application/json" \
     -H "X-Admin-Token: agrovision-admin" \
     -d '{"models": ["custom_cnn"], "profile": "quick"}'
```

Prediction response (abridged):

```json
{
  "id": 12,
  "model_name": "custom_cnn",
  "model_display_name": "Custom CNN",
  "model_profile": "quick",
  "predicted_class": "Tomato___Late_blight",
  "plant": "Tomato",
  "disease": "Late blight",
  "is_healthy": false,
  "confidence": 0.83,
  "confidence_percent": 83.0,
  "confidence_threshold": 0.65,
  "low_confidence": false,
  "low_confidence_message": null,
  "diagnosis": "Diseased - Late blight",
  "top5": [{"class_name": "...", "plant": "...", "disease": "...", "probability": 0.83}],
  "disease_info": {"plant": "Tomato", "disease": "Late blight", "symptoms": ["..."], "management": ["..."]},
  "gradcam": {
    "target_class": "...",
    "focus": {"region": "central-left region", "hot_area_pct": 21.4, "centroid": {"x_pct": 41.2, "y_pct": 55.0}, "grid": [[...]]},
    "explanation": "...",
    "images": {"original": "data:image/png;base64,...", "composite": "data:image/png;base64,...",
               "overlay": "data:image/png;base64,...", "heatmap": "data:image/png;base64,..."}
  },
  "inference_ms": 120.5,
  "disclaimer": "..."
}
```

If `low_confidence` is `true`, `disease_info` is `null` and `low_confidence_message` is exactly:
`"Low-confidence prediction. Please upload a clearer image or consult an agricultural expert."`

Error codes: `400` invalid upload, `403` unauthorised training request, `404` unknown record/class,
`409` training already running, `422` validation error, `503` dataset metadata or trained checkpoint
missing, `500` unexpected error (logged to `logs/agrovision.log`).

## 10. Frontend pages

The Streamlit app (`frontend/app.py`) provides a custom sidebar (no auto-generated navigation), light/dark
theme toggle, and an API connectivity indicator in the footer.

1. **Dashboard (advanced analytics)** — a KPI band (dataset size, trained models, best model, held-out test
   F1, prediction volume, median latency, device) above five interactive tabs, all backed by the analytics
   endpoints and drawn with Plotly:
   - **Overview** — metric selector (accuracy / macro F1 / weighted F1 / precision / recall / top-5) across
     models, quality-vs-speed bubble chart (x = CPU latency, y = accuracy, bubble = parameters),
     split-size chart comparing the run against the full dataset, model line-up, EDA plots, latest diagnoses.
   - **Training monitor** — live job state, phase, epoch progress bar, and per-architecture epoch curves with
     frozen-head vs fine-tune phase shading and a best-epoch marker; per-epoch table, config, checkpoint size
     and the backend log tail.
   - **Evaluation deep-dive** — model + split selectors, row-normalised/raw interactive confusion heatmap,
     per-class F1 bars sorted weakest-first (healthy classes coloured separately), the eight lowest-F1
     classes, the most frequent true→predicted confusion pairs, and inference/size details with a link to the
     downloadable per-class CSV.
   - **Prediction analytics** — real usage telemetry: confidence histogram against the 0.65 threshold,
     inconclusive-rate gauge, per-model / per-crop / outcome donut charts, daily activity series, most
     frequently diagnosed classes, latency percentiles, and one-click CSV export of the history.
   - **System** — device, CUDA availability, torch threads, free RAM, confidence threshold, database status,
     endpoint reference and the on-disk artefact map.
2. **Disease Detection** — upload JPG/JPEG/PNG, preview, choose the best model or a specific architecture,
   run prediction, view plant / disease / confidence, confidence bar vs threshold, low-confidence warning
   with the exact required message, Grad-CAM composite + original/overlay/heatmap, region summary with
   3×3 heat grid, top-5 probabilities chart, disease information and management advice, and download the
   diagnosis as an HTML report.
3. **Model Training** — select architectures, profile (`quick`/`full`), optional epochs/batch overrides,
   resume flag and admin token (authorised users only). Shows validation errors for bad tokens, live job
   status via auto-refreshing fragment (progress bar, current epoch, loss/accuracy curves, log tail),
   hardware info, profile descriptions and per-model epoch histories.
4. **Model Comparison** — leaderboard table (validation vs test, params, size, latency), best-model
   highlight, comparison chart, per-model tabs with validation report, held-out test report (best model
   only), confusion matrices (raw + normalised), per-class F1, hardest classes, top misclassifications,
   training curves and architecture descriptions.
5. **Dataset Explorer** — dataset statistics, class distribution chart, plant categories, healthy vs
   diseased summaries, sample grid, train/test examples, random samples per class and original vs
   augmented examples.
6. **Prediction History** — paginated table with thumbnails, predicted class, confidence, model,
   timestamp, low-confidence flag, Grad-CAM expander, delete action.
7. **About & Documentation** — objectives, dataset, architectures, methodology, limitations and ethics,
   technologies, API reference and run instructions.

## 11. Automated tests

```bash
python -m pytest tests -q
```

Last full run on this machine (2026-12-19, Python 3.13.1, torch 2.16.0+cpu, trained quick-profile
checkpoints present): **98 passed in ~19 s**, no skips.

The frontend was additionally exercised with Streamlit's own `AppTest` harness: all 7 pages render
without exceptions in both the light and the dark theme, sidebar navigation and the theme toggle
switch state correctly, the Dataset Explorer loads sample images and augmentation panels, and the
Disease Detection page completes a real upload → prediction → Grad-CAM → history → delete round trip
against the running API.

The suite covers:

- **Dataset** (`tests/test_dataset.py`): metadata counts, 38 classes, zero corrupted images, cache hit
  without network, archive path validation, TFDS fallback error, label parsing, leaf-id copy grouping,
  sample index, quick/full splits with zero leaf overlap, documented leakage cleanup.
- **Preprocessing** (`tests/test_preprocessing.py`): deterministic eval transform, random training
  augmentation, augmentation preview, `LeafDataset` item loading and error handling, DataLoader batching,
  `build_datasets`.
- **Models** (`tests/test_models.py`): all three architectures build and produce finite `(N, 38)` logits,
  Custom CNN layer composition, MobileNetV3 freeze/unfreeze, Grad-CAM target layers, checkpoint
  save/load round-trip and Grad-CAM output shape/range/focus summary for every model.
- **Inference** (`tests/test_inference.py`): upload validation (accepted leaf images, wrong extension,
  empty file, non-image, too small, blank, extreme aspect ratio), exact low-confidence message, data-URL
  helpers, unknown-model handling, disease knowledge coverage for all 38 classes.
- **Database** (`tests/test_database.py`): isolated temporary SQLite databases for prediction CRUD and
  pagination, model upsert/best-model selection, experiment lifecycle and test-metric updates, and the
  analytics aggregation used by the dashboard (empty-database behaviour, confidence histogram buckets,
  latency percentiles, per-model/per-crop tallies, daily windows).
- **API** (`tests/test_api.py`): `/api/health`, `/api/models`, `/api/statistics`, dataset samples and
  augmentation endpoints, prediction validation errors, full predict → media → history → delete lifecycle
  with Grad-CAM and low-confidence contract (when a checkpoint exists), admin-token protection and input
  validation for `/api/train`, training status/history endpoints, plus the analytics surface:
  `/api/leaderboard`, `/api/analytics/overview` (histogram totals, percentile keys, `days` validation),
  `/api/analytics/training/{model}` (phase segmentation contiguity, unknown-model 404) and
  `/api/analytics/evaluation` (matrix dimensions and row-sum consistency against `num_samples`,
  unknown-split 422).

### 11.1 Continuous integration

`.github/workflows/ci.yml` runs on every push to `main` and on pull requests:

- **`tests`** — installs the CPU-only PyTorch wheels plus `requirements.txt`, then runs
  `python -m pytest tests -q` on Python 3.11 and 3.13, and finally boots uvicorn to confirm
  `/api/health` answers. This job needs no dataset download, so it stays fast.
- **`benchmark`** — manual only (`workflow_dispatch`). A profile (`quick`/`full`), a model
  selection and an optional epoch override are chosen in the GitHub UI; the job runs
  `python train.py --prepare-data` followed by the training/evaluation command and uploads
  `artifacts/reports/`, `artifacts/plots/` and `logs/` as a workflow artifact retained for 30 days.

Artifacts from a `benchmark` run are the evidence trail for any number quoted in this README or
shown on the Model Comparison page. A full-profile run takes many hours even on GitHub's larger
CPU runners, so it is deliberately not on a schedule — trigger it only when a benchmark result is
actually wanted, and never present a `quick` run as a benchmark number.

## 12. Limitations

- **Controlled-condition dataset**: PlantVillage images are mostly single detached leaves on uniform
  backgrounds. Field photographs (cluttered backgrounds, multiple leaves, shadows, varying light) are out
  of distribution; accuracy there will be lower. Grad-CAM focus on background cues is possible.
- **Closed label set**: only 38 classes covering 14 crops; unknown plants/diseases are forced into the
  closest known class (mitigated, not solved, by the confidence threshold).
- **Grad-CAM is approximate**: coarse localisation at the resolution of the last feature map; it explains
  model sensitivity, not causation.
- **Quick-profile results are not benchmark results**: they verify the pipeline on a small CPU-feasible
  subset. Full-dataset training (`--profile full`) is required for publication-grade numbers.
- **Official split leakage cleanup**: 290 training images sharing a leaf with the official test set were
  excluded from training. The official test set itself was kept unchanged.
- **CPU-only training**: no GPU was available, so only the quick profile was trained; full-profile numbers
  are not reported.
- **Single-image inference**: batch throughput was not optimised for production; latency measurements
  reflect the test machine's CPU.
- **Not a medical/veterinary/agronomic authority**: the tool does not replace professional diagnosis.
- **Security**: the admin token default is for local/demo use; change it via `.env` for any shared
  deployment. History and uploads are stored unencrypted on the local disk.

## 13. Future improvements

- Full-dataset training on a GPU with longer schedules, class-balanced sampling and stronger augmentation
  (Mixup/CutMix, RandAugment) and comparison with vision transformers (ViT, Swin).
- Field-image validation on external datasets (e.g., PlantDoc, field-collected photos) to quantify domain
  shift; background-removal preprocessing experiments.
- Additional explainability (Score-CAM, Grad-CAM++, Integrated Gradients) and quantitative faithfulness
  checks.
- User accounts and role-based access instead of a shared admin token; HTTPS deployment with a reverse
  proxy.
- Model export (ONNX/TorchScript) and a mobile-friendly offline inference mode for field use.
- Multi-language disease advice and integration with local weather/outbreak data.
- More granular reliability: temperature scaling / calibration and out-of-distribution detection to
  complement the confidence threshold.
