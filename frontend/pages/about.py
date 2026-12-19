"""Page 7 - About & documentation: objectives, dataset, architectures, methodology, limitations, technologies, API."""
from __future__ import annotations

import streamlit as st

from components import api, ui

ENDPOINTS = [
    ("GET", "/api/health", "Service, database, device and training-job health."),
    ("GET", "/api/models", "Architecture registry, training config, checkpoints, validation/test metrics."),
    ("GET", "/api/statistics", "Dataset statistics, EDA plots, trained models and recent predictions."),
    ("POST", "/api/predict", "Multipart upload (`file`, optional `model_name`, `generate_gradcam`). Returns prediction, top-5, Grad-CAM, disease advice and a printable HTML report."),
    ("GET", "/api/history?limit=&offset=", "Paginated prediction history stored in SQLite."),
    ("GET", "/api/history/{id}", "One stored prediction with media URLs."),
    ("DELETE", "/api/history/{id}", "Delete a prediction, its database row and saved image/Grad-CAM files."),
    ("POST", "/api/train", "Start a controlled background training job. Requires `X-Admin-Token`; returns 409 while another job runs."),
    ("GET", "/api/training/status", "Live job state, current epoch, metrics, history, log tail, hardware."),
    ("GET", "/api/training/history", "Training experiments, per-model epoch histories and the leaderboard."),
    ("GET", "/api/dataset/samples", "Random sample images of a class (explorer)."),
    ("GET", "/api/dataset/augmentation", "Original + augmented preview panels for a training image."),
]

STEPS = [
    ("Dataset acquisition", "PlantVillage (`mohanty/PlantVillage`, `color`) is downloaded programmatically and cache-aware; only the color-image slice is streamed from the archive to keep disk use small. A `datasets.load_dataset` provider and a TensorFlow Datasets fallback are implemented and documented."),
    ("Inspection & preprocessing", "All 54,305 images are decode-verified with PIL, converted to RGB and resized to 224×224, normalised with ImageNet statistics. Training images get RandomResizedCrop, rotation, horizontal flip and colour jitter; validation/test images are deterministic."),
    ("Leaf-group-aware splits", "The official train/test split is preserved. Validation (15%) is carved from training data grouped by physical leaf id (`leaf-map.json`); train images whose leaf also appears in the official test split are excluded so no leaf spans partitions (verified overlap = 0)."),
    ("Three architectures", "Custom CNN from scratch, MobileNetV3-Large (ImageNet pretrained, frozen-head warm-up then fine-tuning) and EfficientNet-B0 (ImageNet pretrained, discriminative learning rates)."),
    ("Automated training", "AdamW, CosineAnnealingLR, CrossEntropyLoss, early stopping on validation macro F1, best/last checkpoints, resumable history, background job runner with duplicate-job guard, OOM batch-halving retry."),
    ("Evaluation & selection", "Each model is evaluated on validation (accuracy, precision, recall, F1 macro/weighted, per-class, top-5, confusion matrix, inference time, model size). The best validation macro F1 model is evaluated once on the held-out test split."),
    ("Explainable AI", "Grad-CAM is computed for the predicted class from the last convolutional stage and overlaid on the original image, with a 3×3 focus grid and a natural-language explanation."),
    ("Deployment", "FastAPI backend with SQLite history, Streamlit dashboard with seven pages, light/dark themes, downloadable HTML diagnosis reports."),
]


def render() -> None:
    ui.hero(
        "About AgroVision AI",
        "Deep Learning-Based Plant Disease Detection and Explainable AI System — an academic, end-to-end deep "
        "learning application that detects plant diseases from leaf photographs and explains every prediction.",
        kicker="AgroVision AI · About & Documentation",
        chips=["PyTorch", "FastAPI", "Streamlit", "SQLite", "Grad-CAM"],
    )

    tabs = st.tabs(["Objectives & problem", "Dataset", "Architectures", "Methodology", "Limitations & ethics",
                    "Technologies", "API reference", "Run it locally"])

    with tabs[0]:
        ui.section("Problem statement")
        ui.card(
            "<p>Plant diseases reduce crop yield and quality worldwide. Visual diagnosis by experts is slow, expensive "
            "and unavailable in many farming regions. Deep convolutional neural networks can recognise disease patterns "
            "from leaf images, but their decisions are opaque. AgroVision AI addresses both sides: accurate "
            "38-class plant disease classification <b>and</b> transparency through Grad-CAM explanations.</p>"
        )
        ui.section("Objectives")
        ui.md(
            '<div class="av-card"><ul class="av-list-tight">'
            "<li>Automatically acquire and verify the public PlantVillage dataset without manual downloads.</li>"
            "<li>Build a leakage-free data pipeline: leaf-grouped validation split, preserved official test split.</li>"
            "<li>Implement and independently train three PyTorch architectures: a custom CNN from scratch, MobileNetV3-Large and EfficientNet-B0.</li>"
            "<li>Provide a reproducible automated training pipeline that adapts to CPU or CUDA hardware, with quick and full profiles.</li>"
            "<li>Evaluate every model with accuracy, precision, recall, macro/weighted F1, per-class metrics, confusion matrices, inference time and model size.</li>"
            "<li>Select the best model by validation macro F1 and evaluate it once on the held-out test split.</li>"
            "<li>Explain predictions with Grad-CAM heatmaps overlaid on the uploaded leaf.</li>"
            "<li>Deliver a production-style FastAPI backend, SQLite storage and a professional Streamlit dashboard.</li>"
            "</ul></div>"
        )

    with tabs[1]:
        ui.section("PlantVillage dataset")
        ui.card(
            "<p><b>Source:</b> <a href='https://huggingface.co/datasets/mohanty/PlantVillage' target='_blank' rel='noopener'>"
            "huggingface.co/datasets/mohanty/PlantVillage</a> (configuration <span class='av-mono'>color</span>). "
            "54,305 leaf images at 256×256, covering <b>14 plant species</b> and <b>38 classes</b> "
            "(26 disease classes + 12 healthy classes, 20 distinct disease names).</p>"
            "<p><b>Official split:</b> 43,596 train / 10,709 test images. AgroVision AI keeps the official test split "
            "untouched and carves a leaf-grouped validation split (15%) from the training data using the dataset's "
            "<span class='av-mono'>leaf-map.json</span> grouping. Train images whose leaf also appears in the official "
            "test split are excluded from training, so the same physical leaf never spans train, validation and test.</p>"
            "<p><b>Acquisition:</b> the archive is streamed with HTTP range requests (only the contiguous colour-image "
            "slice is extracted, ~848 MB), cached locally and skipped on later runs. A <span class='av-mono'>datasets</span> "
            "provider (<span class='av-mono'>load_dataset('mohanty/PlantVillage','color')</span>) and a TensorFlow "
            "Datasets fallback are implemented as alternatives.</p>"
        )
        try:
            stats = api.get("/api/statistics")
            ds = stats["dataset"]
            ui.kpi_grid([
                ui.kpi("Total images", f"{ds['total_images']:,}"),
                ui.kpi("Classes", ds["num_classes"], f"{ds['num_healthy_classes']} healthy · {ds['num_diseased_classes']} diseased", tone="info"),
                ui.kpi("Plant species", ds["num_plants"], tone="info"),
                ui.kpi("Corrupted", ds["corrupted_images"], "decode-checked", tone="muted"),
                ui.kpi("Train / test", f"{ds['train_images']:,} / {ds['test_images']:,}", "official split", tone="accent", small=True),
                ui.kpi("Version", ds.get("version", "—"), ui.esc(ds.get("acquisition_provider", "")), tone="muted", small=True),
            ])
        except api.ApiError:
            pass

    with tabs[2]:
        ui.section("Deep learning architectures")
        try:
            models_payload = api.get("/api/models")
            models = models_payload.get("models", [])
        except api.ApiError:
            models = []
        if models:
            for m in models:
                cfg = m.get("config") or {}
                ui.card(
                    f'<div style="display:flex;justify-content:space-between;gap:8px;align-items:center;flex-wrap:wrap">'
                    f'<h3 style="margin:0">{ui.esc(m["display_name"])}</h3>'
                    f'{ui.badge("Transfer learning" if m.get("transfer_learning") else "From scratch", "info" if m.get("transfer_learning") else "primary")}</div>'
                    f'<p class="av-muted av-small" style="margin:6px 0 8px 0">{ui.esc(m.get("summary", ""))}</p>'
                    + ui.bullet_list(m.get("architecture"))
                    + ui.kv_rows([
                        ("Epochs (default)", cfg.get("epochs", "—")),
                        ("Batch size", cfg.get("batch_size", "—")),
                        ("Learning rate", f"{float(cfg.get('lr') or 0):.1e}" + (f" (backbone {float(cfg.get('lr_backbone')):.1e})" if cfg.get("lr_backbone") else "")),
                        ("Optimizer / scheduler / weight decay", f"{cfg.get('optimizer')} / {cfg.get('scheduler')} / {cfg.get('weight_decay')}"),
                        ("Parameters", f"{m.get('num_parameters'):,}" if m.get("num_parameters") else "see Model Training page after training"),
                    ])
                )
        else:
            st.info("Model registry is unavailable — start the backend to see the architecture details.")
        ui.card(
            "<h4>CNN and transfer-learning concepts</h4>"
            "<p><b>Custom CNN:</b> five convolutional blocks (32→64→128→256→256 channels) with 3×3 kernels, "
            "BatchNorm and ReLU, each followed by 2×2 max pooling; global average pooling then Dropout, Dense(128) and a "
            "38-way softmax head. Trained from random initialisation, so it learns all features from PlantVillage alone.</p>"
            "<p><b>Transfer learning:</b> MobileNetV3-Large and EfficientNet-B0 start from ImageNet weights. Their "
            "classifiers are replaced with 38-way heads. MobileNetV3 trains its head with the backbone frozen (warm-up), "
            "then unfreezes the last three feature blocks for fine-tuning with a lower learning rate. EfficientNet-B0 "
            "fine-tunes the whole network with a smaller learning rate for the backbone and a larger one for the head.</p>"
        )

    with tabs[3]:
        ui.section("Methodology & pipeline")
        steps = "".join(
            f'<div class="av-step"><div class="n">{i + 1}</div><h4>{ui.esc(t)}</h4><p>{ui.esc(d)}</p></div>'
            for i, (t, d) in enumerate(STEPS)
        )
        ui.md(f'<div class="av-steps">{steps}</div>')
        ui.section("Training profiles")
        ui.card(
            "<p><b>Quick profile</b> — a per-class subset selected by whole leaf groups (32 train / 8 val / 12 test images "
            "per class) with 4 epochs, batch 16 and early stopping. Intended for CPU-only pipeline verification; its "
            "results are clearly labelled as subset results and are never presented as full-dataset benchmarks.</p>"
            "<p><b>Full profile</b> — the complete leaf-cleaned training split, 15% leaf-grouped validation split and the "
            "official test split, with the full epoch schedules and batch sizes.</p>"
            "<p><b>Reliability:</b> predictions below the confidence threshold (default 65%) are flagged with the message "
            "<i>“Low-confidence prediction. Please upload a clearer image or consult an agricultural expert.”</i> and no "
            "disease diagnosis or management advice is forced. Uploads are validated for extension, size, decodability, "
            "format, minimum dimensions, aspect ratio and image intensity variation.</p>"
        )

    with tabs[4]:
        ui.section("Limitations & responsible use")
        ui.card(
            "<ul class='av-list-tight'>"
            "<li>PlantVillage images were largely captured under controlled conditions (uniform backgrounds, single leaves, "
            "consistent lighting). Predictions on real-world farm photographs — with clutter, shadows, multiple leaves, "
            "occlusions or disease stages not seen in training — may be significantly less reliable.</li>"
            "<li>The system covers only the 38 PlantVillage classes; it cannot recognise unknown diseases, nutrient "
            "deficiencies, pest damage or other plant species.</li>"
            "<li>Grad-CAM highlights regions that correlate with the prediction; it is an approximate explanation, not a "
            "causal proof of the model's reasoning.</li>"
            "<li>Quick-profile metrics come from a small per-class subset and verify the pipeline only. Full-dataset "
            "benchmark numbers require training with the full profile.</li>"
            "<li>Disease information and management advice are general educational references and may not match local "
            "regulations, crop varieties or resistance profiles.</li>"
            "<li><b>AgroVision AI does not replace professional agricultural diagnosis.</b> Always consult a qualified "
            "agronomist or extension expert before applying treatments.</li>"
            "<li>The demo stores uploaded images and predictions locally in SQLite and the data folder; no personal "
            "information is collected. The admin token protects training endpoints and should be changed in production.</li>"
            "</ul>"
        )

    with tabs[5]:
        ui.section("Technologies used")
        tech = [
            ("Deep learning", "PyTorch, torchvision (MobileNetV3-Large, EfficientNet-B0), custom CNN, Grad-CAM (custom forward/backward hooks)"),
            ("Data & ML", "HuggingFace PlantVillage archive (HTTP-range streaming), Pillow, NumPy, pandas, scikit-learn, matplotlib, plotly"),
            ("Backend", "FastAPI, Uvicorn, Pydantic v2, SQLite (Python sqlite3), python-multipart"),
            ("Frontend", "Streamlit 7-page dashboard, custom CSS light/dark themes, plotly charts"),
            ("Ops & tooling", "YAML configuration, python-dotenv, psutil, tqdm, pytest, rotating file logging, GitHub Actions (tests on push + manual benchmark dispatch)"),
        ]
        ui.card(ui.kv_rows([(k, ui.esc(v)) for k, v in tech]))

    with tabs[6]:
        ui.section("REST API reference", "FastAPI backend · interactive docs at /docs")
        rows = "".join(
            f'<div class="av-kv"><span class="k"><span class="av-badge {"primary" if mth == "GET" else ("warn" if mth == "POST" else "bad")}">{mth}</span> '
            f'<span class="av-mono" style="margin-left:6px">{ui.esc(path)}</span></span>'
            f'<span class="v" style="font-weight:500;max-width:60%;text-align:right">{ui.esc(desc)}</span></div>'
            for mth, path, desc in ENDPOINTS
        )
        ui.card(rows)
        ui.md('<p class="av-muted av-small">Training endpoints require the header <span class="av-mono">X-Admin-Token</span> '
              '(config.yaml → <span class="av-mono">api.default_admin_token</span>, overridable with <span class="av-mono">AGROVISION_ADMIN_TOKEN</span>). '
              'Static media: <span class="av-mono">/media</span> (uploads), <span class="av-mono">/plots</span>, <span class="av-mono">/reports</span>.</p>')

    with tabs[7]:
        ui.section("Run the complete application")
        ui.card(
            "<h4>1 · Install dependencies</h4>"
            "<pre class='av-mono' style='white-space:pre-wrap'>python -m pip install -r requirements.txt</pre>"
            "<h4>2 · Download dataset & build EDA (first time only)</h4>"
            "<pre class='av-mono' style='white-space:pre-wrap'>python train.py --prepare-data</pre>"
            "<h4>3 · Train (quick profile for CPU verification / full profile for benchmarks)</h4>"
            "<pre class='av-mono' style='white-space:pre-wrap'>python train.py --profile quick\npython train.py --profile full</pre>"
            "<h4>4 · Start backend + frontend</h4>"
            "<pre class='av-mono' style='white-space:pre-wrap'>python run.py</pre>"
            "<p class='av-muted av-small'>Backend: <span class='av-mono'>http://127.0.0.1:8000</span> (docs at /docs) · "
            "Frontend: <span class='av-mono'>http://127.0.0.1:8501</span>. Individual processes: "
            "<span class='av-mono'>python -m backend.api.main</span> and <span class='av-mono'>streamlit run frontend/app.py</span>.</p>"
            "<h4>5 · Tests</h4>"
            "<pre class='av-mono' style='white-space:pre-wrap'>python -m pytest tests -q</pre>"
        )
