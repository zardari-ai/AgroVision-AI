"""Model evaluation, leaderboard and architecture comparison.

Protocol
--------
1. Every trained model is evaluated on the **validation** split.
2. The best model is selected by validation macro F1 (ties broken by validation accuracy).
3. The selected model is evaluated **once** on the held-out **test** split.
   Test data is never used for hyper-parameter or model selection.
"""
from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import torch

from backend import config as cfg
from backend.database import db as db_mod
from backend.database import models as db_models
from backend.dataset.preprocessing import (
    LeafDataset,
    build_eval_transform,
    make_loader,
    resolve_splits,
)
from backend.evaluation import metrics as M
from backend.evaluation import visualizations as V
from backend.models.factory import MODEL_NAMES, build_model, count_parameters, display_name
from backend.training.callbacks import load_checkpoint

logger = logging.getLogger(__name__)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def checkpoint_path(model_name: str) -> Path:
    return cfg.path_of("checkpoints_dir") / f"{model_name}_best.pt"


def history_path(model_name: str) -> Path:
    return cfg.path_of("reports_dir") / f"history_{model_name}.json"


def evaluation_report_path(model_name: str, split_name: str) -> Path:
    return cfg.path_of("reports_dir") / f"eval_{model_name}_{split_name}.json"


def leaderboard_path() -> Path:
    return cfg.path_of("reports_dir") / "leaderboard.json"


def load_history(model_name: str) -> dict | None:
    path = history_path(model_name)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def get_leaderboard() -> dict | None:
    path = leaderboard_path()
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _write_per_class_csv(per_class: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "class_name", "plant", "disease", "is_healthy", "support",
                         "precision", "recall", "f1"])
        for row in per_class:
            writer.writerow([row["index"], row["class_name"], row["plant"], row["disease"],
                             int(row["is_healthy"]), row["support"], row["precision"], row["recall"], row["f1"]])


def evaluate_checkpoint(model_name: str, samples: list[dict], split_name: str,
                        batch_size: int = 32, device: str | None = None,
                        save_plots: bool = True, profile_hint: str | None = None) -> dict:
    """Evaluate the saved best checkpoint of ``model_name`` on the given samples."""
    ckpt_path = checkpoint_path(model_name)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found for {model_name}: {ckpt_path}")
    device = device or str(cfg.CONFIG["training"].get("device", "auto"))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    class_names = list(ckpt["class_names"])
    model = build_model(model_name, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])

    eval_tf = build_eval_transform()
    dataset = LeafDataset(samples, cfg.path_of("raw_dir") / "color", transform=eval_tf)
    loader = make_loader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    preds = M.collect_predictions(model, loader, device=device)
    metrics = M.compute_metrics(preds["y_true"], preds["y_pred"], class_names, y_score=preds["y_score"])

    single_ms = M.measure_single_latency(model, dataset[0][0], device=device, runs=5)
    report = {
        "model_name": model_name,
        "display_name": display_name(model_name),
        "split": split_name,
        "profile": ckpt.get("profile", profile_hint),
        "is_full_dataset": (ckpt.get("profile", profile_hint) == "full"),
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_best_epoch": ckpt.get("best_epoch"),
        "training_selection_metric": ckpt.get("best_metric_name", "val_macro_f1"),
        "training_best_val_score": ckpt.get("best_metric"),
        "num_parameters": int(count_parameters(model)),
        "model_size_mb": M.model_size_mb(ckpt_path),
        "inference": {
            "ms_per_image_batched": round(preds["ms_per_image"], 2),
            "ms_per_image_single": single_ms,
            "total_sec": round(preds["inference_time_sec"], 2),
            "batch_size": batch_size,
            "device": str(device),
        },
        "evaluated_at": utcnow(),
        **{k: v for k, v in metrics.items() if k != "confusion_matrix"},
        "confusion_matrix": metrics["confusion_matrix"],
    }
    reports_dir = cfg.path_of("reports_dir")
    plots_dir = cfg.path_of("plots_dir")
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    report["plots"] = {
        "confusion_matrix": f"confusion_matrix_{model_name}_{split_name}.png",
        "confusion_matrix_normalized": f"confusion_matrix_{model_name}_{split_name}_normalized.png",
        "per_class_f1": f"per_class_f1_{model_name}_{split_name}.png",
    }
    report_path = evaluation_report_path(model_name, split_name)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_per_class_csv(metrics["per_class"], reports_dir / f"classification_report_{model_name}_{split_name}.csv")

    if save_plots:
        title = f"{display_name(model_name)} - {split_name} confusion matrix ({ckpt.get('profile', '')} profile)"
        V.plot_confusion_matrix(metrics["confusion_matrix"], class_names, title,
                                plots_dir / report["plots"]["confusion_matrix"], normalize=False)
        V.plot_confusion_matrix(metrics["confusion_matrix_normalized"], class_names, title + " (normalized)",
                                plots_dir / report["plots"]["confusion_matrix_normalized"], normalize=True)
        V.plot_per_class_f1(metrics["per_class"], f"{display_name(model_name)} - per-class F1 ({split_name})",
                            plots_dir / report["plots"]["per_class_f1"])
    logger.info("[eval] %s on %s: acc=%.4f macroF1=%.4f weightedF1=%.4f (n=%d)",
                model_name, split_name, report["accuracy"], report["f1_macro"], report["f1_weighted"],
                report["num_samples"])
    return report


def _compact(metrics: dict) -> dict:
    keys = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_weighted",
            "recall_weighted", "f1_weighted", "top3_accuracy", "top5_accuracy", "num_samples")
    return {k: metrics.get(k) for k in keys if k in metrics}


def run_evaluation(profile: str = "quick", device: str | None = None, progress=None) -> dict:
    """Evaluate all trained models (validation), select best, evaluate it once on test."""
    def emit(msg: str) -> None:
        logger.info(msg)
        if progress:
            progress(msg)

    cfg.ensure_dirs()
    db_mod.init_db()
    bundle = resolve_splits(profile)
    available: dict[str, dict] = {}
    for name in MODEL_NAMES:
        path = checkpoint_path(name)
        if not path.exists():
            continue
        ckpt = load_checkpoint(path, map_location="cpu")
        if ckpt.get("profile") == profile:
            available[name] = ckpt
    if not available:
        raise RuntimeError(f"No trained checkpoints found for profile '{profile}'. Train models first.")

    batch_size = int(cfg.CONFIG["profiles"][profile].get("batch_size") or
                     cfg.CONFIG["training"]["models"]["custom_cnn"].get("batch_size", 32))
    entries: list[dict] = []
    val_reports: dict[str, dict] = {}
    for name in MODEL_NAMES:
        if name not in available:
            emit(f"Skipping {display_name(name)}: no checkpoint for profile '{profile}'")
            continue
        emit(f"Evaluating {display_name(name)} on validation split ({len(bundle.val)} images)...")
        report = evaluate_checkpoint(name, bundle.val, "validation", batch_size=batch_size, device=device)
        val_reports[name] = report
        hist = load_history(name)
        if hist:
            V.plot_training_curves(hist, name, cfg.path_of("plots_dir") / f"training_curves_{name}.png")
        entries.append({
            "model_name": name,
            "display_name": display_name(name),
            "is_best": False,
            "profile": profile,
            "checkpoint": str(checkpoint_path(name)),
            "num_parameters": report["num_parameters"],
            "model_size_mb": report["model_size_mb"],
            "inference_ms_per_image": report["inference"]["ms_per_image_single"],
            "inference_ms_batched": report["inference"]["ms_per_image_batched"],
            "val": _compact(report),
            "test": None,
            "plots": {
                "confusion_matrix": f"confusion_matrix_{name}_validation.png",
                "per_class_f1": f"per_class_f1_{name}_validation.png",
            },
        })

    # Model selection uses validation macro F1 only.
    best_entry = max(entries, key=lambda e: (e["val"]["f1_macro"] or 0.0, e["val"]["accuracy"] or 0.0))
    best_name = best_entry["model_name"]
    best_entry["is_best"] = True
    for e in entries:
        e["is_best"] = e["model_name"] == best_name

    emit(f"Selected best model by validation macro F1: {display_name(best_name)}. "
         f"Evaluating it ONCE on the held-out test split ({len(bundle.test)} images)...")
    test_report = evaluate_checkpoint(best_name, bundle.test, "test", batch_size=batch_size, device=device)
    best_entry["test"] = _compact(test_report)
    best_entry["plots"]["confusion_matrix_test"] = f"confusion_matrix_{best_name}_test.png"
    best_entry["plots"]["per_class_f1_test"] = f"per_class_f1_{best_name}_test.png"

    summary = bundle.summary()
    is_full = bundle.is_full_dataset
    dataset_info = {
        "name": cfg.CONFIG["dataset"]["name"],
        "version": cfg.CONFIG["dataset"]["version"],
        "profile": profile,
        "profile_label": cfg.CONFIG["profiles"][profile]["label"],
        "is_full_dataset": is_full,
        "train_size": summary["train_size"],
        "val_size": summary["val_size"],
        "test_size": summary["test_size"],
        "full_split_sizes": summary["full_split_sizes"],
        "benchmark_note": (
            "Full dataset profile: official PlantVillage train/test split with a leaf-grouped validation split from train."
            if is_full else
            f"QUICK PROFILE: trained on a per-class subset ({summary['train_size']} train / {summary['val_size']} val / "
            f"{summary['test_size']} test images selected by leaf group). These numbers are for pipeline verification and "
            "are NOT full-dataset benchmark results."
        ),
    }

    leaderboard = {
        "profile": profile,
        "is_full_dataset": is_full,
        "selection_metric": "val_macro_f1",
        "selected_model": best_name,
        "selected_display_name": display_name(best_name),
        "evaluated_at": utcnow(),
        "dataset": dataset_info,
        "models": entries,
        "best": {
            "model_name": best_name,
            "display_name": display_name(best_name),
            "val": best_entry["val"],
            "test": best_entry["test"],
            "checkpoint": best_entry["checkpoint"],
            "plots": best_entry["plots"],
        },
        "plots": {"comparison": "model_comparison.png"},
    }
    plots_dir = cfg.path_of("plots_dir")
    V.plot_model_comparison(entries, plots_dir / "model_comparison.png", metric_key="val")
    leaderboard_path().write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")

    # Persist to SQLite
    for e in entries:
        val = e["val"]
        test = e["test"] or {}
        db_models.upsert_model(db_models.ModelInfo(
            model_name=e["model_name"],
            display_name=e["display_name"],
            checkpoint_path=e["checkpoint"],
            profile=profile,
            dataset_version=cfg.CONFIG["dataset"]["version"],
            is_best=e["is_best"],
            val_accuracy=val.get("accuracy"),
            val_macro_f1=val.get("f1_macro"),
            val_weighted_f1=val.get("f1_weighted"),
            test_accuracy=test.get("accuracy"),
            test_macro_f1=test.get("f1_macro"),
            test_weighted_f1=test.get("f1_weighted"),
            test_precision_macro=test.get("precision_macro"),
            test_recall_macro=test.get("recall_macro"),
            num_parameters=e["num_parameters"],
            model_size_mb=e["model_size_mb"],
            inference_ms_per_image=e["inference_ms_per_image"],
            updated_at=utcnow(),
        ))
    db_models.set_best_model(best_name)
    db_models.update_experiment_test_metrics(best_name, profile, _compact(test_report))

    emit(f"Leaderboard saved. Best: {display_name(best_name)} | val macro F1 "
         f"{best_entry['val']['f1_macro']:.4f} | test accuracy {test_report['accuracy']:.4f} | "
         f"test macro F1 {test_report['f1_macro']:.4f}")
    return leaderboard
