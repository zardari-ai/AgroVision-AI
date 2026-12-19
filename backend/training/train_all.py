"""Automated end-to-end training orchestration: all models -> evaluation -> leaderboard."""
from __future__ import annotations

import gc
import logging
from datetime import datetime, timezone
from typing import Callable

import torch

from backend import config as cfg
from backend.database import db as db_mod
from backend.database import models as db_models
from backend.dataset.download import download_dataset
from backend.dataset.preprocessing import build_datasets, get_class_names, make_loader, resolve_splits
from backend.evaluation import comparison
from backend.models.factory import MODEL_NAMES, build_model, display_name
from backend.training.configuration import build_train_config, hardware_info
from backend.training.status import StatusWriter
from backend.training.trainer import Trainer

logger = logging.getLogger(__name__)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_model_selection(models: str | list[str] | None) -> list[str]:
    if models is None or models == "all":
        return list(MODEL_NAMES)
    if isinstance(models, str):
        names = [m.strip() for m in models.split(",") if m.strip()]
    else:
        names = list(models)
    if not names or names == ["all"]:
        return list(MODEL_NAMES)
    unknown = [n for n in names if n not in MODEL_NAMES]
    if unknown:
        raise ValueError(f"Unknown model(s): {unknown}. Available: {MODEL_NAMES}")
    return names


def run_training(models: str | list[str] | None = None, profile: str = "quick",
                 epochs: int | None = None, resume: bool = False,
                 batch_size: int | None = None, run_id: str | None = None,
                 progress: Callable[[str], None] | None = None) -> dict:
    """Train the selected architectures and then evaluate/compare them."""
    selected = parse_model_selection(models)
    if profile not in cfg.CONFIG["profiles"]:
        raise ValueError(f"Unknown profile '{profile}'")
    run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    cfg.ensure_dirs()
    db_mod.init_db()

    status = StatusWriter(run_id, profile, selected)

    def emit(msg: str) -> None:
        logger.info(msg)
        if progress:
            progress(msg)

    try:
        hw = hardware_info()
        status.update(phase="dataset", message=f"Hardware: {hw['device']} | torch {hw['torch_version']} | "
                                                f"threads {hw['cpu_threads']}. Checking dataset cache...")
        meta = download_dataset(progress=lambda m: status.update(message=m))
        class_names = get_class_names(meta)
        num_classes = len(class_names)

        status.update(phase="splits", message=f"Building '{profile}' profile splits...")
        bundle = resolve_splits(profile)
        split_summary = bundle.summary()
        emit(f"Splits [{profile}]: train={split_summary['train_size']} val={split_summary['val_size']} "
             f"test={split_summary['test_size']} (leaf_id overlap={split_summary['leaf_id_overlap']})")

        results: list[dict] = []
        for model_name in selected:
            tcfg = build_train_config(model_name, profile, epochs=epochs, batch_size=batch_size, resume=resume)
            started_at = utcnow()
            status.update(
                current_model=model_name, display_name=tcfg.display_name, phase="loading_data",
                epoch=None, total_epochs=tcfg.epochs, epoch_record=None, error=None,
                message=f"Loading datasets for {tcfg.display_name}...",
            )
            ds_bundle, train_ds, val_ds, _ = build_datasets(profile)
            train_loader = make_loader(train_ds, tcfg.batch_size, shuffle=True, num_workers=tcfg.num_workers)
            val_loader = make_loader(val_ds, tcfg.batch_size, shuffle=False, num_workers=tcfg.num_workers)

            status.update(phase="building_model", message=f"Building {tcfg.display_name} (device: {tcfg.device})...")
            model = build_model(model_name, num_classes=num_classes, pretrained=tcfg.pretrained,
                                dropout=tcfg.dropout)
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            status.update(
                phase="training",
                message=f"Training {tcfg.display_name}: {tcfg.epochs} epochs, batch {tcfg.batch_size}, "
                        f"lr {tcfg.lr}, trainable params {trainable:,}. Resume={resume}",
            )

            def on_epoch(record, history, stopped_early, _status=status):
                _status.set_epoch(record, history, stopped_early)

            trainer = Trainer(tcfg, model, train_loader, val_loader, class_names, status_callback=on_epoch)
            result = trainer.fit()
            result["started_at"] = started_at
            result["finished_at"] = utcnow()
            results.append(result)

            db_models.record_experiment(db_models.TrainingExperiment(
                run_id=run_id,
                architecture=model_name,
                dataset_version=cfg.CONFIG["dataset"]["version"],
                dataset_split=f"{profile} profile (leaf-grouped validation split, official train/test)",
                training_profile=profile,
                subset_info=split_summary,
                epochs=result["epochs_run"],
                best_epoch=result["best_epoch"],
                best_val_score=result["best_val_macro_f1"],
                best_val_metric="val_macro_f1",
                test_metrics=None,
                checkpoint_path=result["best_checkpoint"],
                history_path=result["history_path"],
                status="trained",
                started_at=started_at,
                finished_at=result["finished_at"],
            ))
            done = list(status.data.get("models_done") or []) + [model_name]
            status.update(models_done=done, last_result=result,
                          message=f"{result['model_name']}: best val macro F1 {result['best_val_macro_f1']:.4f} "
                                  f"at epoch {result['best_epoch']}")
            emit(f"[{model_name}] done: {result['epochs_run']} epochs, best epoch {result['best_epoch']}, "
                 f"best val macro F1 {result['best_val_macro_f1']:.4f} -> {result['best_checkpoint']}")
            del trainer, model, train_loader, val_loader, train_ds, val_ds
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        status.update(phase="evaluating", current_model=None, display_name=None,
                      message="Evaluating all trained models on validation, selecting best by macro F1, "
                              "and evaluating the selected model on the held-out test split...")
        leaderboard = comparison.run_evaluation(profile, progress=lambda m: status.update(message=m))
        summary = {
            "selected_model": leaderboard["selected_model"],
            "selected_display_name": leaderboard["selected_display_name"],
            "best_val": leaderboard["best"]["val"],
            "best_test": leaderboard["best"]["test"],
            "is_full_dataset": leaderboard["is_full_dataset"],
            "models": [
                {"model_name": e["model_name"], "display_name": e["display_name"],
                 "val": e["val"], "test": e["test"]}
                for e in leaderboard["models"]
            ],
        }
        status.update(
            state="completed", phase="done", finished_at=utcnow(),
            leaderboard_summary=summary,
            message=f"Training & evaluation complete. Best model: {leaderboard['selected_display_name']} "
                    f"(val macro F1 {leaderboard['best']['val']['f1_macro']:.4f}, "
                    f"test accuracy {leaderboard['best']['test']['accuracy']:.4f})",
        )
        return {"run_id": run_id, "profile": profile, "results": results, "leaderboard": leaderboard}
    except Exception as exc:  # noqa: BLE001
        logger.exception("Training job failed")
        status.update(state="failed", phase="error", error=str(exc), finished_at=utcnow(),
                      message=f"Training failed: {exc}")
        raise
