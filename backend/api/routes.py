"""FastAPI routes for AgroVision AI."""
from __future__ import annotations

import io
import json
import logging
import os
import random
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, File, Form, Header, HTTPException, Query, UploadFile
from PIL import Image
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend import config as cfg
from backend.database import db as db_mod
from backend.database import models as db_models
from backend.dataset.preprocessing import (
    build_augmentation_preview_transform,
    build_sample_index,
    get_class_names,
)
from backend.evaluation import comparison
from backend.inference.predictor import (
    ImageValidationError,
    ModelUnavailableError,
    pil_to_data_url,
    run_prediction,
)
from backend.labels import load_metadata, parse_class_name
from backend.models.factory import MODEL_REGISTRY, MODEL_NAMES, display_name
from backend.training.configuration import hardware_info
from backend.training.status import job_log_path, pid_alive, read_status, tail_job_log, utcnow, write_status
from backend.training.train_all import parse_model_selection

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["agrovision"])

_JOB_LOCK = threading.Lock()
_JOB_PROC: subprocess.Popen | None = None


def _now_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts, tz=timezone.utc) if ts else datetime.now(timezone.utc)
    return dt.isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _enrich_prediction(p: dict) -> dict:
    out = dict(p)
    out["image_url"] = f"/media/{p['image_path']}" if p.get("image_path") else None
    out["gradcam_url"] = f"/media/{p['gradcam_path']}" if p.get("gradcam_path") else None
    if p.get("gradcam_path"):
        gp = str(p["gradcam_path"])
        if gp.endswith("_gradcam.png"):
            base = gp[: -len("_gradcam.png")]
            out["overlay_url"] = f"/media/{base}_overlay.png"
            out["heatmap_url"] = f"/media/{base}_heatmap.png"
    return out


def _safe_metadata() -> dict | None:
    try:
        return load_metadata(cfg.path_of("metadata_dir"))
    except FileNotFoundError:
        return None


def _model_file_info(name: str) -> dict:
    ckpt = cfg.path_of("checkpoints_dir") / f"{name}_best.pt"
    exists = ckpt.exists()
    return {
        "trained": exists,
        "checkpoint_path": str(ckpt) if exists else None,
        "trained_at": _now_iso(ckpt.stat().st_mtime) if exists else None,
    }


def _job_state() -> tuple[bool, dict]:
    st = read_status()
    running = st.get("state") == "running" and bool(pid_alive(st.get("pid")))
    global _JOB_PROC
    if not running and _JOB_PROC is not None and _JOB_PROC.poll() is None:
        running = True
    return running, st


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@router.get("/health")
def health():
    db_status = "ok"
    try:
        db_mod.init_db()
        with db_mod.session() as conn:
            conn.execute("SELECT 1").fetchone()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Database health check failed")
        db_status = f"error: {exc}"
    lb = comparison.get_leaderboard()
    running, _ = _job_state()
    trained = [name for name in MODEL_NAMES if (cfg.path_of("checkpoints_dir") / f"{name}_best.pt").exists()]
    hw = hardware_info()
    return {
        "status": "ok" if db_status == "ok" else "degraded",
        "app": cfg.CONFIG["project"]["name"],
        "version": cfg.CONFIG["project"]["version"],
        "database": db_status,
        "device": hw["device"],
        "cuda_available": hw["cuda_available"],
        "torch_version": hw["torch_version"],
        "trained_models": trained,
        "best_model": lb.get("selected_model") if lb else None,
        "training_running": running,
        "confidence_threshold": cfg.CONFIG["inference"]["confidence_threshold"],
        "timestamp": utcnow(),
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
@router.get("/models")
def list_models():
    try:
        db_mod.init_db()
    except Exception:  # noqa: BLE001
        logger.exception("DB init failed")
    db_rows = {m["model_name"]: m for m in db_models.list_models()}
    lb = comparison.get_leaderboard()
    lb_rows = {e["model_name"]: e for e in lb.get("models", [])} if lb else {}
    base_cfg = cfg.CONFIG["training"]
    models_out = []
    for name in MODEL_NAMES:
        reg = MODEL_REGISTRY[name]
        mcfg = base_cfg["models"][name]
        files = _model_file_info(name)
        row = db_rows.get(name)
        lb_row = lb_rows.get(name)
        ckpt_profile = None
        if files["trained"]:
            try:
                from backend.training.callbacks import load_checkpoint

                ckpt = load_checkpoint(files["checkpoint_path"], map_location="cpu")
                ckpt_profile = ckpt.get("profile")
            except Exception:  # noqa: BLE001
                logger.warning("Could not read checkpoint metadata for %s", name)
        hist = comparison.load_history(name)
        val = lb_row["val"] if lb_row else None
        test = lb_row["test"] if lb_row else None
        if val is None and row:
            val = {"accuracy": row.get("val_accuracy"), "f1_macro": row.get("val_macro_f1"),
                   "f1_weighted": row.get("val_weighted_f1")}
        if test is None and row and row.get("is_best") and row.get("test_accuracy") is not None:
            test = {"accuracy": row.get("test_accuracy"), "f1_macro": row.get("test_macro_f1"),
                    "f1_weighted": row.get("test_weighted_f1")}
        epochs = mcfg.get("epochs") or (mcfg.get("head_warmup_epochs", 0) + mcfg.get("finetune_epochs", 0))
        plots_dir = cfg.path_of("plots_dir")
        plots = {}
        for key, fname in {
            "confusion_matrix_val": f"confusion_matrix_{name}_validation.png",
            "per_class_f1_val": f"per_class_f1_{name}_validation.png",
            "confusion_matrix_test": f"confusion_matrix_{name}_test.png",
            "per_class_f1_test": f"per_class_f1_{name}_test.png",
            "training_curves": f"training_curves_{name}.png",
        }.items():
            if (plots_dir / fname).exists():
                plots[key] = f"/plots/{fname}"
        models_out.append({
            "model_name": name,
            "display_name": reg["display_name"],
            "summary": reg["summary"],
            "architecture": reg["architecture"],
            "transfer_learning": reg["transfer_learning"],
            "config": {
                "epochs": epochs,
                "batch_size": mcfg.get("batch_size"),
                "lr": mcfg.get("lr", mcfg.get("lr_head")),
                "lr_backbone": mcfg.get("lr_backbone", mcfg.get("lr_finetune")),
                "weight_decay": base_cfg.get("weight_decay"),
                "optimizer": base_cfg.get("optimizer"),
                "scheduler": base_cfg.get("scheduler"),
                "head_warmup_epochs": mcfg.get("head_warmup_epochs"),
                "finetune_epochs": mcfg.get("finetune_epochs"),
            },
            "trained": files["trained"],
            "checkpoint_path": files["checkpoint_path"],
            "trained_at": files["trained_at"],
            "profile": (lb_row.get("profile") if lb_row else None) or (row.get("profile") if row else None) or ckpt_profile,
            "is_best": bool(lb_row["is_best"]) if lb_row else bool(row and row.get("is_best")),
            "val": val,
            "test": test,
            "num_parameters": (lb_row or {}).get("num_parameters") or (row or {}).get("num_parameters"),
            "model_size_mb": (lb_row or {}).get("model_size_mb") or (row or {}).get("model_size_mb"),
            "inference_ms_per_image": (lb_row or {}).get("inference_ms_per_image") or (row or {}).get("inference_ms_per_image"),
            "history_summary": ({
                "epochs_completed": hist.get("epochs_completed"),
                "epochs_planned": hist.get("epochs_planned"),
                "best_epoch": hist.get("best_epoch"),
                "best_val_macro_f1": hist.get("best_val_macro_f1"),
                "best_val_accuracy": hist.get("best_val_accuracy"),
            } if hist else None),
            "plots": plots,
        })
    return {
        "models": models_out,
        "model_names": MODEL_NAMES,
        "best_model": lb.get("selected_model") if lb else next((m["model_name"] for m in models_out if m["is_best"]), None),
        "best_display_name": lb.get("selected_display_name") if lb else None,
        "leaderboard_profile": lb.get("profile") if lb else None,
        "is_full_dataset": lb.get("is_full_dataset") if lb else None,
        "benchmark_note": (lb.get("dataset") or {}).get("benchmark_note") if lb else None,
        "selection_protocol": {
            "metric": "validation macro F1",
            "test_evaluation": "Selected model is evaluated once on the held-out official PlantVillage test split.",
        },
        "profiles": {
            k: {
                "label": v["label"],
                "description": v["description"],
                "train_per_class": v.get("train_per_class"),
                "val_per_class": v.get("val_per_class"),
                "test_per_class": v.get("test_per_class"),
                "batch_size": v.get("batch_size"),
                "early_stopping_patience": v.get("early_stopping_patience"),
            }
            for k, v in cfg.CONFIG["profiles"].items()
        },
        "thresholds": {
            "confidence_threshold": cfg.CONFIG["inference"]["confidence_threshold"],
            "max_upload_mb": cfg.CONFIG["inference"]["max_upload_mb"],
            "allowed_extensions": cfg.CONFIG["inference"]["allowed_extensions"],
        },
        "admin_token_required": True,
    }


# ---------------------------------------------------------------------------
# Dataset statistics & explorer
# ---------------------------------------------------------------------------
@router.get("/statistics")
def statistics():
    metadata = _safe_metadata()
    if metadata is None:
        raise HTTPException(503, "Dataset metadata not found. Run `python -m backend.dataset.download` first.")
    eda_path = cfg.path_of("metadata_dir") / "eda_summary.json"
    eda = json.loads(eda_path.read_text(encoding="utf-8")) if eda_path.exists() else {}
    plots = eda.get("plots") or {}
    plot_urls = {k: f"/plots/{Path(v).name}" for k, v in plots.items()}
    try:
        db_mod.init_db()
        pred_count = db_models.count_predictions()
        recent = [_enrich_prediction(p) for p in db_models.list_predictions(limit=6)]
    except Exception:  # noqa: BLE001
        logger.exception("Could not query prediction history")
        pred_count, recent = 0, []
    trained = [n for n in MODEL_NAMES if (cfg.path_of("checkpoints_dir") / f"{n}_best.pt").exists()]
    lb = comparison.get_leaderboard()
    healthy_images = sum(c["total"] for c in metadata["classes"] if c["is_healthy"])
    return {
        "dataset": {
            "name": metadata["dataset"],
            "version": metadata["version"],
            "source_url": metadata["source_url"],
            "license": metadata.get("license"),
            "acquisition_provider": metadata.get("acquisition_provider"),
            "created_at": metadata.get("created_at"),
            "total_images": metadata["total_images"],
            "train_images": metadata["splits"]["train"]["count"],
            "test_images": metadata["splits"]["test"]["count"],
            "validation_note": metadata["splits"]["validation"]["note"],
            "num_classes": metadata["num_classes"],
            "num_plants": metadata["num_plants"],
            "num_disease_categories": metadata["num_disease_categories"],
            "num_healthy_classes": metadata["num_healthy_classes"],
            "num_diseased_classes": metadata["num_diseased_classes"],
            "healthy_images": healthy_images,
            "diseased_images": metadata["total_images"] - healthy_images,
            "corrupted_images": metadata["image_stats"]["corrupted_count"],
            "image_stats": metadata["image_stats"],
            "leaf_map_entries": metadata["leaf_grouping"]["leaf_map_entries"],
        },
        "plants": metadata["plant_distribution"],
        "classes": metadata["classes"],
        "diseases": metadata["diseases"],
        "plots": plot_urls,
        "predictions_count": pred_count,
        "trained_models": trained,
        "trained_models_count": len(trained),
        "recent_predictions": recent,
        "best_model": ({
            "model_name": lb["selected_model"],
            "display_name": lb["selected_display_name"],
            "profile": lb["profile"],
            "is_full_dataset": lb["is_full_dataset"],
            "val": lb["best"]["val"],
            "test": lb["best"]["test"],
            "benchmark_note": lb["dataset"]["benchmark_note"],
        } if lb else None),
        "profiles": {k: {"label": v["label"], "description": v["description"]} for k, v in cfg.CONFIG["profiles"].items()},
    }


@router.get("/dataset/samples")
def dataset_samples(class_name: str = Query(..., min_length=3), n: int = Query(8, ge=1, le=24),
                    split: Literal["train", "test"] | None = None):
    metadata = _safe_metadata()
    if metadata is None:
        raise HTTPException(503, "Dataset metadata not found. Run dataset download first.")
    valid = {c["name"] for c in metadata["classes"]}
    if class_name not in valid:
        raise HTTPException(404, f"Unknown class '{class_name}'.")
    samples = build_sample_index()
    pool = [s for s in samples if s["class_name"] == class_name and (split is None or s["split"] == split)]
    if not pool:
        raise HTTPException(404, f"No images found for '{class_name}'.")
    rng = random.Random()
    picked = rng.sample(pool, min(n, len(pool)))
    color_dir = cfg.path_of("raw_dir") / "color"
    images = []
    for s in picked:
        with Image.open(color_dir / s["rel_path"]) as im:
            thumb = im.convert("RGB")
            thumb.thumbnail((220, 220), Image.BILINEAR)
            images.append({"rel_path": s["rel_path"], "split": s["split"],
                           "data_url": pil_to_data_url(thumb, fmt="JPEG", quality=85)})
    return {"class_name": class_name, "class_info": parse_class_name(class_name), "images": images,
            "pool_size": len(pool)}


@router.get("/dataset/augmentation")
def dataset_augmentation(class_name: str = Query(..., min_length=3), seed: int = Query(7, ge=0)):
    metadata = _safe_metadata()
    if metadata is None:
        raise HTTPException(503, "Dataset metadata not found. Run dataset download first.")
    valid = {c["name"] for c in metadata["classes"]}
    if class_name not in valid:
        raise HTTPException(404, f"Unknown class '{class_name}'.")
    samples = build_sample_index()
    pool = [s for s in samples if s["class_name"] == class_name and s["split"] == "train"]
    if not pool:
        raise HTTPException(404, f"No training images for '{class_name}'.")
    sample = random.Random(seed).choice(pool)
    color_dir = cfg.path_of("raw_dir") / "color"
    with Image.open(color_dir / sample["rel_path"]) as im:
        base = im.convert("RGB")
    preview_tf = build_augmentation_preview_transform()

    panels = [{"title": "Original", "data_url": pil_to_data_url(base, fmt="JPEG", quality=88)}]
    for i in range(5):
        aug = preview_tf(base)
        panels.append({"title": f"Augmented #{i + 1}", "data_url": pil_to_data_url(aug, fmt="JPEG", quality=88)})
    return {"class_name": class_name, "class_info": parse_class_name(class_name), "rel_path": sample["rel_path"],
            "note": "Random augmentation is applied to training images only; validation and test images are never augmented.",
            "panels": panels}


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
@router.post("/predict")
async def predict(file: UploadFile = File(...), model_name: str | None = Form(default=None),
                  generate_gradcam: bool = Form(default=True)):
    max_bytes = int(float(cfg.CONFIG["inference"]["max_upload_mb"]) * 1024 * 1024)
    data = await file.read(max_bytes + 1)
    filename = file.filename or "upload.jpg"
    try:
        result = await run_in_threadpool(run_prediction, data, filename, model_name or None,
                                         bool(generate_gradcam), True)
    except ImageValidationError as exc:
        raise HTTPException(400, str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Prediction failed")
        raise HTTPException(500, f"Prediction failed: {exc}") from exc
    return result


# ---------------------------------------------------------------------------
# Prediction history
# ---------------------------------------------------------------------------
@router.get("/history")
def history(limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)):
    db_mod.init_db()
    items = [_enrich_prediction(p) for p in db_models.list_predictions(limit=limit, offset=offset)]
    return {"items": items, "total": db_models.count_predictions(), "limit": limit, "offset": offset}


@router.get("/history/{prediction_id}")
def history_detail(prediction_id: int):
    db_mod.init_db()
    record = db_models.get_prediction(prediction_id)
    if not record:
        raise HTTPException(404, f"Prediction #{prediction_id} not found.")
    return _enrich_prediction(record)


@router.delete("/history/{prediction_id}")
def history_delete(prediction_id: int):
    db_mod.init_db()
    record = db_models.delete_prediction(prediction_id)
    if not record:
        raise HTTPException(404, f"Prediction #{prediction_id} not found.")
    data_dir = cfg.path_of("data_dir")
    to_remove = []
    if record.get("image_path"):
        to_remove.append(data_dir / record["image_path"])
    gp = record.get("gradcam_path")
    if gp:
        base = str(gp)[: -len("_gradcam.png")] if str(gp).endswith("_gradcam.png") else str(gp)
        for suffix in ("_gradcam.png", "_overlay.png", "_heatmap.png"):
            to_remove.append(data_dir / (base + suffix))
    removed = []
    for path in to_remove:
        try:
            if path.exists():
                path.unlink()
                removed.append(path.name)
        except OSError:
            logger.warning("Could not delete file %s", path)
    return {"deleted": True, "id": prediction_id, "files_removed": removed}


# ---------------------------------------------------------------------------
# Training control
# ---------------------------------------------------------------------------
class TrainRequest(BaseModel):
    models: list[str] | str = "all"
    profile: Literal["quick", "full"] = "quick"
    epochs: int | None = Field(default=None, ge=1, le=200)
    batch_size: int | None = Field(default=None, ge=1, le=512)
    resume: bool = False


@router.post("/train")
def start_training(req: TrainRequest, x_admin_token: str | None = Header(default=None)):
    expected = cfg.admin_token()
    if not x_admin_token or x_admin_token != expected:
        raise HTTPException(403, "Authorised users only: provide the admin token in the X-Admin-Token header.")
    try:
        selected = parse_model_selection(req.models)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    global _JOB_PROC
    with _JOB_LOCK:
        running, st = _job_state()
        if running:
            raise HTTPException(409, f"A training job is already running (run_id={st.get('run_id')}, pid={st.get('pid')}). "
                                     "Wait for it to finish or check /api/training/status.")
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        cmd = [sys.executable, "-u", "train.py", "--models", ",".join(selected), "--profile", req.profile,
               "--run-id", run_id]
        if req.epochs:
            cmd += ["--epochs", str(req.epochs)]
        if req.batch_size:
            cmd += ["--batch-size", str(req.batch_size)]
        if req.resume:
            cmd += ["--resume"]
        log_path = job_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with open(log_path, "w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(cmd, cwd=str(cfg.PROJECT_ROOT), stdout=log_fh, stderr=subprocess.STDOUT,
                                    env=env, creationflags=creationflags)
        _JOB_PROC = proc
        write_status({
            "state": "running",
            "run_id": run_id,
            "pid": proc.pid,
            "profile": req.profile,
            "profile_label": cfg.CONFIG["profiles"][req.profile]["label"],
            "models_requested": selected,
            "models_done": [],
            "current_model": None,
            "display_name": None,
            "phase": "starting",
            "epoch": None,
            "total_epochs": None,
            "epoch_record": None,
            "best_val_macro_f1": None,
            "message": f"Training job queued: {', '.join(selected)} ({req.profile} profile). Starting subprocess...",
            "started_at": utcnow(),
            "updated_at": utcnow(),
            "finished_at": None,
            "error": None,
            "last_result": None,
            "leaderboard_summary": None,
        })
        logger.info("Started training job run_id=%s pid=%s cmd=%s", run_id, proc.pid, " ".join(cmd))
    return {
        "started": True,
        "run_id": run_id,
        "pid": proc.pid,
        "models": selected,
        "profile": req.profile,
        "epochs": req.epochs,
        "resume": req.resume,
        "message": "Training job started in the background. Poll /api/training/status for progress.",
    }


@router.get("/training/status")
def training_status():
    running, st = _job_state()
    out = dict(st)
    out["running"] = running
    out["logs"] = tail_job_log(lines=30)
    current = st.get("current_model")
    hist = comparison.load_history(current) if current else None
    out["history"] = hist.get("history", []) if hist else []
    out["hardware"] = hardware_info()
    out["profiles"] = {k: {"label": v["label"], "description": v["description"],
                           "train_per_class": v.get("train_per_class"), "batch_size": v.get("batch_size")}
                       for k, v in cfg.CONFIG["profiles"].items()}
    return out


@router.get("/training/history")
def training_history():
    db_mod.init_db()
    histories = {}
    for name in MODEL_NAMES:
        hist = comparison.load_history(name)
        if hist:
            histories[name] = {
                "model_name": name,
                "display_name": display_name(name),
                "profile": hist.get("profile"),
                "epochs_planned": hist.get("epochs_planned"),
                "epochs_completed": hist.get("epochs_completed"),
                "best_epoch": hist.get("best_epoch"),
                "best_val_macro_f1": hist.get("best_val_macro_f1"),
                "best_val_accuracy": hist.get("best_val_accuracy"),
                "train_config": hist.get("train_config"),
                "device": hist.get("device"),
                "history": hist.get("history", []),
            }
    running, st = _job_state()
    return {
        "experiments": db_models.list_experiments(limit=50),
        "histories": histories,
        "status": {"state": st.get("state"), "running": running, "run_id": st.get("run_id"),
                   "message": st.get("message")},
        "leaderboard": comparison.get_leaderboard(),
    }


# ---------------------------------------------------------------------------
# Analytics (advanced dashboard)
# ---------------------------------------------------------------------------
@router.get("/leaderboard")
def leaderboard():
    board = comparison.get_leaderboard()
    if not board:
        raise HTTPException(404, "No leaderboard yet. Run `python train.py` or POST /api/train first.")
    board = dict(board)
    board["plots_base"] = "/plots"
    board["available_splits"] = sorted({
        p.stem.replace(f"eval_{board['selected_model']}_", "")
        for p in cfg.path_of("reports_dir").glob(f"eval_{board['selected_model']}_*.json")
    })
    return board


@router.get("/analytics/overview")
def analytics_overview(days: int = Query(30, ge=1, le=365)):
    db_mod.init_db()
    board = comparison.get_leaderboard()
    best = (board or {}).get("best") or {}
    return {
        "generated_at": _now_iso(),
        "predictions": db_models.analytics_overview(days=days),
        "models": db_models.list_models(),
        "best_model": {
            "model_name": best.get("model_name"),
            "display_name": best.get("display_name"),
            "profile": (board or {}).get("profile"),
            "is_full_dataset": (board or {}).get("is_full_dataset"),
            "selection_metric": (board or {}).get("selection_metric"),
            "evaluated_at": (board or {}).get("evaluated_at"),
            "val": best.get("val") or {},
            "test": best.get("test") or {},
        },
        "system": hardware_info(),
    }


@router.get("/analytics/training/{model_name}")
def analytics_training(model_name: str):
    if model_name not in MODEL_NAMES:
        raise HTTPException(404, f"Unknown model '{model_name}'. Available: {MODEL_NAMES}")
    hist = comparison.load_history(model_name)
    if not hist:
        raise HTTPException(404, f"No training history for '{model_name}'. Train it first.")
    records = hist.get("history", []) or []
    phases: list[dict] = []
    for rec in records:
        phase = rec.get("phase", "train")
        if phases and phases[-1]["phase"] == phase:
            phases[-1]["to_epoch"] = rec["epoch"]
        else:
            phases.append({"phase": phase, "from_epoch": rec["epoch"], "to_epoch": rec["epoch"]})
    running, st = _job_state()
    ckpt = cfg.path_of("checkpoints_dir") / f"{model_name}_best.pt"
    return {
        "model_name": model_name,
        "display_name": display_name(model_name),
        "profile": hist.get("profile"),
        "epochs_planned": hist.get("epochs_planned"),
        "epochs_completed": hist.get("epochs_completed") or len(records),
        "best_epoch": hist.get("best_epoch"),
        "best_val_macro_f1": hist.get("best_val_macro_f1"),
        "best_val_accuracy": hist.get("best_val_accuracy"),
        "train_config": hist.get("train_config"),
        "device": hist.get("device"),
        "num_parameters": hist.get("num_parameters"),
        "transfer_learning": hist.get("transfer_learning"),
        "history": records,
        "phases": phases,
        "checkpoint": {
            "exists": ckpt.exists(),
            "path": str(ckpt) if ckpt.exists() else None,
            "size_mb": round(ckpt.stat().st_size / 1e6, 2) if ckpt.exists() else None,
            "saved_at": _now_iso(ckpt.stat().st_mtime) if ckpt.exists() else None,
        },
        "is_current_job": bool(running and st.get("current_model") == model_name),
        "job": {"state": st.get("state"), "running": running, "phase": st.get("phase")} if running else None,
    }


@router.get("/analytics/evaluation")
def analytics_evaluation(model: str = Query(...), split: str = Query("validation", pattern="^(validation|test)$")):
    if model not in MODEL_NAMES:
        raise HTTPException(404, f"Unknown model '{model}'. Available: {MODEL_NAMES}")
    path = comparison.evaluation_report_path(model, split)
    if not path.exists():
        raise HTTPException(404, f"No {split} evaluation report for '{model}'. Run evaluation first.")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"Could not read evaluation report: {exc}") from exc
    return {
        "model_name": model,
        "display_name": report.get("display_name"),
        "split": split,
        "profile": report.get("profile"),
        "is_full_dataset": report.get("is_full_dataset"),
        "evaluated_at": report.get("evaluated_at"),
        "num_samples": report.get("num_samples"),
        "class_names": report.get("class_names"),
        "confusion_matrix": report.get("confusion_matrix"),
        "confusion_matrix_normalized": report.get("confusion_matrix_normalized"),
        "per_class": report.get("per_class"),
        "metrics": {k: v for k, v in report.items()
                    if k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_weighted",
                             "recall_weighted", "f1_weighted", "top3_accuracy", "top5_accuracy", "num_classes")},
        "inference": report.get("inference"),
        "model_size_mb": report.get("model_size_mb"),
        "num_parameters": report.get("num_parameters"),
        "plots": report.get("plots"),
    }
