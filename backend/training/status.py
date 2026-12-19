"""Shared training job status file (written by training process, read by the API)."""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from backend import config as cfg

logger = logging.getLogger(__name__)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def status_path() -> Path:
    return cfg.path_of("logs_dir") / "training_status.json"


def job_log_path() -> Path:
    return cfg.path_of("logs_dir") / "training_job.log"


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        import psutil  # type: ignore

        return psutil.pid_exists(int(pid))
    except Exception:  # noqa: BLE001
        try:
            os.kill(int(pid), 0)
            return True
        except Exception:  # noqa: BLE001
            return False


def write_status(data: dict, path: Path | None = None) -> None:
    path = Path(path) if path else status_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, default=str)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(payload, encoding="utf-8")
    for attempt in range(20):
        try:
            tmp.replace(path)
            return
        except OSError:
            # Windows can briefly deny the rename (antivirus / indexer holding the target open).
            time.sleep(0.05 if attempt < 5 else 0.2)
    try:
        path.write_text(payload, encoding="utf-8")
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def read_status(path: Path | None = None) -> dict:
    path = Path(path) if path else status_path()
    if not path.exists():
        return {"state": "idle", "message": "No training job has been started yet."}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"state": "idle", "message": "No training job has been started yet."}
    if data.get("state") == "running" and not pid_alive(data.get("pid")):
        data["state"] = "failed"
        data["error"] = data.get("error") or "Training process is no longer running (interrupted or crashed)."
        data["message"] = "Training process is no longer running."
        data["finished_at"] = data.get("finished_at") or data.get("updated_at")
    return data


def tail_job_log(lines: int = 25) -> list[str]:
    path = job_log_path()
    if not path.exists():
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return text[-lines:]
    except Exception:  # noqa: BLE001
        return []


class StatusWriter:
    """Atomically updates ``logs/training_status.json`` for the API/frontend."""

    def __init__(self, run_id: str, profile: str, models_requested: list[str], path: Path | None = None):
        self.path = Path(path) if path else status_path()
        self.data = {
            "state": "running",
            "run_id": run_id,
            "pid": os.getpid(),
            "profile": profile,
            "profile_label": cfg.CONFIG["profiles"][profile]["label"],
            "models_requested": list(models_requested),
            "models_done": [],
            "current_model": None,
            "display_name": None,
            "phase": "starting",
            "epoch": None,
            "total_epochs": None,
            "epoch_record": None,
            "best_val_macro_f1": None,
            "message": "Starting training job...",
            "started_at": utcnow(),
            "updated_at": utcnow(),
            "finished_at": None,
            "error": None,
            "last_result": None,
            "leaderboard_summary": None,
        }
        self.flush()

    def flush(self) -> None:
        self.data["updated_at"] = utcnow()
        write_status(self.data, self.path)

    def update(self, **kwargs) -> None:
        self.data.update(kwargs)
        self.flush()

    def message(self, text: str, **kwargs) -> None:
        logger.info(text)
        self.update(message=text, **kwargs)

    def set_epoch(self, record: dict, history, stopped_early: bool) -> None:
        self.data.update(
            epoch=record["epoch"],
            total_epochs=self.data.get("total_epochs") or history.epochs_planned,
            epoch_record=record,
            best_val_macro_f1=round(float(history.best_val_macro_f1), 5),
            message=f"{self.data.get('display_name') or self.data.get('current_model')}: epoch {record['epoch']} "
                    f"done - val accuracy {record['val_accuracy']:.4f}, val macro F1 {record['val_macro_f1']:.4f}",
        )
        self.flush()
