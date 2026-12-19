"""Training callbacks and persistence helpers: early stopping, timing, checkpoints, history."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


class EarlyStopping:
    """Stop training when the monitored validation metric stops improving."""

    def __init__(self, patience: int = 3, min_delta: float = 1e-4, mode: str = "max"):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.best: float | None = None
        self.best_epoch: int = 0
        self.counter: int = 0
        self.improved: bool = False

    def _better(self, value: float) -> bool:
        if self.best is None:
            return True
        return value > self.best + self.min_delta if self.mode == "max" else value < self.best - self.min_delta

    def step(self, value: float, epoch: int) -> bool:
        """Return True if training should stop."""
        self.improved = self._better(value)
        if self.improved:
            self.best = value
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience

    def state_dict(self) -> dict:
        return {"best": self.best, "best_epoch": self.best_epoch, "counter": self.counter}

    def load_state_dict(self, state: dict) -> None:
        self.best = state.get("best")
        self.best_epoch = int(state.get("best_epoch", 0))
        self.counter = int(state.get("counter", 0))


class EpochTimer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.start
        return False


def replace_with_retry(tmp: Path, path: Path, attempts: int = 20) -> None:
    for attempt in range(attempts):
        try:
            tmp.replace(path)
            return
        except OSError:
            # Windows can briefly deny the rename (antivirus / indexer holding the target open).
            time.sleep(0.05 if attempt < 5 else 0.2)
    tmp.replace(path)


def save_checkpoint(path: str | Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    replace_with_retry(tmp, path)
    return path


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict:
    return torch.load(Path(path), map_location=map_location, weights_only=False)


@dataclass
class TrainingHistory:
    """Incremental, resumable training history persisted as JSON."""

    model_name: str
    profile: str
    epochs_planned: int
    path: Path
    records: list[dict] = field(default_factory=list)
    best_epoch: int = 0
    best_val_macro_f1: float = 0.0
    best_val_accuracy: float = 0.0
    extra: dict = field(default_factory=dict)

    def append(self, record: dict) -> None:
        self.records.append(record)
        if record["val_macro_f1"] >= self.best_val_macro_f1:
            self.best_val_macro_f1 = float(record["val_macro_f1"])
            self.best_val_accuracy = float(record["val_accuracy"])
            self.best_epoch = int(record["epoch"])

    def save(self) -> None:
        payload = {
            "model_name": self.model_name,
            "profile": self.profile,
            "epochs_planned": self.epochs_planned,
            "epochs_completed": len(self.records),
            "best_epoch": self.best_epoch,
            "best_val_macro_f1": self.best_val_macro_f1,
            "best_val_accuracy": self.best_val_accuracy,
            "history": self.records,
            **self.extra,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        replace_with_retry(tmp, self.path)

    @classmethod
    def load_or_new(cls, path: Path, model_name: str, profile: str, epochs_planned: int) -> "TrainingHistory":
        if path.exists():
            try:
                data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
                if data.get("model_name") == model_name and data.get("profile") == profile:
                    hist = cls(
                        model_name=model_name, profile=profile, epochs_planned=epochs_planned, path=path,
                        records=list(data.get("history", [])),
                        best_epoch=int(data.get("best_epoch", 0)),
                        best_val_macro_f1=float(data.get("best_val_macro_f1", 0.0)),
                        best_val_accuracy=float(data.get("best_val_accuracy", 0.0)),
                    )
                    return hist
            except Exception:  # noqa: BLE001
                pass
        return cls(model_name=model_name, profile=profile, epochs_planned=epochs_planned, path=path)
