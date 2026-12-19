"""Typed data-access layer for prediction history, models and experiments."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from backend.database import db

logger = logging.getLogger(__name__)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class PredictionRecord:
    id: int | None = None
    image_path: str = ""
    original_filename: str | None = None
    predicted_class: str = ""
    plant: str = ""
    disease: str = ""
    is_healthy: bool = False
    confidence: float = 0.0
    low_confidence: bool = False
    model_name: str = ""
    gradcam_path: str | None = None
    top5: list[dict] = field(default_factory=list)
    inference_ms: float | None = None
    created_at: str = field(default_factory=utcnow)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["is_healthy"] = bool(self.is_healthy)
        data["low_confidence"] = bool(self.low_confidence)
        return data


@dataclass
class ModelInfo:
    model_name: str
    display_name: str | None = None
    checkpoint_path: str | None = None
    profile: str | None = None
    dataset_version: str | None = None
    is_best: bool = False
    val_accuracy: float | None = None
    val_macro_f1: float | None = None
    val_weighted_f1: float | None = None
    test_accuracy: float | None = None
    test_macro_f1: float | None = None
    test_weighted_f1: float | None = None
    test_precision_macro: float | None = None
    test_recall_macro: float | None = None
    num_parameters: int | None = None
    model_size_mb: float | None = None
    inference_ms_per_image: float | None = None
    updated_at: str | None = None


@dataclass
class TrainingExperiment:
    run_id: str | None = None
    architecture: str = ""
    dataset_version: str | None = None
    dataset_split: str | None = None
    training_profile: str = "quick"
    subset_info: dict | None = None
    epochs: int | None = None
    best_epoch: int | None = None
    best_val_score: float | None = None
    best_val_metric: str | None = "val_macro_f1"
    test_metrics: dict | None = None
    checkpoint_path: str | None = None
    history_path: str | None = None
    status: str = "trained"
    started_at: str | None = None
    finished_at: str | None = None


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def _row_to_prediction(row) -> dict:
    data = dict(row)
    data["is_healthy"] = bool(data["is_healthy"])
    data["low_confidence"] = bool(data["low_confidence"])
    try:
        data["top5"] = json.loads(data.pop("top5_json") or "[]")
    except Exception:  # noqa: BLE001
        data["top5"] = []
    return data


def record_prediction(pred: PredictionRecord, db_path=None) -> int:
    with db.session(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO predictions (image_path, original_filename, predicted_class, plant, disease,
                                        is_healthy, confidence, low_confidence, model_name, gradcam_path,
                                        top5_json, inference_ms, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (pred.image_path, pred.original_filename, pred.predicted_class, pred.plant, pred.disease,
             int(pred.is_healthy), float(pred.confidence), int(pred.low_confidence), pred.model_name,
             pred.gradcam_path, json.dumps(pred.top5), pred.inference_ms, pred.created_at or utcnow()),
        )
        return int(cur.lastrowid)


def list_predictions(limit: int = 50, offset: int = 0, db_path=None) -> list[dict]:
    with db.session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ? OFFSET ?", (int(limit), int(offset))
        ).fetchall()
    return [_row_to_prediction(r) for r in rows]


def count_predictions(db_path=None) -> int:
    with db.session(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])


def get_prediction(prediction_id: int, db_path=None) -> dict | None:
    with db.session(db_path) as conn:
        row = conn.execute("SELECT * FROM predictions WHERE id = ?", (int(prediction_id),)).fetchone()
    return _row_to_prediction(row) if row else None


def delete_prediction(prediction_id: int, db_path=None) -> dict | None:
    with db.session(db_path) as conn:
        row = conn.execute("SELECT * FROM predictions WHERE id = ?", (int(prediction_id),)).fetchone()
        if not row:
            return None
        conn.execute("DELETE FROM predictions WHERE id = ?", (int(prediction_id),))
    return _row_to_prediction(row)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def _percentile(values: list[float], pct: float) -> float | None:
    """Linear-interpolated percentile of an unsorted list."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    pos = (len(ordered) - 1) * pct / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return round(float(ordered[lo] * (1 - frac) + ordered[hi] * frac), 2)


def analytics_overview(days: int = 30, db_path=None) -> dict:
    """Aggregate the prediction history for the dashboard."""
    with db.session(db_path) as conn:
        rows = conn.execute(
            "SELECT confidence, low_confidence, is_healthy, model_name, plant, predicted_class, "
            "inference_ms, created_at FROM predictions ORDER BY id ASC"
        ).fetchall()
    items = [dict(r) for r in rows]
    total = len(items)
    confidences = [float(r["confidence"]) for r in items if r["confidence"] is not None]
    latencies = [float(r["inference_ms"]) for r in items if r["inference_ms"] is not None]
    low = sum(1 for r in items if r["low_confidence"])
    healthy = sum(1 for r in items if r["is_healthy"] and not r["low_confidence"])

    def tally(key: str) -> list[dict]:
        counts: dict[str, int] = {}
        for r in items:
            name = str(r[key] or "unknown")
            counts[name] = counts.get(name, 0) + 1
        return [{"name": k, "count": v} for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]

    histogram = [0] * 10
    for c in confidences:
        histogram[min(int(c * 10), 9)] += 1

    daily: dict[str, dict] = {}
    for r in items:
        day = str(r["created_at"] or "")[:10]
        if not day:
            continue
        bucket = daily.setdefault(day, {"date": day, "predictions": 0, "low_confidence": 0,
                                        "total_confidence": 0.0, "total_ms": 0.0, "ms_count": 0})
        bucket["predictions"] += 1
        bucket["low_confidence"] += int(bool(r["low_confidence"]))
        if r["confidence"] is not None:
            bucket["total_confidence"] += float(r["confidence"])
        if r["inference_ms"] is not None:
            bucket["total_ms"] += float(r["inference_ms"])
            bucket["ms_count"] += 1
    series = []
    for day in sorted(daily)[-days:]:
        b = daily[day]
        n = b["predictions"]
        series.append({
            "date": day,
            "predictions": n,
            "low_confidence": b["low_confidence"],
            "avg_confidence": round(b["total_confidence"] / n, 5) if n else None,
            "avg_ms": round(b["total_ms"] / b["ms_count"], 2) if b["ms_count"] else None,
        })

    classes = {}
    for r in items:
        classes[r["predicted_class"]] = classes.get(r["predicted_class"], 0) + 1

    return {
        "total_predictions": total,
        "low_confidence_count": low,
        "low_confidence_rate": round(low / total, 5) if total else None,
        "healthy_count": healthy,
        "diseased_count": sum(1 for r in items if not r["is_healthy"] and not r["low_confidence"]),
        "inconclusive_count": low,
        "avg_confidence": round(sum(confidences) / len(confidences), 5) if confidences else None,
        "median_confidence": _percentile(confidences, 50),
        "confidence_histogram": histogram,
        "latency_ms": {
            "avg": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "p50": _percentile(latencies, 50),
            "p90": _percentile(latencies, 90),
            "p99": _percentile(latencies, 99),
            "max": round(max(latencies), 2) if latencies else None,
            "samples": len(latencies),
        },
        "by_model": tally("model_name"),
        "by_plant": tally("plant"),
        "by_class": [{"name": k, "count": v}
                     for k, v in sorted(classes.items(), key=lambda kv: (-kv[1], kv[0]))[:15]],
        "daily": series,
        "first_prediction_at": items[0]["created_at"] if items else None,
        "last_prediction_at": items[-1]["created_at"] if items else None,
    }


def upsert_model(info: ModelInfo, db_path=None) -> None:
    data = asdict(info)
    data["updated_at"] = data["updated_at"] or utcnow()
    data["is_best"] = int(bool(data["is_best"]))
    columns = list(data.keys())
    placeholders = ", ".join("?" for _ in columns)
    updates = ", ".join(f"{c}=excluded.{c}" for c in columns if c != "model_name")
    with db.session(db_path) as conn:
        conn.execute(
            f"INSERT INTO models ({', '.join(columns)}) VALUES ({placeholders}) "
            f"ON CONFLICT(model_name) DO UPDATE SET {updates}",
            [data[c] for c in columns],
        )


def set_best_model(best_name: str | None, db_path=None) -> None:
    with db.session(db_path) as conn:
        conn.execute("UPDATE models SET is_best = 0")
        if best_name:
            conn.execute("UPDATE models SET is_best = 1 WHERE model_name = ?", (best_name,))


def list_models(db_path=None) -> list[dict]:
    with db.session(db_path) as conn:
        rows = conn.execute("SELECT * FROM models ORDER BY is_best DESC, val_macro_f1 DESC").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["is_best"] = bool(d["is_best"])
        out.append(d)
    return out


def get_model(model_name: str, db_path=None) -> dict | None:
    with db.session(db_path) as conn:
        row = conn.execute("SELECT * FROM models WHERE model_name = ?", (model_name,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["is_best"] = bool(d["is_best"])
    return d


# ---------------------------------------------------------------------------
# Training experiments
# ---------------------------------------------------------------------------
def record_experiment(exp: TrainingExperiment, db_path=None) -> int:
    data = asdict(exp)
    columns = ["run_id", "architecture", "dataset_version", "dataset_split", "training_profile",
               "subset_info", "epochs", "best_epoch", "best_val_score", "best_val_metric",
               "test_metrics", "checkpoint_path", "history_path", "status", "started_at", "finished_at"]
    values = []
    for c in columns:
        v = data[c]
        if c in ("subset_info", "test_metrics") and v is not None:
            v = json.dumps(v)
        values.append(v)
    with db.session(db_path) as conn:
        cur = conn.execute(
            f"INSERT INTO training_experiments ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
            values,
        )
        return int(cur.lastrowid)


def update_experiment_test_metrics(arch: str, profile: str, test_metrics: dict, db_path=None) -> None:
    with db.session(db_path) as conn:
        row = conn.execute(
            "SELECT id FROM training_experiments WHERE architecture = ? AND training_profile = ? ORDER BY id DESC LIMIT 1",
            (arch, profile),
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE training_experiments SET test_metrics = ?, status = 'evaluated' WHERE id = ?",
                (json.dumps(test_metrics), row["id"]),
            )


def list_experiments(limit: int = 50, db_path=None) -> list[dict]:
    with db.session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM training_experiments ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        for key in ("subset_info", "test_metrics"):
            if d.get(key):
                try:
                    d[key] = json.loads(d[key])
                except Exception:  # noqa: BLE001
                    pass
        out.append(d)
    return out


def latest_experiment(arch: str, profile: str | None = None, db_path=None) -> dict | None:
    with db.session(db_path) as conn:
        if profile:
            row = conn.execute(
                "SELECT * FROM training_experiments WHERE architecture = ? AND training_profile = ? ORDER BY id DESC LIMIT 1",
                (arch, profile),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM training_experiments WHERE architecture = ? ORDER BY id DESC LIMIT 1", (arch,)
            ).fetchone()
    if not row:
        return None
    d = dict(row)
    for key in ("subset_info", "test_metrics"):
        if d.get(key):
            try:
                d[key] = json.loads(d[key])
            except Exception:  # noqa: BLE001
                pass
    return d
