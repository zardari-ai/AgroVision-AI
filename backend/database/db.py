"""SQLite connection helpers and schema for AgroVision AI."""
from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from backend import config as cfg

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path TEXT NOT NULL,
    original_filename TEXT,
    predicted_class TEXT NOT NULL,
    plant TEXT NOT NULL,
    disease TEXT NOT NULL,
    is_healthy INTEGER NOT NULL DEFAULT 0,
    confidence REAL NOT NULL,
    low_confidence INTEGER NOT NULL DEFAULT 0,
    model_name TEXT NOT NULL,
    gradcam_path TEXT,
    top5_json TEXT,
    inference_ms REAL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at DESC);

CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL UNIQUE,
    display_name TEXT,
    checkpoint_path TEXT,
    profile TEXT,
    dataset_version TEXT,
    is_best INTEGER NOT NULL DEFAULT 0,
    val_accuracy REAL,
    val_macro_f1 REAL,
    val_weighted_f1 REAL,
    test_accuracy REAL,
    test_macro_f1 REAL,
    test_weighted_f1 REAL,
    test_precision_macro REAL,
    test_recall_macro REAL,
    num_parameters INTEGER,
    model_size_mb REAL,
    inference_ms_per_image REAL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    architecture TEXT NOT NULL,
    dataset_version TEXT,
    dataset_split TEXT,
    training_profile TEXT NOT NULL,
    subset_info TEXT,
    epochs INTEGER,
    best_epoch INTEGER,
    best_val_score REAL,
    best_val_metric TEXT,
    test_metrics TEXT,
    checkpoint_path TEXT,
    history_path TEXT,
    status TEXT NOT NULL DEFAULT 'trained',
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_experiments_arch ON training_experiments (architecture, id DESC);
"""


def get_db_path(db_path: str | Path | None = None) -> Path:
    path = Path(db_path) if db_path else cfg.path_of("database")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(get_db_path(db_path)), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def session(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> Path:
    path = get_db_path(db_path)
    with session(db_path) as conn:
        conn.executescript(SCHEMA)
    return path


if __name__ == "__main__":
    print(init_db())
