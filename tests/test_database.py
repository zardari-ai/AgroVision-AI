"""SQLite persistence tests (isolated temporary databases)."""
from __future__ import annotations

import sqlite3

import pytest

from backend.database import db as db_mod
from backend.database import models as m


def test_init_db_creates_tables(tmp_db):
    with sqlite3.connect(tmp_db) as con:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"predictions", "models", "training_experiments"} <= tables


def test_prediction_crud(tmp_db):
    rec_id = m.record_prediction(m.PredictionRecord(
        image_path="uploads/a.jpg",
        original_filename="a.jpg",
        predicted_class="Tomato___Late_blight",
        plant="Tomato",
        disease="Late blight",
        is_healthy=False,
        confidence=0.82,
        low_confidence=False,
        model_name="custom_cnn",
        gradcam_path="uploads/a_gradcam.png",
        top5=[{"class_name": "Tomato___Late_blight", "probability": 0.82}],
        inference_ms=42.5,
        created_at="2026-12-18T10:00:00+00:00",
    ), db_path=tmp_db)
    assert rec_id > 0

    got = m.get_prediction(rec_id, db_path=tmp_db)
    assert got is not None
    assert got["predicted_class"] == "Tomato___Late_blight"
    assert got["plant"] == "Tomato"
    assert got["confidence"] == pytest.approx(0.82)
    assert got["low_confidence"] is False
    assert got["top5"][0]["class_name"] == "Tomato___Late_blight"

    assert m.count_predictions(db_path=tmp_db) == 1
    rows = m.list_predictions(limit=10, offset=0, db_path=tmp_db)
    assert len(rows) == 1
    assert rows[0]["id"] == rec_id

    deleted = m.delete_prediction(rec_id, db_path=tmp_db)
    assert deleted is not None and deleted["id"] == rec_id
    assert m.get_prediction(rec_id, db_path=tmp_db) is None
    assert m.count_predictions(db_path=tmp_db) == 0
    assert m.delete_prediction(rec_id, db_path=tmp_db) is None


def test_prediction_listing_order_and_pagination(tmp_db):
    for i in range(5):
        m.record_prediction(m.PredictionRecord(
            image_path=f"uploads/{i}.jpg",
            original_filename=f"{i}.jpg",
            predicted_class="Apple___Apple_scab",
            plant="Apple",
            disease="Apple scab",
            is_healthy=False,
            confidence=0.7 + i * 0.01,
            low_confidence=False,
            model_name="custom_cnn",
            gradcam_path=None,
            top5=None,
            inference_ms=10.0,
            created_at=f"2026-12-18T10:00:0{i}+00:00",
        ), db_path=tmp_db)
    rows = m.list_predictions(limit=2, offset=0, db_path=tmp_db)
    assert len(rows) == 2
    assert rows[0]["id"] > rows[1]["id"]
    rest = m.list_predictions(limit=10, offset=2, db_path=tmp_db)
    assert len(rest) == 3


def test_model_upsert_and_best(tmp_db):
    for name, best in (("custom_cnn", True), ("mobilenetv3", False)):
        m.upsert_model(m.ModelInfo(
            model_name=name,
            display_name=name,
            checkpoint_path=f"artifacts/checkpoints/{name}_best.pt",
            profile="quick",
            dataset_version="color-v1.0.0",
            is_best=best,
            val_accuracy=0.70,
            val_macro_f1=0.68,
            val_weighted_f1=0.71,
            test_accuracy=0.65 if best else None,
            test_macro_f1=0.63 if best else None,
            test_weighted_f1=0.66 if best else None,
            test_precision_macro=0.64 if best else None,
            test_recall_macro=0.62 if best else None,
            num_parameters=1000,
            model_size_mb=12.0,
            inference_ms_per_image=3.5,
            updated_at="2026-12-18T10:00:00+00:00",
        ), db_path=tmp_db)
    models = {row["model_name"]: row for row in m.list_models(db_path=tmp_db)}
    assert len(models) == 2
    assert models["custom_cnn"]["is_best"] in (1, True)
    assert models["mobilenetv3"]["is_best"] in (0, False)

    m.set_best_model("mobilenetv3", db_path=tmp_db)
    models = {row["model_name"]: row for row in m.list_models(db_path=tmp_db)}
    assert models["mobilenetv3"]["is_best"] in (1, True)
    assert models["custom_cnn"]["is_best"] in (0, False)
    assert sum(1 for row in models.values() if row["is_best"]) == 1

    # upsert again updates, does not duplicate
    m.upsert_model(m.ModelInfo(
        model_name="custom_cnn", display_name="Custom CNN", checkpoint_path="p", profile="quick",
        dataset_version="color-v1.0.0", is_best=False, val_accuracy=0.75, val_macro_f1=0.74,
        val_weighted_f1=0.76, test_accuracy=None, test_macro_f1=None, test_weighted_f1=None,
        test_precision_macro=None, test_recall_macro=None, num_parameters=1000, model_size_mb=12.0,
        inference_ms_per_image=3.5, updated_at="2026-12-18T10:05:00+00:00",
    ), db_path=tmp_db)
    got = m.get_model("custom_cnn", db_path=tmp_db)
    assert got["val_accuracy"] == pytest.approx(0.75)
    assert len(m.list_models(db_path=tmp_db)) == 2


def test_experiment_lifecycle(tmp_db):
    exp_id = m.record_experiment(m.TrainingExperiment(
        run_id="run-1",
        architecture="custom_cnn",
        dataset_version="color-v1.0.0",
        dataset_split="quick profile",
        training_profile="quick",
        subset_info={"train_size": 1273},
        epochs=4,
        best_epoch=4,
        best_val_score=0.5,
        best_val_metric="val_macro_f1",
        test_metrics=None,
        checkpoint_path="artifacts/checkpoints/custom_cnn_best.pt",
        history_path="artifacts/reports/history_custom_cnn.json",
        status="trained",
        started_at="2026-12-18T09:50:00+00:00",
        finished_at="2026-12-18T10:05:00+00:00",
    ), db_path=tmp_db)
    assert exp_id > 0

    experiments = {e["run_id"] for e in m.list_experiments(db_path=tmp_db)}
    assert "run-1" in experiments
    latest = m.latest_experiment("custom_cnn", "quick", db_path=tmp_db)
    assert latest is not None and latest["run_id"] == "run-1"

    m.update_experiment_test_metrics("custom_cnn", "quick", {"accuracy": 0.61, "f1_macro": 0.58}, db_path=tmp_db)
    latest = m.latest_experiment("custom_cnn", "quick", db_path=tmp_db)
    assert latest["test_metrics"]["accuracy"] == pytest.approx(0.61)
    assert latest["status"] == "evaluated"
    assert m.latest_experiment("mobilenetv3", db_path=tmp_db) is None


def test_init_db_is_idempotent(tmp_db):
    db_mod.init_db(tmp_db)
    db_mod.init_db(tmp_db)
    with sqlite3.connect(tmp_db) as con:
        assert con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0


def test_analytics_overview_on_empty_database(tmp_db):
    data = m.analytics_overview(db_path=tmp_db)
    assert data["total_predictions"] == 0
    assert data["avg_confidence"] is None
    assert data["latency_ms"]["p50"] is None
    assert data["confidence_histogram"] == [0] * 10
    assert data["daily"] == []


def test_analytics_overview_aggregates(tmp_db):
    rows = [
        ("Tomato___Late_blight", "Tomato", 0.91, False, "mobilenetv3", 20.0, "2026-12-19T08:00:00+00:00"),
        ("Tomato___healthy", "Tomato", 0.72, False, "mobilenetv3", 30.0, "2026-12-19T09:00:00+00:00"),
        ("Corn___Grey_leaf_spot", "Corn", 0.44, True, "custom_cnn", 60.0, "2026-12-18T10:00:00+00:00"),
        ("Apple___healthy", "Apple", 0.13, True, "custom_cnn", 90.0, "2026-12-18T11:00:00+00:00"),
    ]
    for cls, plant, conf, low, model, ms, when in rows:
        m.record_prediction(m.PredictionRecord(
            image_path="uploads/x.jpg", predicted_class=cls, plant=plant, disease="d",
            is_healthy=not low, confidence=conf, low_confidence=low, model_name=model,
            inference_ms=ms, created_at=when,
        ), db_path=tmp_db)

    data = m.analytics_overview(db_path=tmp_db)
    assert data["total_predictions"] == 4
    assert data["low_confidence_count"] == 2
    assert data["low_confidence_rate"] == 0.5
    assert data["avg_confidence"] == round((0.91 + 0.72 + 0.44 + 0.13) / 4, 5)
    assert data["median_confidence"] == round((0.44 + 0.72) / 2, 2)
    assert data["latency_ms"]["p50"] == 45.0
    assert data["latency_ms"]["p99"] == 89.1
    assert data["confidence_histogram"][9] == 1   # 90-100%
    assert data["confidence_histogram"][7] == 1   # 70-80%
    assert data["confidence_histogram"][4] == 1   # 40-50%
    assert data["confidence_histogram"][1] == 1   # 10-20%
    assert sum(data["confidence_histogram"]) == 4
    assert {d["name"]: d["count"] for d in data["by_model"]} == {"mobilenetv3": 2, "custom_cnn": 2}
    assert {d["name"]: d["count"] for d in data["by_plant"]} == {"Tomato": 2, "Corn": 1, "Apple": 1}
    days = {d["date"]: d for d in data["daily"]}
    assert set(days) == {"2026-12-18", "2026-12-19"}
    assert days["2026-12-19"]["predictions"] == 2 and days["2026-12-19"]["low_confidence"] == 0
    assert days["2026-12-18"]["avg_confidence"] == round((0.44 + 0.13) / 2, 5)
    assert days["2026-12-18"]["avg_ms"] == 75.0


def test_analytics_overview_respects_days_window(tmp_db):
    for day in range(1, 13):
        m.record_prediction(m.PredictionRecord(
            image_path="uploads/x.jpg", predicted_class="Tomato___Late_blight", plant="Tomato",
            disease="d", confidence=0.8, low_confidence=False, model_name="mobilenetv3",
            inference_ms=25.0, created_at=f"2026-12-{day:02d}T08:00:00+00:00",
        ), db_path=tmp_db)
    assert len(m.analytics_overview(days=30, db_path=tmp_db)["daily"]) == 12
    assert len(m.analytics_overview(days=5, db_path=tmp_db)["daily"]) == 5
