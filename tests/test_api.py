"""FastAPI endpoint tests using Starlette's TestClient."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import config as cfg
from backend.api.main import app
from backend.knowledge import LOW_CONFIDENCE_MESSAGE
from backend.models.factory import MODEL_NAMES


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _best_checkpoint_exists() -> bool:
    ckpt_dir = cfg.path_of("checkpoints_dir")
    return any((ckpt_dir / f"{name}_best.pt").exists() for name in MODEL_NAMES)


def _available_model_name() -> str | None:
    ckpt_dir = cfg.path_of("checkpoints_dir")
    lb = cfg.path_of("reports_dir") / "leaderboard.json"
    if lb.exists():
        try:
            name = json.loads(lb.read_text(encoding="utf-8")).get("selected_model")
            if name and (ckpt_dir / f"{name}_best.pt").exists():
                return name
        except Exception:  # noqa: BLE001
            pass
    for name in MODEL_NAMES:
        if (ckpt_dir / f"{name}_best.pt").exists():
            return name
    return None


# --------------------------------------------------------------------------- meta
def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "health" in r.json()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["app"]
    assert data["database"] == "ok"
    assert isinstance(data["trained_models"], list)
    assert "best_model" in data
    assert "training_running" in data
    assert data["torch_version"]


def test_models_endpoint(client):
    r = client.get("/api/models")
    assert r.status_code == 200
    data = r.json()
    names = [m["model_name"] for m in data["models"]]
    assert names == MODEL_NAMES
    assert set(data["profiles"]) >= {"quick", "full"}
    assert data["thresholds"]["confidence_threshold"] == pytest.approx(
        float(cfg.CONFIG["inference"]["confidence_threshold"])
    )
    assert data["thresholds"]["max_upload_mb"] == cfg.CONFIG["inference"]["max_upload_mb"]
    assert data["admin_token_required"] is True
    for m in data["models"]:
        assert m["display_name"]
        assert isinstance(m["architecture"], list)
        assert "config" in m


def test_statistics_endpoint(client):
    r = client.get("/api/statistics")
    assert r.status_code == 200
    data = r.json()
    assert data["dataset"]["total_images"] == 54305
    assert data["dataset"]["num_classes"] == 38
    assert len(data["classes"]) == 38
    assert data["dataset"]["corrupted_images"] == 0
    assert "predictions_count" in data
    assert "recent_predictions" in data
    assert len(data["diseases"]) >= 20


def test_dataset_samples_endpoint(client):
    r = client.get("/api/dataset/samples", params={"class_name": "Tomato___Late_blight", "n": 4, "split": "test"})
    assert r.status_code == 200
    data = r.json()
    assert data["class_name"] == "Tomato___Late_blight"
    assert 1 <= len(data["images"]) <= 4
    assert data["images"][0]["data_url"].startswith("data:image/jpeg;base64,")


def test_dataset_samples_unknown_class(client):
    r = client.get("/api/dataset/samples", params={"class_name": "Not___A_class"})
    assert r.status_code == 404


def test_dataset_augmentation_endpoint(client):
    r = client.get("/api/dataset/augmentation", params={"class_name": "Apple___Apple_scab", "seed": 3})
    assert r.status_code == 200
    data = r.json()
    assert len(data["panels"]) == 6
    assert all(p["data_url"].startswith("data:image/jpeg;base64,") for p in data["panels"])
    assert "training images only" in data["note"]


# --------------------------------------------------------------------------- predict
def test_predict_rejects_bad_extension(client, real_leaf_image, tmp_path):
    data, _ = real_leaf_image
    r = client.post("/api/predict", files={"file": ("leaf.txt", data, "text/plain")})
    assert r.status_code == 400


def test_predict_rejects_non_image(client, tmp_path):
    r = client.post("/api/predict", files={"file": ("fake.jpg", b"not-an-image-bytes", "image/jpeg")})
    assert r.status_code == 400
    assert "valid" in r.json()["detail"].lower()


def test_predict_rejects_blank_image(client):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (100, 100, 100)).save(buf, format="PNG")
    r = client.post("/api/predict", files={"file": ("blank.png", buf.getvalue(), "image/png")})
    assert r.status_code == 400


def test_predict_unknown_model_returns_503(client, synthetic_leaf_bytes):
    data, name = synthetic_leaf_bytes
    r = client.post("/api/predict", files={"file": (name, data, "image/jpeg")}, data={"model_name": "nope"})
    assert r.status_code == 503


def test_predict_and_history_lifecycle(client, real_leaf_image):
    model_name = _available_model_name()
    if model_name is None:
        pytest.skip("No trained checkpoint available yet")
    data, name = real_leaf_image
    r = client.post(
        "/api/predict",
        files={"file": (name, data, "image/jpeg")},
        data={"model_name": model_name, "generate_gradcam": "true"},
    )
    assert r.status_code == 200, r.text
    res = r.json()
    pred_id = res["id"]
    try:
        assert res["predicted_class"]
        assert res["plant"]
        assert res["disease"]
        assert 0.0 <= res["confidence"] <= 1.0
        assert res["confidence_percent"] == pytest.approx(res["confidence"] * 100, abs=0.05)
        assert len(res["top5"]) == 5
        assert res["top5"][0]["probability"] >= res["top5"][-1]["probability"]
        assert res["model_name"] == model_name
        assert res["inference_ms"] > 0
        assert res["disclaimer"]
        assert res["report_html"].startswith("<!DOCTYPE html>")

        # Grad-CAM artefacts
        gradcam = res["gradcam"]
        assert gradcam["images"]["composite"].startswith("data:image/png;base64,")
        assert gradcam["images"]["overlay"].startswith("data:image/png;base64,")
        assert gradcam["images"]["heatmap"].startswith("data:image/png;base64,")
        assert gradcam["explanation"]
        assert gradcam["focus"]["region"]
        assert len(gradcam["focus"]["grid"]) == 3
        assert res["gradcam_url"] and res["gradcam_url"].startswith("/media/")

        # Low-confidence contract
        if res["low_confidence"]:
            assert res["low_confidence_message"] == LOW_CONFIDENCE_MESSAGE
            assert res["disease_info"] is None
        else:
            assert res["confidence"] >= res["confidence_threshold"]
            assert res["disease_info"] is not None
            assert res["disease_info"]["management"]

        # Media is served statically
        media = client.get(res["gradcam_url"])
        assert media.status_code == 200

        # History endpoints
        listing = client.get("/api/history", params={"limit": 50})
        assert listing.status_code == 200
        ids = [item["id"] for item in listing.json()["items"]]
        assert pred_id in ids

        detail = client.get(f"/api/history/{pred_id}")
        assert detail.status_code == 200
        assert detail.json()["id"] == pred_id
        assert detail.json()["predicted_class"] == res["predicted_class"]
    finally:
        if pred_id is not None:
            d = client.delete(f"/api/history/{pred_id}")
            assert d.status_code == 200
            assert d.json()["deleted"] is True

    assert client.get(f"/api/history/{pred_id}").status_code == 404
    assert client.delete(f"/api/history/{pred_id}").status_code == 404


def test_history_missing_id_404(client):
    assert client.get("/api/history/99999999").status_code == 404


# --------------------------------------------------------------------------- training control
def test_train_requires_admin_token(client):
    r = client.post("/api/train", json={"models": "all", "profile": "quick"})
    assert r.status_code == 403
    r = client.post("/api/train", json={"models": "all", "profile": "quick"}, headers={"X-Admin-Token": "wrong"})
    assert r.status_code == 403


def test_train_validates_model_names_without_launching(client):
    token = cfg.admin_token()
    r = client.post(
        "/api/train",
        json={"models": ["not_a_model"], "profile": "quick"},
        headers={"X-Admin-Token": token},
    )
    assert r.status_code == 422
    assert "Unknown model" in r.json()["detail"]


def test_train_validates_profile(client):
    token = cfg.admin_token()
    r = client.post(
        "/api/train",
        json={"models": "all", "profile": "gigantic"},
        headers={"X-Admin-Token": token},
    )
    assert r.status_code == 422


def test_training_status_endpoint(client):
    r = client.get("/api/training/status")
    assert r.status_code == 200
    data = r.json()
    assert "running" in data
    assert "hardware" in data
    assert "profiles" in data
    assert "state" in data


def test_training_history_endpoint(client):
    r = client.get("/api/training/history")
    assert r.status_code == 200
    data = r.json()
    assert "experiments" in data
    assert "histories" in data
    assert "status" in data
    for key, hist in data["histories"].items():
        assert hist["model_name"] == key
        assert isinstance(hist["history"], list)


# --------------------------------------------------------------------------- analytics
def test_leaderboard_endpoint(client):
    r = client.get("/api/leaderboard")
    if r.status_code == 404:
        pytest.skip("no leaderboard yet (train models first)")
    data = r.json()
    assert data["selected_model"] in MODEL_NAMES
    assert data["selection_metric"] == "val_macro_f1"
    assert isinstance(data["models"], list) and data["models"]
    assert sum(1 for m in data["models"] if m["is_best"]) == 1
    assert data["plots_base"] == "/plots"
    assert "validation" in data["available_splits"]


def test_analytics_overview_endpoint(client):
    r = client.get("/api/analytics/overview", params={"days": 30})
    assert r.status_code == 200
    data = r.json()
    pred = data["predictions"]
    assert len(pred["confidence_histogram"]) == 10
    assert set(pred["latency_ms"]) >= {"p50", "p90", "p99", "avg", "samples"}
    assert pred["total_predictions"] == sum(pred["confidence_histogram"])
    assert all(d["predictions"] > 0 for d in pred["daily"])
    assert {m["model_name"] for m in data["models"]} <= set(MODEL_NAMES)
    assert data["system"]["device"] in ("cpu", "cuda")
    assert "generated_at" in data


def test_analytics_overview_rejects_bad_days(client):
    assert client.get("/api/analytics/overview", params={"days": 0}).status_code == 422


def test_analytics_training_endpoint(client):
    r = client.get("/api/analytics/training/mobilenetv3")
    if r.status_code == 404:
        pytest.skip("mobilenetv3 has no training history yet")
    data = r.json()
    assert data["display_name"]
    assert data["epochs_completed"] == len(data["history"])
    assert data["history"][0]["epoch"] == 1
    spans = data["phases"]
    assert spans and spans[0]["from_epoch"] == 1
    assert spans[-1]["to_epoch"] == data["history"][-1]["epoch"]
    for prev, nxt in zip(spans, spans[1:]):
        assert nxt["from_epoch"] == prev["to_epoch"] + 1
        assert nxt["phase"] != prev["phase"]


def test_analytics_training_unknown_model(client):
    assert client.get("/api/analytics/training/does_not_exist").status_code == 404


def test_analytics_evaluation_endpoint(client):
    r = client.get("/api/analytics/evaluation", params={"model": "mobilenetv3", "split": "validation"})
    if r.status_code == 404:
        pytest.skip("no validation evaluation report yet")
    data = r.json()
    names = data["class_names"]
    matrix = data["confusion_matrix"]
    assert len(matrix) == len(names)
    assert all(len(row) == len(names) for row in matrix)
    assert sum(sum(row) for row in matrix) == data["num_samples"]
    assert len(data["per_class"]) == len(names)
    assert data["metrics"]["accuracy"] is not None
    assert 0.0 <= float(data["metrics"]["accuracy"]) <= 1.0
    assert 0.0 <= data["metrics"]["f1_macro"] <= 1.0


def test_analytics_evaluation_rejects_unknown_split(client):
    assert client.get("/api/analytics/evaluation",
                      params={"model": "mobilenetv3", "split": "train"}).status_code == 422
