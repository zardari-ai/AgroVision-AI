"""Evaluation metrics: accuracy, precision, recall, F1, per-class performance, timing, size."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from backend.labels import parse_class_name


@torch.no_grad()
def collect_predictions(model, loader, device: str | torch.device = "cpu") -> dict:
    """Run the model over a loader; return labels, predictions, probabilities and timings."""
    device = torch.device(device)
    model.eval().to(device)
    y_true, y_pred, y_score = [], [], []
    total_time = 0.0
    num_samples = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        _sync(device)
        start = time.perf_counter()
        logits = model(images)
        _sync(device)
        total_time += time.perf_counter() - start
        probs = torch.softmax(logits, dim=1)
        y_true.append(labels.cpu().numpy())
        y_pred.append(logits.argmax(dim=1).cpu().numpy())
        y_score.append(probs.cpu().numpy())
        num_samples += int(labels.size(0))
    return {
        "y_true": np.concatenate(y_true),
        "y_pred": np.concatenate(y_pred),
        "y_score": np.concatenate(y_score),
        "inference_time_sec": total_time,
        "num_samples": num_samples,
        "ms_per_image": 1000.0 * total_time / max(num_samples, 1),
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        try:
            torch.mps.synchronize()
        except Exception:  # noqa: BLE001
            pass


def measure_single_latency(model, image_tensor: torch.Tensor, device: str | torch.device = "cpu",
                           runs: int = 5) -> float:
    """Average single-image forward latency in milliseconds."""
    device = torch.device(device)
    model.eval().to(device)
    x = image_tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        model(x)  # warm-up
        _sync(device)
        start = time.perf_counter()
        for _ in range(runs):
            model(x)
        _sync(device)
        elapsed = time.perf_counter() - start
    return round(1000.0 * elapsed / max(runs, 1), 2)


def compute_metrics(y_true, y_pred, class_names: list[str], y_score=None) -> dict:
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), np.clip(row_sums, 1, None))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    per_class = []
    for i, cls in enumerate(class_names):
        info = parse_class_name(cls)
        per_class.append({
            "index": i,
            "class_name": cls,
            "plant": info["plant"],
            "disease": info["disease"],
            "is_healthy": info["is_healthy"],
            "support": int(support[i]),
            "precision": round(float(precision[i]), 5),
            "recall": round(float(recall[i]), 5),
            "f1": round(float(f1[i]), 5),
        })

    result = {
        "num_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "precision_macro": round(float(p_macro), 5),
        "recall_macro": round(float(r_macro), 5),
        "f1_macro": round(float(f1_macro), 5),
        "precision_weighted": round(float(p_w), 5),
        "recall_weighted": round(float(r_w), 5),
        "f1_weighted": round(float(f1_w), 5),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 4).tolist(),
        "class_names": list(class_names),
    }
    if y_score is not None:
        order = np.argsort(np.asarray(y_score), axis=1)
        result["top3_accuracy"] = round(float(np.mean([y_true[i] in order[i, -3:] for i in range(len(y_true))])), 5)
        result["top5_accuracy"] = round(float(np.mean([y_true[i] in order[i, -5:] for i in range(len(y_true))])), 5)
    return result


def model_size_mb(path: str | Path) -> float:
    p = Path(path)
    return round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0
