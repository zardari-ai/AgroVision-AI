"""All report figures: training curves, confusion matrices, comparison and EDA plots."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

logger = logging.getLogger(__name__)

GREEN = "#15803d"
LIGHT_GREEN = "#86efac"
ORANGE = "#ea580c"
BLUE = "#1d4ed8"
GRAY = "#64748b"


def _save(fig, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------
def plot_training_curves(history: dict, model_name: str, out_path: str | Path) -> Path:
    records = history.get("history", [])
    epochs = [r["epoch"] for r in records]
    best_epoch = history.get("best_epoch")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    ax.plot(epochs, [r["train_loss"] for r in records], marker="o", color=BLUE, label="Training loss")
    ax.plot(epochs, [r["val_loss"] for r in records], marker="s", color=ORANGE, label="Validation loss")
    ax.set_title(f"{history.get('display_name', model_name)} - Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.legend()
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(epochs, [r["train_accuracy"] for r in records], marker="o", color=BLUE, label="Training accuracy")
    ax.plot(epochs, [r["val_accuracy"] for r in records], marker="s", color=GREEN, label="Validation accuracy")
    ax.plot(epochs, [r["val_macro_f1"] for r in records], marker="^", color=ORANGE, linestyle="--", label="Validation macro F1")
    ax.set_title(f"{history.get('display_name', model_name)} - Accuracy / Macro F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    if best_epoch and best_epoch in epochs:
        for a in axes:
            a.axvline(best_epoch, color=GRAY, linestyle=":", linewidth=1.2, label=f"Best epoch ({best_epoch})")
        axes[0].legend()
    fig.suptitle(
        f"{history.get('display_name', model_name)} - training history ({history.get('profile', '')} profile)",
        fontsize=12,
    )
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm, class_names: list[str], title: str, out_path: str | Path,
                          normalize: bool = False) -> Path:
    cm = np.asarray(cm, dtype=float)
    n = len(class_names)
    if normalize:
        cm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    short = [c.split("___")[0].strip()[:10] + "|" + c.split("___")[-1].strip().replace("_", " ")[:16] for c in class_names]
    fig, ax = plt.subplots(figsize=(max(10, n * 0.52), max(9, n * 0.48)))
    cmap = LinearSegmentedColormap.from_list("agro", ["#ffffff", "#bbf7d0", "#22c55e", "#166534"])
    vmax = 1.0 if normalize else float(cm.max() or 1.0)
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap, vmin=0, vmax=vmax)
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(short, rotation=90, fontsize=6.5)
    ax.set_yticklabels(short, fontsize=6.5)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Normalized recall" if normalize else "Images")
    thresh = vmax * 0.6
    for i in range(n):
        for j in range(n):
            val = cm[i, j]
            if val > 0:
                text = f"{val:.2f}" if normalize else f"{int(val)}"
                ax.text(j, i, text, ha="center", va="center", fontsize=4.6,
                        color="white" if val > thresh else "#14532d")
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Per-class F1
# ---------------------------------------------------------------------------
def plot_per_class_f1(per_class: list[dict], title: str, out_path: str | Path) -> Path:
    rows = sorted(per_class, key=lambda r: r["f1"])
    labels = [f"{r['plant']} - {r['disease']} (n={r['support']})" for r in rows]
    values = [r["f1"] for r in rows]
    colors = [GREEN if r["is_healthy"] else ORANGE for r in rows]
    fig, ax = plt.subplots(figsize=(10, max(6, 0.32 * len(rows) + 1.5)))
    bars = ax.barh(labels, values, color=colors, alpha=0.88)
    for bar, v in zip(bars, values):
        ax.text(min(v + 0.01, 1.0), bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=7.5)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("F1-score")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------
def plot_model_comparison(models_summary: list[dict], out_path: str | Path, metric_key: str = "val") -> Path:
    names = [m.get("display_name", m["model_name"]) for m in models_summary]
    metric_names = [("accuracy", "Accuracy"), ("f1_macro", "Macro F1"), ("f1_weighted", "Weighted F1")]
    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5.2))
    palette = [BLUE, GREEN, ORANGE]
    for idx, (key, label) in enumerate(metric_names):
        vals = [float(m.get(metric_key, {}).get(key) or 0) for m in models_summary]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=label, color=palette[idx], alpha=0.9)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on validation split (selected model is the highest macro F1)")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Dataset EDA plots
# ---------------------------------------------------------------------------
def plot_dataset_class_distribution(metadata: dict, out_path: str | Path) -> Path:
    classes = sorted(metadata["classes"], key=lambda c: c["total"])
    labels = [f"{c['plant']} - {c['disease']}" for c in classes]
    totals = [c["total"] for c in classes]
    colors = [GREEN if c["is_healthy"] else ORANGE for c in classes]
    fig, ax = plt.subplots(figsize=(10, max(8, 0.30 * len(classes) + 1.5)))
    bars = ax.barh(labels, totals, color=colors, alpha=0.88)
    for bar, v in zip(bars, totals):
        ax.text(v + max(totals) * 0.004, bar.get_y() + bar.get_height() / 2, str(v), va="center", fontsize=7)
    ax.set_xlabel("Number of images")
    ax.set_title(f"PlantVillage class distribution - {metadata['total_images']} images, {len(classes)} classes "
                 f"(green = healthy, orange = diseased)")
    ax.set_xlim(0, max(totals) * 1.12)
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, out_path)


def plot_dataset_plant_distribution(metadata: dict, out_path: str | Path) -> Path:
    plants = sorted(metadata["plant_distribution"].values(), key=lambda p: p["total"])
    names = [p["plant"] for p in plants]
    train = [p["train"] for p in plants]
    test = [p["test"] for p in plants]
    total = [p["total"] for p in plants]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(names, train, color=GREEN, alpha=0.85, label="Train (official)")
    ax.barh(names, test, left=train, color="#0ea5e9", alpha=0.85, label="Test (official held-out)")
    for i, (t, v) in enumerate(zip(total, train)):
        ax.text(v + max(total) * 0.01, i, str(t), va="center", fontsize=8)
    ax.set_xlabel("Number of images")
    ax.set_title(f"Images per plant species (total {metadata['total_images']})")
    ax.set_xlim(0, max(total) * 1.1)
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, out_path)


def plot_sample_grid(items: list[tuple[Image.Image, str]], out_path: str | Path, cols: int = 4,
                     title: str | None = None) -> Path:
    if not items:
        raise ValueError("No images to plot")
    cols = min(cols, len(items))
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 3.35))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (img, label) in zip(axes, items):
        ax.imshow(img)
        ax.set_title(label, fontsize=7.5, wrap=True)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    return _save(fig, out_path)


def plot_augmentation_examples(image: Image.Image, preview_transform, out_path: str | Path,
                               n: int = 5, title: str | None = None, seed: int = 7) -> Path:
    import random

    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    panels = [(image.resize((224, 224)), "Original")]
    for i in range(n):
        panels.append((preview_transform(image), f"Augmented #{i + 1}"))
    return plot_sample_grid(panels, out_path, cols=3,
                            title=title or "Training augmentation preview (applied to training images only)")


def plot_health_summary(metadata: dict, out_path: str | Path) -> Path:
    healthy = sum(c["total"] for c in metadata["classes"] if c["is_healthy"])
    diseased = metadata["total_images"] - healthy
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    bars = ax.bar(["Healthy", "Diseased"], [healthy, diseased], color=[GREEN, ORANGE], width=0.55)
    for bar, v in zip(bars, [healthy, diseased]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(healthy, diseased) * 0.01,
                f"{v} ({v / metadata['total_images'] * 100:.1f}%)", ha="center", fontsize=10)
    ax.set_ylabel("Images")
    ax.set_title("Healthy vs diseased leaf images")
    ax.set_ylim(0, max(healthy, diseased) * 1.15)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, out_path)
