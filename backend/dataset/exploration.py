"""Exploratory data analysis: dataset statistics and visualizations."""
from __future__ import annotations

import json
import logging
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image

from backend import config as cfg
from backend.dataset.preprocessing import build_augmentation_preview_transform, build_sample_index
from backend.evaluation import visualizations as V
from backend.labels import load_metadata, parse_class_name

logger = logging.getLogger(__name__)

PLOT_FILES = {
    "class_distribution": "dataset_class_distribution.png",
    "plant_distribution": "dataset_plant_distribution.png",
    "health_summary": "dataset_healthy_vs_diseased_summary.png",
    "sample_grid": "dataset_sample_grid.png",
    "healthy_vs_diseased_examples": "dataset_healthy_vs_diseased_examples.png",
    "train_test_examples": "dataset_train_test_examples.png",
    "augmentation_examples": "dataset_augmentation_examples.png",
}


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def run_exploration(progress=None, seed: int | None = None) -> dict:
    """Create EDA plots in ``artifacts/plots`` and ``data/metadata/eda_summary.json``."""
    def emit(msg: str) -> None:
        logger.info(msg)
        if progress:
            progress(msg)

    metadata = load_metadata(cfg.path_of("metadata_dir"))
    color_dir = cfg.path_of("raw_dir") / "color"
    plots_dir = cfg.path_of("plots_dir")
    plots_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(cfg.CONFIG["dataset"]["seed"] if seed is None else seed))

    emit("EDA: class distribution, plant distribution and health summary plots...")
    V.plot_dataset_class_distribution(metadata, plots_dir / PLOT_FILES["class_distribution"])
    V.plot_dataset_plant_distribution(metadata, plots_dir / PLOT_FILES["plant_distribution"])
    V.plot_health_summary(metadata, plots_dir / PLOT_FILES["health_summary"])

    samples = build_sample_index()
    by_class: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"train": [], "test": []})
    for s in samples:
        by_class[s["class_name"]][s["split"]].append(s)
    class_names = sorted(by_class)

    # --- one random example per selected class (mixed healthy / diseased) -----
    healthy_classes = [c for c in class_names if parse_class_name(c)["is_healthy"]]
    diseased_classes = [c for c in class_names if not parse_class_name(c)["is_healthy"]]
    picked_classes = rng.sample(healthy_classes, 4) + rng.sample(diseased_classes, 8)
    items = []
    for cls in picked_classes:
        sample = rng.choice(by_class[cls]["train"] + by_class[cls]["test"])
        info = parse_class_name(cls)
        label = f"{info['plant']} - {info['disease']}\n[{sample['split']}]"
        items.append((_load_rgb(color_dir / sample["rel_path"]), label))
    rng.shuffle(items)
    V.plot_sample_grid(items, plots_dir / PLOT_FILES["sample_grid"], cols=4,
                       title="PlantVillage sample images (official train/test splits)")

    # --- healthy vs diseased examples -----------------------------------------
    h_items, d_items = [], []
    for cls in rng.sample(healthy_classes, 4):
        sample = rng.choice(by_class[cls]["train"])
        info = parse_class_name(cls)
        h_items.append((_load_rgb(color_dir / sample["rel_path"]), f"HEALTHY\n{info['plant']}"))
    for cls in rng.sample(diseased_classes, 4):
        sample = rng.choice(by_class[cls]["train"])
        info = parse_class_name(cls)
        d_items.append((_load_rgb(color_dir / sample["rel_path"]), f"DISEASED\n{info['plant']} - {info['disease']}"))
    V.plot_sample_grid(h_items + d_items, plots_dir / PLOT_FILES["healthy_vs_diseased_examples"], cols=4,
                       title="Healthy (top row) vs diseased (bottom row) leaves")

    # --- train vs test examples for a few classes -----------------------------
    tt_items = []
    for cls in rng.sample(class_names, 3):
        info = parse_class_name(cls)
        for split in ("train", "test"):
            for sample in rng.sample(by_class[cls][split], min(2, len(by_class[cls][split]))):
                tt_items.append((_load_rgb(color_dir / sample["rel_path"]),
                                 f"{info['plant']} - {info['disease']}\n[{split}]"))
    V.plot_sample_grid(tt_items, plots_dir / PLOT_FILES["train_test_examples"], cols=4,
                       title="Official train / test split examples (same class, different leaves)")

    # --- augmentation preview --------------------------------------------------
    aug_class = "Tomato___Late_blight" if "Tomato___Late_blight" in by_class else diseased_classes[0]
    aug_sample = rng.choice(by_class[aug_class]["train"])
    aug_img = _load_rgb(color_dir / aug_sample["rel_path"])
    V.plot_augmentation_examples(
        aug_img, build_augmentation_preview_transform(), plots_dir / PLOT_FILES["augmentation_examples"],
        n=5, title=f"Training augmentation preview - {parse_class_name(aug_class)['plant']} / "
                   f"{parse_class_name(aug_class)['disease']} (applied to training data only)",
    )

    plot_urls = {key: f"artifacts/plots/{fname}" for key, fname in PLOT_FILES.items()}
    healthy_total = sum(c["total"] for c in metadata["classes"] if c["is_healthy"])
    summary = {
        "dataset": {
            "name": metadata["dataset"],
            "version": metadata["version"],
            "license": metadata.get("license"),
            "source_url": metadata["source_url"],
            "acquisition_provider": metadata.get("acquisition_provider"),
            "created_at": metadata.get("created_at"),
        },
        "counts": {
            "total_images": metadata["total_images"],
            "train_images": metadata["splits"]["train"]["count"],
            "test_images": metadata["splits"]["test"]["count"],
            "validation_images_note": "Validation split is carved from train per profile, grouped by leaf_id.",
            "num_classes": metadata["num_classes"],
            "num_plant_categories": metadata["num_plants"],
            "num_disease_categories": metadata["num_disease_categories"],
            "num_healthy_classes": metadata["num_healthy_classes"],
            "num_diseased_classes": metadata["num_diseased_classes"],
            "healthy_images": healthy_total,
            "diseased_images": metadata["total_images"] - healthy_total,
            "corrupted_images": metadata["image_stats"]["corrupted_count"],
            "leaf_map_entries": metadata["leaf_grouping"]["leaf_map_entries"],
        },
        "image_stats": metadata["image_stats"],
        "plants": metadata["plant_distribution"],
        "classes": metadata["classes"],
        "diseases": metadata["diseases"],
        "plots": plot_urls,
        "examples": {
            "sample_grid_classes": picked_classes,
            "augmentation_class": aug_class,
        },
    }
    eda_path = cfg.path_of("metadata_dir") / "eda_summary.json"
    eda_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    emit(f"EDA complete: {len(plot_urls)} plots written to {plots_dir}")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    run_exploration(progress=print)
