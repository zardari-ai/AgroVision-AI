"""Label helpers shared by dataset, training, evaluation and inference."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


def parse_class_name(class_name: str) -> dict:
    """Split a PlantVillage class name like ``Apple___Apple_scab`` into parts."""
    if "___" in class_name:
        plant_raw, disease_raw = class_name.split("___", 1)
    else:
        plant_raw, disease_raw = class_name, "healthy"
    is_healthy = disease_raw.strip().lower() == "healthy"
    return {
        "class_name": class_name,
        "plant": pretty_name(plant_raw),
        "disease": "Healthy" if is_healthy else pretty_name(disease_raw),
        "is_healthy": is_healthy,
    }


def pretty_name(raw: str) -> str:
    return " ".join(raw.replace("_", " ").split()).strip()


def derive_leaf_id(class_name: str, file_name: str, leaf_map: dict) -> str:
    """Reproduce the HuggingFace ``plant_village.py`` leaf_id grouping logic."""
    identifier = file_name.replace("_final_masked", "")
    if "___" in identifier:
        identifier = identifier.split("___")[-1]
    identifier = identifier.split("copy")[0]
    for ext in (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"):
        identifier = identifier.replace(ext, "")
    identifier = identifier.strip()
    key = identifier.lower().strip()
    suggestions = leaf_map.get(key)
    if suggestions:
        if len(suggestions) == 1:
            return suggestions[0]
        for suggestion in suggestions:
            if class_name in suggestion:
                return suggestion
        return f"fallback_{identifier}"
    return f"fallback_{identifier}"


@lru_cache(maxsize=4)
def _load_json_cached(path_str: str, mtime: float) -> dict:
    with open(path_str, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_leaf_map(path: Path) -> dict:
    if not path.exists():
        return {}
    return _load_json_cached(str(path), path.stat().st_mtime)


def load_metadata(metadata_dir: Path) -> dict:
    path = metadata_dir / "dataset_metadata.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset metadata not found at {path}. Run `python -m backend.dataset.download` first."
        )
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
