"""Disease knowledge base lookup and disclaimers."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

KNOWLEDGE_PATH = Path(__file__).resolve().parent / "disease_info.json"

DISCLAIMER = (
    "AgroVision AI is an educational decision-support prototype. PlantVillage images were largely "
    "captured under controlled conditions (single detached leaf, uniform background, steady lighting), "
    "so predictions on real-world farm photographs may be less reliable. The system does not replace "
    "professional agricultural diagnosis. Always consult a qualified agricultural expert before "
    "applying treatments."
)

LOW_CONFIDENCE_MESSAGE = (
    "Low-confidence prediction. Please upload a clearer image or consult an agricultural expert."
)


@lru_cache(maxsize=1)
def load_knowledge() -> dict:
    with KNOWLEDGE_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def get_disease_info(class_name: str) -> dict | None:
    kb = load_knowledge()
    entry = kb["classes"].get(class_name)
    if entry is None:
        return None
    return {"class_name": class_name, **entry}


def get_meta_disclaimer() -> str:
    return load_knowledge().get("_meta", {}).get("disclaimer", DISCLAIMER)
