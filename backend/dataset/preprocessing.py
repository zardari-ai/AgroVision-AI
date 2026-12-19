"""Data preprocessing: label encoding, leaf-grouped splits, transforms, datasets.

Key guarantees
--------------
* The official PlantVillage train/test split is preserved exactly.
* A validation split is carved out of the *training* data while respecting
  ``leaf_id`` groups (images of the same physical leaf never straddle the
  train/validation boundary, and never appear across train/val/test).
* Random augmentation is applied to training images only; validation and test
  images use deterministic resize + normalisation.
* The ``quick`` profile selects a per-class subset of *leaf groups* (not
  individual images) so results are honest and leakage-free. Quick-profile
  numbers are never presented as full-dataset benchmarks.
"""
from __future__ import annotations

import csv
import json
import logging
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from backend import config as cfg
from backend.labels import derive_leaf_id, load_leaf_map, load_metadata, parse_class_name

logger = logging.getLogger(__name__)

INDEX_FILENAME = "samples_index.csv"


# ---------------------------------------------------------------------------
# Label encoding
# ---------------------------------------------------------------------------
def get_class_names(metadata: dict | None = None) -> list[str]:
    metadata = metadata or load_metadata(cfg.path_of("metadata_dir"))
    return [c["name"] for c in sorted(metadata["classes"], key=lambda c: c["index"])]


def get_class_to_index(class_names: list[str] | None = None) -> dict[str, int]:
    class_names = class_names or get_class_names()
    return {name: idx for idx, name in enumerate(class_names)}


def decode_class(class_names: list[str], index: int) -> dict:
    return parse_class_name(class_names[int(index)])


# ---------------------------------------------------------------------------
# Sample index (one row per dataset image)
# ---------------------------------------------------------------------------
def _index_path() -> Path:
    return cfg.path_of("metadata_dir") / INDEX_FILENAME


def build_sample_index(force: bool = False) -> list[dict]:
    """Map every official split entry to (local path, label index, leaf_id)."""
    path = _index_path()
    if path.exists() and not force:
        with path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            return [
                {"rel_path": r["rel_path"], "class_name": r["class_name"], "label": int(r["label"]),
                 "split": r["split"], "leaf_id": r["leaf_id"]}
                for r in rows
            ]

    raw_dir = cfg.path_of("raw_dir")
    class_names = get_class_names()
    class_to_idx = get_class_to_index(class_names)
    leaf_map = load_leaf_map(raw_dir / "leaf-map.json")
    samples: list[dict] = []
    for split, fname in (("train", "splits/color_train.txt"), ("test", "splits/color_test.txt")):
        split_file = raw_dir / fname
        if not split_file.exists():
            raise FileNotFoundError(f"Missing split file {split_file}. Run dataset download first.")
        for line in split_file.read_text(encoding="utf-8").splitlines():
            rel = line.strip()
            if not rel:
                continue
            parts = rel.split("/")
            if len(parts) < 4:
                continue
            class_name, file_name = parts[2], "/".join(parts[3:])
            leaf_id = derive_leaf_id(class_name, file_name, leaf_map)
            samples.append({
                "rel_path": f"{class_name}/{file_name}",
                "class_name": class_name,
                "label": class_to_idx[class_name],
                "split": split,
                "leaf_id": leaf_id,
            })

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.part")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["rel_path", "class_name", "label", "split", "leaf_id"])
        writer.writeheader()
        writer.writerows(samples)
    tmp.replace(path)
    return samples


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def make_validation_split(samples: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Stratified, leaf-group-aware validation split carved from training data."""
    by_class: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        by_class[s["class_name"]].append(s)
    rng = random.Random(seed)
    train_out: list[dict] = []
    val_out: list[dict] = []
    for cls in sorted(by_class):
        items = by_class[cls]
        groups: dict[str, list[dict]] = defaultdict(list)
        for s in items:
            groups[s["leaf_id"]].append(s)
        leaf_ids = sorted(groups)
        rng.shuffle(leaf_ids)
        target = int(round(len(items) * val_fraction))
        val_leaves: set[str] = set()
        val_count = 0
        if len(leaf_ids) > 1:
            for lid in leaf_ids:
                if val_count >= target or len(val_leaves) >= len(leaf_ids) - 1:
                    break
                val_leaves.add(lid)
                val_count += len(groups[lid])
        for lid in leaf_ids:
            if lid in val_leaves:
                val_out.extend(groups[lid])
            else:
                train_out.extend(groups[lid])
    return train_out, val_out


def subset_by_leaf_groups(samples: list[dict], per_class: int | None, seed: int) -> list[dict]:
    """Take whole leaf groups per class until ``per_class`` images are reached."""
    if per_class is None:
        return list(samples)
    rng = random.Random(seed)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        by_class[s["class_name"]].append(s)
    out: list[dict] = []
    for cls in sorted(by_class):
        items = by_class[cls]
        groups: dict[str, list[dict]] = defaultdict(list)
        for s in items:
            groups[s["leaf_id"]].append(s)
        leaf_ids = sorted(groups)
        rng.shuffle(leaf_ids)
        picked: list[dict] = []
        for lid in leaf_ids:
            if len(picked) >= per_class:
                break
            picked.extend(groups[lid])
        out.extend(picked)
    return out


@dataclass
class SplitBundle:
    profile: str
    train: list[dict]
    val: list[dict]
    test: list[dict]
    leaf_overlap: int = 0
    full_counts: dict = field(default_factory=dict)
    is_full_dataset: bool = False
    leakage_cleanup: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "profile": self.profile,
            "is_full_dataset": self.is_full_dataset,
            "train_size": len(self.train),
            "val_size": len(self.val),
            "test_size": len(self.test),
            "leaf_id_overlap": self.leaf_overlap,
            "full_split_sizes": self.full_counts,
            "leakage_cleanup": self.leakage_cleanup,
            "class_registry": sorted({s["class_name"] for s in self.train}),
        }


def _count_overlap(partitions: list[list[dict]]) -> int:
    key = lambda s: (s["class_name"], s["leaf_id"])
    sets = [set(key(s) for s in part) for part in partitions]
    return len((sets[0] & sets[1]) | (sets[0] & sets[2]) | (sets[1] & sets[2]))


def resolve_splits(profile: str = "quick", seed: int | None = None, use_cache: bool = True) -> SplitBundle:
    """Return train/val/test samples for the requested training profile."""
    cfg.ensure_dirs()
    if profile not in cfg.CONFIG["profiles"]:
        raise ValueError(f"Unknown profile '{profile}'. Choose from {list(cfg.CONFIG['profiles'])}.")
    seed = int(cfg.CONFIG["dataset"]["seed"] if seed is None else seed)
    cache_path = cfg.path_of("metadata_dir") / f"splits_{profile}.json"
    if use_cache and cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if data.get("seed") == seed:
                return SplitBundle(
                    profile=profile,
                    train=data["train"], val=data["val"], test=data["test"],
                    leaf_overlap=data["leaf_overlap"], full_counts=data["full_counts"],
                    is_full_dataset=data["is_full_dataset"],
                    leakage_cleanup=data.get("leakage_cleanup", {}),
                )
        except Exception:  # noqa: BLE001 - rebuild cache if unreadable
            logger.warning("Split cache unreadable; rebuilding.")

    samples = build_sample_index()
    train_all = [s for s in samples if s["split"] == "train"]
    test_all = [s for s in samples if s["split"] == "test"]

    # The official PlantVillage split places some copies of the same physical leaf in
    # both train and test. Keep the official test split untouched and remove those
    # leaf groups from training so no leaf spans partitions.
    test_keys = {(s["class_name"], s["leaf_id"]) for s in test_all}
    leaked_train = [s for s in train_all if (s["class_name"], s["leaf_id"]) in test_keys]
    leaked_groups = {(s["class_name"], s["leaf_id"]) for s in leaked_train}
    train_all = [s for s in train_all if (s["class_name"], s["leaf_id"]) not in test_keys]
    leakage_cleanup = {
        "note": ("Train images whose leaf_id also appears in the official test split were excluded "
                 "from training. The official test split itself is unchanged."),
        "shared_leaf_groups_in_official_split": len(leaked_groups),
        "train_images_excluded": len(leaked_train),
        "train_images_after_cleanup": len(train_all),
    }
    if leaked_groups:
        logger.info("Excluded %d train images (%d leaf groups) that share a leaf with the official test split.",
                    len(leaked_train), len(leaked_groups))

    val_fraction = float(cfg.CONFIG["dataset"]["val_fraction"])
    train_full, val_full = make_validation_split(train_all, val_fraction, seed)

    prof = cfg.CONFIG["profiles"][profile]
    train = subset_by_leaf_groups(train_full, prof.get("train_per_class"), seed)
    val = subset_by_leaf_groups(val_full, prof.get("val_per_class"), seed + 1)
    test = subset_by_leaf_groups(test_all, prof.get("test_per_class"), seed + 2)

    train = [dict(s, split="train") for s in train]
    val = [dict(s, split="val") for s in val]
    test = [dict(s, split="test") for s in test]
    overlap = _count_overlap([train, val, test])
    if overlap:
        raise RuntimeError(f"Leaf-group leakage detected: {overlap} leaf ids span partitions.")

    full_counts = {"train": len(train_all), "validation": len(val_full), "test": len(test_all)}
    bundle = SplitBundle(profile=profile, train=train, val=val, test=test, leaf_overlap=overlap,
                         full_counts=full_counts, is_full_dataset=(profile == "full"),
                         leakage_cleanup=leakage_cleanup)
    payload = {
        "profile": profile, "seed": seed, "train": train, "val": val, "test": test,
        "leaf_overlap": overlap, "full_counts": full_counts, "is_full_dataset": bundle.is_full_dataset,
        "leakage_cleanup": leakage_cleanup,
    }
    tmp = cache_path.with_suffix(".json.part")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(cache_path)
    return bundle


# ---------------------------------------------------------------------------
# Transforms (augmentation only for training)
# ---------------------------------------------------------------------------
def _norm_params() -> tuple[list[float], list[float]]:
    pre = cfg.CONFIG["preprocessing"]
    return pre["mean"], pre["std"]


def build_train_transform(image_size: int | None = None) -> transforms.Compose:
    pre = cfg.CONFIG["preprocessing"]
    aug = pre["augment"]
    size = image_size or int(pre["image_size"])
    mean, std = _norm_params()
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=tuple(aug["random_resized_crop_scale"])),
        transforms.RandomHorizontalFlip(p=aug["horizontal_flip_prob"]),
        transforms.RandomRotation(aug["rotation_degrees"]),
        transforms.ColorJitter(brightness=aug["brightness"], contrast=aug["contrast"],
                               saturation=aug["saturation"], hue=aug["hue"]),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def build_eval_transform(image_size: int | None = None) -> transforms.Compose:
    pre = cfg.CONFIG["preprocessing"]
    size = image_size or int(pre["image_size"])
    mean, std = _norm_params()
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def build_augmentation_preview_transform(image_size: int | None = None) -> transforms.Compose:
    """Augmentation without normalisation - used only for human-readable plots."""
    pre = cfg.CONFIG["preprocessing"]
    aug = pre["augment"]
    size = image_size or int(pre["image_size"])
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=tuple(aug["random_resized_crop_scale"])),
        transforms.RandomHorizontalFlip(p=aug["horizontal_flip_prob"]),
        transforms.RandomRotation(aug["rotation_degrees"]),
        transforms.ColorJitter(brightness=aug["brightness"], contrast=aug["contrast"],
                               saturation=aug["saturation"], hue=aug["hue"]),
    ])


# ---------------------------------------------------------------------------
# Dataset / DataLoader
# ---------------------------------------------------------------------------
class LeafDataset(Dataset):
    """PlantVillage leaf images loaded lazily from disk as RGB tensors."""

    def __init__(self, samples: list[dict], color_dir: Path | None = None, transform=None):
        self.samples = samples
        self.color_dir = Path(color_dir) if color_dir else (cfg.path_of("raw_dir") / "color")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def image_path(self, index: int) -> Path:
        return self.color_dir / self.samples[index]["rel_path"]

    def load_image(self, index: int) -> Image.Image:
        path = self.image_path(index)
        with Image.open(path) as im:
            return im.convert("RGB")

    def __getitem__(self, index: int):
        sample = self.samples[index]
        path = self.color_dir / sample["rel_path"]
        try:
            with Image.open(path) as im:
                image = im.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Unreadable image {path}: {exc}") from exc
        if self.transform is not None:
            image = self.transform(image)
        return image, sample["label"]


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int = 0,
                pin_memory: bool | None = None) -> DataLoader:
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def build_datasets(profile: str = "quick", image_size: int | None = None,
                   use_cache: bool = True) -> tuple[SplitBundle, LeafDataset, LeafDataset, LeafDataset]:
    bundle = resolve_splits(profile, use_cache=use_cache)
    color_dir = cfg.path_of("raw_dir") / "color"
    train_ds = LeafDataset(bundle.train, color_dir, transform=build_train_transform(image_size))
    val_ds = LeafDataset(bundle.val, color_dir, transform=build_eval_transform(image_size))
    test_ds = LeafDataset(bundle.test, color_dir, transform=build_eval_transform(image_size))
    return bundle, train_ds, val_ds, test_ds


def build_loaders(profile: str = "quick", batch_size: int | None = None,
                  num_workers: int | None = None) -> dict:
    bundle, train_ds, val_ds, test_ds = build_datasets(profile)
    prof = cfg.CONFIG["profiles"][profile]
    bs = int(batch_size or prof.get("batch_size") or cfg.CONFIG["training"]["models"]["custom_cnn"]["batch_size"])
    nw = int(cfg.CONFIG["training"]["num_workers"] if num_workers is None else num_workers)
    return {
        "bundle": bundle,
        "train": make_loader(train_ds, bs, shuffle=True, num_workers=nw),
        "val": make_loader(val_ds, bs, shuffle=False, num_workers=nw),
        "test": make_loader(test_ds, bs, shuffle=False, num_workers=nw),
    }
