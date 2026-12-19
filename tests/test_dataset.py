"""Dataset download/cache, metadata, label encoding and leaf-id grouping tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend import config as cfg
from backend.dataset import download as dl
from backend.dataset.preprocessing import build_sample_index, resolve_splits
from backend.labels import derive_leaf_id, load_metadata, parse_class_name


# --------------------------------------------------------------------------- download
def test_is_cached_true_with_real_dataset():
    assert dl.is_cached() is True


def test_is_cached_false_without_metadata(tmp_path):
    assert dl.is_cached(metadata_dir=tmp_path / "meta", raw_dir=tmp_path / "raw") is False


def test_download_dataset_uses_cache_without_network(monkeypatch):
    def _fail(*args, **kwargs):
        raise AssertionError("network extraction must not be triggered when cache exists")

    monkeypatch.setattr(dl, "extract_color_images", _fail)
    monkeypatch.setattr(dl, "download_file", _fail)
    messages: list[str] = []
    meta = dl.download_dataset(force=False, progress=messages.append)
    assert meta["total_images"] == 54305
    assert any("cache" in m.lower() for m in messages)


@pytest.mark.parametrize("entry", [
    "raw/color/Apple___Apple_scab/abc.jpg",
    "raw/color/Tomato___healthy/0001.jpg",
])
def test_local_rel_path_valid(entry):
    rel = dl._local_rel_path(entry)
    assert len(rel.parts) == 2


@pytest.mark.parametrize("entry", [
    "raw/other/Apple___Apple_scab/abc.jpg",
    "raw/color/onlyclass",
    "raw/color/../evil.jpg",
    "raw/color/class/bad:name.jpg",
])
def test_local_rel_path_rejects_unsafe(entry):
    with pytest.raises(ValueError):
        dl._local_rel_path(entry)


def test_tfds_fallback_reports_helpful_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "tensorflow_datasets" or name.startswith("tensorflow_datasets."):
            raise ImportError("No module named 'tensorflow_datasets'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError):
        dl.download_with_tfds(progress=None)


# --------------------------------------------------------------------------- metadata
def test_metadata_counts_and_integrity(metadata):
    assert metadata["total_images"] == 54305
    assert metadata["num_classes"] == 38
    assert metadata["acquisition_provider"] == "hf_archive"
    assert metadata["image_stats"]["checked"] == 54305
    assert metadata["image_stats"]["corrupted_count"] == 0
    splits = metadata["splits"]
    assert splits["train"]["count"] == 43596
    assert splits["test"]["count"] == 10709
    assert splits["train"]["count"] + splits["test"]["count"] == metadata["total_images"]
    assert metadata["num_plants"] == 14
    assert metadata["num_healthy_classes"] == 12
    assert metadata["num_diseased_classes"] == 26
    assert metadata["leaf_grouping"]["leaf_map_entries"] == 40328


def test_class_names_cover_38_classes(metadata):
    from backend.dataset.preprocessing import get_class_names

    names = get_class_names(metadata)
    assert len(names) == 38
    assert len(set(names)) == 38
    assert "Tomato___healthy" in names
    assert "Apple___Apple_scab" in names


# --------------------------------------------------------------------------- labels
def test_parse_class_name_diseased():
    info = parse_class_name("Apple___Apple_scab")
    assert info["plant"] == "Apple"
    assert info["disease"] == "Apple scab"
    assert info["is_healthy"] is False


def test_parse_class_name_healthy():
    info = parse_class_name("Tomato___healthy")
    assert info["plant"] == "Tomato"
    assert info["disease"] == "Healthy"
    assert info["is_healthy"] is True


def test_parse_class_name_all_metadata_classes():
    meta = load_metadata(cfg.path_of("metadata_dir"))
    healthy = 0
    for c in meta["classes"]:
        info = parse_class_name(c["name"])
        assert info["plant"]
        assert info["disease"]
        assert info["is_healthy"] == (c["name"].endswith("healthy"))
        healthy += int(info["is_healthy"])
    assert healthy == 12


def test_derive_leaf_id_groups_copies():
    leaf_map = {}
    base = derive_leaf_id("Tomato___Late_blight", "0001a1b2.jpg", leaf_map)
    copy1 = derive_leaf_id("Tomato___Late_blight", "0001a1b2 copy.jpg", leaf_map)
    copy2 = derive_leaf_id("Tomato___Late_blight", "0001a1b2 copy 2.jpg", leaf_map)
    assert base == copy1 == copy2


def test_derive_leaf_id_uses_leaf_map():
    leaf_map = {"sampleleaf": ["Tomato___Late_blight:::1", "Potato___Early_blight:::2"]}
    assert derive_leaf_id("Tomato___Late_blight", "sampleleaf.jpg", leaf_map) == "Tomato___Late_blight:::1"
    assert derive_leaf_id("Potato___Early_blight", "sampleleaf.jpg", leaf_map) == "Potato___Early_blight:::2"


def test_derive_leaf_id_strips_masked_and_suffix():
    assert derive_leaf_id("Apple___Black_rot", "abc_final_masked.jpg", {}) == "fallback_abc"


# --------------------------------------------------------------------------- sample index
def test_sample_index_covers_official_split(metadata):
    rows = build_sample_index()
    assert len(rows) == 54305
    assert sum(1 for r in rows if r["split"] == "train") == 43596
    assert sum(1 for r in rows if r["split"] == "test") == 10709
    labels = {r["label"] for r in rows}
    assert labels == set(range(38))
    assert all(r["leaf_id"] for r in rows)
    color_dir = cfg.path_of("raw_dir") / "color"
    for r in rows[:20]:
        assert (color_dir / r["rel_path"]).exists()


# --------------------------------------------------------------------------- splits
def test_quick_split_has_no_leaf_leakage():
    bundle = resolve_splits("quick")
    assert bundle.leaf_overlap == 0
    key = lambda s: (s["class_name"], s["leaf_id"])
    train, val, test = (set(map(key, part)) for part in (bundle.train, bundle.val, bundle.test))
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)


def test_quick_split_covers_all_classes():
    bundle = resolve_splits("quick")
    for part in (bundle.train, bundle.val, bundle.test):
        assert len({s["class_name"] for s in part}) == 38
    assert len(bundle.train) == 1273
    assert len(bundle.val) == 361
    assert len(bundle.test) == 495
    assert bundle.is_full_dataset is False


def test_leakage_cleanup_documented():
    bundle = resolve_splits("quick")
    cleanup = bundle.leakage_cleanup
    assert cleanup["shared_leaf_groups_in_official_split"] > 0
    assert cleanup["train_images_excluded"] > 0
    assert cleanup["train_images_after_cleanup"] == bundle.full_counts["train"]
    assert "official test split itself is unchanged" in cleanup["note"]


def test_full_counts_consistent_with_cache_file():
    bundle = resolve_splits("full")
    assert bundle.is_full_dataset is True
    assert bundle.leaf_overlap == 0
    # full_counts["train"] is the cleaned official-train pool before the validation carve-out.
    assert len(bundle.train) + len(bundle.val) == bundle.full_counts["train"]
    assert len(bundle.val) == bundle.full_counts["validation"]
    assert len(bundle.test) == bundle.full_counts["test"]
    assert len(bundle.test) == 10709
    cache = cfg.path_of("metadata_dir") / "splits_quick.json"
    assert cache.exists()
    data = json.loads(cache.read_text(encoding="utf-8"))
    assert data["leaf_overlap"] == 0
    assert data["is_full_dataset"] is False


def test_unknown_profile_raises():
    with pytest.raises(ValueError):
        resolve_splits("does-not-exist")
