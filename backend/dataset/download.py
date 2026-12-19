"""Automatic acquisition of the PlantVillage (color) dataset from Hugging Face.

Source: https://huggingface.co/datasets/mohanty/PlantVillage

Providers
---------
``hf_archive`` (default, disk-safe)
    Streams the official ``data.zip`` archive using HTTP range requests and
    extracts *only* the ``raw/color`` images (54,305 RGB leaf images) together
    with the official split lists (``splits/color_train.txt`` /
    ``color_test.txt``) and the leaf-grouping map (``leaf_grouping/leaf-map.json``).
    The upstream predefined train/test split is preserved exactly.

``datasets`` (opt-in)
    Calls ``datasets.load_dataset("mohanty/PlantVillage", "color")`` directly.
    The repository is a *script-based* dataset and materialising 54k images in
    Arrow cache needs roughly 8-12 GB of free disk and ``datasets<4`` (or
    ``trust_remote_code``), so it is not the default on this machine.

``tfds`` (documented fallback)
    TensorFlow Datasets ships the same data as ``plant_village``. Used only if
    the Hugging Face source is unavailable and ``tensorflow_datasets`` is
    installed (or can be installed).

Caching: the extracted ``color/`` tree + ``dataset_metadata.json`` act as the
local cache. Re-running the downloader returns immediately when the cache is
valid, and never re-downloads the archive.
"""
from __future__ import annotations

import collections
import csv
import io
import json
import logging
import os
import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import requests
from PIL import Image

from backend import config as cfg
from backend.labels import parse_class_name

logger = logging.getLogger(__name__)

ProgressFn = Callable[[str], None]

ARCHIVE_PREFIX = "raw/color/"
SMALL_FILES = (
    ("leaf_map_url", "leaf-map.json"),
    ("train_split_url", "splits/color_train.txt"),
    ("test_split_url", "splits/color_test.txt"),
)


def _noop(_: str) -> None:
    return None


def _emit(progress: ProgressFn | None, message: str) -> None:
    logger.info(message)
    if progress:
        progress(message)


# ---------------------------------------------------------------------------
# Small file download
# ---------------------------------------------------------------------------
def download_file(url: str, dest: Path, timeout: int = 120, retries: int = 4) -> Path:
    """Download ``url`` to ``dest`` atomically (skips when already present)."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=(20, timeout)) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception as exc:  # noqa: BLE001 - network errors are retried
            last_error = exc
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to download {url}: {last_error}")


# ---------------------------------------------------------------------------
# HTTP range reader (gives zipfile random access over the network)
# ---------------------------------------------------------------------------
class HttpRangeReader(io.RawIOBase):
    """Seekable, read-only file object backed by HTTP range requests.

    A small thread pool prefetches upcoming blocks so that sequential reads
    (zip deflate streams) run at full download speed.
    """

    def __init__(self, url: str, block_size: int = 4 * 1024 * 1024, workers: int = 4,
                 lookahead: int = 3, retries: int = 8):
        super().__init__()
        self._block_size = block_size
        self._lookahead = lookahead
        self._retries = retries
        self._local = threading.local()
        probe = requests.get(url, headers={"Range": "bytes=0-0"}, stream=True,
                             allow_redirects=True, timeout=(20, 60))
        probe.raise_for_status()
        self._final_url = probe.url
        content_range = probe.headers.get("Content-Range", "")
        if "/" in content_range:
            self._size = int(content_range.rsplit("/", 1)[1])
        else:
            self._size = int(probe.headers.get("Content-Length", "0"))
        probe.close()
        if self._size <= 0:
            raise RuntimeError("Server did not report a valid Content-Range for archive.")
        self._n_blocks = (self._size + block_size - 1) // block_size
        self._pos = 0
        self._blocks: dict[int, bytes] = {}
        self._futures: dict[int, object] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="range-get")

    # -- helpers ------------------------------------------------------------
    @property
    def size(self) -> int:
        return self._size

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            self._local.session = sess
        return sess

    def _fetch_block(self, idx: int) -> bytes:
        start = idx * self._block_size
        end = min(start + self._block_size, self._size) - 1
        expected = end - start + 1
        last_error: Exception | None = None
        for attempt in range(self._retries):
            try:
                resp = self._session().get(
                    self._final_url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=(20, 180),
                )
                resp.raise_for_status()
                data = resp.content
                if len(data) != expected:
                    raise IOError(f"Short range read: got {len(data)} of {expected} bytes")
                return data
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                time.sleep(min(2.0 * (attempt + 1), 12.0))
        raise IOError(f"Range fetch failed for block {idx}: {last_error}")

    def _schedule(self, idx: int) -> None:
        with self._lock:
            for j in range(idx, min(idx + 1 + self._lookahead, self._n_blocks)):
                if j not in self._blocks and j not in self._futures:
                    self._futures[j] = self._executor.submit(self._fetch_block, j)

    def _get_block(self, idx: int) -> bytes:
        with self._lock:
            block = self._blocks.get(idx)
            fut = self._futures.get(idx)
        if block is not None:
            return block
        if fut is None:
            self._schedule(idx)
            with self._lock:
                fut = self._futures[idx]
        data = fut.result()
        with self._lock:
            self._blocks[idx] = data
            self._futures.pop(idx, None)
        return data

    # -- io.RawIOBase API ---------------------------------------------------
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            pos = offset
        elif whence == io.SEEK_CUR:
            pos = self._pos + offset
        elif whence == io.SEEK_END:
            pos = self._size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        if pos < 0:
            raise ValueError("Negative seek position")
        self._pos = pos
        return self._pos

    def readinto(self, buffer) -> int:  # type: ignore[override]
        if self._pos >= self._size:
            return 0
        view = memoryview(buffer).cast("B")
        remaining = min(len(view), self._size - self._pos)
        written = 0
        while remaining > 0:
            idx = self._pos // self._block_size
            data = self._get_block(idx)
            offset = self._pos - idx * self._block_size
            n = min(remaining, len(data) - offset)
            view[written:written + n] = data[offset:offset + n]
            self._pos += n
            written += n
            remaining -= n
            next_idx = min(self._pos // self._block_size, self._n_blocks - 1)
            self._schedule(next_idx)
            with self._lock:
                for old in [k for k in self._blocks if k < idx - 1]:
                    del self._blocks[old]
        return written

    def close(self) -> None:
        if self.closed:
            return
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        finally:
            super().close()


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def _local_rel_path(entry_name: str) -> Path:
    """``raw/color/<class>/<file>`` -> ``<class>/<file>`` (validated)."""
    parts = entry_name.split("/")
    if len(parts) != 4 or parts[0] != "raw" or parts[1] != "color":
        raise ValueError(f"Unexpected archive entry: {entry_name}")
    class_dir, file_name = parts[2], parts[3]
    for piece in (class_dir, file_name):
        if piece in ("", ".", "..") or any(ch in piece for ch in '<>:"|?*'):
            raise ValueError(f"Unsafe archive entry name: {entry_name}")
    return Path(class_dir) / file_name


def extract_color_images(color_dir: Path, archive_url: str, progress: ProgressFn | None = None,
                         resume: bool = True) -> dict:
    """Stream-extract ``raw/color/*`` from the remote zip into ``color_dir``."""
    _emit(progress, f"Opening remote archive: {archive_url}")
    reader = HttpRangeReader(archive_url)
    stats = {"total_entries": 0, "extracted": 0, "skipped_existing": 0, "errors": 0,
             "archive_bytes": reader.size, "error_samples": []}
    started = time.time()
    try:
        with zipfile.ZipFile(reader) as zf:
            infos = [i for i in zf.infolist() if i.filename.startswith(ARCHIVE_PREFIX) and not i.is_dir()]
            stats["total_entries"] = len(infos)
            _emit(progress, f"Archive lists {len(infos)} color images ({reader.size / 1e6:.0f} MB archive). Extracting...")
            last_report = 0.0
            for n, info in enumerate(infos, start=1):
                rel = _local_rel_path(info.filename)
                dest = color_dir / rel
                if resume and dest.exists() and dest.stat().st_size == info.file_size:
                    stats["skipped_existing"] += 1
                else:
                    try:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(info, "r") as src, dest.open("wb") as dst:
                            shutil.copyfileobj(src, dst, length=1024 * 128)
                        stats["extracted"] += 1
                    except Exception as exc:  # noqa: BLE001
                        stats["errors"] += 1
                        if len(stats["error_samples"]) < 20:
                            stats["error_samples"].append(f"{info.filename}: {exc}")
                        if dest.exists():
                            dest.unlink(missing_ok=True)
                now = time.time()
                if progress and (now - last_report > 8 or n == len(infos)):
                    last_report = now
                    rate = (n) / max(now - started, 1e-6)
                    eta = (len(infos) - n) / max(rate, 1e-6)
                    progress(f"  extracted {n}/{len(infos)} files ({rate:.0f} files/s, ETA {eta:.0f}s)")
    finally:
        reader.close()
    stats["elapsed_sec"] = round(time.time() - started, 1)
    return stats


# ---------------------------------------------------------------------------
# Optional alternative providers
# ---------------------------------------------------------------------------
def download_with_datasets_library(progress: ProgressFn | None = None) -> dict:
    """Opt-in provider that literally runs ``load_dataset("mohanty/PlantVillage", "color")``.

    Requires ``datasets`` and ~10 GB free disk (Arrow cache). Images are then
    exported to ``data/raw/plantvillage/color`` so the rest of the pipeline is
    identical. Falls back to the archive provider on any failure.
    """
    _emit(progress, "Provider 'datasets': calling load_dataset('mohanty/PlantVillage', 'color')")
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("mohanty/PlantVillage", "color")
        color_dir = cfg.path_of("raw_dir") / "color"
        for split_name in ("train", "test"):
            if split_name not in ds:
                continue
            for row in ds[split_name]:
                rel = _local_rel_path(row["image_path"])
                dest = color_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    row["image"].convert("RGB").save(dest, quality=95)
        return {"provider": "datasets"}
    except Exception as exc:  # noqa: BLE001
        _emit(progress, f"Provider 'datasets' unavailable ({exc}); falling back to 'hf_archive'.")
        return {"provider": "hf_archive", "fallback_reason": str(exc)}


def download_with_tfds(progress: ProgressFn | None = None) -> dict:
    """Documented fallback provider using TensorFlow Datasets ``plant_village``.

    Only used when the Hugging Face source is unreachable. Requires
    ``tensorflow_datasets`` (and TensorFlow) to be installed.
    """
    _emit(progress, "Provider 'tfds': loading TensorFlow Datasets 'plant_village'")
    try:
        import tensorflow_datasets as tfds  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Hugging Face source failed and TensorFlow Datasets is not installed. "
            "Install `tensorflow` + `tensorflow-datasets` and re-run, or retry when "
            "huggingface.co is reachable."
        ) from exc

    builder = tfds.builder("plant_village")
    builder.download_and_prepare(download_dir=str(cfg.path_of("data_dir") / "tfds"))
    raise RuntimeError(
        "TFDS fallback downloaded the dataset into data/tfds but export is not automated "
        "in this environment; use provider 'hf_archive' when Hugging Face is reachable."
    )


# ---------------------------------------------------------------------------
# Validation scan + metadata
# ---------------------------------------------------------------------------
def _verify_one(path: Path) -> tuple[str, str, tuple[int, int] | None, str]:
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            return ("ok", im.mode, im.size, "")
    except Exception as exc:  # noqa: BLE001
        return ("corrupt", "", None, str(exc))


def scan_images(color_dir: Path, rel_paths: list[str], workers: int = 8,
                progress: ProgressFn | None = None) -> dict:
    """Decode-check every image; return corruption report and image statistics."""
    modes: collections.Counter = collections.Counter()
    sizes: collections.Counter = collections.Counter()
    corrupted: list[dict] = []
    total = len(rel_paths)
    done = 0
    last = time.time()

    def task(rel: str):
        return rel, _verify_one(color_dir / rel)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(task, rel) for rel in rel_paths]
        for fut in as_completed(futures):
            rel, (status, mode, size, err) = fut.result()
            done += 1
            if status == "ok":
                modes[mode] += 1
                sizes[f"{size[0]}x{size[1]}"] += 1
            else:
                corrupted.append({"path": rel, "error": err})
            if progress and time.time() - last > 8:
                last = time.time()
                progress(f"  verified {done}/{total} images, corrupted so far: {len(corrupted)}")
    return {
        "checked": total,
        "modes": dict(modes.most_common()),
        "sizes": dict(sizes.most_common(10)),
        "corrupted_count": len(corrupted),
        "corrupted": corrupted[:200],
    }


def build_metadata(raw_dir: Path, metadata_dir: Path, provider: str, progress: ProgressFn | None = None) -> dict:
    """Combine official splits, class folders and leaf map into dataset metadata."""
    color_dir = raw_dir / "color"
    train_list = [l.strip() for l in (raw_dir / "splits/color_train.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_list = [l.strip() for l in (raw_dir / "splits/color_test.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    path_to_split = {p: "train" for p in train_list}
    path_to_split.update({p: "test" for p in test_list})
    all_rel = list(path_to_split.keys())

    missing = []
    for rel in all_rel:
        local = color_dir / _local_rel_path(rel)
        if not local.exists():
            missing.append(rel)
    if missing:
        raise RuntimeError(f"{len(missing)} files from official split lists are missing on disk, e.g. {missing[:3]}")

    class_names = sorted({rel.split("/")[2] for rel in all_rel})
    per_class = {c: {"train": 0, "test": 0} for c in class_names}
    for rel, split in path_to_split.items():
        per_class[rel.split("/")[2]][split] += 1

    classes = []
    plant_dist: dict[str, dict] = {}
    disease_names: set[str] = set()
    for idx, name in enumerate(class_names):
        info = parse_class_name(name)
        entry = {
            "index": idx,
            "name": name,
            "plant": info["plant"],
            "disease": info["disease"],
            "is_healthy": info["is_healthy"],
            "train": per_class[name]["train"],
            "test": per_class[name]["test"],
            "total": per_class[name]["train"] + per_class[name]["test"],
        }
        classes.append(entry)
        p = plant_dist.setdefault(info["plant"], {"plant": info["plant"], "total": 0, "train": 0, "test": 0,
                                                   "diseases": [], "classes": []})
        p["total"] += entry["total"]
        p["train"] += entry["train"]
        p["test"] += entry["test"]
        p["classes"].append(name)
        if not info["is_healthy"]:
            p["diseases"].append(info["disease"])
            disease_names.add(info["disease"])

    leaf_map = json.loads((raw_dir / "leaf-map.json").read_text(encoding="utf-8"))
    _emit(progress, f"Verifying {len(all_rel)} images (decode check)...")
    scan = scan_images(color_dir, [_local_rel_path(p).as_posix() for p in all_rel], progress=progress)

    meta = {
        "dataset": cfg.CONFIG["dataset"]["name"],
        "config": cfg.CONFIG["dataset"]["config"],
        "version": cfg.CONFIG["dataset"]["version"],
        "source_url": cfg.CONFIG["dataset"]["source_url"],
        "license": "CC BY-SA 3.0",
        "acquisition_provider": provider,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_images": len(all_rel),
        "splits": {
            "train": {"count": len(train_list)},
            "test": {"count": len(test_list)},
            "validation": {"count": 0, "note": "Created later from train, grouped by leaf_id (see preprocessing.py)"},
        },
        "num_classes": len(class_names),
        "num_plants": len(plant_dist),
        "num_disease_categories": len(disease_names),
        "num_healthy_classes": sum(1 for c in classes if c["is_healthy"]),
        "num_diseased_classes": sum(1 for c in classes if not c["is_healthy"]),
        "classes": classes,
        "class_distribution": {c["name"]: c["total"] for c in classes},
        "plant_distribution": {k: plant_dist[k] for k in sorted(plant_dist)},
        "diseases": sorted(disease_names),
        "leaf_grouping": {
            "leaf_map_entries": len(leaf_map),
            "note": "Predefined train/test split already respects leaf_id grouping.",
        },
        "image_stats": {
            "checked": scan["checked"],
            "modes": scan["modes"],
            "common_sizes": scan["sizes"],
            "corrupted_count": scan["corrupted_count"],
            "corrupted_samples": scan["corrupted"][:50],
        },
        "paths": {
            "color_images": "data/raw/plantvillage/color",
            "train_split": "data/raw/plantvillage/splits/color_train.txt",
            "test_split": "data/raw/plantvillage/splits/color_test.txt",
            "leaf_map": "data/raw/plantvillage/leaf-map.json",
        },
    }
    metadata_dir.mkdir(parents=True, exist_ok=True)
    meta_path = metadata_dir / "dataset_metadata.json"
    tmp = meta_path.with_suffix(".json.part")
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp.replace(meta_path)

    with (metadata_dir / "class_distribution.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "class_name", "plant", "disease", "is_healthy", "train", "test", "total"])
        for c in classes:
            writer.writerow([c["index"], c["name"], c["plant"], c["disease"], int(c["is_healthy"]),
                             c["train"], c["test"], c["total"]])
    return meta


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def is_cached(metadata_dir: Path | None = None, raw_dir: Path | None = None) -> bool:
    metadata_dir = metadata_dir or cfg.path_of("metadata_dir")
    raw_dir = raw_dir or cfg.path_of("raw_dir")
    meta_path = metadata_dir / "dataset_metadata.json"
    if not meta_path.exists() or not (raw_dir / "color").exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return (raw_dir / "color").exists() and bool(meta.get("total_images"))
    except Exception:  # noqa: BLE001
        return False


def download_dataset(force: bool = False, progress: ProgressFn | None = None,
                     provider: str | None = None) -> dict:
    """Ensure the PlantVillage color dataset exists locally; return metadata.

    * Checks the local cache first (no repeated downloads).
    * Downloads splits + leaf map + images programmatically.
    * Verifies every image and writes ``data/metadata/dataset_metadata.json``.
    """
    cfg.ensure_dirs()
    raw_dir = cfg.path_of("raw_dir")
    metadata_dir = cfg.path_of("metadata_dir")
    meta_path = metadata_dir / "dataset_metadata.json"
    if not force and is_cached(metadata_dir, raw_dir):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        _emit(progress, f"Dataset cache found ({meta['total_images']} images, {meta['num_classes']} classes). Skipping download.")
        return meta

    provider = (provider or os.environ.get("AGROVISION_DATASET_PROVIDER") or cfg.CONFIG["dataset"].get("provider", "hf_archive")).lower()

    if provider == "datasets":
        res = download_with_datasets_library(progress)
        provider = res.get("provider", "hf_archive")
    if provider == "tfds":
        download_with_tfds(progress)
        provider = "tfds"

    _emit(progress, "Checking small dataset assets (splits, leaf map)...")
    raw_dir.mkdir(parents=True, exist_ok=True)
    for key, rel in SMALL_FILES:
        url = cfg.CONFIG["dataset"][key]
        download_file(url, raw_dir / rel)
    _emit(progress, "Split lists and leaf map are present.")

    color_dir = raw_dir / "color"
    expected_splits = None
    try:
        expected_splits = sum(
            1 for l in (raw_dir / "splits/color_train.txt").read_text(encoding="utf-8").splitlines() if l.strip()
        ) + sum(
            1 for l in (raw_dir / "splits/color_test.txt").read_text(encoding="utf-8").splitlines() if l.strip()
        )
    except Exception:  # noqa: BLE001
        pass

    existing = sum(1 for _ in color_dir.rglob("*.*")) if color_dir.exists() else 0
    if expected_splits and existing < expected_splits:
        try:
            ext_stats = None
            for attempt in range(1, 4):
                ext_stats = extract_color_images(color_dir, cfg.CONFIG["dataset"]["archive_url"], progress=progress)
                _emit(progress, f"Extraction attempt {attempt} finished: {ext_stats['extracted']} new, "
                                f"{ext_stats['skipped_existing']} already present, {ext_stats['errors']} errors "
                                f"in {ext_stats['elapsed_sec']}s")
                if ext_stats["errors"] == 0:
                    break
                _emit(progress, f"Retrying {ext_stats['errors']} failed entries (resume mode)...")
                time.sleep(3)
            if ext_stats and ext_stats["errors"]:
                raise RuntimeError(f"Archive extraction still had {ext_stats['errors']} errors: "
                                   f"{ext_stats['error_samples'][:3]}. Re-run the downloader to resume.")
        except Exception as exc:  # noqa: BLE001
            if provider != "hf_archive" or existing > 0:
                raise
            _emit(progress, f"Archive extraction failed ({exc}); trying TensorFlow Datasets fallback...")
            download_with_tfds(progress)
    else:
        _emit(progress, f"Color images already extracted ({existing} files).")

    meta = build_metadata(raw_dir, metadata_dir, provider, progress=progress)
    meta["acquisition_provider"] = provider
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _emit(progress, f"Dataset ready: {meta['total_images']} images | {meta['num_plants']} plants | "
                    f"{meta['num_classes']} classes | corrupted: {meta['image_stats']['corrupted_count']}")
    return meta


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    metadata = download_dataset(progress=print)
    summary = {k: v for k, v in metadata.items() if k not in ("classes", "plant_distribution")}
    print(json.dumps(summary, indent=2))
