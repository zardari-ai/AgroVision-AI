"""Shared pytest fixtures for the AgroVision AI test suite."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def metadata():
    from backend import config as cfg
    from backend.labels import load_metadata

    try:
        return load_metadata(cfg.path_of("metadata_dir"))
    except FileNotFoundError:
        pytest.skip("Dataset metadata not built yet; run `python train.py --prepare-data` first.")


@pytest.fixture(scope="session")
def color_dir() -> Path:
    from backend import config as cfg

    path = cfg.path_of("raw_dir") / "color"
    if not path.exists():
        pytest.skip("Dataset images not downloaded yet; run `python train.py --prepare-data` first.")
    return path


@pytest.fixture(scope="session")
def real_leaf_image(color_dir) -> tuple[bytes, str]:
    """A real PlantVillage test image (falls back to a synthetic leaf)."""
    for cls_dir in sorted(color_dir.iterdir())[:5]:
        if not cls_dir.is_dir():
            continue
        files = sorted(cls_dir.glob("*.jpg"))
        if files:
            return files[0].read_bytes(), files[0].name
    return _synthetic_jpeg(), "synthetic_leaf.jpg"


def _synthetic_jpeg(size: int = 256) -> bytes:
    img = Image.new("RGB", (size, size), (46, 125, 50))
    draw = ImageDraw.Draw(img)
    for i in range(0, size, 8):
        draw.line([(i, 0), (size - 1 - i, size - 1)], fill=(30, 90, 35), width=1)
        draw.line([(0, i), (size - 1, size - 1 - i)], fill=(60, 140, 60), width=1)
    for cx, cy in ((80, 90), (150, 140), (110, 190)):
        draw.ellipse((cx - 14, cy - 10, cx + 14, cy + 10), fill=(120, 80, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


@pytest.fixture(scope="session")
def synthetic_leaf_bytes() -> tuple[bytes, str]:
    return _synthetic_jpeg(), "synthetic_leaf.jpg"


@pytest.fixture()
def tensor_batch():
    import torch

    torch.manual_seed(0)
    return torch.randn(2, 3, 224, 224)


@pytest.fixture()
def tmp_db(tmp_path):
    from backend.database import db as db_mod

    db_path = tmp_path / "test.db"
    db_mod.init_db(db_path)
    return db_path
