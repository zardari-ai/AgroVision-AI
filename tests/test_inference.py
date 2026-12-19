"""Upload validation and inference helper tests."""
from __future__ import annotations

import io

import pytest
from PIL import Image

from backend.inference import predictor as P
from backend.knowledge import LOW_CONFIDENCE_MESSAGE


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_validate_accepts_real_leaf(real_leaf_image):
    data, name = real_leaf_image
    meta = P.validate_image_bytes(data, name)
    assert meta["format"] in ("JPEG", "PNG")
    assert meta["width"] >= 32 and meta["height"] >= 32
    assert meta["intensity_std"] >= 6.0


def test_validate_accepts_synthetic_leaf(synthetic_leaf_bytes):
    data, name = synthetic_leaf_bytes
    meta = P.validate_image_bytes(data, name)
    assert meta["size_bytes"] == len(data)


def test_validate_rejects_unsupported_extension(real_leaf_image):
    data, _ = real_leaf_image
    with pytest.raises(P.ImageValidationError, match="Unsupported file type"):
        P.validate_image_bytes(data, "leaf.txt")


def test_validate_rejects_empty_file():
    with pytest.raises(P.ImageValidationError, match="empty"):
        P.validate_image_bytes(b"", "leaf.jpg")


def test_validate_rejects_non_image_bytes():
    with pytest.raises(P.ImageValidationError):
        P.validate_image_bytes(b"this is definitely not a jpeg", "leaf.jpg")


def test_validate_rejects_tiny_image():
    img = Image.new("RGB", (16, 16), (30, 120, 40))
    with pytest.raises(P.ImageValidationError, match="too small"):
        P.validate_image_bytes(_png_bytes(img), "tiny.png")


def test_validate_rejects_blank_image():
    img = Image.new("RGB", (224, 224), (128, 128, 128))
    with pytest.raises(P.ImageValidationError, match="blank"):
        P.validate_image_bytes(_png_bytes(img), "blank.png")


def test_validate_rejects_extreme_aspect_ratio():
    img = Image.new("RGB", (400, 40), (30, 120, 40))
    for x in range(0, 400, 3):
        img.putpixel((x, 20), (200, 180, 40))
    with pytest.raises(P.ImageValidationError, match="aspect ratio"):
        P.validate_image_bytes(_png_bytes(img), "wide.png")


def test_low_confidence_message_exact():
    assert LOW_CONFIDENCE_MESSAGE == (
        "Low-confidence prediction. Please upload a clearer image or consult an agricultural expert."
    )


def test_pil_to_data_url_png_and_jpeg():
    img = Image.new("RGB", (8, 8), (10, 200, 30))
    assert P.pil_to_data_url(img).startswith("data:image/png;base64,")
    assert P.pil_to_data_url(img, fmt="JPEG").startswith("data:image/jpeg;base64,")


def test_resolve_model_checkpoint_unknown_model():
    with pytest.raises(P.ModelUnavailableError, match="Unknown model"):
        P.resolve_model_checkpoint("not_a_model")


def test_disease_knowledge_covers_all_classes():
    from backend.dataset.preprocessing import get_class_names
    from backend.knowledge import get_disease_info

    for name in get_class_names():
        info = get_disease_info(name)
        assert info is not None, f"missing knowledge entry for {name}"
        assert info.get("plant")
        assert info.get("disease")
