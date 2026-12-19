"""Preprocessing, transforms and dataset loading tests."""
from __future__ import annotations

import torch
from PIL import Image

from backend import config as cfg
from backend.dataset import preprocessing as pp


def test_eval_transform_shape_and_dtype(real_leaf_image):
    from PIL import Image
    import io

    data, _ = real_leaf_image
    image = Image.open(io.BytesIO(data)).convert("RGB")
    out = pp.build_eval_transform()(image)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (3, 224, 224)
    assert out.dtype == torch.float32
    # ImageNet normalisation keeps values in a bounded, roughly zero-centred range.
    assert float(out.min()) > -3.0
    assert float(out.max()) < 3.0


def test_eval_transform_is_deterministic(real_leaf_image):
    from PIL import Image
    import io

    data, _ = real_leaf_image
    image = Image.open(io.BytesIO(data)).convert("RGB")
    tf = pp.build_eval_transform()
    assert torch.allclose(tf(image), tf(image))


def test_train_transform_shape(real_leaf_image):
    from PIL import Image
    import io

    data, _ = real_leaf_image
    image = Image.open(io.BytesIO(data)).convert("RGB")
    out = pp.build_train_transform()(image)
    assert out.shape == (3, 224, 224)


def test_train_transform_is_random(real_leaf_image):
    from PIL import Image
    import io

    data, _ = real_leaf_image
    image = Image.open(io.BytesIO(data)).convert("RGB")
    tf = pp.build_train_transform()
    torch.manual_seed(0)
    a = tf(image)
    torch.manual_seed(1)
    b = tf(image)
    assert not torch.allclose(a, b)


def test_augmentation_preview_transform(real_leaf_image):
    from PIL import Image
    import io

    data, _ = real_leaf_image
    image = Image.open(io.BytesIO(data)).convert("RGB")
    out = pp.build_augmentation_preview_transform()(image)
    assert isinstance(out, Image.Image)
    assert out.size == (224, 224)
    assert out.mode == "RGB"


def test_leaf_dataset_getitem():
    bundle = pp.resolve_splits("quick")
    color_dir = cfg.path_of("raw_dir") / "color"
    ds = pp.LeafDataset(bundle.train, color_dir, transform=pp.build_eval_transform())
    assert len(ds) == len(bundle.train)
    image, label = ds[0]
    assert image.shape == (3, 224, 224)
    assert 0 <= label < 38
    assert ds.image_path(0).exists()


def test_leaf_dataset_missing_file_raises(tmp_path):
    import pytest

    ds = pp.LeafDataset([{"rel_path": "nope/none.jpg", "label": 0}], tmp_path, transform=None)
    with pytest.raises(RuntimeError, match="Unreadable image"):
        ds[0]


def test_make_loader_batches():
    bundle = pp.resolve_splits("quick")
    color_dir = cfg.path_of("raw_dir") / "color"
    ds = pp.LeafDataset(bundle.val[:10], color_dir, transform=pp.build_eval_transform())
    loader = pp.make_loader(ds, batch_size=4, shuffle=False, num_workers=0)
    batches = list(loader)
    assert len(batches) == 3
    images, labels = batches[0]
    assert images.shape == (4, 3, 224, 224)
    assert labels.shape == (4,)


def test_build_datasets_returns_three_splits():
    bundle, train_ds, val_ds, test_ds = pp.build_datasets("quick")
    assert len(train_ds) == len(bundle.train)
    assert len(val_ds) == len(bundle.val)
    assert len(test_ds) == len(bundle.test)
