"""Model construction, forward pass and checkpoint round-trip tests."""
from __future__ import annotations

import torch
import torch.nn as nn
import pytest

from backend.dataset.preprocessing import build_eval_transform
from backend.inference import gradcam as gc
from backend.models.custom_cnn import CustomCNN
from backend.models.factory import MODEL_NAMES, build_model, count_parameters, display_name, get_gradcam_target_layer
from backend.training.callbacks import load_checkpoint, save_checkpoint


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_build_model_and_forward(name, tensor_batch):
    torch.manual_seed(0)
    model = build_model(name, num_classes=38, pretrained=False)
    model.eval()
    with torch.no_grad():
        logits = model(tensor_batch)
    assert logits.shape == (2, 38)
    assert torch.isfinite(logits).all()
    assert count_parameters(model) > 0


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_supports_38_classes_and_softmax(name):
    model = build_model(name, num_classes=38, pretrained=False)
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)
    assert probs.shape == (1, 38)
    assert abs(float(probs.sum()) - 1.0) < 1e-4


def test_custom_cnn_is_from_scratch_architecture():
    model = CustomCNN(num_classes=38)
    types = {type(m) for m in model.modules()}
    for required in (nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d, nn.Dropout, nn.Linear):
        assert required in types
    assert not hasattr(model, "pretrained")


def test_mobilenet_freeze_and_unfreeze():
    from backend.models.mobilenet import freeze_backbone, unfreeze_last_blocks

    model = build_model("mobilenetv3", num_classes=38, pretrained=False)
    freeze_backbone(model)
    trainable_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    unfreeze_last_blocks(model, n_blocks=3)
    trainable_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable_after > trainable_before
    assert trainable_before > 0


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_gradcam_target_layer_is_module(name):
    model = build_model(name, num_classes=38, pretrained=False)
    layer = get_gradcam_target_layer(model, name)
    assert isinstance(layer, nn.Module)


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("mystery_net", pretrained=False)


def test_display_names():
    assert display_name("custom_cnn") == "Custom CNN"
    assert display_name("mobilenetv3") == "MobileNetV3-Large"
    assert display_name("efficientnet_b0") == "EfficientNet-B0"
    assert display_name("unknown") == "unknown"


@pytest.mark.parametrize("name", ["custom_cnn", "mobilenetv3"])
def test_checkpoint_save_load_roundtrip(name, tmp_path, real_leaf_image):
    from PIL import Image
    import io

    torch.manual_seed(0)
    model = build_model(name, num_classes=38, pretrained=False)
    model.eval()
    data, _ = real_leaf_image
    image = Image.open(io.BytesIO(data)).convert("RGB")
    x = build_eval_transform()(image).unsqueeze(0)
    with torch.no_grad():
        before = model(x)
    payload = {
        "model_name": name,
        "class_names": [f"class_{i}" for i in range(38)],
        "num_classes": 38,
        "model_state_dict": model.state_dict(),
        "epoch": 3,
        "profile": "quick",
        "best_metric_name": "val_macro_f1",
        "best_metric": 0.123,
    }
    path = save_checkpoint(tmp_path / f"{name}_best.pt", payload)
    ckpt = load_checkpoint(path)
    assert ckpt["epoch"] == 3
    assert ckpt["profile"] == "quick"
    rebuilt = build_model(name, num_classes=38, pretrained=False)
    rebuilt.load_state_dict(ckpt["model_state_dict"])
    rebuilt.eval()
    with torch.no_grad():
        after = rebuilt(x)
    assert torch.allclose(before, after, atol=1e-6)


def _cam_for(name: str, image_tensor: torch.Tensor) -> tuple:
    torch.manual_seed(0)
    model = build_model(name, num_classes=38, pretrained=False)
    model.eval()
    target = get_gradcam_target_layer(model, name)
    cam_engine = gc.GradCAM(model, target)
    try:
        return cam_engine.generate(image_tensor, class_idx=None)
    finally:
        cam_engine.remove()


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_gradcam_generate_and_describe(name, real_leaf_image):
    from PIL import Image
    import io
    import numpy as np

    data, _ = real_leaf_image
    image = Image.open(io.BytesIO(data)).convert("RGB")
    x = build_eval_transform()(image).unsqueeze(0)
    cam, class_idx, probability = _cam_for(name, x)
    assert cam.ndim == 2
    assert 0 <= float(cam.min()) and float(cam.max()) <= 1.0 + 1e-6
    assert 0 <= class_idx < 38
    assert 0.0 <= probability <= 1.0

    heat, overlay = gc.overlay_heatmap(image, cam)
    assert heat.size == image.size
    assert overlay.size == image.size

    side = gc.make_side_by_side(image, overlay)
    assert side.width > side.height
    assert side.mode == "RGB"

    focus = gc.describe_focus(cam)
    assert set(focus) == {"region", "hot_area_pct", "centroid", "grid"}
    assert len(focus["grid"]) == 3 and all(len(row) == 3 for row in focus["grid"])
    assert 0.0 <= focus["hot_area_pct"] <= 100.0
    assert 0.0 <= focus["centroid"]["x_pct"] <= 100.0
    assert 0.0 <= focus["centroid"]["y_pct"] <= 100.0
    assert isinstance(focus["region"], str) and focus["region"]


def test_gradcam_hooks_removed_after_use():
    torch.manual_seed(0)
    model = build_model("custom_cnn", num_classes=38, pretrained=False)
    target = get_gradcam_target_layer(model, "custom_cnn")
    handles_before = len(target._forward_hooks) + len(target._backward_hooks)
    engine = gc.GradCAM(model, target)
    engine.remove()
    handles_after = len(target._forward_hooks) + len(target._backward_hooks)
    assert handles_after == handles_before
