"""Grad-CAM explainability.

Grad-CAM (Selvaraju et al., 2017) weights the feature maps of the last
convolutional layer by the average gradient of the predicted class score with
respect to those feature maps. The resulting coarse localisation map is
upsampled and overlaid on the input image to show which regions drove the
prediction.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402


class GradCAM:
    """Compute Grad-CAM heatmaps for any model given a target conv layer."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._forward_handle = target_layer.register_forward_hook(self._forward_hook)
        self._backward_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output):
        self._activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def remove(self) -> None:
        self._forward_handle.remove()
        self._backward_handle.remove()

    def generate(self, input_tensor: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int, float]:
        """Return (normalised HxW heatmap in [0,1], class index, class probability)."""
        self.model.eval()
        device = next(self.model.parameters()).device
        x = input_tensor.detach().clone().to(device)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._gradients = None
        with torch.enable_grad():
            logits = self.model(x)
            probs = torch.softmax(logits.detach(), dim=1)
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())
            score = logits[0, int(class_idx)]
            score.backward()
        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients for the target layer.")
        # Global-average-pool the gradients -> channel importance weights.
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), int(class_idx), float(probs[0, int(class_idx)].item())


def _colormap_rgb(norm: np.ndarray) -> np.ndarray:
    cmap = plt.get_cmap("jet")
    return (cmap(np.clip(norm, 0, 1))[:, :, :3] * 255).astype(np.uint8)


def overlay_heatmap(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> tuple[Image.Image, Image.Image]:
    """Return (heatmap RGB image, blended overlay) at the original image size."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    cam_img = Image.fromarray((np.clip(cam, 0, 1) * 255).astype(np.uint8)).resize((width, height), Image.BILINEAR)
    heat_rgb = _colormap_rgb(np.asarray(cam_img, dtype=np.float32) / 255.0)
    heat_img = Image.fromarray(heat_rgb)
    overlay = Image.blend(rgb, heat_img, alpha)
    return heat_img, overlay


def make_side_by_side(original: Image.Image, overlay: Image.Image, title_left: str = "Original image",
                      title_right: str = "Grad-CAM overlay", panel: int = 336) -> Image.Image:
    """Compose the original and Grad-CAM-highlighted images side by side with captions."""
    strip = 34
    gap = 12
    canvas = Image.new("RGB", (panel * 2 + gap, panel + strip), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=15)
    except Exception:  # noqa: BLE001 - older Pillow without size kwarg
        font = ImageFont.load_default()
    for idx, (img, title) in enumerate(((original, title_left), (overlay, title_right))):
        x0 = idx * (panel + gap)
        canvas.paste(img.convert("RGB").resize((panel, panel), Image.BILINEAR), (x0, strip))
        bbox = draw.textbbox((0, 0), title, font=font)
        tw = bbox[2] - bbox[0]
        draw.text((x0 + (panel - tw) // 2, 8), title, fill="#14532d", font=font)
    return canvas


def describe_focus(cam: np.ndarray) -> dict:
    """Summarise which image regions the heatmap highlights most strongly."""
    h, w = cam.shape
    rows = ["upper", "middle", "lower"]
    cols = ["left", "centre", "right"]
    grid = []
    for r in range(3):
        row_vals = []
        for c in range(3):
            cell = cam[r * h // 3:(r + 1) * h // 3, c * w // 3:(c + 1) * w // 3]
            row_vals.append(float(cell.mean()) if cell.size else 0.0)
        grid.append(row_vals)
    grid_arr = np.asarray(grid)
    peak = np.unravel_index(int(np.argmax(grid_arr)), grid_arr.shape)
    peak_row, peak_col = int(peak[0]), int(peak[1])
    if peak_row == 1 and peak_col == 1:
        region = "central region"
    elif peak_row == 1:
        region = f"central-{cols[peak_col]} region"
    elif peak_col == 1:
        region = f"{rows[peak_row]} centre region"
    else:
        region = f"{rows[peak_row]}-{cols[peak_col]} region"
    hot_area_pct = float((cam >= 0.5).mean() * 100.0)
    total = cam.sum() + 1e-8
    ys = (np.arange(h)[:, None] + 0.5) / h
    xs = (np.arange(w)[None, :] + 0.5) / w
    cx = float((cam * xs).sum() / total * 100.0)
    cy = float((cam * ys).sum() / total * 100.0)
    return {
        "region": region,
        "hot_area_pct": round(hot_area_pct, 2),
        "centroid": {"x_pct": round(cx, 1), "y_pct": round(cy, 1)},
        "grid": [[round(v, 3) for v in row] for row in grid],
    }
