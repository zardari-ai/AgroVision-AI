"""Inference engine: input validation, prediction, Grad-CAM explanation, report and DB record."""
from __future__ import annotations

import base64
import html
import io
import json
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from backend import config as cfg
from backend.database import models as db_models
from backend.dataset.preprocessing import build_eval_transform
from backend.inference import gradcam as gc
from backend.knowledge import DISCLAIMER, LOW_CONFIDENCE_MESSAGE, get_disease_info
from backend.labels import parse_class_name
from backend.models.factory import MODEL_NAMES, build_model, display_name, get_gradcam_target_layer
from backend.training.callbacks import load_checkpoint

logger = logging.getLogger(__name__)


class ImageValidationError(ValueError):
    """Raised when an uploaded file is not an acceptable leaf image."""


class ModelUnavailableError(RuntimeError):
    """Raised when no trained checkpoint can be loaded."""


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
def validate_image_bytes(data: bytes, filename: str | None) -> dict:
    """Basic upload validation: type, size, readability, dimensions, blank check."""
    inf = cfg.CONFIG["inference"]
    ext = Path(filename or "").suffix.lower()
    allowed_ext = [e.lower() for e in inf["allowed_extensions"]]
    if ext not in allowed_ext:
        raise ImageValidationError(f"Unsupported file type '{ext or 'unknown'}'. Allowed: {', '.join(allowed_ext)}")
    if not data:
        raise ImageValidationError("The uploaded file is empty.")
    max_bytes = int(float(inf["max_upload_mb"]) * 1024 * 1024)
    if len(data) > max_bytes:
        raise ImageValidationError(f"File is too large ({len(data) / 1e6:.1f} MB). Maximum allowed is {inf['max_upload_mb']} MB.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = (probe.format or "").upper()
            probe.verify()
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            width, height = im.size
            mode = im.mode
            rgb = im.convert("RGB")
            small = np.asarray(rgb.resize((128, 128)), dtype=np.float32)
    except Exception as exc:  # noqa: BLE001
        raise ImageValidationError("The uploaded file is not a valid or readable image.") from exc
    allowed_fmt = [f.upper() for f in inf["allowed_formats"]]
    if fmt not in allowed_fmt:
        raise ImageValidationError(f"Unsupported image format '{fmt}'. Allowed formats: {', '.join(allowed_fmt)}.")
    min_side = int(inf["min_image_side"])
    if min(width, height) < min_side:
        raise ImageValidationError(f"Image is too small ({width}x{height}px). Minimum side length is {min_side}px.")
    aspect = max(width, height) / max(1, min(width, height))
    if aspect > float(inf["max_aspect_ratio"]):
        raise ImageValidationError(f"Image aspect ratio is too extreme ({aspect:.1f}:1). Please upload a normal leaf photo.")
    std = float(small.std())
    if std < float(inf["min_intensity_std"]):
        raise ImageValidationError("The image appears blank or has almost no visible detail. Please upload a clear leaf photo.")
    return {"format": fmt, "width": width, "height": height, "mode": mode, "size_bytes": len(data),
            "intensity_std": round(std, 2)}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def pil_to_data_url(image: Image.Image, fmt: str = "PNG", quality: int = 90) -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        image.convert("RGB").save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        image.save(buf, format="PNG")
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def resolve_model_checkpoint(model_name: str | None = None) -> tuple[str, Path]:
    ckpt_dir = cfg.path_of("checkpoints_dir")
    if model_name:
        if model_name not in MODEL_NAMES:
            raise ModelUnavailableError(f"Unknown model '{model_name}'. Available: {MODEL_NAMES}")
        path = ckpt_dir / f"{model_name}_best.pt"
        if not path.exists():
            raise ModelUnavailableError(f"No trained checkpoint found for '{model_name}'. Train it first.")
        return model_name, path
    lb_path = cfg.path_of("reports_dir") / "leaderboard.json"
    if lb_path.exists():
        try:
            lb = json.loads(lb_path.read_text(encoding="utf-8"))
            name = lb.get("selected_model")
            if name:
                path = ckpt_dir / f"{name}_best.pt"
                if path.exists():
                    return name, path
        except Exception:  # noqa: BLE001
            pass
    for name in MODEL_NAMES:
        path = ckpt_dir / f"{name}_best.pt"
        if path.exists():
            return name, path
    raise ModelUnavailableError(
        "No trained model is available yet. Run `python train.py --profile quick` first."
    )


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------
class Predictor:
    def __init__(self, model_name: str | None = None, device: str | None = None):
        dev = device or str(cfg.CONFIG["training"].get("device", "auto"))
        if dev in ("auto", "cuda") and not torch.cuda.is_available():
            dev = "cpu"
        elif dev == "mps":
            dev = "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(dev)
        self.model_name = model_name
        self.checkpoint_path: Path | None = None
        self.checkpoint: dict = {}
        self.class_names: list[str] = []
        self.model = None
        self.load(model_name)

    def load(self, model_name: str | None = None) -> "Predictor":
        name, path = resolve_model_checkpoint(model_name or self.model_name)
        ckpt = load_checkpoint(path, map_location="cpu")
        class_names = list(ckpt["class_names"])
        model = build_model(name, num_classes=len(class_names), pretrained=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval().to(self.device)
        self.model_name = name
        self.checkpoint_path = path
        self.checkpoint = ckpt
        self.class_names = class_names
        self.model = model
        self.threshold = float(cfg.CONFIG["inference"]["confidence_threshold"])
        return self

    def _class_info(self, class_name: str) -> dict:
        info = parse_class_name(class_name)
        return {"class_name": class_name, "plant": info["plant"], "disease": info["disease"], "is_healthy": info["is_healthy"]}

    def predict(self, image: Image.Image, generate_gradcam: bool = True, save_prefix: Path | None = None) -> dict:
        """Predict class, confidence, top-5, Grad-CAM explanation and disease advice."""
        t0 = time.perf_counter()
        rgb = image.convert("RGB")
        transform = build_eval_transform()
        tensor = transform(rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            f_start = time.perf_counter()
            logits = self.model(tensor)
            inference_ms = (time.perf_counter() - f_start) * 1000.0
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

        order = np.argsort(probs)[::-1]
        top_k = int(cfg.CONFIG["inference"]["top_k"])
        top = []
        for i in order[:top_k]:
            entry = self._class_info(self.class_names[int(i)])
            entry["probability"] = round(float(probs[int(i)]), 5)
            entry["probability_percent"] = round(float(probs[int(i)]) * 100.0, 2)
            top.append(entry)

        pred_idx = int(order[0])
        predicted_class = self.class_names[pred_idx]
        info = parse_class_name(predicted_class)
        confidence = float(probs[pred_idx])
        low = confidence < self.threshold
        status = "Healthy" if info["is_healthy"] else "Diseased"

        result: dict = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_name": self.model_name,
            "model_display_name": display_name(self.model_name),
            "model_profile": self.checkpoint.get("profile"),
            "predicted_class": predicted_class,
            "plant": info["plant"],
            "disease": info["disease"],
            "is_healthy": bool(info["is_healthy"]),
            "status": status,
            "confidence": round(confidence, 5),
            "confidence_percent": round(confidence * 100.0, 2),
            "confidence_threshold": self.threshold,
            "low_confidence": bool(low),
            "low_confidence_message": LOW_CONFIDENCE_MESSAGE if low else None,
            "diagnosis": ("Inconclusive - low confidence" if low
                          else (f"{info['plant']} - Healthy" if info["is_healthy"] else f"{info['plant']} - {info['disease']}")),
            "top5": top,
            "disease_info": None if low else get_disease_info(predicted_class),
            "inference_ms": round(inference_ms, 2),
            "disclaimer": DISCLAIMER,
        }

        if generate_gradcam:
            cam_engine = gc.GradCAM(self.model, get_gradcam_target_layer(self.model, self.model_name))
            try:
                cam, _, _ = cam_engine.generate(tensor, class_idx=pred_idx)
            finally:
                cam_engine.remove()
            heat_img, overlay = gc.overlay_heatmap(rgb, cam)
            composite = gc.make_side_by_side(rgb, overlay)
            focus = gc.describe_focus(cam)
            explanation = (
                f"Grad-CAM shows which parts of the leaf most influenced the prediction "
                f"'{info['plant']} - {'Healthy' if info['is_healthy'] else info['disease']}'. "
                f"The strongest activation is concentrated in the {focus['region']} of the image; "
                f"about {focus['hot_area_pct']:.1f}% of the image is strongly highlighted. "
                "Warm colours (red/yellow) mark regions with high importance for the predicted class, "
                "while cool colours (blue) mark low importance."
            )
            saved = {}
            if save_prefix is not None:
                save_prefix = Path(save_prefix)
                save_prefix.parent.mkdir(parents=True, exist_ok=True)
                paths = {
                    "gradcam": save_prefix.with_name(save_prefix.name + "_gradcam.png"),
                    "overlay": save_prefix.with_name(save_prefix.name + "_overlay.png"),
                    "heatmap": save_prefix.with_name(save_prefix.name + "_heatmap.png"),
                }
                composite.save(paths["gradcam"])
                overlay.save(paths["overlay"])
                heat_img.save(paths["heatmap"])
                saved = {k: str(v) for k, v in paths.items()}
            result["gradcam"] = {
                "target_class": predicted_class,
                "focus": focus,
                "explanation": explanation,
                "images": {
                    "original": pil_to_data_url(rgb),
                    "composite": pil_to_data_url(composite),
                    "overlay": pil_to_data_url(overlay),
                    "heatmap": pil_to_data_url(heat_img),
                },
                "files": saved,
            }

        result["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return result


# ---------------------------------------------------------------------------
# Singleton accessor (reloads when the best checkpoint changes)
# ---------------------------------------------------------------------------
_CACHE_LOCK = threading.Lock()
_CACHE: dict = {"key": None, "predictor": None}


def get_predictor(model_name: str | None = None) -> Predictor:
    name, path = resolve_model_checkpoint(model_name)
    key = (name, path.stat().st_mtime_ns)
    with _CACHE_LOCK:
        if _CACHE["key"] != key or _CACHE["predictor"] is None:
            logger.info("Loading predictor for %s from %s", name, path)
            _CACHE["predictor"] = Predictor(name)
            _CACHE["key"] = key
        return _CACHE["predictor"]


# ---------------------------------------------------------------------------
# Diagnosis report (standalone, printable HTML)
# ---------------------------------------------------------------------------
def build_report_html(result: dict) -> str:
    esc = html.escape
    info = result.get("disease_info") or {}
    gradcam = result.get("gradcam") or {}
    imgs = gradcam.get("images") or {}
    rows = "".join(
        f"<tr><td>{esc(t['plant'])}</td><td>{esc(t['disease'])}</td><td style='text-align:right'>{t['probability_percent']:.2f}%</td></tr>"
        for t in result.get("top5", [])
    )
    symptoms = "".join(f"<li>{esc(s)}</li>" for s in info.get("symptoms", []) or [])
    management = "".join(f"<li>{esc(s)}</li>" for s in info.get("management", []) or [])
    low_banner = (
        f"<div class='banner warn'>{esc(result.get('low_confidence_message') or '')}</div>"
        if result.get("low_confidence") else ""
    )
    if result.get("low_confidence"):
        advice_html = ("<p class='muted'>Because confidence is below the configured threshold "
                       f"({result.get('confidence_percent', 0):.1f}% &lt; {result.get('confidence_threshold', 0) * 100:.0f}%), "
                       "no disease diagnosis or management advice is forced. Please upload a clearer, well-lit image "
                       "of a single leaf or consult an agricultural expert.</p>")
    else:
        advice_html = f"""
        <h2>Disease overview</h2>
        <p>{esc(info.get('overview', 'No additional information available.'))}</p>
        <p><b>Likely cause:</b> {esc(str(info.get('pathogen') or 'Not applicable'))} &nbsp;|&nbsp;
           <b>Severity:</b> {esc(str(info.get('severity') or 'Unknown'))}</p>
        <div class="two-col">
          <div><h3>Typical symptoms</h3><ul>{symptoms or '<li>None listed</li>'}</ul></div>
          <div><h3>General management recommendations</h3><ul>{management or '<li>None listed</li>'}</ul></div>
        </div>
        <p class="muted"><b>Favourable conditions:</b> {esc(str(info.get('favorable_conditions') or 'Not applicable'))}</p>
        """
    status_cls = "ok" if result.get("is_healthy") and not result.get("low_confidence") else ("warn" if result.get("low_confidence") else "bad")
    report = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>AgroVision AI Diagnosis Report #{result.get('id', '')}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color:#0f172a; margin:0; background:#f8fafc; }}
  .page {{ max-width: 900px; margin: 24px auto; background:#fff; padding: 34px 40px; border-radius: 14px; box-shadow: 0 2px 14px rgba(15,23,42,.08); }}
  .brand {{ display:flex; justify-content:space-between; align-items:center; border-bottom: 3px solid #15803d; padding-bottom: 12px; margin-bottom: 18px; }}
  .brand h1 {{ margin:0; font-size: 24px; color:#14532d; }}
  .brand span {{ color:#475569; font-size: 12px; }}
  h2 {{ color:#14532d; font-size: 17px; margin: 22px 0 8px; }}
  h3 {{ font-size: 14px; margin: 10px 0 6px; color:#1e293b; }}
  .grid {{ display:grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 14px 0; }}
  .card {{ background:#f0fdf4; border:1px solid #bbf7d0; border-radius:10px; padding: 12px 14px; }}
  .card .k {{ font-size: 11px; text-transform: uppercase; letter-spacing: .4px; color:#64748b; }}
  .card .v {{ font-size: 16px; font-weight: 600; margin-top: 3px; }}
  .card.healthy {{ background:#ecfdf5; border-color:#86efac; }}
  .card.diseased {{ background:#fff7ed; border-color:#fdba74; }}
  .banner {{ padding: 12px 16px; border-radius: 10px; margin: 14px 0; font-weight: 600; }}
  .banner.warn {{ background:#fef3c7; border:1px solid #f59e0b; color:#92400e; }}
  .ok {{ color:#15803d; }} .bad {{ color:#c2410c; }} .warn {{ color:#b45309; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 6px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 7px 10px; text-align: left; }}
  th {{ background:#f1f5f9; }}
  .two-col {{ display:grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  ul {{ margin: 6px 0 6px 18px; padding: 0; font-size: 13.5px; line-height: 1.55; }}
  img.shot {{ width: 100%; border-radius: 10px; border: 1px solid #e2e8f0; }}
  .muted {{ color:#475569; font-size: 12.5px; line-height: 1.5; }}
  .disc {{ margin-top: 24px; padding: 12px 14px; background:#f1f5f9; border-radius: 10px; font-size: 12px; color:#475569; }}
  footer {{ margin-top: 14px; font-size: 11px; color:#94a3b8; text-align:center; }}
  @media print {{ body {{ background:#fff; }} .page {{ box-shadow:none; margin:0; }} }}
</style></head>
<body><div class="page">
  <div class="brand"><h1>AgroVision AI - Diagnosis Report</h1><span>Report #{esc(str(result.get('id', 'N/A')))}<br>{esc(str(result.get('created_at', '')))}</span></div>
  {low_banner}
  <div class="grid">
    <div class="card"><div class="k">Plant species</div><div class="v">{esc(str(result.get('plant', '')))}</div></div>
    <div class="card"><div class="k">Condition</div><div class="v">{esc(str(result.get('disease', '')))}</div></div>
    <div class="card"><div class="k">Status</div><div class="v {status_cls}">{esc(str(result.get('diagnosis', '')))}</div></div>
    <div class="card"><div class="k">Confidence</div><div class="v">{result.get('confidence_percent', 0):.2f}%</div></div>
    <div class="card"><div class="k">Model</div><div class="v">{esc(str(result.get('model_display_name', result.get('model_name', ''))))}</div></div>
    <div class="card"><div class="k">Training profile</div><div class="v">{esc(str(result.get('model_profile', 'n/a')))}</div></div>
  </div>
  {f'<h2>Grad-CAM explanation</h2><img class="shot" src="{imgs.get("composite", "")}" alt="Original vs Grad-CAM overlay"><p class="muted">{esc(gradcam.get("explanation", ""))}</p>' if imgs.get("composite") else ''}
  <h2>Top-5 class probabilities</h2>
  <table><thead><tr><th>Plant</th><th>Class</th><th style="text-align:right">Probability</th></tr></thead><tbody>{rows}</tbody></table>
  {advice_html}
  <div class="disc"><b>Important limitations:</b> {esc(str(result.get('disclaimer', DISCLAIMER)))}</div>
  <footer>Generated by AgroVision AI &middot; Deep Learning-Based Plant Disease Detection and Explainable AI System</footer>
</div></body></html>"""
    return report


# ---------------------------------------------------------------------------
# High-level service used by the API route
# ---------------------------------------------------------------------------
def run_prediction(image_bytes: bytes, filename: str, model_name: str | None = None,
                   generate_gradcam: bool = True, record: bool = True) -> dict:
    """Validate upload, predict, save artifacts, store history and return API payload."""
    meta = validate_image_bytes(image_bytes, filename)
    predictor = get_predictor(model_name)
    image = Image.open(io.BytesIO(image_bytes))
    image.load()

    uploads_dir = cfg.path_of("uploads_dir")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(filename or "image.jpg").suffix.lower() or ".jpg"
    uid = uuid.uuid4().hex
    original_path = uploads_dir / f"{uid}{ext}"
    original_path.write_bytes(image_bytes)

    result = predictor.predict(image, generate_gradcam=generate_gradcam, save_prefix=uploads_dir / uid)
    result["image_meta"] = meta
    result["original_filename"] = filename

    data_dir = cfg.path_of("data_dir")
    try:
        image_rel = original_path.relative_to(data_dir).as_posix()
    except ValueError:
        image_rel = original_path.name
    gradcam_rel = None
    if result.get("gradcam", {}).get("files", {}).get("gradcam"):
        gradcam_rel = Path(result["gradcam"]["files"]["gradcam"]).relative_to(data_dir).as_posix()

    pred_id = None
    if record:
        from backend.database import db as db_mod

        db_mod.init_db()
        pred_id = db_models.record_prediction(db_models.PredictionRecord(
            image_path=image_rel,
            original_filename=filename,
            predicted_class=result["predicted_class"],
            plant=result["plant"],
            disease=result["disease"],
            is_healthy=result["is_healthy"],
            confidence=result["confidence"],
            low_confidence=result["low_confidence"],
            model_name=result["model_name"],
            gradcam_path=gradcam_rel,
            top5=[{k: t[k] for k in ("class_name", "plant", "disease", "probability")} for t in result["top5"]],
            inference_ms=result["inference_ms"],
        ))
        result["id"] = pred_id

    result["image_url"] = f"/media/{image_rel}"
    result["gradcam_url"] = f"/media/{gradcam_rel}" if gradcam_rel else None
    result["report_html"] = build_report_html(result)
    return result
