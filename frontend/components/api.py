"""Thin HTTP client used by the Streamlit frontend to talk to the FastAPI backend."""
from __future__ import annotations

import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import admin_token, api_base_url  # noqa: E402


class ApiError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.message = message
        self.status = status


def base_url() -> str:
    return api_base_url().rstrip("/")


def full_url(path: str | None) -> str | None:
    if not path:
        return None
    if path.startswith("http://") or path.startswith("https://") or path.startswith("data:"):
        return path
    return base_url() + (path if path.startswith("/") else "/" + path)


def _detail(resp: requests.Response) -> str:
    try:
        data = resp.json()
    except ValueError:
        return (resp.text or f"HTTP {resp.status_code}")[:400]
    detail = data.get("detail", data) if isinstance(data, dict) else data
    if isinstance(detail, list):
        return "; ".join(str(item.get("msg", item)) if isinstance(item, dict) else str(item) for item in detail)
    return str(detail)


def _request(method: str, path: str, timeout: float = 30, **kwargs):
    try:
        resp = requests.request(method, full_url(path), timeout=timeout, **kwargs)
    except requests.RequestException as exc:
        raise ApiError(
            f"Cannot reach the AgroVision API at {base_url()}. Start the backend with "
            f"`python run.py` (or `python -m backend.api.main`). Details: {exc}"
        ) from exc
    if resp.status_code >= 400:
        raise ApiError(_detail(resp), resp.status_code)
    try:
        return resp.json()
    except ValueError as exc:
        raise ApiError(f"Unexpected non-JSON response from {path}: {resp.text[:200]}", resp.status_code) from exc


def get(path: str, params: dict | None = None, timeout: float = 30):
    return _request("GET", path, timeout=timeout, params=params)


def post(path: str, json: dict | None = None, headers: dict | None = None, timeout: float = 60):
    return _request("POST", path, json=json, headers=headers, timeout=timeout)


def delete(path: str, timeout: float = 30):
    return _request("DELETE", path, timeout=timeout)


def health(timeout: float = 5) -> dict:
    return get("/api/health", timeout=timeout)


def predict(image_bytes: bytes, filename: str, model_name: str | None = None,
            generate_gradcam: bool = True, timeout: float = 300) -> dict:
    files = {"file": (filename, image_bytes, "application/octet-stream")}
    data = {"generate_gradcam": "true" if generate_gradcam else "false"}
    if model_name:
        data["model_name"] = model_name
    return _request("POST", "/api/predict", timeout=timeout, files=files, data=data)


def start_training(payload: dict, token: str | None = None) -> dict:
    headers = {"X-Admin-Token": token if token is not None else admin_token()}
    return post("/api/train", json=payload, headers=headers, timeout=60)
