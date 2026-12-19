"""Central configuration loader for AgroVision AI.

Loads ``config.yaml`` from the project root, applies ``.env`` / environment
overrides (prefixed with ``AGROVISION_``) and exposes resolved paths.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE lines, '#' comments). Existing env wins."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_dotenv(PROJECT_ROOT / ".env")


def _env_override(cfg: dict[str, Any]) -> None:
    """Apply a small set of well-known environment overrides."""
    threshold = os.environ.get("AGROVISION_CONFIDENCE_THRESHOLD")
    if threshold:
        cfg["inference"]["confidence_threshold"] = float(threshold)
    port = os.environ.get("AGROVISION_API_PORT")
    if port:
        cfg["api"]["port"] = int(port)
    token = os.environ.get("AGROVISION_ADMIN_TOKEN")
    if token:
        cfg["api"]["admin_token"] = token
    api_url = os.environ.get("AGROVISION_API_URL")
    if api_url:
        cfg["frontend"]["api_url"] = api_url
    device = os.environ.get("AGROVISION_DEVICE")
    if device:
        cfg["training"]["device"] = device


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg.setdefault("api", {})
    if "admin_token" not in cfg["api"]:
        cfg["api"]["admin_token"] = cfg["api"].get("default_admin_token", "agrovision-admin")
    _env_override(cfg)
    return cfg


CONFIG: dict[str, Any] = load_config()


def reload_config() -> dict[str, Any]:
    global CONFIG
    CONFIG = load_config()
    return CONFIG


def get_config() -> dict[str, Any]:
    return CONFIG


def resolve(path_value: str | os.PathLike[str]) -> Path:
    """Resolve a path from config relative to the project root."""
    p = Path(path_value)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def path_of(key: str) -> Path:
    return resolve(CONFIG["paths"][key])


def ensure_dirs() -> None:
    for key in (
        "data_dir", "metadata_dir", "uploads_dir", "artifacts_dir",
        "checkpoints_dir", "reports_dir", "plots_dir", "logs_dir",
    ):
        path_of(key).mkdir(parents=True, exist_ok=True)


def admin_token() -> str:
    return str(os.environ.get("AGROVISION_ADMIN_TOKEN") or get_config()["api"]["admin_token"])


def api_base_url() -> str:
    return str(os.environ.get("AGROVISION_API_URL") or get_config()["frontend"]["api_url"])
