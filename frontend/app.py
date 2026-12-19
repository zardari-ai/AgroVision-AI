"""AgroVision AI - Streamlit frontend entry point.

Run with:  streamlit run frontend/app.py   (or simply `python run.py` from the project root)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT), str(FRONTEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st  # noqa: E402

from components import api, theme, ui  # noqa: E402
from pages import (  # noqa: E402
    about,
    dashboard,
    dataset_explorer,
    disease_detection,
    model_comparison,
    model_training,
    prediction_history,
)

st.set_page_config(
    page_title="AgroVision AI · Plant Disease Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    ("Dashboard", "Overview, dataset KPIs and best-model performance", dashboard.render),
    ("Disease Detection", "Upload a leaf image, get a diagnosis and Grad-CAM explanation", disease_detection.render),
    ("Model Training", "Inspect architectures & config, launch and monitor training jobs", model_training.render),
    ("Model Comparison", "Leaderboard, validation/test metrics, confusion matrices", model_comparison.render),
    ("Dataset Explorer", "PlantVillage statistics, class distribution and sample images", dataset_explorer.render),
    ("Prediction History", "Saved diagnoses with reports and deletion", prediction_history.render),
    ("About & Documentation", "Objectives, methodology, limitations and API reference", about.render),
]
PAGE_TITLES = [p[0] for p in PAGES]

if "av_theme" not in st.session_state:
    st.session_state["av_theme"] = "light"
if st.session_state.get("av_page") not in PAGE_TITLES:
    st.session_state["av_page"] = "Dashboard"

theme.inject_css()


def _brand_html() -> str:
    return (
        '<div class="av-brand"><div class="av-logo">AV</div><div>'
        '<div class="av-brand-name">AGROVISION AI</div>'
        '<div class="av-brand-sub">Plant disease detection &amp; explainable AI</div>'
        "</div></div>"
    )


def _sidebar() -> None:
    with st.sidebar:
        ui.md(_brand_html())
        ui.md('<div class="av-nav-label">Workspace</div>')
        for title, _desc, _render in PAGES:
            active = st.session_state["av_page"] == title
            if st.button(title, key=f"nav::{title}", width="stretch",
                         type="primary" if active else "secondary"):
                st.session_state["av_page"] = title
                st.rerun()

        ui.md('<div class="av-nav-label" style="margin-top:14px">Appearance</div>')
        dark = theme.get_theme_name() == "dark"
        if st.button("Switch to light theme" if dark else "Switch to dark theme",
                     key="theme_toggle", width="stretch", type="secondary"):
            st.session_state["av_theme"] = "light" if dark else "dark"
            st.rerun()

        status_badge = ui.badge("API offline", "bad")
        detail = "Backend not reachable"
        try:
            health = api.health(timeout=4)
            device = str(health.get("device", "cpu")).upper()
            trained = health.get("trained_models") or []
            status_badge = ui.badge("API online", "ok")
            detail = (f"Device: <b>{ui.esc(device)}</b><br>"
                      f"Trained models: <b>{len(trained)}/3</b><br>"
                      f"Torch {ui.esc(health.get('torch_version', ''))}")
            if health.get("training_running"):
                detail += "<br>" + ui.badge("Training running", "info")
        except api.ApiError:
            pass
        ui.md(
            '<div class="av-side-foot">'
            f'<div style="margin-bottom:7px">{status_badge}</div>'
            f"<div>{detail}</div>"
            f'<div style="margin-top:8px" class="av-mono">{ui.esc(api.base_url())}</div>'
            "</div>"
        )
        ui.md(
            '<div class="av-side-foot" style="margin-top:8px">'
            "Research &amp; education project. Predictions support, but never replace, "
            "professional agricultural diagnosis."
            "</div>"
        )


def _render_page() -> None:
    title = st.session_state["av_page"]
    render = next(p[2] for p in PAGES if p[0] == title)
    try:
        render()
    except api.ApiError as exc:
        st.error(str(exc))
    except Exception as exc:  # noqa: BLE001
        st.error(f"Unexpected error while rendering '{title}': {exc}")
        with st.expander("Technical details"):
            st.exception(exc)


_sidebar()
_render_page()
