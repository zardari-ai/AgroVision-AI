"""Visual theme for the AgroVision AI Streamlit dashboard (light & dark)."""
from __future__ import annotations

import streamlit as st

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#f3f7f3",
        "bg_soft": "#e8f1e8",
        "card": "#ffffff",
        "card_2": "#f7faf7",
        "border": "#d9e5d9",
        "border_strong": "#c2d5c4",
        "text": "#15251b",
        "muted": "#5d7264",
        "primary": "#17824d",
        "primary_2": "#0f6a3d",
        "primary_soft": "#e2f3e8",
        "on_primary": "#ffffff",
        "accent": "#d97706",
        "warn": "#b45309",
        "warn_soft": "#fef3c7",
        "warn_border": "#f5c56b",
        "danger": "#b91c1c",
        "danger_soft": "#fee2e2",
        "danger_border": "#f3a8a8",
        "ok": "#15803d",
        "ok_soft": "#dcfce7",
        "ok_border": "#86efac",
        "info": "#1d4ed8",
        "info_soft": "#dbeafe",
        "info_border": "#93c5fd",
        "shadow": "0 10px 28px rgba(21, 37, 27, 0.08)",
        "shadow_sm": "0 3px 10px rgba(21, 37, 27, 0.06)",
        "hero": "linear-gradient(125deg, #0c4327 0%, #14663b 46%, #2e9a5f 100%)",
        "sidebar": "#ffffff",
        "input_bg": "#ffffff",
        "plot_bg": "#ffffff",
    },
    "dark": {
        "bg": "#0b1410",
        "bg_soft": "#111d17",
        "card": "#13231b",
        "card_2": "#182c21",
        "border": "#24392d",
        "border_strong": "#2f4a3a",
        "text": "#e8f1eb",
        "muted": "#9cb3a4",
        "primary": "#3ecf83",
        "primary_2": "#2fb371",
        "primary_soft": "#15301f",
        "on_primary": "#062012",
        "accent": "#f59e0b",
        "warn": "#fbbf24",
        "warn_soft": "#3a2a08",
        "warn_border": "#8a6415",
        "danger": "#fca5a5",
        "danger_soft": "#3b1414",
        "danger_border": "#7f2a2a",
        "ok": "#4ade80",
        "ok_soft": "#0f2e1c",
        "ok_border": "#1f6b42",
        "info": "#93c5fd",
        "info_soft": "#11233d",
        "info_border": "#254a7a",
        "shadow": "0 12px 30px rgba(0, 0, 0, 0.42)",
        "shadow_sm": "0 4px 12px rgba(0, 0, 0, 0.32)",
        "hero": "linear-gradient(125deg, #0a3520 0%, #10542f 48%, #1c7d49 100%)",
        "sidebar": "#0e1a13",
        "input_bg": "#0f1d15",
        "plot_bg": "#13231b",
    },
}


def get_theme_name() -> str:
    return st.session_state.get("av_theme", "light")


def palette(name: str | None = None) -> dict[str, str]:
    return THEMES[name or get_theme_name()]


def _vars(p: dict[str, str]) -> str:
    mapping = {
        "--av-bg": p["bg"], "--av-bg-soft": p["bg_soft"], "--av-card": p["card"], "--av-card-2": p["card_2"],
        "--av-border": p["border"], "--av-border-strong": p["border_strong"], "--av-text": p["text"],
        "--av-muted": p["muted"], "--av-primary": p["primary"], "--av-primary-2": p["primary_2"],
        "--av-primary-soft": p["primary_soft"], "--av-on-primary": p["on_primary"], "--av-accent": p["accent"],
        "--av-warn": p["warn"], "--av-warn-soft": p["warn_soft"], "--av-warn-border": p["warn_border"],
        "--av-danger": p["danger"], "--av-danger-soft": p["danger_soft"], "--av-danger-border": p["danger_border"],
        "--av-ok": p["ok"], "--av-ok-soft": p["ok_soft"], "--av-ok-border": p["ok_border"],
        "--av-info": p["info"], "--av-info-soft": p["info_soft"], "--av-info-border": p["info_border"],
        "--av-shadow": p["shadow"], "--av-shadow-sm": p["shadow_sm"], "--av-hero": p["hero"],
        "--av-sidebar": p["sidebar"], "--av-input-bg": p["input_bg"], "--av-plot-bg": p["plot_bg"],
    }
    return "; ".join(f"{k}: {v}" for k, v in mapping.items())


def build_css(theme: str) -> str:
    p = palette(theme)
    return f"""
:root {{ {_vars(p)} }}
html, body, .stApp {{ background: var(--av-bg) !important; color: var(--av-text) !important; }}
.stApp {{ font-family: "Segoe UI", "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif; }}
[data-testid="stHeader"] {{ background: transparent !important; }}
[data-testid="stToolbar"] {{ color: var(--av-muted); }}
[data-testid="stDecoration"] {{ background: linear-gradient(90deg, var(--av-primary), #7ad39b) !important; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 3.5rem; max-width: 1280px; }}
footer, [data-testid="stStatusWidget"] {{ visibility: hidden; }}

/* Sidebar */
section[data-testid="stSidebar"] {{ background: var(--av-sidebar) !important; border-right: 1px solid var(--av-border); }}
/* Hide Streamlit's automatic pages/ navigation; the app renders its own styled sidebar nav. */
[data-testid="stSidebarNav"], [data-testid="stSidebarNavItems"], [data-testid="stSidebarNavSeparator"] {{ display: none !important; }}
section[data-testid="stSidebar"] > div {{ padding-top: 1.1rem; }}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{ color: var(--av-text); }}
.av-brand {{ display: flex; align-items: center; gap: 11px; padding: 2px 2px 12px 2px; }}
.av-logo {{ width: 40px; height: 40px; border-radius: 12px; background: var(--av-hero); display: flex; align-items: center; justify-content: center; color: #fff; font-weight: 800; font-size: 17px; letter-spacing: -0.5px; box-shadow: var(--av-shadow-sm); flex: 0 0 auto; }}
.av-brand-name {{ font-size: 17px; font-weight: 800; letter-spacing: 0.4px; color: var(--av-text); line-height: 1.1; }}
.av-brand-sub {{ font-size: 11px; color: var(--av-muted); margin-top: 3px; letter-spacing: 0.2px; }}
.av-nav-label {{ font-size: 10.5px; font-weight: 700; letter-spacing: 1.1px; text-transform: uppercase; color: var(--av-muted); margin: 6px 0 2px 2px; }}

/* Sidebar buttons (used as navigation) */
section[data-testid="stSidebar"] .stButton > button {{ width: 100%; justify-content: flex-start; text-align: left; border-radius: 10px; padding: 8px 12px; font-weight: 600; font-size: 14px; min-height: 40px; }}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {{ background: transparent !important; border: 1px solid transparent !important; color: var(--av-text) !important; }}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{ background: var(--av-bg-soft) !important; border-color: var(--av-border) !important; color: var(--av-primary) !important; }}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{ background: var(--av-primary) !important; border: 1px solid var(--av-primary) !important; color: var(--av-on-primary) !important; }}
.av-side-foot {{ margin-top: 10px; padding: 12px; border-radius: 12px; background: var(--av-card-2); border: 1px solid var(--av-border); font-size: 11.5px; color: var(--av-muted); line-height: 1.55; }}

/* Markdown text colours */
[data-testid="stMarkdownContainer"] {{ color: var(--av-text); }}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{ color: inherit; }}
[data-testid="stWidgetLabel"] label, [data-testid="stWidgetLabel"] p {{ color: var(--av-text) !important; font-weight: 600; }}
h1, h2, h3, h4, h5 {{ color: var(--av-text); letter-spacing: -0.01em; }}

/* Buttons & inputs */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
  border-radius: 10px; border: 1px solid var(--av-border-strong); background: var(--av-card); color: var(--av-text);
  font-weight: 600; transition: all .15s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {{ border-color: var(--av-primary); color: var(--av-primary); }}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"], .stDownloadButton > button[data-testid="stBaseButton-primary"] {{
  background: var(--av-primary) !important; border-color: var(--av-primary) !important; color: var(--av-on-primary) !important;
}}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {{ background: var(--av-primary-2) !important; }}
.stButton > button:focus:not(:active), .stDownloadButton > button:focus:not(:active) {{ border-color: var(--av-primary) !important; color: var(--av-primary) !important; box-shadow: none !important; }}
.stButton > button[kind="primary"]:focus:not(:active) {{ color: var(--av-on-primary) !important; }}

.stTextInput input, .stNumberInput input, .stTextArea textarea, .stDateInput input {{
  background: var(--av-input-bg) !important; color: var(--av-text) !important; border-color: var(--av-border-strong) !important; border-radius: 10px !important;
}}
.stTextInput input::placeholder, .stTextArea textarea::placeholder {{ color: var(--av-muted) !important; }}
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="textarea"] {{ background: var(--av-input-bg) !important; border-color: var(--av-border-strong) !important; }}
[data-baseweb="select"] > div {{ background: var(--av-input-bg) !important; border-color: var(--av-border-strong) !important; color: var(--av-text) !important; border-radius: 10px !important; }}
[data-baseweb="select"] * {{ color: var(--av-text); }}
[data-baseweb="popover"], [data-baseweb="popover"] ul, [data-baseweb="menu"] {{ background: var(--av-card) !important; }}
[data-baseweb="popover"] li, [data-baseweb="menu"] li, [role="option"] {{ color: var(--av-text) !important; }}
[role="option"]:hover, [aria-selected="true"][role="option"] {{ background: var(--av-primary-soft) !important; }}
[data-baseweb="checkbox"] span[data-testid="stCheckbox"] * , .stCheckbox label p {{ color: var(--av-text) !important; }}
[data-testid="stFileUploaderDropzone"] {{ background: var(--av-card-2) !important; border: 1.5px dashed var(--av-border-strong) !important; border-radius: 14px !important; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color: var(--av-primary) !important; }}
[data-testid="stFileUploaderDropzoneInstructions"] * {{ color: var(--av-muted) !important; }}
[data-testid="stFileUploaderFile"] * {{ color: var(--av-text) !important; }}
[data-testid="stExpander"] details {{ background: var(--av-card) !important; border: 1px solid var(--av-border) !important; border-radius: 12px !important; }}
[data-testid="stExpander"] summary {{ color: var(--av-text) !important; }}
[data-testid="stExpander"] summary span {{ color: var(--av-text) !important; }}
.stSlider [data-baseweb="slider"] div {{ color: var(--av-text); }}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid var(--av-border); }}
.stTabs [data-baseweb="tab"] {{ border-radius: 10px 10px 0 0; padding: 8px 14px; color: var(--av-muted); }}
.stTabs [data-baseweb="tab"] p {{ color: inherit !important; font-weight: 600; }}
.stTabs [aria-selected="true"] {{ color: var(--av-primary) !important; background: var(--av-primary-soft); }}
.stTabs [data-baseweb="tab-highlight"] {{ background: var(--av-primary) !important; }}

/* Alerts rendered by Streamlit (keep dark text on the light tinted backgrounds) */
[data-testid="stAlert"] {{ border-radius: 12px; }}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"], [data-testid="stAlert"] [data-testid="stMarkdownContainer"] * {{ color: #1f2937 !important; }}
[data-testid="stAlert"] a {{ color: #1d4ed8 !important; }}

/* Progress / spinner text */
.stProgress > div > div > div > div {{ background: var(--av-primary) !important; }}
[data-testid="stSpinner"] * {{ color: var(--av-text) !important; }}
[data-testid="stSpinner"] i {{ border-top-color: var(--av-primary) !important; }}

/* Dataframes */
[data-testid="stDataFrame"] {{ border: 1px solid var(--av-border); border-radius: 12px; overflow: hidden; }}

/* Custom HTML building blocks */
.av-hero {{ position: relative; overflow: hidden; background: var(--av-hero); border-radius: 20px; padding: 26px 30px 24px 30px; color: #fff; margin-bottom: 18px; box-shadow: var(--av-shadow); }}
.av-hero:after {{ content: ""; position: absolute; right: -60px; top: -70px; width: 240px; height: 240px; border-radius: 50%; background: rgba(255,255,255,0.08); }}
.av-hero:before {{ content: ""; position: absolute; right: 90px; bottom: -90px; width: 170px; height: 170px; border-radius: 50%; background: rgba(255,255,255,0.06); }}
.av-kicker {{ font-size: 11px; letter-spacing: 1.6px; text-transform: uppercase; font-weight: 700; color: #b9f2cf; margin-bottom: 6px; }}
.av-hero h1 {{ margin: 0 0 6px 0; font-size: 30px; font-weight: 800; color: #ffffff !important; letter-spacing: -0.02em; }}
.av-hero p {{ margin: 0; font-size: 14.5px; line-height: 1.55; color: rgba(255,255,255,0.9) !important; max-width: 860px; position: relative; z-index: 1; }}
.av-hero .av-hero-meta {{ margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px; position: relative; z-index: 1; }}
.av-hero-chip {{ display: inline-flex; align-items: center; gap: 6px; background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.22); color: #fff; border-radius: 999px; padding: 4px 11px; font-size: 12px; font-weight: 600; }}

.av-section {{ display: flex; align-items: baseline; justify-content: space-between; gap: 12px; margin: 22px 0 10px 0; }}
.av-section h3 {{ margin: 0; font-size: 17px; font-weight: 750; color: var(--av-text); }}
.av-section span {{ font-size: 12.5px; color: var(--av-muted); }}

.av-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin-bottom: 4px; }}
.av-kpi {{ background: var(--av-card); border: 1px solid var(--av-border); border-radius: 16px; padding: 15px 16px 14px 16px; box-shadow: var(--av-shadow-sm); position: relative; overflow: hidden; }}
.av-kpi:before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--av-primary); opacity: .85; }}
.av-kpi.accent:before {{ background: var(--av-accent); }}
.av-kpi.info:before {{ background: #3b82f6; }}
.av-kpi.muted:before {{ background: var(--av-muted); opacity: .5; }}
.av-kpi.danger:before {{ background: var(--av-danger); }}
.av-kpi .label {{ font-size: 11px; letter-spacing: 0.8px; text-transform: uppercase; color: var(--av-muted); font-weight: 700; }}
.av-kpi .value {{ font-size: 27px; font-weight: 800; color: var(--av-text); line-height: 1.15; margin-top: 5px; letter-spacing: -0.02em; }}
.av-kpi .value.small {{ font-size: 19px; }}
.av-kpi .sub {{ font-size: 12px; color: var(--av-muted); margin-top: 5px; line-height: 1.4; }}

.av-card {{ background: var(--av-card); border: 1px solid var(--av-border); border-radius: 16px; padding: 18px 20px; box-shadow: var(--av-shadow-sm); margin-bottom: 12px; }}
.av-card.flat {{ box-shadow: none; }}
.av-card h3, .av-card h4 {{ margin: 0 0 8px 0; color: var(--av-text); font-weight: 750; }}
.av-card h3 {{ font-size: 16px; }}
.av-card h4 {{ font-size: 13.5px; }}
.av-card p {{ color: var(--av-text); line-height: 1.6; font-size: 14px; }}
.av-card .av-muted {{ color: var(--av-muted); }}
.av-card ul {{ margin: 6px 0 4px 18px; padding: 0; }}
.av-card li {{ margin-bottom: 5px; line-height: 1.55; font-size: 14px; }}
.av-muted {{ color: var(--av-muted); }}
.av-small {{ font-size: 12.5px; }}
.av-mono {{ font-family: "Cascadia Code", Consolas, "SF Mono", monospace; font-size: 12.5px; }}

.av-badge {{ display: inline-flex; align-items: center; gap: 5px; padding: 3px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 700; letter-spacing: 0.2px; border: 1px solid transparent; white-space: nowrap; }}
.av-badge.ok {{ background: var(--av-ok-soft); color: var(--av-ok); border-color: var(--av-ok-border); }}
.av-badge.warn {{ background: var(--av-warn-soft); color: var(--av-warn); border-color: var(--av-warn-border); }}
.av-badge.bad {{ background: var(--av-danger-soft); color: var(--av-danger); border-color: var(--av-danger-border); }}
.av-badge.info {{ background: var(--av-info-soft); color: var(--av-info); border-color: var(--av-info-border); }}
.av-badge.neutral {{ background: var(--av-bg-soft); color: var(--av-muted); border-color: var(--av-border); }}
.av-badge.primary {{ background: var(--av-primary-soft); color: var(--av-primary); border-color: var(--av-primary); }}

.av-banner {{ border-radius: 14px; padding: 14px 16px; margin: 6px 0 12px 0; border: 1px solid var(--av-border); background: var(--av-card-2); color: var(--av-text); line-height: 1.55; font-size: 13.5px; }}
.av-banner.warn {{ background: var(--av-warn-soft); border-color: var(--av-warn-border); color: var(--av-text); }}
.av-banner.warn strong {{ color: var(--av-warn); }}
.av-banner.ok {{ background: var(--av-ok-soft); border-color: var(--av-ok-border); }}
.av-banner.danger {{ background: var(--av-danger-soft); border-color: var(--av-danger-border); }}
.av-banner.info {{ background: var(--av-info-soft); border-color: var(--av-info-border); }}
.av-banner .av-banner-title {{ font-weight: 750; margin-bottom: 3px; font-size: 14px; }}

.av-bar {{ height: 10px; background: var(--av-bg-soft); border-radius: 999px; overflow: hidden; margin: 8px 0 4px 0; border: 1px solid var(--av-border); }}
.av-bar > div {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--av-primary), #6fd39a); }}
.av-bar.warn > div {{ background: linear-gradient(90deg, #d97706, #fbbf24); }}

.av-empty {{ text-align: center; padding: 34px 18px; border: 1.5px dashed var(--av-border-strong); border-radius: 16px; background: var(--av-card-2); color: var(--av-muted); }}
.av-empty h4 {{ color: var(--av-text); margin: 0 0 6px 0; font-size: 15px; }}
.av-empty p {{ margin: 0; font-size: 13.5px; color: var(--av-muted); line-height: 1.55; }}

.av-pred {{ display: flex; align-items: center; gap: 12px; padding: 10px 12px; border: 1px solid var(--av-border); border-radius: 14px; background: var(--av-card); margin-bottom: 8px; }}
.av-pred img {{ width: 52px; height: 52px; border-radius: 10px; object-fit: cover; border: 1px solid var(--av-border); flex: 0 0 auto; }}
.av-pred .av-pred-main {{ flex: 1 1 auto; min-width: 0; }}
.av-pred .av-pred-title {{ font-weight: 700; font-size: 13.5px; color: var(--av-text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.av-pred .av-pred-sub {{ font-size: 12px; color: var(--av-muted); margin-top: 2px; }}

.av-split {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
.av-list-tight {{ margin: 4px 0 0 18px; padding: 0; }}
.av-list-tight li {{ margin-bottom: 4px; line-height: 1.5; font-size: 13.5px; color: var(--av-text); }}
.av-kv {{ display: flex; justify-content: space-between; gap: 12px; padding: 7px 0; border-bottom: 1px dashed var(--av-border); font-size: 13.5px; }}
.av-kv:last-child {{ border-bottom: none; }}
.av-kv .k {{ color: var(--av-muted); }}
.av-kv .v {{ font-weight: 650; color: var(--av-text); text-align: right; }}

.av-gridcam {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; max-width: 220px; margin-top: 8px; }}
.av-gridcam div {{ aspect-ratio: 1 / 1; border-radius: 8px; border: 1px solid var(--av-border); display: flex; align-items: center; justify-content: center; font-size: 10.5px; font-weight: 700; color: rgba(255,255,255,0.92); text-shadow: 0 1px 2px rgba(0,0,0,.45); }}

.av-plots img {{ border-radius: 14px; border: 1px solid var(--av-border); }}
.av-steps {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
.av-step {{ background: var(--av-card-2); border: 1px solid var(--av-border); border-radius: 14px; padding: 14px 15px; }}
.av-step .n {{ display: inline-flex; width: 24px; height: 24px; border-radius: 8px; background: var(--av-primary); color: var(--av-on-primary); font-weight: 800; font-size: 12px; align-items: center; justify-content: center; margin-bottom: 7px; }}
.av-step h4 {{ margin: 0 0 4px 0; font-size: 14px; color: var(--av-text); }}
.av-step p {{ margin: 0; font-size: 12.5px; line-height: 1.5; color: var(--av-muted); }}

@media (max-width: 760px) {{
  .av-split {{ grid-template-columns: 1fr; }}
  .av-hero h1 {{ font-size: 23px; }}
  .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
}}
"""


def inject_css(theme: str | None = None) -> None:
    st.markdown(f"<style>{build_css(theme or get_theme_name())}</style>", unsafe_allow_html=True)
