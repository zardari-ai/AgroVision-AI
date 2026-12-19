"""Reusable HTML/UI helpers for the AgroVision AI Streamlit frontend."""
from __future__ import annotations

import html as _html
from typing import Any, Iterable

import plotly.graph_objects as go
import streamlit as st

from . import theme as _theme


def esc(value: Any) -> str:
    return _html.escape(str(value if value is not None else ""))


def md(html_str: str) -> None:
    st.markdown(html_str, unsafe_allow_html=True)


def hero(title: str, subtitle: str, kicker: str = "AGROVISION AI", chips: Iterable[str] | None = None) -> None:
    chips_html = ""
    if chips:
        chips_html = '<div class="av-hero-meta">' + "".join(
            f'<span class="av-hero-chip">{esc(c)}</span>' for c in chips
        ) + "</div>"
    md(
        f'<div class="av-hero"><div class="av-kicker">{esc(kicker)}</div>'
        f"<h1>{esc(title)}</h1><p>{esc(subtitle)}</p>{chips_html}</div>"
    )


def section(title: str, sub: str | None = None) -> None:
    right = f"<span>{esc(sub)}</span>" if sub else ""
    md(f'<div class="av-section"><h3>{esc(title)}</h3>{right}</div>')


def badge(text: str, tone: str = "neutral") -> str:
    return f'<span class="av-badge {esc(tone)}">{esc(text)}</span>'


def kpi(label: str, value: Any, sub: str | None = None, tone: str = "default", small: bool = False) -> str:
    sub_html = f'<div class="sub">{esc(sub)}</div>' if sub else ""
    cls = "value small" if small else "value"
    return (f'<div class="av-kpi {esc(tone)}"><div class="label">{esc(label)}</div>'
            f'<div class="{cls}">{esc(value)}</div>{sub_html}</div>')


def kpi_grid(cards: Iterable[str]) -> None:
    md('<div class="av-grid">' + "".join(cards) + "</div>")


def card(body_html: str, flat: bool = False) -> None:
    cls = "av-card flat" if flat else "av-card"
    md(f'<div class="{cls}">{body_html}</div>')


def banner(body_html: str, tone: str = "info", title: str | None = None) -> None:
    title_html = f'<div class="av-banner-title">{esc(title)}</div>' if title else ""
    md(f'<div class="av-banner {esc(tone)}">{title_html}{body_html}</div>')


def empty_state(title: str, text: str) -> None:
    md(f'<div class="av-empty"><h4>{esc(title)}</h4><p>{esc(text)}</p></div>')


def kv_rows(rows: Iterable[tuple[str, Any]]) -> str:
    return "".join(f'<div class="av-kv"><span class="k">{esc(k)}</span><span class="v">{v}</span></div>' for k, v in rows)


def bullet_list(items: Iterable[str] | None) -> str:
    items = list(items or [])
    if not items:
        return '<p class="av-muted av-small">None listed.</p>'
    return '<ul class="av-list-tight">' + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul>"


def confidence_bar(percent: float, low: bool = False) -> str:
    pct = max(0.0, min(100.0, float(percent)))
    cls = "av-bar warn" if low else "av-bar"
    return f'<div class="{cls}"><div style="width:{pct:.1f}%"></div></div>'


def fmt_pct(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.{digits}f}%"


def fmt_num(value: float | int | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{float(value):.{digits}f}"


def fmt_ms(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1f} ms"


def fmt_dt(value: str | None) -> str:
    if not value:
        return "—"
    text = str(value).replace("T", " ")
    return text[:19]


def profile_badge(profile: str | None) -> str:
    if profile == "full":
        return badge("Full dataset profile", "ok")
    if profile == "quick":
        return badge("Quick profile · subset", "warn")
    return badge("Profile unknown", "neutral")


def plotly_layout(fig: go.Figure, height: int | None = None, **kwargs) -> go.Figure:
    p = _theme.palette()
    fig.update_layout(
        paper_bgcolor=p["plot_bg"],
        plot_bgcolor=p["plot_bg"],
        font=dict(color=p["text"], family="Segoe UI, Inter, sans-serif"),
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        **kwargs,
    )
    if height:
        fig.update_layout(height=height)
    fig.update_xaxes(gridcolor=p["border"], linecolor=p["border"], zerolinecolor=p["border"])
    fig.update_yaxes(gridcolor=p["border"], linecolor=p["border"], zerolinecolor=p["border"])
    return fig


def plotly_show(fig: go.Figure, height: int | None = None, **kwargs) -> None:
    st.plotly_chart(plotly_layout(fig, height=height, **kwargs), width="stretch", theme=None)


def api_error_box(exc: Exception) -> None:
    st.error(str(exc))


def confidence_grid(grid: list[list[float]] | None) -> str:
    """Render the 3x3 Grad-CAM focus grid as coloured cells."""
    if not grid:
        return ""
    cells = []
    for row in grid:
        for value in row:
            v = max(0.0, min(1.0, float(value)))
            # blue -> yellow -> red intensity ramp matching the jet-like heatmap
            if v < 0.5:
                t = v / 0.5
                r, g, b = int(30 + 120 * t), int(90 + 140 * t), int(200 - 150 * t)
            else:
                t = (v - 0.5) / 0.5
                r, g, b = int(150 + 105 * t), int(230 - 150 * t), int(50 - 30 * t)
            cells.append(f'<div style="background:rgba({r},{g},{b},0.88)">{int(round(v * 100))}%</div>')
    return '<div class="av-gridcam">' + "".join(cells) + "</div>"
