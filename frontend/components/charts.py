"""Plotly chart builders for the advanced AgroVision AI dashboard."""
from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

from . import theme as _theme


def _p() -> dict[str, str]:
    return _theme.palette()


def _axis_range(values: list[float], pad: float = 0.08) -> list[float]:
    lo, hi = min(values), max(values)
    if lo == hi:
        return [lo - 0.05, hi + 0.05]
    span = hi - lo
    return [round(lo - span * pad, 4), round(hi + span * pad, 4)]


def training_curves(history: list[dict], phases: list[dict] | None = None,
                    best_epoch: int | None = None) -> go.Figure:
    """Loss (left axis) and accuracy / macro F1 (right axis) with training-phase shading."""
    p = _p()
    epochs = [r["epoch"] for r in history]
    fig = go.Figure()
    for i, ph in enumerate(phases or []):
        fig.add_vrect(x0=ph["from_epoch"] - 0.5, x1=ph["to_epoch"] + 0.5,
                      fillcolor=p["primary"] if i % 2 == 0 else p["info"],
                      opacity=0.06, line_width=0,
                      annotation_text=ph["phase"], annotation_position="top left",
                      annotation_font_size=10)
    series = [
        ("train_loss", "Train loss", p["muted"], "left", "dash"),
        ("val_loss", "Val loss", p["danger"], "left", "solid"),
    ]
    for key, label, color, _side, dash in series:
        fig.add_trace(go.Scatter(
            x=epochs, y=[r.get(key) for r in history], name=label, mode="lines+markers",
            line=dict(color=color, width=2, dash=dash), yaxis="y2",
            hovertemplate=f"<b>{label}</b> epoch %{{x}}: %{{y:.4f}}<extra></extra>",
        ))
    for key, label, color, dash in [
        ("train_accuracy", "Train accuracy", p["primary_2"], "dot"),
        ("val_accuracy", "Val accuracy", p["primary"], "solid"),
        ("val_macro_f1", "Val macro F1", p["accent"], "solid"),
    ]:
        fig.add_trace(go.Scatter(
            x=epochs, y=[r.get(key) for r in history], name=label, mode="lines+markers",
            line=dict(color=color, width=2.5, dash=dash),
            hovertemplate=f"<b>{label}</b> epoch %{{x}}: %{{y:.4f}}<extra></extra>",
        ))
    if best_epoch:
        fig.add_vline(x=best_epoch, line_color=p["ok"], line_width=2, line_dash="dot",
                      annotation_text=f"best (epoch {best_epoch})", annotation_position="bottom right")
    fig.update_layout(
        xaxis=dict(title="Epoch", dtick=1, range=[min(epochs) - 0.5, max(epochs) + 0.5]),
        yaxis=dict(title="Accuracy / F1", range=[0, 1.05], side="left"),
        yaxis2=dict(title="Loss", overlaying="y", side="right", showgrid=False,
                    range=_axis_range([float(r.get("val_loss") or 0) for r in history]
                                      + [float(r.get("train_loss") or 0) for r in history])),
        hovermode="x unified",
    )
    return fig


def metric_bars(entries: list[dict], metric_key: str, metric_field: str,
                title: str, fmt: str = "pct", value_suffix: str = "") -> go.Figure:
    """Compare one metric across models; the selected best model is highlighted."""
    p = _p()
    names, values, colors = [], [], []
    for e in entries:
        value = (e.get(metric_key) or {}).get(metric_field)
        if value is None:
            continue
        names.append(e.get("display_name") or e.get("model_name"))
        values.append(float(value))
        colors.append(p["primary"] if e.get("is_best") else p["info"])
    display = [v * 100 if fmt == "pct" else v for v in values]
    fig = go.Figure(go.Bar(
        x=display, y=names, orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{d:.2f}{value_suffix}" for d in display], textposition="auto",
        hovertemplate="<b>%{y}</b>: %{x:.3f}" + value_suffix + "<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)), xaxis=dict(
            range=[0, max(display) * 1.15 if display else 1],
            tickformat="%" if fmt == "pct" else None,
        ), yaxis=dict(autorange="reversed"), showlegend=False, bargap=0.45,
    )
    return fig


def accuracy_latency_scatter(entries: list[dict], metric_key: str = "val") -> go.Figure:
    """Accuracy vs inference latency bubble chart (bubble area = parameters)."""
    p = _p()
    fig = go.Figure()
    for e in entries:
        metrics = e.get(metric_key) or {}
        if metrics.get("accuracy") is None or e.get("inference_ms_per_image") is None:
            continue
        fig.add_trace(go.Scatter(
            x=[e["inference_ms_per_image"]], y=[metrics["accuracy"] * 100],
            mode="markers+text",
            marker=dict(size=max(18, (e.get("num_parameters") or 1e6) ** 0.28 / 12),
                        color=p["primary"] if e.get("is_best") else p["accent"],
                        opacity=0.75, line=dict(color=p["text"], width=1)),
            text=[f" {e.get('display_name')}<br>{e.get('model_size_mb')} MB"],
            textposition="top center", textfont=dict(size=10),
            name=e.get("display_name"),
            hovertemplate=(f"<b>{e.get('display_name')}</b><br>latency %{{x:.1f}} ms"
                           f"<br>accuracy %{{y:.2f}}%<br>params {e.get('num_parameters'):,}"
                           "<extra></extra>"),
        ))
    fig.update_layout(
        title=dict(text="Quality vs speed (bubble = parameters)", font=dict(size=14)),
        xaxis=dict(title="CPU inference time per image (ms)", ticksuffix=" ms"),
        yaxis=dict(title="Accuracy (%)", range=[0, 105]), showlegend=False, hovermode="closest",
    )
    return fig


def confusion_heatmap(matrix: list[list[int]], class_names: list[str], title: str,
                      normalize: bool = False) -> go.Figure:
    """Interactive confusion matrix with hover readouts per cell."""
    p = _p()
    z = [[float(v) for v in row] for row in matrix]
    if normalize:
        totals = [sum(row) or 1 for row in z]
        z = [[v / totals[i] for v in row] for i, row in enumerate(z)]
    hover = [[f"true {class_names[i]} → predicted {class_names[j]}<br>{matrix[i][j]} images"
              for j in range(len(class_names))] for i in range(len(class_names))]
    fig = go.Figure(go.Heatmap(
        z=z, x=class_names, y=class_names,
        colorscale=[[0.0, p["plot_bg"]], [0.35, "#9fd3b4"], [0.7, "#f3c969"], [1.0, "#c0392b"]],
        text=hover, hovertemplate="%{text}<extra></extra>", zsmooth=False, showscale=True,
        colorbar=dict(title="Share" if normalize else "Count"),
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        xaxis=dict(title="Predicted", tickangle=-90, tickfont=dict(size=7)),
        yaxis=dict(title="True", tickfont=dict(size=7), autorange="reversed"),
    )
    return fig


def per_class_chart(rows: list[dict], field: str = "f1", title: str = "") -> go.Figure:
    """Per-class metric bars coloured by healthy / diseased, weakest first."""
    p = _p()
    ordered = sorted(rows, key=lambda r: float(r.get(field) or 0))
    names = [r["class_name"].replace("___", " · ") for r in ordered]
    values = [float(r.get(field) or 0) for r in ordered]
    colors = [p["ok"] if r.get("is_healthy") else (p["primary"] if float(r.get(field) or 0) >= 0.7
                else (p["accent"] if float(r.get(field) or 0) >= 0.4 else p["danger"])) for r in ordered]
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", marker=dict(color=colors),
        text=[f"{v:.2f} (n={r.get('support')})" for v, r in zip(values, ordered)],
        textposition="auto", hovertemplate="<b>%{y}</b>: %{x:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title or f"Per-class {field}", font=dict(size=14)),
        xaxis=dict(range=[0, 1.05], tickformat="%"), yaxis=dict(tickfont=dict(size=9)),
        showlegend=False, height=max(360, 18 * len(names)), bargap=0.25,
    )
    return fig


def confidence_histogram(buckets: list[int], threshold: float = 0.65) -> go.Figure:
    """Distribution of stored prediction confidences across 10 equal bins."""
    p = _p()
    labels = [f"{i * 10}–{(i + 1) * 10}%" for i in range(len(buckets))]
    colors = [p["warn"] if (i + 1) * 10 <= threshold * 100 else p["primary"] for i in range(len(buckets))]
    fig = go.Figure(go.Bar(x=labels, y=buckets, marker=dict(color=colors),
                           text=buckets, textposition="auto",
                           hovertemplate="%{x}: %{y} predictions<extra></extra>"))
    fig.update_layout(
        title=dict(text=f"Confidence distribution (threshold {threshold:.0%})", font=dict(size=14)),
        xaxis=dict(title="Predicted confidence"), yaxis=dict(title="Predictions"), showlegend=False,
    )
    return fig


def donut(parts: list[dict], title: str, hole: float = 0.58) -> go.Figure:
    """Single-ring share chart for model / crop / outcome breakdowns."""
    p = _p()
    palette = [p["primary"], p["accent"], p["info"], p["danger"], p["ok"], p["muted"], p["warn_border"]]
    labels = [d["name"] for d in parts]
    values = [d["count"] for d in parts]
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=hole, sort=False,
        marker=dict(colors=[palette[i % len(palette)] for i in range(len(labels))],
                    line=dict(color=p["plot_bg"], width=2)),
        textinfo="label+percent", textfont=dict(size=10),
        hovertemplate="<b>%{label}</b>: %{value} (%{percent})<extra></extra>",
    ))
    fig.update_layout(title=dict(text=title, font=dict(size=14)), showlegend=False)
    return fig


def daily_series(series: list[dict], metric: str = "predictions") -> go.Figure:
    """Per-day volume with a secondary low-confidence count."""
    p = _p()
    dates = [d["date"] for d in series]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=dates, y=[d.get(metric) or 0 for d in series], name="Predictions",
                         marker=dict(color=p["primary"], opacity=0.75),
                         hovertemplate="%{x}: %{y} predictions<extra></extra>"))
    fig.add_trace(go.Scatter(x=dates, y=[d.get("avg_confidence") for d in series], name="Avg confidence",
                             yaxis="y2", mode="lines+markers", line=dict(color=p["accent"], width=2),
                             hovertemplate="%{x}: %{y:.3f} avg confidence<extra></extra>"))
    fig.update_layout(
        title=dict(text="Prediction activity by day", font=dict(size=14)),
        xaxis=dict(title="Date"), yaxis=dict(title="Predictions", rangemode="tozero"),
        yaxis2=dict(title="Avg confidence", overlaying="y", side="right", range=[0, 1.05],
                    showgrid=False), legend=dict(orientation="h", y=1.12, x=0), barmode="relative",
    )
    return fig


def gauge(value: float, title: str, invert: bool = False, limits: tuple[float, float] = (0, 1)) -> go.Figure:
    """Bullet-style gauge for a single ratio (low-confidence rate, coverage, ...)."""
    p = _p()
    pct = max(0.0, min(1.0, float(value))) * 100
    good = p["danger"] if invert and pct > 25 else (p["warn"] if invert and pct > 10 else p["ok"])
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=pct,
        number={"suffix": "%", "font": {"size": 30}},
        title={"text": title, "font": {"size": 13}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": good},
            "steps": [
                {"range": [0, 10 * limits[1]], "color": p["ok_soft"]},
                {"range": [10 * limits[1], 25 * limits[1]], "color": p["warn_soft"]},
                {"range": [25 * limits[1], 100], "color": p["danger_soft"]},
            ],
            "threshold": {"line": {"color": good, "width": 3}, "thickness": 0.8, "value": pct},
        },
    ))
    fig.update_layout(height=200, margin=dict(l=25, r=25, t=45, b=10))
    return fig


def profile_split_bar(entry: dict[str, Any]) -> go.Figure:
    """Stacked split-size bar comparing the subset actually used against the full dataset."""
    p = _p()
    full = entry.get("full_split_sizes") or {}
    cats = ["This run"] + (["Full dataset"] if full else [])
    train = [entry.get("train_size", 0)] + ([full.get("train", 0)] if full else [])
    val = [entry.get("val_size", 0)] + ([full.get("validation", 0)] if full else [])
    test = [entry.get("test_size", 0)] + ([full.get("test", 0)] if full else [])
    fig = go.Figure()
    for name, values, color in (("Train", train, p["primary"]), ("Validation", val, p["accent"]),
                                ("Test", test, p["info"])):
        fig.add_trace(go.Bar(x=cats, y=values, name=name, marker_color=color,
                             text=[f"{v:,}" for v in values], textposition="auto",
                             hovertemplate=f"<b>{name}</b>: %{{y:,}} images<extra></extra>"))
    fig.update_layout(
        barmode="stack", title=dict(text="Images used in this evaluation", font=dict(size=14)),
        yaxis=dict(title="Images"), xaxis=dict(title=""), legend=dict(orientation="h", y=1.18, x=0),
    )
    return fig
