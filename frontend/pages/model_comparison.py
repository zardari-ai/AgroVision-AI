"""Page 4 - Model comparison: leaderboard, validation/test metrics, confusion matrices, per-class reports."""
from __future__ import annotations

import plotly.graph_objects as go
import requests
import streamlit as st

from components import api, ui


def _fetch_report(model_name: str, split: str) -> dict | None:
    try:
        resp = requests.get(api.full_url(f"/reports/eval_{model_name}_{split}.json"), timeout=15)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        pass
    return None


def _model_metric_figure(models: list[dict]) -> go.Figure:
    names = [m["display_name"] for m in models]
    val_acc = [(m.get("val") or {}).get("accuracy") or 0 for m in models]
    val_f1 = [(m.get("val") or {}).get("f1_macro") or 0 for m in models]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Val accuracy", x=names, y=val_acc, marker_color="#2563eb",
                         text=[f"{v * 100:.1f}%" for v in val_acc], textposition="outside", cliponaxis=False))
    fig.add_trace(go.Bar(name="Val macro F1", x=names, y=val_f1, marker_color="#17824d",
                         text=[f"{v * 100:.1f}%" for v in val_f1], textposition="outside", cliponaxis=False))
    tested = [m for m in models if m.get("test")]
    for m in tested:
        fig.add_trace(go.Bar(name=f"Test accuracy ({m['display_name']} · selected)", x=[m["display_name"]],
                             y=[(m.get("test") or {}).get("accuracy") or 0], marker_color="#d97706",
                             text=[f"{(m.get('test') or {}).get('accuracy', 0) * 100:.1f}%"], textposition="outside",
                             cliponaxis=False))
    fig.update_yaxes(range=[0, 1.12], tickformat=".0%", title="Score")
    fig.update_layout(barmode="group")
    return fig


def _metrics_table(entries: list[dict], best_name: str | None) -> str:
    head = ["Rank", "Model", "Profile", "Val accuracy", "Val macro F1", "Val weighted F1",
            "Test accuracy", "Test macro F1", "Params", "Size", "Inference"]
    rows = []
    for i, e in enumerate(entries, start=1):
        val = e.get("val") or {}
        test = e.get("test") or {}
        best = f' {ui.badge("BEST", "primary")}' if e["model_name"] == best_name else ""
        cells = [
            str(i),
            f'<b>{ui.esc(e["display_name"])}</b>{best}',
            ui.profile_badge(e.get("profile")),
            ui.fmt_pct(val.get("accuracy")),
            ui.fmt_pct(val.get("f1_macro")),
            ui.fmt_pct(val.get("f1_weighted")),
            ui.fmt_pct(test.get("accuracy")) if test else '<span class="av-muted">not evaluated</span>',
            ui.fmt_pct(test.get("f1_macro")) if test else '<span class="av-muted">not evaluated</span>',
            f'{e.get("num_parameters"):,}' if e.get("num_parameters") else "—",
            f'{e.get("model_size_mb"):.1f} MB' if e.get("model_size_mb") else "—",
            f'{float(e.get("inference_ms_per_image") or 0):.1f} ms',
        ]
        rows.append("<tr>" + "".join(
            f'<td style="padding:8px 9px;border-bottom:1px solid var(--av-border);white-space:nowrap">{c}</td>' for c in cells
        ) + "</tr>")
    return (
        '<div class="av-card" style="overflow-x:auto"><table style="width:100%;border-collapse:collapse;font-size:13px">'
        "<thead><tr>" + "".join(
            f'<th style="text-align:left;padding:8px 9px;border-bottom:2px solid var(--av-border);color:var(--av-muted);font-size:11.5px;text-transform:uppercase;letter-spacing:.5px">{h}</th>'
            for h in head
        ) + f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        '<p class="av-muted av-small" style="margin:10px 0 0 0">Selection rule: highest <b>validation macro F1</b> '
        "(validation accuracy breaks ties). The held-out test split is evaluated once, only for the selected model.</p></div>"
    )


def _per_class_table(per_class: list[dict], worst_first: bool = True, limit: int | None = None) -> str:
    items = sorted(per_class, key=lambda c: (c.get("f1", 0.0) if c.get("f1") is not None else 0.0), reverse=not worst_first)
    if limit:
        items = items[:limit]
    rows = "".join(
        f'<tr><td style="padding:6px 9px;border-bottom:1px solid var(--av-border)">{ui.esc(c.get("plant"))}</td>'
        f'<td style="padding:6px 9px;border-bottom:1px solid var(--av-border)">{ui.esc(c.get("disease"))}</td>'
        f'<td style="padding:6px 9px;border-bottom:1px solid var(--av-border);text-align:right">{c.get("support")}</td>'
        f'<td style="padding:6px 9px;border-bottom:1px solid var(--av-border);text-align:right">{ui.fmt_pct(c.get("precision"))}</td>'
        f'<td style="padding:6px 9px;border-bottom:1px solid var(--av-border);text-align:right">{ui.fmt_pct(c.get("recall"))}</td>'
        f'<td style="padding:6px 9px;border-bottom:1px solid var(--av-border);text-align:right">{ui.fmt_pct(c.get("f1"))}</td></tr>'
        for c in items
    )
    return (
        '<div class="av-card" style="overflow-x:auto;margin-top:8px"><table style="width:100%;border-collapse:collapse;font-size:13px">'
        '<thead><tr>' + "".join(
            f'<th style="text-align:left;padding:6px 9px;border-bottom:2px solid var(--av-border);color:var(--av-muted);font-size:11.5px;text-transform:uppercase">{h}</th>'
            for h in ("Plant", "Disease", "Support", "Precision", "Recall", "F1")
        ) + f"</tr></thead><tbody>{rows}</tbody></table></div>"
    )


def _report_block(model_name: str, display: str, split: str, is_best: bool) -> None:
    report = _fetch_report(model_name, split)
    if not report:
        ui.banner(f"No {split} evaluation report found for {ui.esc(display)}. Run evaluation via training first.", tone="info")
        return
    cards = [
        ui.kpi("Accuracy", ui.fmt_pct(report.get("accuracy")), f"{report.get('num_samples')} images", tone="default"),
        ui.kpi("Macro F1", ui.fmt_pct(report.get("f1_macro")), "primary selection metric", tone="accent"),
        ui.kpi("Weighted F1", ui.fmt_pct(report.get("f1_weighted")), "support-weighted", tone="info"),
        ui.kpi("Precision (macro)", ui.fmt_pct(report.get("precision_macro")), f"recall {ui.fmt_pct(report.get('recall_macro'))}", tone="muted"),
        ui.kpi("Top-5 accuracy", ui.fmt_pct(report.get("top5_accuracy")), f"top-3 {ui.fmt_pct(report.get('top3_accuracy'))}", tone="muted"),
        ui.kpi("Inference", ui.fmt_ms((report.get("inference") or {}).get("ms_per_image_single")),
               f"batched {ui.fmt_ms((report.get('inference') or {}).get('ms_per_image_batched'))}", tone="muted"),
    ]
    ui.kpi_grid(cards)

    plots = report.get("plots") or {}
    plots_dir_url = "/plots/"
    c1, c2 = st.columns([1.15, 1])
    with c1:
        cm_name = f"confusion_matrix_{model_name}_{split}.png"
        st.image(api.full_url(plots_dir_url + cm_name), caption=f"{display} · {split} confusion matrix", width="stretch")
    with c2:
        f1_name = f"per_class_f1_{model_name}_{split}.png"
        st.image(api.full_url(plots_dir_url + f1_name), caption=f"{display} · per-class F1 ({split})", width="stretch")

    per_class = report.get("per_class") or []
    if per_class:
        with st.expander(f"Per-class performance ({split}, all 38 classes)"):
            ui.md(_per_class_table(per_class, worst_first=False))
        weakest = sorted(per_class, key=lambda c: c.get("f1", 0.0) if c.get("f1") is not None else 0.0)[:8]
        ui.md('<div class="av-section"><h3>Hardest classes on this split</h3><span>lowest F1 first</span></div>')
        ui.md(_per_class_table(weakest, worst_first=True))

    cm = report.get("confusion_matrix") or []
    if cm:
        # top off-diagonal confusions
        pairs = []
        names = report.get("class_names") or []
        for i, row in enumerate(cm):
            for j, count in enumerate(row):
                if i != j and count:
                    pairs.append((int(count), names[i], names[j]))
        pairs.sort(reverse=True)
        if pairs:
            rows = "".join(
                f'<div class="av-kv"><span class="k">{ui.esc(t)} → predicted as {ui.esc(p)}</span>'
                f'<span class="v">{n} images</span></div>' for n, t, p in pairs[:10]
            )
            ui.md('<div class="av-section"><h3>Most frequent misclassifications</h3><span>true → predicted</span></div>')
            ui.card(rows)


def render() -> None:
    ui.hero(
        "Model comparison & leaderboard",
        "Compare the Custom CNN, MobileNetV3-Large and EfficientNet-B0 on accuracy, macro/weighted F1, precision, "
        "recall, top-5 accuracy, parameter count, model size and inference time — plus confusion matrices and per-class "
        "reports. Only actual experimental results are shown.",
        kicker="AgroVision AI · Model Comparison",
        chips=["Validation-based selection", "Held-out test once", "Confusion matrices", "Per-class reports"],
    )

    try:
        models_payload = api.get("/api/models")
        th = api.get("/api/training/history")
    except api.ApiError as exc:
        st.error(str(exc))
        return
    leaderboard = th.get("leaderboard")
    models = models_payload.get("models", [])

    if not leaderboard:
        ui.empty_state("No evaluation results yet",
                       "Train the models first. When training finishes, all architectures are evaluated on the validation "
                       "split, the best one (by validation macro F1) is evaluated once on the held-out test split, and "
                       "the leaderboard appears here.")
        return

    is_full = bool(leaderboard.get("is_full_dataset"))
    if not is_full:
        ui.banner(
            "This leaderboard comes from the <b>quick profile</b> (per-class subset of leaf groups) used to verify the "
            "pipeline on CPU hardware. It is <b>not a full-dataset benchmark</b>; use the full profile for benchmark claims.",
            tone="warn", title="Quick-profile subset results",
        )
    ds = leaderboard.get("dataset") or {}
    cards = [
        ui.kpi("Best model", leaderboard.get("selected_display_name"), "selected on validation macro F1", tone="accent", small=True),
        ui.kpi("Best val macro F1", ui.fmt_pct(((leaderboard.get("best") or {}).get("val") or {}).get("f1_macro")), "validation split", tone="default"),
        ui.kpi("Best test accuracy", ui.fmt_pct(((leaderboard.get("best") or {}).get("test") or {}).get("accuracy")), "held-out official test split", tone="info"),
        ui.kpi("Best test macro F1", ui.fmt_pct(((leaderboard.get("best") or {}).get("test") or {}).get("f1_macro")), "evaluated once", tone="info"),
        ui.kpi("Split sizes", f"{ds.get('train_size'):,} / {ds.get('val_size'):,} / {ds.get('test_size'):,}", "train / val / test images", tone="muted", small=True),
        ui.kpi("Evaluated at", ui.fmt_dt(leaderboard.get("evaluated_at")), "UTC", tone="muted", small=True),
    ]
    ui.kpi_grid(cards)

    entries = sorted(leaderboard.get("models") or [],
                     key=lambda e: ((e.get("val") or {}).get("f1_macro") or 0.0, (e.get("val") or {}).get("accuracy") or 0.0),
                     reverse=True)
    ui.section("Leaderboard", "Ranked by validation macro F1")
    ui.md(_metrics_table(entries, leaderboard.get("selected_model")))

    ui.section("Visual comparison", "Validation metrics for all models; test metrics only for the selected model")
    c1, c2 = st.columns([1.1, 1])
    with c1:
        fig = _model_metric_figure(entries)
        ui.plotly_show(fig, height=340)
    with c2:
        st.image(api.full_url("/plots/model_comparison.png"), caption="Saved comparison chart (validation)", width="stretch")

    ui.section("Per-model details", "Confusion matrices, per-class F1 and training curves")
    best_name = leaderboard.get("selected_model")
    tabs = st.tabs([f"{m['display_name']}{' (best)' if m['model_name'] == best_name else ''}" for m in models])
    for tab, m in zip(tabs, models):
        with tab:
            if not m.get("trained"):
                ui.empty_state(f"{m['display_name']} is not trained yet", "Run training from the Model Training page.")
                continue
            val = m.get("val") or {}
            test = m.get("test") or {}
            summary = (
                f'<div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:8px">'
                f'<b>{ui.esc(m["display_name"])}</b>{ui.profile_badge(m.get("profile"))}'
                + (ui.badge("Best model", "primary") + " " if m.get("is_best") else "")
                + ui.badge("Trained", "ok") + "</div>"
                + ui.kv_rows([
                    ("Paradigm", "Transfer learning (ImageNet)" if m.get("transfer_learning") else "Custom CNN from scratch"),
                    ("Parameters", f"{m.get('num_parameters'):,}" if m.get("num_parameters") else "—"),
                    ("Model size", f"{m.get('model_size_mb'):.1f} MB" if m.get("model_size_mb") else "—"),
                    ("Inference (single image)", f"{float(m.get('inference_ms_per_image') or 0):.1f} ms"),
                    ("Validation", f"acc {ui.fmt_pct(val.get('accuracy'))} · macro F1 {ui.fmt_pct(val.get('f1_macro'))} · weighted F1 {ui.fmt_pct(val.get('f1_weighted'))}"),
                    ("Test (selected model only)", (f"acc {ui.fmt_pct(test.get('accuracy'))} · macro F1 {ui.fmt_pct(test.get('f1_macro'))}"
                                                    if test else "Not evaluated — only the best model is tested")),
                ])
            )
            ui.card(summary)
            sub = st.tabs(["Validation report", "Test report (held-out)", "Training curves", "Architecture"])
            with sub[0]:
                _report_block(m["model_name"], m["display_name"], "validation", m.get("is_best"))
            with sub[1]:
                if m.get("is_best"):
                    _report_block(m["model_name"], m["display_name"], "test", True)
                else:
                    ui.banner("The held-out test split is evaluated once, only for the model selected by validation macro F1. "
                              "This model was not selected, so no test metrics are reported for it.", tone="info")
            with sub[2]:
                curves = m.get("plots", {}).get("training_curves")
                if curves:
                    st.image(api.full_url(curves), caption=f"{m['display_name']} training curves", width="stretch")
                hist = ((th.get("histories") or {}).get(m["model_name"]) or {}).get("history") or []
                if hist:
                    rows = "".join(
                        f'<div class="av-kv"><span class="k">Epoch {r.get("epoch")} ({ui.esc(r.get("phase"))}) · '
                        f'lr {float(r.get("lr", 0)):.2e}</span><span class="v">train {ui.fmt_num(r.get("train_loss"), 4)} · '
                        f'val {ui.fmt_num(r.get("val_loss"), 4)} · val macro F1 {ui.fmt_pct(r.get("val_macro_f1"))}</span></div>'
                        for r in hist
                    )
                    ui.card(rows)
            with sub[3]:
                ui.card(
                    f"<h4>{ui.esc(m['display_name'])}</h4><p>{ui.esc(m.get('summary', ''))}</p>"
                    + ui.bullet_list(m.get("architecture"))
                )
