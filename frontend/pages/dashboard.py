"""Page 1 - Advanced analytics dashboard: live training, evaluation deep-dives and prediction telemetry."""
from __future__ import annotations

import csv
import io

import streamlit as st

from components import api, charts, ui

QUALITY_METRICS = {
    "Validation accuracy": "accuracy",
    "Validation macro F1": "f1_macro",
    "Validation weighted F1": "f1_weighted",
    "Validation precision (macro)": "precision_macro",
    "Validation recall (macro)": "recall_macro",
    "Validation top-5 accuracy": "top5_accuracy",
}
EFFICIENCY_METRICS = {
    "CPU latency (ms/image)": "inference_ms_per_image",
    "Checkpoint size (MB)": "model_size_mb",
    "Parameters": "num_parameters",
}


# --------------------------------------------------------------------------- data
@st.cache_data(ttl=8, show_spinner=False)
def _get(path: str, params: dict | None = None, stamp: int = 0):
    return api.get(path, params=params)


def _optional(path: str, params: dict | None = None, stamp: int = 0):
    try:
        return _get(path, params, stamp)
    except api.ApiError as exc:
        if exc.status == 404:
            return None
        raise


def _refresh_button() -> None:
    with st.sidebar:
        if st.button("Refresh dashboard data", width="stretch", key="adv_refresh"):
            st.cache_data.clear()
            st.session_state["adv_stamp"] = int(st.session_state.get("adv_stamp", 0)) + 1
            st.rerun()


def _recent_predictions_html(items: list[dict]) -> str:
    rows = []
    for p in items:
        img = api.full_url(p.get("image_url")) or ""
        low = bool(p.get("low_confidence"))
        conf = ui.badge(f"{float(p.get('confidence', 0)) * 100:.1f}%", "warn" if low else "primary")
        label = "Inconclusive (low confidence)" if low else (
            "Healthy" if p.get("is_healthy") else ui.esc(p.get("disease")))
        rows.append(
            '<div class="av-pred">'
            f'<img src="{ui.esc(img)}" alt="leaf thumbnail">'
            '<div class="av-pred-main">'
            f'<div class="av-pred-title">{ui.esc(p.get("plant"))} · {label}</div>'
            f'<div class="av-pred-sub">#{p.get("id")} · {ui.esc(p.get("model_name"))} · '
            f'{ui.esc(ui.fmt_dt(p.get("created_at")))}</div></div>{conf}</div>'
        )
    return "".join(rows)


# --------------------------------------------------------------------------- tabs
def _tab_overview(stats: dict, board: dict | None, models: list[dict], stamp: int) -> None:
    ds = stats["dataset"]
    best = (board or {}).get("best") or {}
    val, test = best.get("val") or {}, best.get("test") or {}

    if board and not board.get("is_full_dataset"):
        ui.banner(
            "Charted metrics come from the <b>quick profile</b> (leaf-grouped subset of PlantVillage trained on CPU). "
            "They verify the pipeline end to end and must not be quoted as full-dataset benchmark results. "
            "Re-run with <span class='av-mono'>python train.py --profile full</span> to replace them with benchmark numbers.",
            tone="warn", title="Quick-profile subset metrics — not a benchmark",
        )

    if board:
        entries = board.get("models") or []
        left, right = st.columns([1.35, 1])
        with left:
            choice = st.selectbox("Compare metric", list(QUALITY_METRICS), key="adv_metric",
                                  help="Validation metrics drive model selection; the test split is used once.")
            field = QUALITY_METRICS[choice]
            ui.plotly_show(charts.metric_bars(entries, "val", field, f"{choice} by model", fmt="pct",
                                              value_suffix="%"), height=300)
        with right:
            ui.plotly_show(charts.accuracy_latency_scatter(entries, "val"), height=300)

        c1, c2 = st.columns([1, 1])
        with c1:
            ui.plotly_show(charts.profile_split_bar(board.get("dataset") or {}), height=250)
        with c2:
            ui.plotly_show(charts.metric_bars(entries, "val", "top5_accuracy",
                                              "Top-5 accuracy (is the answer in the shortlist?)", fmt="pct",
                                              value_suffix="%"), height=250)

        ui.section("Selected model", f"chosen by {board.get('selection_metric', 'val_macro_f1')} · "
                                    f"evaluated {ui.fmt_dt(board.get('evaluated_at'))}")
        cells = "".join(
            f'<div class="av-kpi {"accent" if k.startswith("Test") else "info"}">'
            f'<div class="label">{ui.esc(k)}</div><div class="value small">{ui.esc(v)}</div></div>'
            for k, v in [
                ("Validation accuracy", ui.fmt_pct(val.get("accuracy"))),
                ("Validation macro F1", ui.fmt_pct(val.get("f1_macro"))),
                ("Validation top-5", ui.fmt_pct(val.get("top5_accuracy"))),
                ("Test accuracy (held-out)", ui.fmt_pct(test.get("accuracy"))),
                ("Test macro F1", ui.fmt_pct(test.get("f1_macro"))),
                ("Test top-5", ui.fmt_pct(test.get("top5_accuracy"))),
            ]
        )
        ui.card(f'<div style="font-weight:800;font-size:18px;margin-bottom:10px">'
                f'{ui.esc(board.get("selected_display_name"))}</div>'
                f'<div class="av-grid">{cells}</div>')
    else:
        ui.empty_state("No leaderboard yet", "Train the three architectures, then this tab fills with "
                                             "comparison charts. Use the Model Training page or "
                                             "`python train.py --profile quick`.")

    ui.section("Model lineup")
    cols = st.columns(max(1, len(models)))
    for col, m in zip(cols, models):
        with col:
            tags = (ui.badge("Trained", "ok") if m.get("trained") else ui.badge("Not trained", "neutral"))
            if m.get("is_best"):
                tags += " " + ui.badge("Best", "primary")
            ui.card(
                f'<div style="display:flex;justify-content:space-between;gap:8px;align-items:center">'
                f'<h3 style="margin:0">{ui.esc(m["display_name"])}</h3><div>{tags}</div></div>'
                + ui.kv_rows([
                    ("Parameters", f"{m['num_parameters']:,}" if m.get("num_parameters") else "—"),
                    ("Size", ui.fmt_num(m.get("model_size_mb"), 2) + " MB" if m.get("model_size_mb") else "—"),
                    ("Latency", ui.fmt_ms(m.get("inference_ms_per_image"))),
                    ("Approach", "From scratch" if not m.get("transfer_learning") else "Transfer learning"),
                ])
            )

    plots = stats.get("plots") or {}
    ui.section("Dataset at a glance", f"{ds['total_images']:,} images · {ds['num_classes']} classes · "
                                      f"{ds['num_plants']} crops")
    c1, c2 = st.columns([1.25, 1])
    with c1:
        if plots.get("class_distribution"):
            st.image(api.full_url(plots["class_distribution"]), caption="Class distribution (38 classes)",
                     width="stretch")
    with c2:
        if plots.get("health_summary"):
            st.image(api.full_url(plots["health_summary"]), caption="Healthy vs diseased", width="stretch")
        if plots.get("plant_distribution"):
            st.image(api.full_url(plots["plant_distribution"]), caption="Images per crop", width="stretch")

    recent = stats.get("recent_predictions") or []
    ui.section("Latest diagnoses", f"{stats.get('predictions_count', 0)} stored")
    ui.card(_recent_predictions_html(recent)) if recent else ui.empty_state(
        "No predictions recorded", "Upload a leaf on the Disease Detection page; every diagnosis appears here.")


def _tab_training(status: dict, models: list[dict], stamp: int) -> None:
    running = bool(status.get("running"))
    names = [m["model_name"] for m in models]
    default = status.get("current_model") if status.get("current_model") in names else (
        (status.get("models_done") or [None])[-1] if status.get("models_done") else
        (names[0] if names else None))

    phase = ui.badge("Training live", "ok") if running else ui.badge("Idle", "neutral")
    ui.card(
        f'<div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;justify-content:space-between">'
        f'<div><b>{ui.esc(status.get("display_name") or status.get("run_id") or "no job")}</b> '
        f'<span class="av-muted av-small">{ui.esc(status.get("profile_label") or "")}</span></div>{phase}</div>'
        + ui.kv_rows([
            ("Phase", status.get("phase") or "—"),
            ("Epoch", f"{status.get('epoch') or '—'} / {status.get('total_epochs') or '—'}"),
            ("Models done", ", ".join(status.get("models_done") or []) or "none yet"),
            ("Requested", ", ".join(status.get("models_requested") or []) or "—"),
            ("Last message", (status.get("message") or "")[:180]),
        ])
    )
    if running and status.get("total_epochs"):
        done = len(status.get("models_done") or [])
        requested = max(1, len(status.get("models_requested") or [1]))
        epoch = int(status.get("epoch") or 0)
        total = int(status.get("total_epochs") or 1)
        st.progress(min(0.999, (done + epoch / total) / requested),
                    f"{done}/{requested} models finished · epoch {epoch}/{total} of "
                    f"{status.get('display_name') or status.get('current_model')}")

    if not names:
        ui.empty_state("No architectures", "The API did not report any models.")
        return
    choice = st.selectbox("Architecture", names, index=names.index(default) if default in names else 0,
                          key="adv_train_model", format_func=lambda n: next(
                              (m["display_name"] for m in models if m["model_name"] == n), n))
    detail = _optional(f"/api/analytics/training/{choice}", stamp=stamp)
    if not detail or not detail.get("history"):
        ui.empty_state("No history for this model yet",
                       "Start a training run; epoch-by-epoch curves appear here as it progresses.")
    else:
        hist = detail["history"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Epochs run", f"{detail['epochs_completed']} / {detail['epochs_planned']}")
        c2.metric("Best val macro F1", ui.fmt_num(detail.get("best_val_macro_f1"), 4))
        c3.metric("Best val accuracy", ui.fmt_num(detail.get("best_val_accuracy"), 4))
        c4.metric("Best checkpoint", f"{detail['checkpoint']['size_mb']} MB"
                  if detail.get("checkpoint", {}).get("exists") else "missing")
        ui.plotly_show(charts.training_curves(hist, detail.get("phases"), detail.get("best_epoch")), height=380)
        ui.section("Per-epoch log", f"device {detail.get('device')} · profile {detail.get('profile')}")
        st.dataframe(
            [{k: r.get(k) for k in ("epoch", "phase", "lr", "train_loss", "train_accuracy", "train_macro_f1",
                                    "val_loss", "val_accuracy", "val_macro_f1", "epoch_time_sec")} for r in hist],
            width="stretch", hide_index=True,
        )
        if detail.get("train_config"):
            with st.expander("Training configuration"):
                st.json(detail["train_config"])
    with st.expander(f"Backend job log ({len(status.get('logs') or [])} lines)"):
        st.code("\n".join(status.get("logs") or []) or "(no log lines yet)", language="log")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.button("Open Model Training controls", width="stretch", key="adv_go_train",
                  on_click=lambda: st.session_state.update(av_page="Model Training"))
    with c2:
        ui.md('<p class="av-muted av-small">Training is launched from the Model Training page (admin token '
              'required) or from a shell with <span class="av-mono">python train.py --profile quick</span>. '
              'Interrupted runs continue with <span class="av-mono">--resume</span>.</p>')


def _tab_evaluation(board: dict | None, models: list[dict], stamp: int) -> None:
    if not board:
        ui.empty_state("Evaluation pending", "Once models are trained, evaluation writes the reports that "
                                             "power this tab.")
        return
    trained = [m["model_name"] for m in models if m.get("trained")]
    splits = board.get("available_splits") or ["validation"]
    default_model = board.get("selected_model") if board.get("selected_model") in trained else (
        trained[0] if trained else None)
    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        model = st.selectbox("Model", trained or [board.get("selected_model")], index=0, key="adv_eval_model",
                             format_func=lambda n: next((m["display_name"] for m in models
                                                          if m["model_name"] == n), n))
    with c2:
        split = st.selectbox("Split", splits, index=0 if "validation" in splits else len(splits) - 1,
                             key="adv_eval_split")
    with c3:
        normalize = st.toggle("Row-normalised", value=True, key="adv_eval_norm",
                              help="Per-class recall view; unnormalised shows absolute image counts.")
    report = _optional("/api/analytics/evaluation", {"model": model, "split": split}, stamp=stamp)
    if not report:
        ui.empty_state("No report for this combination",
                       f"Only the validation-selected best model is evaluated on test, so "
                       f"{model} · {split} has not been computed.")
        return
    metrics = report.get("metrics") or {}
    ui.section(f"{report.get('display_name')} on {report.get('split')}",
               f"{report.get('num_samples')} images · {ui.fmt_dt(report.get('evaluated_at'))}")
    vals = [
        ("Accuracy", metrics.get("accuracy")), ("Macro F1", metrics.get("f1_macro")),
        ("Weighted F1", metrics.get("f1_weighted")), ("Precision (macro)", metrics.get("precision_macro")),
        ("Recall (macro)", metrics.get("recall_macro")), ("Top-3", metrics.get("top3_accuracy")),
        ("Top-5", metrics.get("top5_accuracy")),
    ]
    ui.kpi_grid([ui.kpi(label, ui.fmt_pct(value), tone="accent" if label in ("Macro F1", "Accuracy") else "info",
                         small=True) for label, value in vals])

    matrix = report.get("confusion_matrix") or []
    names = report.get("class_names") or []
    if matrix:
        ui.plotly_show(charts.confusion_heatmap(report.get("confusion_matrix_normalized") if normalize else matrix,
                                                names,
                                                f"Confusion matrix · {report.get('display_name')} · {report.get('split')}",
                                                normalize=normalize), height=620)

    per_class = report.get("per_class") or []
    left, right = st.columns([1.15, 1])
    with left:
        ui.plotly_show(charts.per_class_chart(per_class, "f1", "Per-class F1 (weakest first)"), height=620)
    with right:
        weakest = sorted(per_class, key=lambda r: float(r.get("f1") or 0))[:8]
        ui.section("Needs attention", "lowest F1 classes on this split")
        st.dataframe([{ "class": w["class_name"], "support": w.get("support"), "precision": w.get("precision"),
                       "recall": w.get("recall"), "f1": w.get("f1")} for w in weakest],
                     width="stretch", hide_index=True)
        pairs = []
        for i, row in enumerate(matrix):
            for j, count in enumerate(row):
                if i != j and count:
                    pairs.append((count, names[i], names[j]))
        pairs.sort(reverse=True)
        ui.section("Most frequent confusions")
        if pairs:
            st.dataframe([{"true class": p[1], "predicted as": p[2], "images": p[0]} for p in pairs[:8]],
                         width="stretch", hide_index=True)
        else:
            ui.md('<p class="av-muted av-small">No misclassifications on this split.</p>')
        inf = report.get("inference") or {}
        report_href = api.full_url(f"/reports/classification_report_{model}_{split}.csv")
        ui.card(ui.kv_rows([
            ("Single-image latency", ui.fmt_ms(inf.get("ms_per_image_single"))),
            ("Batched latency", f"{ui.fmt_num(inf.get('ms_per_image_batched'), 2)} ms/img (batch "
                               f"{inf.get('batch_size')})"),
            ("Device", inf.get("device") or "—"),
            ("Checkpoint", f"{ui.fmt_num(report.get('model_size_mb'), 2)} MB"),
            ("Downloadable report", f"<a href='{ui.esc(report_href)}' target='_blank'>per-class CSV</a>"),
        ]))


def _tab_analytics(overview: dict, threshold: float, stamp: int) -> None:
    data = overview.get("predictions") or {}
    total = int(data.get("total_predictions") or 0)
    if not total:
        ui.empty_state("No prediction telemetry yet",
                       "This tab charts real usage: confidence distribution, low-confidence rate, model and crop "
                       "mix, and latency percentiles. Run a few diagnoses on the Disease Detection page first.")
        return
    lat = data.get("latency_ms") or {}
    ui.kpi_grid([
        ui.kpi("Predictions", f"{total:,}", f"since {ui.fmt_dt(data.get('first_prediction_at'))[:10]}"),
        ui.kpi("Inconclusive", data.get("low_confidence_count"),
               f"{ui.fmt_pct(data.get('low_confidence_rate'))} of runs", tone="danger" if total else "muted"),
        ui.kpi("Avg confidence", ui.fmt_pct(data.get("avg_confidence")),
               f"median {ui.fmt_pct(data.get('median_confidence'))}", tone="accent"),
        ui.kpi("Latency p50 / p90", f"{lat.get('p50')} / {lat.get('p90')} ms",
               f"p99 {lat.get('p99')} ms · max {lat.get('max')} ms", tone="info"),
    ])
    left, right = st.columns([1.3, 1])
    with left:
        ui.plotly_show(charts.confidence_histogram(data.get("confidence_histogram") or [], threshold), height=320)
    with right:
        ui.plotly_show(charts.gauge(float(data.get("low_confidence_rate") or 0), "Inconclusive rate", invert=True),
                       height=240)
    c1, c2, c3 = st.columns(3)
    with c1:
        ui.plotly_show(charts.donut(data.get("by_model") or [], "Predictions by model"), height=300)
    with c2:
        ui.plotly_show(charts.donut(data.get("by_plant") or [], "Predictions by crop"), height=300)
    with c3:
        ui.plotly_show(charts.donut(
            [{"name": "Healthy", "count": data.get("healthy_count", 0)},
             {"name": "Diseased", "count": data.get("diseased_count", 0)},
             {"name": "Inconclusive", "count": data.get("inconclusive_count", 0)}],
            "Diagnosis outcome"), height=300)
    if data.get("daily"):
        ui.plotly_show(charts.daily_series(data["daily"]), height=300)
    top = data.get("by_class") or []
    if top:
        ui.section("Most frequently diagnosed classes")
        st.dataframe(top, width="stretch", hide_index=True)
    rows = _optional("/api/history", {"limit": 200}, stamp=stamp) or {}
    items = rows.get("items") or []
    if items:
        buf = io.StringIO(newline="")
        writer = csv.writer(buf)
        writer.writerow(["id", "created_at", "model", "predicted_class", "plant", "disease", "is_healthy",
                         "confidence", "low_confidence", "inference_ms", "original_filename"])
        for p in items:
            writer.writerow([p.get("id"), p.get("created_at"), p.get("model_name"), p.get("predicted_class"),
                             p.get("plant"), p.get("disease"), int(bool(p.get("is_healthy"))),
                             p.get("confidence"), int(bool(p.get("low_confidence"))), p.get("inference_ms"),
                             p.get("original_filename")])
        st.download_button("Export prediction history (CSV)", buf.getvalue().encode("utf-8"),
                           file_name="agrovision_predictions.csv", mime="text/csv", width="stretch",
                           key="adv_export_hist")


def _tab_system(overview: dict, models_payload: dict, health: dict, stats: dict, stamp: int) -> None:
    sysinfo = overview.get("system") or {}
    ui.section("Runtime", "measured on the machine serving this dashboard")
    ui.kpi_grid([
        ui.kpi("Inference device", str(sysinfo.get("device", "—")).upper(),
               f"torch {sysinfo.get('torch_version')}", tone="info"),
        ui.kpi("GPU", "CUDA available" if sysinfo.get("cuda_available") else "CPU only",
               sysinfo.get("gpu_name") or "no CUDA device detected", tone="muted"),
        ui.kpi("CPU threads", sysinfo.get("cpu_threads"), "torch intra-op threads"),
        ui.kpi("RAM free", f"{sysinfo.get('ram_available_gb')} GB",
               f"of {sysinfo.get('ram_total_gb')} GB total", tone="warn" if (sysinfo.get("ram_available_gb") or 99) < 1.5
               else "ok"),
        ui.kpi("Confidence threshold", f"{float(health.get('confidence_threshold', 0.65)):.0%}",
               "below this, advice is withheld", tone="accent"),
        ui.kpi("Database", "connected", stats.get("database_path", "SQLite"), tone="ok"),
    ])
    ui.section("Endpoints")
    st.dataframe([
        {"method": "GET", "path": "/api/health", "purpose": "service, device and trained-model status"},
        {"method": "GET", "path": "/api/models", "purpose": "architectures, configs, thresholds"},
        {"method": "GET", "path": "/api/statistics", "purpose": "dataset counts and EDA plot links"},
        {"method": "GET", "path": "/api/leaderboard", "purpose": "full evaluation leaderboard JSON"},
        {"method": "GET", "path": "/api/analytics/overview", "purpose": "prediction telemetry + best model"},
        {"method": "GET", "path": "/api/analytics/training/{model}", "purpose": "per-epoch training history"},
        {"method": "GET", "path": "/api/analytics/evaluation", "purpose": "confusion matrix and per-class metrics"},
        {"method": "POST", "path": "/api/predict", "purpose": "diagnosis + Grad-CAM + advice"},
        {"method": "GET", "path": "/api/history", "purpose": "paginated prediction history"},
        {"method": "DELETE", "path": "/api/history/{id}", "purpose": "remove a record and its files"},
        {"method": "POST", "path": "/api/train", "purpose": "launch training (admin token required)"},
    ], width="stretch", hide_index=True)
    ui.section("Stored artefacts")
    ui.card(ui.kv_rows([
        ("Leaderboard", "artifacts/reports/leaderboard.json"),
        ("Eval reports", "artifacts/reports/eval_*.json"),
        ("Per-class CSVs", "artifacts/reports/classification_report_*.csv"),
        ("Plots", "artifacts/plots/ (served at /plots)"),
        ("Checkpoints", "artifacts/checkpoints/ (git-ignored, ~200 MB)"),
        ("Dataset cache", "data/raw/ (git-ignored, re-downloaded automatically)"),
        ("Prediction database", "data/agrovision.db (git-ignored)"),
    ]))
    ui.md(f'<p class="av-muted av-small">API docs: <a href="{ui.esc(api.base_url())}/docs" target="_blank">'
          f'{ui.esc(api.base_url())}/docs</a> · admin token comes from <span class="av-mono">.env</span> '
          f'(AGROVISION_ADMIN_TOKEN) and is never sent to the browser except on explicit training requests.</p>')


# --------------------------------------------------------------------------- entry
def render() -> None:
    ui.hero(
        "Plant disease intelligence command centre",
        "Live training monitor, evaluation deep-dives, Grad-CAM evidence and prediction telemetry for the "
        "PlantVillage classifier — all served by the FastAPI backend.",
        kicker="AgroVision AI · Advanced dashboard",
        chips=["38 classes", "3 architectures", "Grad-CAM", "FastAPI + Streamlit"],
    )
    _refresh_button()
    stamp = int(st.session_state.get("adv_stamp", 0))
    try:
        health = _get("/api/health", stamp=stamp)
        stats = _get("/api/statistics", stamp=stamp)
        models_payload = _get("/api/models", stamp=stamp)
        overview = _get("/api/analytics/overview", {"days": 30}, stamp=stamp)
        board = _optional("/api/leaderboard", stamp=stamp)
        status = _get("/api/training/status", stamp=stamp)
    except api.ApiError as exc:
        st.error(str(exc))
        return

    models = models_payload.get("models", [])
    trained = [m for m in models if m.get("trained")]
    ds = stats["dataset"]
    best = (board or {}).get("best") or {}
    pred = overview.get("predictions") or {}
    lat = pred.get("latency_ms") or {}
    ui.kpi_grid([
        ui.kpi("Dataset images", f"{ds['total_images']:,}", f"{ds['num_classes']} classes · {ds['num_plants']} crops"),
        ui.kpi("Trained models", f"{len(trained)} / {len(models)}", "checkpoints on disk", tone="info"),
        ui.kpi("Best model", best.get("display_name", "not selected"), "chosen by validation macro F1",
               tone="accent", small=True),
        ui.kpi("Held-out test F1", ui.fmt_pct((best.get("test") or {}).get("f1_macro")) if best else "—",
               f"test accuracy {ui.fmt_pct((best.get('test') or {}).get('accuracy'))}"
               if best and (best.get("test") or {}).get("accuracy") else "run evaluation to fill", tone="accent"),
        ui.kpi("Predictions", f"{pred.get('total_predictions', 0):,}",
               f"{ui.fmt_pct(pred.get('low_confidence_rate'))} inconclusive", tone="muted"),
        ui.kpi("Median latency", f"{lat.get('p50')} ms" if lat.get("p50") else "—",
               f"p90 {lat.get('p90')} ms" if lat.get("p90") else "no usage yet"),
        ui.kpi("Device", str(health.get("device", "—")).upper(), f"torch {health.get('torch_version')}",
               tone="muted"),
    ])

    tabs = st.tabs(["Overview", "Training monitor", "Evaluation deep-dive", "Prediction analytics", "System"])
    with tabs[0]:
        _tab_overview(stats, board, models, stamp)
    with tabs[1]:
        _tab_training(status, models, stamp)
    with tabs[2]:
        _tab_evaluation(board, models, stamp)
    with tabs[3]:
        _tab_analytics(overview, float(health.get("confidence_threshold", 0.65)), stamp)
    with tabs[4]:
        _tab_system(overview, models_payload, health, stats, stamp)
