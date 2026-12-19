"""Page 3 - Model training: architectures, configuration, launch & live progress monitor."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from components import api, ui


def _curves_figure(records: list[dict], height: int = 300) -> go.Figure | None:
    if not records:
        return None
    epochs = [r.get("epoch") for r in records]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=[r.get("train_loss") for r in records], name="Train loss",
                             mode="lines+markers", line=dict(color="#2563eb", width=2.5)))
    fig.add_trace(go.Scatter(x=epochs, y=[r.get("val_loss") for r in records], name="Val loss",
                             mode="lines+markers", line=dict(color="#dc2626", width=2.5)))
    fig.add_trace(go.Scatter(x=epochs, y=[r.get("train_accuracy") for r in records], name="Train accuracy",
                             mode="lines+markers", line=dict(color="#16a34a", width=2.5, dash="dot"), yaxis="y2"))
    fig.add_trace(go.Scatter(x=epochs, y=[r.get("val_accuracy") for r in records], name="Val accuracy",
                             mode="lines+markers", line=dict(color="#d97706", width=2.5, dash="dot"), yaxis="y2"))
    fig.add_trace(go.Scatter(x=epochs, y=[r.get("val_macro_f1") for r in records], name="Val macro F1",
                             mode="lines+markers", line=dict(color="#7c3aed", width=2), yaxis="y2"))
    fig.update_layout(
        height=height, hovermode="x unified",
        yaxis=dict(title="Loss"),
        yaxis2=dict(title="Score", overlaying="y", side="right", range=[0, 1.02], showgrid=False),
    )
    return fig


def _render_status(status: dict) -> None:
    state = status.get("state") or "idle"
    running = bool(status.get("running"))
    tone = {"running": "info", "completed": "ok", "failed": "bad"}.get(state, "neutral")
    state_badge = ui.badge(state.upper(), tone if tone != "neutral" else "neutral")
    if running:
        state_badge += " " + ui.badge("job active", "primary")

    header = (
        '<div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;align-items:center">'
        f"<div><b>Run</b> <span class='av-mono'>{ui.esc(status.get('run_id') or '—')}</span> &nbsp; "
        f"<b>Profile</b> {ui.esc(status.get('profile') or '—')}</div><div>{state_badge}</div></div>"
    )
    msg_html = f'<p style="margin:12px 0 10px 0">{ui.esc(status["message"])}</p>' if status.get("message") else ""

    # progress bar
    epoch = status.get("epoch")
    total = status.get("total_epochs")
    models_req = status.get("models_requested") or []
    models_done = status.get("models_done") or []
    if total and epoch:
        pct = max(0.0, min(1.0, float(epoch) / float(total)))
    elif state == "completed":
        pct = 1.0
    else:
        pct = 0.0
    model_pos = len(models_done) + (1 if status.get("current_model") and status.get("current_model") not in models_done else 0)
    steps = f"{model_pos}/{len(models_req)} models" if models_req else ""
    epoch_txt = f"epoch {epoch}/{total}" if epoch and total else "waiting for first epoch"
    ui.md(
        f'<div class="av-card">{header}{msg_html}'
        f'<div style="display:flex;justify-content:space-between;gap:10px;font-size:13px;margin:6px 0 4px 0">'
        f'<span><b>{ui.esc(status.get("display_name") or status.get("current_model") or "—")}</b> · '
        f'phase: {ui.esc(status.get("phase") or "—")} · {ui.esc(epoch_txt)}</span>'
        f'<span class="av-muted">{ui.esc(steps)}</span></div>'
        f'<div class="av-bar"><div style="width:{pct * 100:.1f}%"></div></div></div>'
    )

    rec = status.get("epoch_record") or {}
    if rec:
        cards = [
            ui.kpi("Epoch", f"{rec.get('epoch')} / {total or '—'}", f"phase: {rec.get('phase', '—')} · {rec.get('epoch_time_sec', '—')} s", tone="info"),
            ui.kpi("Train loss", ui.fmt_num(rec.get("train_loss"), 4), f"accuracy {ui.fmt_pct(rec.get('train_accuracy'), 1)}", tone="default"),
            ui.kpi("Val loss", ui.fmt_num(rec.get("val_loss"), 4), f"accuracy {ui.fmt_pct(rec.get('val_accuracy'), 1)}", tone="accent"),
            ui.kpi("Val macro F1", ui.fmt_pct(rec.get("val_macro_f1")), f"best {ui.fmt_pct(status.get('best_val_macro_f1'))}", tone="info"),
            ui.kpi("Learning rate", f"{float(rec.get('lr', 0)):.2e}", "AdamW + cosine schedule", tone="muted"),
        ]
        ui.kpi_grid(cards)

    history = status.get("history") or []
    if history:
        fig = _curves_figure(history, height=290)
        if fig is not None:
            ui.plotly_show(fig)

    summary = status.get("leaderboard_summary") or {}
    if summary:
        models_html = "".join(
            f'<div class="av-kv"><span class="k">{ui.esc(m["display_name"])}</span>'
            f'<span class="v">val macro F1 {ui.fmt_pct((m.get("val") or {}).get("f1_macro"))} · '
            f'{(("test acc " + ui.fmt_pct((m.get("test") or {}).get("accuracy"))) if m.get("test") else "test: not evaluated")}</span></div>'
            for m in summary.get("models", [])
        )
        ui.md(
            '<div class="av-card" style="margin-top:10px"><h4>Latest completed run</h4>'
            f'<p style="margin:0 0 6px 0">Best model: <b>{ui.esc(summary.get("selected_display_name"))}</b> '
            f'{ui.profile_badge("full" if summary.get("is_full_dataset") else "quick")}</p>'
            f"{models_html}</div>"
        )

    if status.get("error"):
        ui.banner(ui.esc(status["error"]), tone="danger", title="Training job error")

    logs = status.get("logs") or []
    if logs:
        with st.expander("Training job log (tail)", expanded=running):
            ui.md('<pre class="av-mono" style="white-space:pre-wrap;margin:0;line-height:1.5">' + ui.esc("\n".join(logs)) + "</pre>")


def _start_form(models_payload: dict, running: bool) -> None:
    models = models_payload.get("models", [])
    profiles = models_payload.get("profiles", {})
    names = [m["model_name"] for m in models]
    labels = {m["model_name"]: m["display_name"] for m in models}

    ui.section("Start a training run", "Authorised users only — protected by the X-Admin-Token header")
    if running:
        ui.banner("A training job is already running. Starting another job is blocked (HTTP 409) until the current "
                  "one finishes.", tone="info")
    with st.form("train_form"):
        selected = st.multiselect("Architectures", names, default=names, format_func=lambda n: labels.get(n, n))
        c1, c2, c3 = st.columns(3)
        with c1:
            profile = st.selectbox("Training profile", list(profiles.keys()), index=0,
                                   format_func=lambda k: profiles[k]["label"])
        with c2:
            epochs = st.number_input("Epochs override (0 = profile default)", min_value=0, max_value=200, value=0, step=1)
        with c3:
            batch = st.number_input("Batch size override (0 = profile default)", min_value=0, max_value=256, value=0, step=8)
        c4, c5 = st.columns([1, 2])
        with c4:
            resume = st.checkbox("Resume from last checkpoint", value=False,
                                 help="Continue an interrupted run of the same profile from the saved *_last.pt checkpoint.")
        with c5:
            token = st.text_input("Admin token", type="password", placeholder="X-Admin-Token value",
                                  help="Configured in config.yaml → api.default_admin_token, or override with the "
                                       "AGROVISION_ADMIN_TOKEN environment variable.")
        submitted = st.form_submit_button("Start training job", type="primary", disabled=running)
    if submitted:
        payload = {
            "models": selected or "all",
            "profile": profile,
            "epochs": int(epochs) if epochs and int(epochs) > 0 else None,
            "batch_size": int(batch) if batch and int(batch) > 0 else None,
            "resume": bool(resume),
        }
        try:
            resp = api.start_training(payload, token or None)
            st.success(f"Training job started (run_id {resp.get('run_id')}, pid {resp.get('pid')}). "
                       "Progress updates automatically below.")
            st.rerun()
        except api.ApiError as exc:
            if exc.status == 403:
                st.error("Authorised users only: the admin token is missing or incorrect (HTTP 403).")
            elif exc.status == 409:
                st.warning(exc.message)
            else:
                st.error(exc.message)


def _histories_section() -> None:
    try:
        th = api.get("/api/training/history")
    except api.ApiError as exc:
        st.error(str(exc))
        return
    histories = th.get("histories") or {}
    ui.section("Training histories", "Epoch-by-epoch records saved for each architecture")
    if not histories:
        ui.empty_state("No training history yet", "Launch a training run to generate epoch histories and curves.")
        return
    tabs = st.tabs([histories[k].get("display_name") or k for k in histories])
    for tab, name in zip(tabs, histories):
        h = histories[name]
        with tab:
            c = h.get("train_config") or {}
            cards = [
                ui.kpi("Profile", str(h.get("profile") or "—").capitalize(), ui.esc(str(h.get("device") or "")), tone="info", small=True),
                ui.kpi("Epochs completed", f"{h.get('epochs_completed', 0)} / {h.get('epochs_planned', '—')}", "early stopping on val macro F1", tone="muted", small=True),
                ui.kpi("Best epoch", h.get("best_epoch", "—"), "selected by val macro F1", tone="accent", small=True),
                ui.kpi("Best val macro F1", ui.fmt_pct(h.get("best_val_macro_f1")), f"val accuracy {ui.fmt_pct(h.get('best_val_accuracy'))}", tone="default", small=True),
                ui.kpi("Batch / LR", f"{c.get('batch_size', '—')} / {float(c.get('lr', 0)):.1e}", f"weight decay {c.get('weight_decay', '—')}", tone="muted", small=True),
            ]
            ui.kpi_grid(cards)
            fig = _curves_figure(h.get("history") or [], height=330)
            if fig is not None:
                ui.plotly_show(fig)

            rows = "".join(
                f'<tr><td>{r.get("epoch")}</td><td>{ui.esc(r.get("phase"))}</td><td>{ui.fmt_num(r.get("train_loss"), 4)}</td>'
                f'<td>{ui.fmt_pct(r.get("train_accuracy"), 2)}</td><td>{ui.fmt_num(r.get("val_loss"), 4)}</td>'
                f'<td>{ui.fmt_pct(r.get("val_accuracy"), 2)}</td><td>{ui.fmt_pct(r.get("val_macro_f1"), 2)}</td>'
                f'<td>{r.get("epoch_time_sec")} s</td></tr>'
                for r in (h.get("history") or [])
            )
            ui.md(
                '<div class="av-card" style="margin-top:6px;overflow-x:auto"><table style="width:100%;border-collapse:collapse;font-size:13px">'
                "<thead><tr>"
                + "".join(f'<th style="text-align:left;padding:6px 8px;border-bottom:1px solid var(--av-border);color:var(--av-muted)">{h_}</th>'
                          for h_ in ("Epoch", "Phase", "Train loss", "Train acc", "Val loss", "Val acc", "Val macro F1", "Time"))
                + f"</tr></thead><tbody>{rows}</tbody></table></div>"
            )


def render() -> None:
    ui.hero(
        "Train, monitor and compare models",
        "Three independent PyTorch architectures — a Custom CNN from scratch, pretrained MobileNetV3-Large and "
        "EfficientNet-B0. Choose the quick profile for CPU-friendly pipeline verification or the full profile for "
        "complete-dataset training. Training runs as a controlled background job that blocks duplicates.",
        kicker="AgroVision AI · Model Training",
        chips=["AdamW + cosine LR", "Early stopping", "Resume checkpoints", "Duplicate-job guard"],
    )

    try:
        models_payload = api.get("/api/models")
        status = api.get("/api/training/status")
    except api.ApiError as exc:
        st.error(str(exc))
        return

    running = bool(status.get("running"))

    # ---------------------------------------------------------------- live monitor
    ui.section("Live training monitor", "Auto-refreshes every 3 seconds while a job is running")

    @st.fragment(run_every=3 if running else None)
    def _monitor() -> None:
        try:
            st_now = api.get("/api/training/status", timeout=10)
        except api.ApiError as exc:
            st.error(str(exc))
            return
        _render_status(st_now)

    _monitor()

    # ---------------------------------------------------------------- launch + hardware
    left, right = st.columns([1.55, 1])
    with left:
        _start_form(models_payload, running)
    with right:
        hw = status.get("hardware") or {}
        ui.section("Environment & profiles")
        ui.card(
            "<h4>Detected hardware</h4>"
            + ui.kv_rows([
                ("Device", ui.esc(str(hw.get("device", "cpu")).upper()) + (" (CUDA available)" if hw.get("cuda_available") else " (no CUDA GPU)")),
                ("Torch", ui.esc(hw.get("torch_version", "—"))),
                ("CPU threads", hw.get("cpu_threads", "—")),
                ("CPU cores", f"{hw.get('cpu_cores_physical', '—')} physical / {hw.get('cpu_cores_logical', '—')} logical"),
                ("RAM", f"{hw.get('ram_available_gb', '—')} GB free of {hw.get('ram_total_gb', '—')} GB"),
            ])
            + '<p class="av-muted av-small" style="margin:8px 0 0 0">CUDA is selected automatically when present; otherwise '
              "training falls back to CPU. If the host runs out of memory the batch size is halved and the epoch retried.</p>"
        )
        prof_html = ""
        for key, p in (models_payload.get("profiles") or {}).items():
            size = (f"{p.get('train_per_class')} train · {p.get('val_per_class')} val · {p.get('test_per_class')} test images per class"
                    if p.get("train_per_class") else "complete official splits (no per-class subset)")
            prof_html += (
                f'<div style="padding:9px 0;border-bottom:1px dashed var(--av-border)">'
                f'<div style="display:flex;gap:6px;align-items:center;margin-bottom:3px"><b>{ui.esc(p.get("label"))}</b>'
                f'{" " + ui.badge("quick", "warn") if key == "quick" else " " + ui.badge("benchmark", "ok")}</div>'
                f'<div class="av-muted av-small">{ui.esc(p.get("description", ""))}</div>'
                f'<div class="av-muted av-small" style="margin-top:3px">{ui.esc(size)} · batch {p.get("batch_size")} · '
                f'patience {p.get("early_stopping_patience")}</div></div>'
            )
        ui.card("<h4>Training profiles</h4>" + prof_html)

    # ---------------------------------------------------------------- architectures
    ui.section("Available architectures", "All three are trained independently and compared on validation macro F1")
    cols = st.columns(3)
    for col, m in zip(cols, models_payload.get("models", [])):
        with col:
            cfg = m.get("config") or {}
            status_b = ui.badge("Trained", "ok") if m.get("trained") else ui.badge("Not trained", "neutral")
            body = (
                f'<div style="display:flex;justify-content:space-between;gap:8px;align-items:center">'
                f'<h3 style="margin:0">{ui.esc(m["display_name"])}</h3>{status_b}</div>'
                f'<p class="av-muted av-small" style="margin:8px 0 10px 0">{ui.esc(m.get("summary", ""))}</p>'
                + ui.bullet_list(m.get("architecture"))
                + ui.kv_rows([
                    ("Learning paradigm", ui.esc(str(m.get("transfer_learning") and "Transfer learning (ImageNet)" or "From scratch")),),
                    ("Epochs (default)", cfg.get("epochs", "—")),
                    ("Batch size", cfg.get("batch_size", "—")),
                    ("Learning rate", f"{float(cfg.get('lr') or 0):.1e}" + (f" / backbone {float(cfg.get('lr_backbone')):.1e}" if cfg.get("lr_backbone") else "")),
                    ("Optimizer / scheduler", f"{cfg.get('optimizer', '—')} / {cfg.get('scheduler', '—')}"),
                    ("Weight decay", cfg.get("weight_decay", "—")),
                    ("Head warm-up epochs", cfg.get("head_warmup_epochs") if cfg.get("head_warmup_epochs") is not None else "—"),
                    ("Parameters", f"{m.get('num_parameters'):,}" if m.get("num_parameters") else "—"),
                ])
            )
            ui.card(body)

    _histories_section()
