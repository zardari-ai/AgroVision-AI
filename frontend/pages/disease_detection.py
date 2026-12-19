"""Page 2 - Disease detection: upload a leaf image, predict, explain with Grad-CAM, download report."""
from __future__ import annotations

import io

import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from components import api, ui

ACCEPTED = ["jpg", "jpeg", "png"]


def _top5_figure(top5: list[dict]) -> go.Figure:
    labels = [f"{t['plant']} · {t['disease']}" for t in top5][::-1]
    values = [float(t.get("probability_percent", 0)) for t in top5][::-1]
    colors = ["#9cc9ad"] * len(values)
    if colors:
        colors[-1] = "#17824d"
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors,
                           text=[f"{v:.1f}%" for v in values], textposition="outside", cliponaxis=False))
    fig.update_xaxes(title="Probability (%)", range=[0, max(100.0, max(values) * 1.18 if values else 100)])
    fig.update_layout(showlegend=False)
    return fig


def _result_card(result: dict) -> None:
    low = bool(result.get("low_confidence"))
    healthy = bool(result.get("is_healthy")) and not low
    status_badge = ui.badge("Low confidence", "warn") if low else (
        ui.badge("Healthy", "ok") if healthy else ui.badge("Diseased", "bad"))
    condition = "Inconclusive — low confidence" if low else ("Healthy leaf" if healthy else result["disease"])

    conf = float(result.get("confidence_percent", 0.0))
    threshold = float(result.get("confidence_threshold", 0.65)) * 100.0
    cards = [
        ui.kpi("Plant species", result["plant"], f"predicted class: {result['predicted_class']}", small=True),
        ui.kpi("Disease classification", condition, result.get("diagnosis", ""), tone="accent", small=True),
        ui.kpi("Confidence", f"{conf:.1f}%", f"threshold {threshold:.0f}% · {conf - threshold:+.1f} pts",
               tone="danger" if low else "info", small=False),
        ui.kpi("Model", result.get("model_display_name", result.get("model_name")),
               f"profile: {result.get('model_profile', 'n/a')}", tone="muted", small=True),
        ui.kpi("Inference", f"{float(result.get('inference_ms', 0)):.1f} ms", "single-image forward pass", tone="muted"),
    ]
    ui.kpi_grid(cards)
    ui.md(
        f'<div class="av-card" style="margin-top:10px"><div class="label av-muted av-small" '
        f'style="text-transform:uppercase;letter-spacing:.8px;font-weight:700">Confidence</div>'
        f'{ui.confidence_bar(conf, low)}'
        f'<div style="display:flex;justify-content:space-between;align-items:center;gap:10px">'
        f'<span class="av-muted av-small">Threshold marker at {threshold:.0f}% · prediction #{result.get("id", "n/a")} · '
        f'{ui.esc(ui.fmt_dt(result.get("created_at")))}</span>{status_badge}</div></div>'
    )


def _gradcam_section(result: dict) -> None:
    gc = result.get("gradcam") or {}
    imgs = gc.get("images") or {}
    if not imgs:
        ui.banner("Grad-CAM was disabled for this prediction. Enable the Grad-CAM option to see which image regions "
                  "drove the decision.", tone="info")
        return
    ui.section("Explainable AI — Grad-CAM", f"Target class: {gc.get('target_class', result['predicted_class'])}")
    ui.card(
        f'<h4>Original image vs Grad-CAM overlay</h4>'
        f'<p class="av-muted av-small" style="margin-top:0">Left: original upload. Right: warm colours mark the regions '
        f"that contributed most to the predicted class.</p>"
        f'<img src="{ui.esc(imgs.get("composite"))}" style="width:100%;border-radius:12px;border:1px solid var(--av-border)" '
        f'alt="Original leaf next to Grad-CAM overlay">'
        f'<p style="margin:12px 0 0 0">{ui.esc(gc.get("explanation", ""))}</p>'
    )
    col1, col2 = st.columns([1.15, 1])
    with col1:
        t1, t2, t3 = st.columns(3)
        if imgs.get("original"):
            t1.image(imgs["original"], caption="Original", width="stretch")
        if imgs.get("overlay"):
            t2.image(imgs["overlay"], caption="Heatmap overlay", width="stretch")
        if imgs.get("heatmap"):
            t3.image(imgs["heatmap"], caption="Raw Grad-CAM", width="stretch")
    with col2:
        focus = gc.get("focus") or {}
        centroid = focus.get("centroid") or {}
        grid_html = ui.confidence_grid(focus.get("grid"))
        ui.card(
            "<h4>Where the model looked</h4>"
            + ui.kv_rows([
                ("Focus region", ui.esc(focus.get("region", "—"))),
                ("Strongly highlighted area", f"{focus.get('hot_area_pct', 0):.1f}% of image"),
                ("Activation centroid", f"x {centroid.get('x_pct', '—')}% · y {centroid.get('y_pct', '—')}%"),
            ])
            + '<p class="av-muted av-small" style="margin:10px 0 2px 0">3×3 importance grid (row: upper→lower, column: left→right)</p>'
            + grid_html
        )


def _disease_info_section(result: dict) -> None:
    if result.get("low_confidence"):
        ui.banner(
            "<b>No disease diagnosis is forced.</b> The top prediction is shown for transparency only, but its confidence "
            "is below the configured threshold, so disease details and management advice are withheld. Please upload a "
            "clearer, well-lit image of a single leaf or consult an agricultural expert.",
            tone="warn",
        )
        return
    info = result.get("disease_info") or {}
    if not info:
        return
    ui.section("Disease information & general management", "Reference knowledge base — not a substitute for expert advice")
    healthy = bool(result.get("is_healthy"))
    overview = info.get("overview", "")
    cause = (
        f'<b>Likely cause:</b> {ui.esc(info.get("pathogen") or "Not applicable (healthy leaf)")} &nbsp;|&nbsp; '
        f'<b>Severity:</b> {ui.esc(info.get("severity") or "None")}'
    )
    if healthy:
        ui.card(
            f"<h4>{ui.esc(result['plant'])} — healthy leaf</h4>"
            f"<p>{ui.esc(overview)}</p>"
            f'<p class="av-muted av-small">{cause}</p>'
            "<h4>General management recommendations</h4>"
            + ui.bullet_list(info.get("management"))
        )
    else:
        c1, c2 = st.columns(2)
        with c1:
            ui.card(
                f"<h4>{ui.esc(info.get('disease') or result['disease'])} on {ui.esc(result['plant'])}</h4>"
                f"<p>{ui.esc(overview)}</p>"
                f'<p class="av-muted av-small">{cause}</p>'
                f'<p class="av-muted av-small"><b>Favourable conditions:</b> {ui.esc(info.get("favorable_conditions") or "Not specified")}</p>'
            )
        with c2:
            ui.card("<h4>Typical symptoms</h4>" + ui.bullet_list(info.get("symptoms")))
        ui.card("<h4>General management recommendations</h4>" + ui.bullet_list(info.get("management")))


def render() -> None:
    ui.hero(
        "Disease detection with explainable AI",
        "Upload a JPG, JPEG or PNG leaf photo. AgroVision AI predicts the plant species, the disease (or healthy "
        "status) and the confidence, then highlights the image regions that drove the decision with Grad-CAM.",
        kicker="AgroVision AI · Detection",
        chips=["JPG · JPEG · PNG", "Grad-CAM heatmap", "Top-5 probabilities", "Downloadable report"],
    )

    try:
        models_payload = api.get("/api/models")
    except api.ApiError as exc:
        st.error(str(exc))
        return
    trained = [m for m in models_payload.get("models", []) if m.get("trained")]
    if not trained:
        st.warning("No trained model is available yet. Open **Model Training** to train the three architectures, or run "
                   "`python train.py --profile quick` from the project root.")
        return

    options = ["auto"] + [m["model_name"] for m in trained]
    labels = {"auto": f"Auto — best trained model ({models_payload.get('best_model') or trained[0]['model_name']})"}
    labels.update({m["model_name"]: f"{m['display_name']} ({m.get('profile', 'n/a')} profile)" for m in trained})

    top = st.container()
    with top:
        c1, c2 = st.columns([1.4, 1])
        with c1:
            model_choice = st.selectbox("Model", options, format_func=lambda k: labels[k], key="detect_model")
        with c2:
            generate_gradcam = st.checkbox("Generate Grad-CAM explanation", value=True, key="detect_gradcam",
                                           help="Adds a heatmap overlay showing which regions contributed most to the prediction.")
        uploaded = st.file_uploader("Upload a leaf image", type=ACCEPTED, key="detect_upload",
                                    help="PlantVillage images are square leaf photos. Real-world photos are accepted but may be less reliable.")

    if uploaded is None:
        ui.empty_state(
            "Upload a leaf image to begin",
            "Supported formats: JPG, JPEG, PNG · max 10 MB · minimum side 32 px. "
            "A single, well-lit leaf on a plain background gives the most reliable result.",
        )
        return

    data = uploaded.getvalue()
    sig = f"{uploaded.name}|{len(data)}|{model_choice}|{generate_gradcam}"

    left, right = st.columns([1, 1.2])
    with left:
        try:
            with Image.open(io.BytesIO(data)) as im:
                st.image(im.convert("RGB"), caption=f"{uploaded.name}", width="stretch")
                dims = f"{im.width} × {im.height} px"
        except Exception:  # noqa: BLE001
            st.error("This file could not be read as an image. Please upload a valid JPG, JPEG or PNG leaf photo.")
            return
    with right:
        ui.card(
            "<h4>Selected file</h4>"
            + ui.kv_rows([
                ("Filename", ui.esc(uploaded.name)),
                ("Size", f"{len(data) / 1024:.1f} KB"),
                ("Dimensions", dims),
                ("Model", ui.esc(labels[model_choice])),
                ("Grad-CAM", "Enabled" if generate_gradcam else "Disabled"),
            ])
            + '<p class="av-muted av-small" style="margin:8px 0 0 0">Confidence below '
              f'{float(models_payload.get("thresholds", {}).get("confidence_threshold", 0.65)) * 100:.0f}% is reported as '
              "low-confidence and no diagnosis is forced.</p>"
        )
        run_clicked = st.button("Run disease prediction", type="primary", width="stretch", key="detect_run")

    state = st.session_state.get("av_detect_state") or {}
    if run_clicked:
        with st.spinner("Running prediction and generating Grad-CAM explanation…"):
            try:
                result = api.predict(data, uploaded.name, None if model_choice == "auto" else model_choice,
                                     generate_gradcam)
                st.session_state["av_detect_state"] = {"sig": sig, "result": result, "error": None}
            except api.ApiError as exc:
                st.session_state["av_detect_state"] = {"sig": sig, "result": None, "error": str(exc)}
        state = st.session_state.get("av_detect_state") or {}

    if state.get("sig") != sig:
        ui.banner("Click <b>Run disease prediction</b> to analyse the uploaded image.", tone="info")
        return
    if state.get("error"):
        st.error(state["error"])
        return
    result = state.get("result")
    if not result:
        return

    # ------------------------------------------------------------------ results
    ui.section("Prediction result", f"Stored as prediction #{result.get('id')} · {ui.fmt_dt(result.get('created_at'))} UTC")
    if result.get("low_confidence"):
        ui.banner(
            f"<b>{ui.esc(result.get('low_confidence_message'))}</b><br>"
            f"Confidence {float(result.get('confidence_percent', 0)):.1f}% is below the configured threshold of "
            f"{float(result.get('confidence_threshold', 0.65)) * 100:.0f}%. The top prediction is shown for transparency "
            "only; no disease diagnosis or management advice is forced.",
            tone="warn", title="Low-confidence prediction",
        )
    _result_card(result)

    # download + reset
    c1, c2, c3 = st.columns([1.3, 1, 1.7])
    with c1:
        st.download_button(
            "Download diagnosis report (HTML)",
            data=result.get("report_html", ""),
            file_name=f"agrovision_diagnosis_{result.get('id', 'report')}.html",
            mime="text/html", width="stretch", type="primary", key="detect_download",
        )
    with c2:
        if st.button("Clear result", width="stretch", key="detect_clear"):
            st.session_state.pop("av_detect_state", None)
            st.session_state.pop("detect_upload", None)
            st.rerun()

    # top-5
    ui.section("Top-5 class probabilities", "Softmax distribution over the 38 PlantVillage classes")
    g1, g2 = st.columns([1.35, 1])
    with g1:
        ui.plotly_show(_top5_figure(result.get("top5") or []), height=270)
    with g2:
        rows = "".join(
            f'<div class="av-kv"><span class="k">{i + 1}. {ui.esc(t["plant"])} · {ui.esc(t["disease"])}</span>'
            f'<span class="v">{float(t.get("probability_percent", 0)):.2f}%</span></div>'
            for i, t in enumerate(result.get("top5") or [])
        )
        ui.card("<h4>Ranked candidates</h4>" + rows)

    _gradcam_section(result)
    _disease_info_section(result)

    ui.md(
        f'<div class="av-banner info" style="margin-top:16px"><div class="av-banner-title">Important limitations</div>'
        f'{ui.esc(result.get("disclaimer", ""))}</div>'
    )
