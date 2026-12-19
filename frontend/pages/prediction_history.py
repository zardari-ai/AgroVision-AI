"""Page 6 - Prediction history: stored predictions with thumbnails, Grad-CAM and deletion."""
from __future__ import annotations

import streamlit as st

from components import api, ui


def _load_page(limit: int, offset: int) -> dict:
    return api.get("/api/history", params={"limit": limit, "offset": offset})


def _item_html(p: dict) -> str:
    low = bool(p.get("low_confidence"))
    conf = float(p.get("confidence", 0.0)) * 100.0
    if low:
        state = ui.badge("Low confidence", "warn")
        condition = "Inconclusive — low confidence"
    elif p.get("is_healthy"):
        state = ui.badge("Healthy", "ok")
        condition = "Healthy leaf"
    else:
        state = ui.badge("Diseased", "bad")
        condition = ui.esc(p.get("disease"))
    return (
        f'<div style="display:flex;justify-content:space-between;gap:10px;align-items:center;flex-wrap:wrap">'
        f'<div><span style="font-size:16px;font-weight:750">{ui.esc(p.get("plant"))}</span> '
        f'<span class="av-muted">·</span> <span style="font-weight:600">{condition}</span></div>'
        f'<div style="display:flex;gap:6px;align-items:center">{ui.badge(f"{conf:.1f}%", "warn" if low else "primary")}{state}</div></div>'
        + ui.confidence_bar(conf, low)
        + ui.kv_rows([
            ("Prediction ID", f"#{p.get('id')}"),
            ("Predicted class", f'<span class="av-mono">{ui.esc(p.get("predicted_class"))}</span>'),
            ("Model", ui.esc(p.get("model_name"))),
            ("Timestamp (UTC)", ui.esc(ui.fmt_dt(p.get("created_at")))),
            ("Inference", ui.fmt_ms(p.get("inference_ms"))),
            ("Original file", ui.esc(p.get("original_filename") or "—")),
            ("Low confidence", "Yes — diagnosis withheld" if low else "No"),
        ])
    )


def render() -> None:
    ui.hero(
        "Prediction history",
        "Every diagnosis is stored in the local SQLite database with the uploaded image reference, predicted plant, "
        "disease, confidence, model name and timestamp. Inspect a Grad-CAM explanation or delete entries you no "
        "longer need.",
        kicker="AgroVision AI · History",
        chips=["SQLite storage", "Thumbnails & Grad-CAM", "Per-entry delete", "No personal data stored"],
    )

    if st.session_state.pop("av_hist_flash", None):
        st.success("Prediction deleted.")

    c1, c2, c3 = st.columns([1, 1, 2.4])
    with c1:
        limit = st.selectbox("Rows per page", [5, 10, 20, 50], index=1, key="hist_limit")
    with c3:
        st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
        if st.button("Refresh history", key="hist_refresh"):
            st.rerun()

    offset = int(st.session_state.get("hist_offset", 0))
    try:
        data = _load_page(limit, offset)
    except api.ApiError as exc:
        st.error(exc.message)
        return
    total = int(data.get("total", 0))
    items = data.get("items", [])
    if total == 0:
        ui.empty_state("No predictions stored yet",
                       "Run a diagnosis from the Disease Detection page; it will be saved here automatically.")
        return
    if offset >= total and offset > 0:
        st.session_state["hist_offset"] = 0
        st.rerun()
    shown_from = offset + 1 if items else 0
    shown_to = offset + len(items)
    ui.section("Stored predictions", f"Showing {shown_from}–{shown_to} of {total}")

    for p in items:
        cols = st.columns([0.95, 4.4, 0.85])
        with cols[0]:
            img = api.full_url(p.get("image_url"))
            if img:
                st.image(img, width="stretch")
        with cols[1]:
            ui.md(f'<div class="av-card" style="margin-bottom:8px">{_item_html(p)}</div>')
        with cols[2]:
            st.markdown("<div style='height: 6px'></div>", unsafe_allow_html=True)
            if st.button("Delete", key=f"hist_del_{p['id']}", width="stretch"):
                try:
                    api.delete(f"/api/history/{p['id']}")
                    st.session_state["av_hist_flash"] = True
                    st.session_state["hist_offset"] = max(0, offset - (1 if len(items) == 1 and offset > 0 else 0))
                    st.rerun()
                except api.ApiError as exc:
                    st.error(exc.message)

        # details in an expander
        top5 = p.get("top5") or []
        overlay = api.full_url(p.get("overlay_url"))
        gradcam = api.full_url(p.get("gradcam_url"))
        with st.expander(f"Details, Grad-CAM & top-5 — prediction #{p['id']}"):
            d1, d2 = st.columns([1.2, 1])
            with d1:
                if overlay:
                    st.image(overlay, caption="Grad-CAM overlay on the uploaded image", width="stretch")
                elif gradcam:
                    st.image(gradcam, caption="Grad-CAM side-by-side comparison", width="stretch")
                else:
                    ui.banner("No Grad-CAM was generated for this prediction.", tone="info")
            with d2:
                if top5:
                    rows = "".join(
                        f'<div class="av-kv"><span class="k">{i + 1}. {ui.esc(t.get("class_name"))}</span>'
                        f'<span class="v">{float(t.get("probability", 0)) * 100:.2f}%</span></div>'
                        for i, t in enumerate(top5)
                    )
                    ui.card("<h4>Top-5 probabilities</h4>" + rows)
                else:
                    ui.banner("Top-5 probabilities were not stored for this entry.", tone="info")
                detail = api.full_url(p.get("image_url"))
                if detail:
                    ui.md(f'<p class="av-small"><a href="{ui.esc(detail)}" target="_blank" rel="noopener">Open original image in a new tab</a></p>')

    # pagination
    pages = max(1, (total + limit - 1) // limit)
    current = offset // limit + 1
    p1, p2, p3 = st.columns([1, 2, 1])
    with p1:
        if st.button("Previous page", disabled=offset <= 0, width="stretch", key="hist_prev"):
            st.session_state["hist_offset"] = max(0, offset - limit)
            st.rerun()
    with p2:
        ui.md(f'<p class="av-muted av-small" style="text-align:center;margin-top:8px">Page {current} of {pages} · {total} stored predictions</p>')
    with p3:
        if st.button("Next page", disabled=offset + limit >= total, width="stretch", key="hist_next"):
            st.session_state["hist_offset"] = offset + limit
            st.rerun()
