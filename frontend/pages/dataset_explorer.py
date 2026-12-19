"""Page 5 - Dataset explorer: PlantVillage statistics, distribution, samples and augmentation previews."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from components import api, ui


def _class_distribution_figure(classes: list[dict]) -> go.Figure:
    items = sorted(classes, key=lambda c: c.get("total", 0))
    labels = [f"{c['plant']} · {c['disease']}" for c in items]
    max_len = 46
    labels = [(l[: max_len - 1] + "…") if len(l) > max_len else l for l in labels]
    colors = ["#17824d" if c.get("is_healthy") else "#d97706" for c in items]
    fig = go.Figure(go.Bar(
        x=[c.get("total", 0) for c in items], y=labels, orientation="h", marker_color=colors,
        customdata=[[c.get("train", 0), c.get("test", 0)] for c in items],
        hovertemplate="%{y}<br>Total: %{x}<br>Train: %{customdata[0]} · Test: %{customdata[1]}<extra></extra>",
    ))
    fig.update_layout(height=780, showlegend=False)
    fig.update_xaxes(title="Images")
    return fig


def _samples_section(classes: list[dict]) -> None:
    ui.section("Sample images by class", "Loaded on demand from the local PlantVillage files through the API")
    names = [c["name"] for c in classes]
    pretty = {c["name"]: f"{c['plant']} · {c['disease']}{' (healthy)' if c.get('is_healthy') else ''}" for c in classes}
    default_idx = names.index("Apple___Apple_scab") if "Apple___Apple_scab" in names else 0
    c1, c2, c3, c4 = st.columns([2.2, 0.8, 0.9, 0.9])
    with c1:
        cls = st.selectbox("Class", names, index=default_idx, format_func=lambda n: pretty.get(n, n), key="ds_class")
    with c2:
        n = st.slider("Images", 4, 16, 8, step=4, key="ds_n")
    with c3:
        split = st.selectbox("Split", ["any", "train", "test"], key="ds_split")
    with c4:
        st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
        load = st.button("Load samples", width="stretch", type="primary", key="ds_load")
    if load or st.session_state.get("ds_show_samples"):
        st.session_state["ds_show_samples"] = True
        try:
            params = {"class_name": cls, "n": n}
            if split != "any":
                params["split"] = split
            data = api.get("/api/dataset/samples", params=params, timeout=60)
        except api.ApiError as exc:
            st.error(exc.message)
            return
        info = data.get("class_info") or {}
        ui.md(
            f'<p class="av-muted av-small">Showing {len(data.get("images", []))} random images from '
            f'<b>{ui.esc(pretty.get(cls, cls))}</b> · pool size {data.get("pool_size", 0):,} · '
            f'{"Healthy" if info.get("is_healthy") else "Diseased"} class</p>'
        )
        cols = st.columns(min(4, n))
        for i, img in enumerate(data.get("images", [])):
            with cols[i % len(cols)]:
                st.image(img["data_url"], caption=f"{img['split']} · {img['rel_path'].split('/')[-1][:34]}",
                         width="stretch")


def _augmentation_section(classes: list[dict]) -> None:
    ui.section("Data augmentation preview", "Training-only transforms: RandomResizedCrop, rotation, horizontal flip, colour jitter")
    names = [c["name"] for c in classes]
    pretty = {c["name"]: f"{c['plant']} · {c['disease']}" for c in classes}
    default_idx = names.index("Tomato___Late_blight") if "Tomato___Late_blight" in names else 0
    c1, c2, c3 = st.columns([2.4, 0.8, 1])
    with c1:
        cls = st.selectbox("Class for augmentation", names, index=default_idx, format_func=lambda n: pretty.get(n, n),
                           key="ds_aug_class")
    with c2:
        seed = st.number_input("Seed", min_value=0, max_value=9999, value=7, step=1, key="ds_aug_seed")
    with c3:
        st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
        run = st.button("Generate 5 augmentations", width="stretch", key="ds_aug_run")
    if run:
        try:
            st.session_state["ds_aug_data"] = api.get("/api/dataset/augmentation",
                                                      params={"class_name": cls, "seed": int(seed)}, timeout=60)
        except api.ApiError as exc:
            st.error(exc.message)
            return
    data = st.session_state.get("ds_aug_data")
    if data:
        panels = data.get("panels") or []
        cols = st.columns(len(panels) or 1)
        for col, panel in zip(cols, panels):
            with col:
                st.image(panel["data_url"], caption=panel["title"], width="stretch")
        ui.banner(ui.esc(data.get("note", "Augmentation is applied to training images only.")), tone="info")
        ui.md(f'<p class="av-muted av-small">Source image: <span class="av-mono">{ui.esc(data.get("rel_path", ""))}</span></p>')


def render() -> None:
    ui.hero(
        "Explore the PlantVillage dataset",
        "54,305 leaf images across 38 classes (14 plant species, 26 diseased classes + 12 healthy classes) from the "
        "public PlantVillage dataset. Inspect class balance, plant categories, healthy versus diseased examples, "
        "train/test distribution, random samples and augmentation previews.",
        kicker="AgroVision AI · Dataset Explorer",
        chips=["mohanty/PlantVillage · color", "54,305 images", "38 classes · 14 plants", "Official train/test split"],
    )

    try:
        stats = api.get("/api/statistics")
    except api.ApiError as exc:
        st.error(exc.message)
        return
    ds = stats["dataset"]
    plots = stats.get("plots") or {}

    cards = [
        ui.kpi("Total images", f"{ds['total_images']:,}", "all decoded and verified", tone="default"),
        ui.kpi("Plant species", ds["num_plants"], "crop types", tone="info"),
        ui.kpi("Disease classes", ds["num_diseased_classes"], f"{ds['num_disease_categories']} distinct disease names", tone="accent"),
        ui.kpi("Healthy classes", ds["num_healthy_classes"], f"{ds['healthy_images']:,} healthy images", tone="default"),
        ui.kpi("Diseased images", f"{ds['diseased_images']:,}", "leaf images with symptoms", tone="accent"),
        ui.kpi("Corrupted images", ds["corrupted_images"], "decode-checked with PIL", tone="muted"),
        ui.kpi("Leaf map entries", f"{ds['leaf_map_entries']:,}", "official leaf_id grouping keys", tone="muted"),
        ui.kpi("Train / Test", f"{ds['train_images']:,} / {ds['test_images']:,}", "official predefined split", tone="info", small=True),
    ]
    ui.kpi_grid(cards)

    ui.card(
        "<h4>Source & acquisition</h4>"
        + ui.kv_rows([
            ("Dataset", ui.esc(ds.get("name"))),
            ("Version", ui.esc(ds.get("version"))),
            ("Source", f'<a href="{ui.esc(ds.get("source_url"))}" target="_blank" rel="noopener">{ui.esc(ds.get("source_url"))}</a>'),
            ("License", ui.esc(ds.get("license"))),
            ("Acquisition provider", ui.esc(ds.get("acquisition_provider"))),
            ("Metadata created", ui.esc(ui.fmt_dt(ds.get("created_at")))),
            ("Validation split", ui.esc(ds.get("validation_note"))),
            ("Image stats", f"modes {ui.esc(ds.get('image_stats', {}).get('modes'))} · sizes {ui.esc(ds.get('image_stats', {}).get('common_sizes'))}"),
        ])
    )

    ui.section("Class distribution", "Images per class across all 38 classes (green = healthy, amber = diseased)")
    classes = stats.get("classes") or []
    ui.plotly_show(_class_distribution_figure(classes), height=780)
    if plots.get("class_distribution"):
        with st.expander("Static class distribution figure (matplotlib)"):
            st.image(api.full_url(plots["class_distribution"]), width="stretch")

    ui.section("Plant categories & train/test distribution", "Images per plant species, split into official train/test")
    c1, c2 = st.columns([1, 1.15])
    with c1:
        plants = stats.get("plants") or {}
        rows = []
        for name, p in sorted(plants.items(), key=lambda kv: kv[1].get("total", 0), reverse=True):
            rows.append(
                f'<div class="av-kv"><span class="k">{ui.esc(name)} '
                f'<span class="av-muted av-small">({len(p.get("diseases", []))} diseases)</span></span>'
                f'<span class="v">{p.get("total", 0):,} <span class="av-muted av-small">· train {p.get("train", 0):,} · test {p.get("test", 0):,}</span></span></div>'
            )
        ui.md('<div class="av-card">' + "".join(rows) + "</div>")
    with c2:
        if plots.get("plant_distribution"):
            st.image(api.full_url(plots["plant_distribution"]), caption="Images per plant species (train vs test)", width="stretch")
        if plots.get("health_summary"):
            st.image(api.full_url(plots["health_summary"]), caption="Healthy vs diseased summary", width="stretch")

    ui.section("Healthy vs diseased examples", "Random leaf examples from the dataset")
    c1, c2 = st.columns(2)
    with c1:
        if plots.get("sample_grid"):
            st.image(api.full_url(plots["sample_grid"]), caption="Sample grid across selected classes", width="stretch")
    with c2:
        if plots.get("healthy_vs_diseased_examples"):
            st.image(api.full_url(plots["healthy_vs_diseased_examples"]), caption="Healthy vs diseased examples", width="stretch")
    if plots.get("train_test_examples"):
        with st.expander("Official train vs test examples"):
            st.image(api.full_url(plots["train_test_examples"]), width="stretch")

    _samples_section(classes)
    _augmentation_section(classes)
