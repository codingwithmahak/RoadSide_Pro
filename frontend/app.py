"""Roadside Pro — Road Accident Severity Prediction & Smart Traffic Analytics Platform."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run frontend/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.auth import (
    clerk_sign_in_with_password,
    clerk_sign_up_user,
    fetch_clerk_user_profile,
    verify_clerk_token,
)
from backend.data_generator import CORRIDORS, DAYS_OF_WEEK, REQUIRED_FEATURE_COLUMNS, SEVERITY_CLASSES
from backend.ml_engine import predict_single
from frontend.api_client import (
    API_BASE_URL,
    check_api_health,
    get_active_dataset,
    get_auth_config,
    get_hotspots_df,
    get_model_bundle,
    predict_incident,
    reset_to_default_dataset,
    upload_and_retrain,
    verify_clerk_session_token,
)
from frontend.theme import (
    ACCENT_PRIMARY,
    ACCENT_SECONDARY,
    RISK_TIER_COLORS,
    SEVERITY_COLORS,
    inject_custom_css,
    render_empty_state,
    render_metric_strip,
    render_page_header,
    render_section_heading,
    style_plotly,
    svg_icon,
)

st.set_page_config(
    page_title="Roadside Pro | Traffic Analytics & Severity Prediction",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

SCREENS = [
    "Command Center",
    "Accident Explorer",
    "Risk Prediction",
    "Interactive GIS Map",
    "SHAP Explainable AI",
    "Traffic Analytics",
    "Model Evaluation",
    "Dataset Management",
]


@st.cache_data(show_spinner=False)
def load_cached_data() -> pd.DataFrame:
    return get_active_dataset()


@st.cache_resource(show_spinner="Loading trained models and SHAP explainer...")
def load_cached_bundle(_df: pd.DataFrame) -> dict:
    return get_model_bundle(_df)


@st.cache_data(show_spinner=False)
def load_cached_hotspots(_df: pd.DataFrame, eps_km: float = 1.0, min_samples: int = 15) -> pd.DataFrame:
    return get_hotspots_df(_df, eps_km=eps_km, min_samples=min_samples)


def _refresh_state() -> None:
    load_cached_data.clear()
    load_cached_bundle.clear()
    load_cached_hotspots.clear()
    st.rerun()


# ---------------------------------------------------------------------------
# 1. COMMAND CENTER
# ---------------------------------------------------------------------------
def render_command_center(df: pd.DataFrame, bundle: dict, hotspots_df: pd.DataFrame) -> None:
    render_page_header(
        "Command Center",
        "Operational overview of recorded road incidents, severity ratios, spatial hotspots, and model performance.",
        meta_text=f"XGBoost ROC-AUC {bundle['metrics']['XGBoost']['roc_auc_ovr']:.3f}",
    )

    total = len(df)
    fatal_n = int((df["severity"] == "Fatal").sum())
    serious_n = int((df["severity"] == "Serious").sum())
    sev_rate = 100.0 * (fatal_n + serious_n) / max(total, 1)
    avg_cas = float(df["casualties"].mean()) if "casualties" in df.columns else 0.0
    xgb_f1 = bundle["metrics"]["XGBoost"]["f1_macro"]
    xgb_acc = bundle["metrics"]["XGBoost"]["accuracy"]

    render_metric_strip(
        [
            {"label": "Total incidents", "value": f"{total:,}", "delta": "Active dataset", "color": "#94A3B8"},
            {"label": "Serious + fatal rate", "value": f"{sev_rate:.1f}%", "delta": f"{fatal_n:,} fatal, {serious_n:,} serious", "color": "#EF4444"},
            {"label": "Detected hotspots", "value": f"{len(hotspots_df)}", "delta": "DBSCAN spatial clusters", "color": "#F59E0B"},
            {"label": "Avg casualties / crash", "value": f"{avg_cas:.2f}", "delta": "Across all corridors", "color": "#94A3B8"},
            {"label": "XGBoost accuracy", "value": f"{xgb_acc * 100:.1f}%", "delta": f"Macro F1: {xgb_f1:.3f}", "color": "#10B981"},
        ]
    )

    col_left, col_right = st.columns([1.0, 1.65])
    with col_left:
        sev_counts = df["severity"].value_counts().reindex(SEVERITY_CLASSES, fill_value=0).reset_index()
        sev_counts.columns = ["severity", "count"]
        fig_pie = px.pie(
            sev_counts,
            names="severity",
            values="count",
            hole=0.58,
            color="severity",
            color_discrete_map=SEVERITY_COLORS,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_plotly(fig_pie, height=350, title="Severity distribution"), width="stretch")

    with col_right:
        hourly = df.groupby(["hour", "severity"]).size().reset_index(name="count")
        fig_hr = px.bar(
            hourly,
            x="hour",
            y="count",
            color="severity",
            color_discrete_map=SEVERITY_COLORS,
            category_orders={"severity": SEVERITY_CLASSES},
            barmode="stack",
        )
        fig_hr.update_xaxes(dtick=2, title="Hour of day (0-23)")
        fig_hr.update_yaxes(title="Incidents")
        st.plotly_chart(style_plotly(fig_hr, height=350, title="24-hour incident and severity profile"), width="stretch")

    col_a, col_b = st.columns([1.4, 1.0])
    with col_a:
        pivot = (
            df.assign(is_severe=df["severity"].isin(["Serious", "Fatal"]).astype(int))
            .pivot_table(index="day_of_week", columns="hour", values="is_severe", aggfunc="mean")
            .reindex(DAYS_OF_WEEK)
        )
        fig_hm = px.imshow(
            pivot * 100,
            color_continuous_scale="YlOrRd",
            aspect="auto",
            labels=dict(x="Hour of day", y="Day of week", color="Severe %"),
        )
        st.plotly_chart(style_plotly(fig_hm, height=350, title="Severe and fatal rate by day and hour (%)"), width="stretch")

    with col_b:
        corridor_df = (
            df.groupby("corridor")
            .agg(incidents=("accident_id", "count"), fatal=("severity", lambda s: int((s == "Fatal").sum())))
            .reset_index()
            .sort_values("incidents", ascending=True)
        )
        fig_cor = px.bar(
            corridor_df,
            x="incidents",
            y="corridor",
            orientation="h",
            color="fatal",
            color_continuous_scale="Reds",
            labels={"incidents": "Total incidents", "corridor": "", "fatal": "Fatalities"},
        )
        st.plotly_chart(style_plotly(fig_cor, height=350, title="Corridor incident volume and fatalities"), width="stretch")

    render_section_heading(
        "Priority spatial hotspots",
        icon_name="alert",
        caption="Top high-density clusters ranked by incident count and severity index.",
    )
    if not hotspots_df.empty:
        st.dataframe(hotspots_df.head(6), width="stretch", hide_index=True)
    else:
        render_empty_state(
            "No spatial hotspots detected",
            "No clusters met the default density threshold. Adjust clustering parameters in Interactive GIS Map.",
            icon_name="map",
        )

    summary_payload = {
        "total_incidents": total,
        "fatal_count": fatal_n,
        "serious_count": serious_n,
        "severe_or_fatal_pct": round(sev_rate, 2),
        "active_hotspots": int(len(hotspots_df)),
        "xgboost_metrics": {
            "accuracy": xgb_acc,
            "f1_macro": xgb_f1,
            "roc_auc_ovr": bundle["metrics"]["XGBoost"]["roc_auc_ovr"],
        },
        "top_global_shap_drivers": bundle["global_shap_features"][:5],
    }
    st.download_button(
        label="Download executive summary (JSON)",
        data=json.dumps(summary_payload, indent=2),
        file_name="roadside_pro_executive_summary.json",
        mime="application/json",
    )


# ---------------------------------------------------------------------------
# 2. ACCIDENT EXPLORER
# ---------------------------------------------------------------------------
def render_accident_explorer(df: pd.DataFrame) -> None:
    render_page_header(
        "Accident Explorer",
        "Filter historical incident records by road geometry, weather, lighting, and speed limit.",
        meta_text=f"{len(df):,} total records",
    )

    with st.expander("Filters", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            sel_sev = st.multiselect("Severity", SEVERITY_CLASSES, default=SEVERITY_CLASSES, key="exp_sev")
            sel_cor = st.multiselect("Corridor", sorted(df["corridor"].unique()), default=[], key="exp_cor")
        with f2:
            sel_weather = st.multiselect("Weather", sorted(df["weather"].unique()), default=[], key="exp_weather")
            sel_road = st.multiselect("Road type", sorted(df["road_type"].unique()), default=[], key="exp_road")
        with f3:
            sel_light = st.multiselect("Light condition", sorted(df["light_condition"].unique()), default=[], key="exp_light")
            sel_alc = st.selectbox("Alcohol suspected", ["All", "Yes", "No"], key="exp_alc")
        with f4:
            min_spd, max_spd = int(df["speed_limit"].min()), int(df["speed_limit"].max())
            speed_range = st.slider("Speed limit (mph)", min_spd, max_spd, (min_spd, max_spd), key="exp_spd")
            hour_range = st.slider("Hour of day", 0, 23, (0, 23), key="exp_hr")

    filtered = df.copy()
    if sel_sev:
        filtered = filtered[filtered["severity"].isin(sel_sev)]
    if sel_cor:
        filtered = filtered[filtered["corridor"].isin(sel_cor)]
    if sel_weather:
        filtered = filtered[filtered["weather"].isin(sel_weather)]
    if sel_road:
        filtered = filtered[filtered["road_type"].isin(sel_road)]
    if sel_light:
        filtered = filtered[filtered["light_condition"].isin(sel_light)]
    if sel_alc != "All":
        filtered = filtered[filtered["alcohol_suspected"] == sel_alc]
    filtered = filtered[
        (filtered["speed_limit"].between(speed_range[0], speed_range[1]))
        & (filtered["hour"].between(hour_range[0], hour_range[1]))
    ]

    f_cnt = int((filtered["severity"] == "Fatal").sum())
    avg_spd = float(filtered["speed_limit"].mean()) if len(filtered) else 0.0
    avg_vis = float(filtered["visibility_km"].mean()) if len(filtered) else 0.0

    render_metric_strip(
        [
            {"label": "Matching incidents", "value": f"{len(filtered):,}", "delta": f"{100 * len(filtered) / max(len(df), 1):.1f}% of dataset", "color": "#94A3B8"},
            {"label": "Fatal incidents", "value": f"{f_cnt:,}", "delta": f"{100 * f_cnt / max(len(filtered), 1):.1f}% of selection", "color": "#EF4444"},
            {"label": "Avg speed limit", "value": f"{avg_spd:.1f} mph", "delta": "Selected corridors", "color": "#F59E0B"},
            {"label": "Avg visibility", "value": f"{avg_vis:.2f} km", "delta": "Mean weather clarity", "color": "#10B981"},
        ]
    )

    if filtered.empty:
        render_empty_state(
            "No incidents match the selected filters",
            "Broaden the severity, corridor, weather, or speed limit filters to view matching records and charts.",
            icon_name="filter",
        )
        return

    c1, c2 = st.columns(2)
    with c1:
        w_grp = filtered.groupby(["weather", "severity"]).size().reset_index(name="count")
        fig_w = px.bar(
            w_grp,
            x="weather",
            y="count",
            color="severity",
            color_discrete_map=SEVERITY_COLORS,
            barmode="group",
        )
        st.plotly_chart(style_plotly(fig_w, height=320, title="Incidents by weather"), width="stretch")
    with c2:
        j_grp = filtered.groupby(["junction_type", "severity"]).size().reset_index(name="count")
        fig_j = px.bar(
            j_grp,
            x="junction_type",
            y="count",
            color="severity",
            color_discrete_map=SEVERITY_COLORS,
            barmode="stack",
        )
        st.plotly_chart(style_plotly(fig_j, height=320, title="Incidents by junction type"), width="stretch")

    render_section_heading(
        "Incident records",
        icon_name="search",
        caption=f"Showing up to 500 of {len(filtered):,} matching rows.",
    )
    st.dataframe(filtered.head(500), width="stretch", hide_index=True)

    st.download_button(
        "Download filtered CSV",
        data=filtered.to_csv(index=False),
        file_name="roadside_pro_filtered_accidents.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# 3. RISK PREDICTION
# ---------------------------------------------------------------------------
def render_risk_prediction(df: pd.DataFrame, bundle: dict) -> None:
    render_page_header(
        "Risk Prediction",
        "Estimate accident severity, composite 0-100 risk score, and local TreeSHAP feature attribution for a scenario.",
        meta_text="XGBoost real-time inference",
    )

    corridor_names = [c["name"] for c in CORRIDORS]
    col_form, col_result = st.columns([1.15, 1.15])

    with col_form:
        with st.form("prediction_form"):
            render_section_heading("Scenario parameters", icon_name="activity")
            p1, p2 = st.columns(2)
            with p1:
                corridor_choice = st.selectbox("Corridor", corridor_names)
                cor_meta = next(c for c in CORRIDORS if c["name"] == corridor_choice)
                area_type = st.selectbox(
                    "Area type",
                    ["Urban", "Suburban", "Rural"],
                    index=["Urban", "Suburban", "Rural"].index(str(cor_meta["area"])),
                )
                road_type = st.selectbox("Road type", ["Highway", "Arterial", "Collector", "Local Street", "Roundabout"])
                junction_type = st.selectbox(
                    "Junction type",
                    ["Highway Ramp", "Signalized Intersection", "Unsignalized Junction", "Roundabout", "Midblock"],
                )
                speed_limit = st.select_slider("Speed limit (mph)", options=[25, 35, 45, 55, 65, 75], value=65)
                vehicles_involved = st.slider("Vehicles involved", 1, 6, 3)
                driver_age = st.selectbox("Driver age group", ["18-25", "26-40", "41-60", "60+"], index=1)
                alcohol = st.selectbox("Alcohol suspected", ["No", "Yes"])

            with p2:
                hour = st.slider("Hour of day", 0, 23, 22)
                day_of_week = st.selectbox("Day of week", DAYS_OF_WEEK, index=4)
                month = st.slider("Month", 1, 12, 11)
                weather = st.selectbox("Weather", ["Clear", "Rain", "Heavy Rain", "Fog", "Windy"], index=2)
                light_condition = st.selectbox(
                    "Light condition",
                    ["Daylight", "Dusk/Dawn", "Dark - Streetlights", "Dark - No Streetlights"],
                    index=3,
                )
                road_surface = st.selectbox("Road surface", ["Dry", "Wet", "Standing Water", "Loose Debris"], index=2)
                traffic_density = st.selectbox("Traffic density", ["Low", "Moderate", "High", "Congested"], index=2)
                visibility_km = st.slider("Visibility (km)", 0.2, 10.0, 1.4, step=0.2)

            submitted = st.form_submit_button("Run risk prediction", width="stretch", type="primary")

    payload = {
        "hour": int(hour),
        "day_of_week": day_of_week,
        "month": int(month),
        "latitude": float(cor_meta["lat"]),
        "longitude": float(cor_meta["lon"]),
        "area_type": area_type,
        "road_type": road_type,
        "junction_type": junction_type,
        "speed_limit": int(speed_limit),
        "weather": weather,
        "light_condition": light_condition,
        "road_surface": road_surface,
        "traffic_density": traffic_density,
        "visibility_km": float(visibility_km),
        "vehicles_involved": int(vehicles_involved),
        "driver_age_group": driver_age,
        "alcohol_suspected": alcohol,
    }

    if submitted or "last_prediction" not in st.session_state:
        result, source = predict_incident(payload, bundle, token=st.session_state.get("clerk_token"))
        if source == "Session Expired":
            st.session_state.pop("clerk_token", None)
            st.session_state.pop("clerk_user", None)
            st.session_state["auth_error"] = "Your session has expired. Please sign in again."
            st.rerun()
        st.session_state["last_prediction"] = (result, source, payload)

    result, source, used_payload = st.session_state["last_prediction"]
    pred_sev = result["predicted_severity"]
    risk_score = result["risk_score"]
    risk_tier = result["risk_tier"]
    probs = result["probabilities"]
    tier_color = RISK_TIER_COLORS.get(risk_tier, ACCENT_PRIMARY)
    sev_color = SEVERITY_COLORS.get(pred_sev, ACCENT_PRIMARY)

    with col_result:
        st.markdown(
            f"""
            <div class="rp-panel" style="border-left: 3px solid {sev_color};">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                    <div>
                        <div class="rp-metric-label">Predicted severity ({source})</div>
                        <div style="font-size:1.5rem; font-weight:600; color:{sev_color};">{pred_sev}</div>
                    </div>
                    <div style="text-align:right;">
                        <div class="rp-metric-label">Risk tier</div>
                        <span class="rp-tag" style="color:{tier_color}; border-color:{tier_color};">
                            {risk_tier} &middot; {risk_score}/100
                        </span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=risk_score,
                number={"suffix": " / 100", "font": {"size": 26, "color": "#F1F5F9"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#64748B"},
                    "bar": {"color": tier_color},
                    "bgcolor": "#161E2E",
                    "steps": [
                        {"range": [0, 30], "color": "rgba(16, 185, 129, 0.16)"},
                        {"range": [30, 55], "color": "rgba(245, 158, 11, 0.16)"},
                        {"range": [55, 75], "color": "rgba(249, 115, 22, 0.18)"},
                        {"range": [75, 100], "color": "rgba(239, 68, 68, 0.22)"},
                    ],
                },
            )
        )
        st.plotly_chart(style_plotly(fig_gauge, height=225, title="Composite risk score"), width="stretch")

        prob_df = pd.DataFrame([{"Severity": k, "Probability": v * 100} for k, v in probs.items()])
        fig_prob = px.bar(
            prob_df,
            x="Probability",
            y="Severity",
            orientation="h",
            color="Severity",
            color_discrete_map=SEVERITY_COLORS,
            text=prob_df["Probability"].map(lambda x: f"{x:.1f}%"),
        )
        fig_prob.update_xaxes(range=[0, 100], title="Probability (%)")
        fig_prob.update_yaxes(title="")
        st.plotly_chart(style_plotly(fig_prob, height=210, title="Class probability distribution"), width="stretch")

    st.divider()
    sh1, sh2 = st.columns([1.35, 1.0])
    with sh1:
        contribs = pd.DataFrame(result["shap_contributions"][:10]).iloc[::-1]
        contribs["color"] = contribs["shap_value"].apply(lambda v: "#EF4444" if v > 0 else "#10B981")
        fig_shap = go.Figure(
            go.Bar(
                x=contribs["shap_value"],
                y=contribs["feature"] + " (" + contribs["value"] + ")",
                orientation="h",
                marker_color=contribs["color"],
            )
        )
        fig_shap.update_xaxes(title=f"Local SHAP impact on {contribs['target_class'].iloc[0]} risk")
        st.plotly_chart(style_plotly(fig_shap, height=340, title="Local SHAP feature attribution"), width="stretch")

    with sh2:
        render_section_heading("Safety recommendations", icon_name="shield")
        for idx, rec in enumerate(result["recommendations"], 1):
            st.markdown(f"**{idx}.** {rec}")

        st.download_button(
            "Download prediction report (JSON)",
            data=json.dumps({"input": used_payload, "prediction": result}, indent=2),
            file_name="roadside_pro_prediction_report.json",
            mime="application/json",
        )


# ---------------------------------------------------------------------------
# 4. INTERACTIVE GIS MAP
# ---------------------------------------------------------------------------
def render_interactive_gis_map(df: pd.DataFrame) -> None:
    render_page_header(
        "Interactive GIS Map",
        "Geospatial incident distribution, density heatmaps, and DBSCAN spatial hotspot detection.",
        meta_text="OpenStreetMap + DBSCAN",
    )

    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.0, 1.0])
    with c1:
        layer_mode = st.selectbox("Map layer", ["Incidents + Hotspots", "Density Heatmap", "Hotspot Centroids Only"])
    with c2:
        sev_filter = st.multiselect("Severity filter", SEVERITY_CLASSES, default=SEVERITY_CLASSES)
    with c3:
        eps_km = st.slider("Cluster radius (km)", 0.4, 2.5, 1.0, step=0.1)
    with c4:
        min_samples = st.slider("Min incidents / hotspot", 8, 40, 15, step=1)

    map_df = df[df["severity"].isin(sev_filter)] if sev_filter else df
    if map_df.empty:
        render_empty_state(
            "No incidents to display on map",
            "Select at least one severity class above to render spatial points and hotspots.",
            icon_name="map",
        )
        return

    map_sample = map_df.sample(1500, random_state=42) if len(map_df) > 1500 else map_df
    hs_df = load_cached_hotspots(map_df, eps_km=eps_km, min_samples=min_samples)
    center_lat = float(map_df["latitude"].mean())
    center_lon = float(map_df["longitude"].mean())

    if layer_mode == "Density Heatmap":
        fig = px.density_map(
            map_sample,
            lat="latitude",
            lon="longitude",
            z=map_sample["severity"].map({"Slight": 1, "Serious": 2, "Fatal": 4}),
            radius=16,
            center=dict(lat=center_lat, lon=center_lon),
            zoom=10.5,
            map_style="open-street-map",
            color_continuous_scale="Inferno",
        )
    elif layer_mode == "Hotspot Centroids Only" and not hs_df.empty:
        fig = px.scatter_map(
            hs_df,
            lat="latitude",
            lon="longitude",
            size="incident_count",
            color="severity_index",
            color_continuous_scale="YlOrRd",
            hover_name="hotspot_id",
            hover_data=["corridor", "incident_count", "fatal_count", "serious_count", "top_weather"],
            center=dict(lat=center_lat, lon=center_lon),
            zoom=10.5,
            map_style="open-street-map",
            size_max=34,
        )
    else:
        fig = px.scatter_map(
            map_sample,
            lat="latitude",
            lon="longitude",
            color="severity",
            color_discrete_map=SEVERITY_COLORS,
            hover_name="accident_id",
            hover_data=["corridor", "road_type", "speed_limit", "weather", "light_condition"],
            center=dict(lat=center_lat, lon=center_lon),
            zoom=10.5,
            map_style="open-street-map",
            opacity=0.72,
        )
        if not hs_df.empty:
            fig.add_trace(
                go.Scattermap(
                    lat=hs_df["latitude"],
                    lon=hs_df["longitude"],
                    mode="markers+text",
                    marker=go.scattermap.Marker(size=22, color="#3B82F6", opacity=0.88),
                    text=hs_df["hotspot_id"],
                    textposition="top center",
                    name="Detected hotspots",
                    hovertext=hs_df.apply(
                        lambda r: f"{r['hotspot_id']} ({r['corridor']})<br>Incidents: {r['incident_count']} | Fatal: {r['fatal_count']}",
                        axis=1,
                    ),
                    hoverinfo="text",
                )
            )

    fig.update_layout(height=500, margin=dict(l=0, r=0, t=8, b=0), paper_bgcolor="#121826")
    st.plotly_chart(fig, width="stretch")

    render_section_heading(
        f"Detected spatial hotspots ({len(hs_df)})",
        icon_name="map",
        caption=f"DBSCAN parameters: radius {eps_km:.1f} km, minimum {min_samples} incidents.",
    )
    if not hs_df.empty:
        st.dataframe(hs_df, width="stretch", hide_index=True)
        st.download_button(
            "Download hotspots CSV",
            data=hs_df.to_csv(index=False),
            file_name="roadside_pro_hotspots.csv",
            mime="text/csv",
        )
    else:
        render_empty_state(
            "No clusters met the density threshold",
            "Lower 'Min incidents / hotspot' or increase 'Cluster radius (km)' to detect broader zones.",
            icon_name="map",
        )


# ---------------------------------------------------------------------------
# 5. SHAP EXPLAINABLE AI
# ---------------------------------------------------------------------------
def render_shap_explainability(df: pd.DataFrame, bundle: dict) -> None:
    render_page_header(
        "SHAP Explainable AI",
        "Global and local TreeSHAP feature attribution showing how road, weather, and behavioral factors influence severity.",
        meta_text="TreeSHAP · XGBoost",
    )

    g_df = pd.DataFrame(bundle["global_shap_features"])
    e_df = pd.DataFrame(bundle["top_encoded_shap"])

    c1, c2 = st.columns(2)
    with c1:
        fig_g = px.bar(
            g_df.sort_values("mean_abs_shap", ascending=True),
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            color="mean_abs_shap",
            color_continuous_scale="Tealgrn",
            labels={"mean_abs_shap": "Mean |SHAP value|", "feature": "Feature"},
        )
        st.plotly_chart(style_plotly(fig_g, height=400, title="Global feature importance (aggregated |SHAP|)"), width="stretch")

    with c2:
        fig_e = px.bar(
            e_df.sort_values("mean_abs_shap", ascending=True),
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            color="mean_abs_shap",
            color_continuous_scale="Blues",
            labels={"mean_abs_shap": "Mean |SHAP value|", "feature": "Encoded feature"},
        )
        st.plotly_chart(style_plotly(fig_e, height=400, title="Top specific risk signals (encoded |SHAP|)"), width="stretch")

    st.divider()
    shap_sample = bundle["shap_sample"]
    X_raw: pd.DataFrame = shap_sample["X_raw"]
    fatal_shap: np.ndarray = shap_sample["fatal_shap"]
    feature_names: list = bundle["feature_names"]

    d1, d2 = st.columns([1.0, 2.0])
    with d1:
        render_section_heading("SHAP dependence explorer", icon_name="cpu")
        numeric_choice = st.selectbox("Numeric feature", ["speed_limit", "visibility_km", "hour", "vehicles_involved"])
    if numeric_choice in feature_names:
        f_idx = feature_names.index(numeric_choice)
        dep_df = pd.DataFrame(
            {
                numeric_choice: X_raw[numeric_choice].values,
                "SHAP (Fatal risk)": fatal_shap[:, f_idx],
                "Weather": X_raw["weather"].values,
            }
        )
        fig_dep = px.scatter(dep_df, x=numeric_choice, y="SHAP (Fatal risk)", color="Weather", opacity=0.75)
        fig_dep.add_hline(y=0, line_dash="dash", line_color="#64748B")
        with d2:
            st.plotly_chart(
                style_plotly(fig_dep, height=330, title=f"SHAP dependence: {numeric_choice} vs fatal risk"),
                width="stretch",
            )

    st.divider()
    render_section_heading("Inspect local SHAP for a recorded incident", icon_name="search")
    sample_ids = df["accident_id"].head(60).tolist()
    chosen_id = st.selectbox("Incident ID", sample_ids)
    row = df[df["accident_id"] == chosen_id].iloc[0]
    row_payload = {col: row[col] for col in REQUIRED_FEATURE_COLUMNS}
    local_res = predict_single(bundle, row_payload)

    i1, i2 = st.columns([1.0, 1.5])
    with i1:
        st.markdown(
            f"""
            <div class="rp-panel">
                <div class="rp-metric-label">Incident summary</div>
                <p style="margin:6px 0; font-size:0.875rem;">
                    <strong>Actual:</strong> {row['severity']} &middot; <strong>Predicted:</strong> {local_res.predicted_severity}<br/>
                    <strong>Risk score:</strong> {local_res.risk_score}/100 ({local_res.risk_tier})<br/>
                    <strong>Corridor:</strong> {row['corridor']} ({row['speed_limit']} mph)<br/>
                    <strong>Conditions:</strong> {row['weather']}, {row['light_condition']}<br/>
                    <strong>Alcohol:</strong> {row['alcohol_suspected']} &middot; <strong>Vehicles:</strong> {row['vehicles_involved']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with i2:
        lc = pd.DataFrame(local_res.shap_contributions[:8]).iloc[::-1]
        lc["color"] = lc["shap_value"].apply(lambda v: "#EF4444" if v > 0 else "#10B981")
        fig_lc = go.Figure(
            go.Bar(
                x=lc["shap_value"],
                y=lc["feature"] + " = " + lc["value"],
                orientation="h",
                marker_color=lc["color"],
            )
        )
        st.plotly_chart(style_plotly(fig_lc, height=290, title=f"Local SHAP attribution for {chosen_id}"), width="stretch")


# ---------------------------------------------------------------------------
# 6. TRAFFIC ANALYTICS
# ---------------------------------------------------------------------------
def render_traffic_analytics(df: pd.DataFrame) -> None:
    render_page_header(
        "Traffic Analytics",
        "Temporal trends, speed limit impact, and environmental correlations across road surface and lighting.",
        meta_text="Multi-factor correlation",
    )

    t1, t2 = st.columns(2)
    with t1:
        if "timestamp" in df.columns:
            ts_df = df.copy()
            ts_df["year_month"] = pd.to_datetime(ts_df["timestamp"], errors="coerce").dt.to_period("M").astype(str)
            m_grp = ts_df.groupby(["year_month", "severity"]).size().reset_index(name="count").sort_values("year_month")
            fig_m = px.line(
                m_grp,
                x="year_month",
                y="count",
                color="severity",
                color_discrete_map=SEVERITY_COLORS,
                markers=True,
            )
            st.plotly_chart(style_plotly(fig_m, height=340, title="Monthly incident trend by severity"), width="stretch")

    with t2:
        spd_grp = df.groupby(["speed_limit", "severity"]).size().reset_index(name="count")
        fig_spd = px.bar(
            spd_grp,
            x="speed_limit",
            y="count",
            color="severity",
            color_discrete_map=SEVERITY_COLORS,
            barmode="stack",
        )
        st.plotly_chart(style_plotly(fig_spd, height=340, title="Speed limit vs severity volume"), width="stretch")

    b1, b2 = st.columns(2)
    with b1:
        env_piv = (
            df.assign(severe=df["severity"].isin(["Serious", "Fatal"]).astype(int))
            .pivot_table(index="weather", columns="road_surface", values="severe", aggfunc="mean")
            .fillna(0)
            * 100
        )
        fig_env = px.imshow(
            env_piv,
            color_continuous_scale="OrRd",
            text_auto=".1f",
            aspect="auto",
            labels=dict(color="Severe %"),
        )
        st.plotly_chart(style_plotly(fig_env, height=350, title="Weather x road surface severe crash rate (%)"), width="stretch")

    with b2:
        td_grp = (
            df.groupby(["traffic_density", "light_condition"])
            .agg(fatal_rate=("severity", lambda s: 100.0 * (s == "Fatal").mean()))
            .reset_index()
        )
        fig_td = px.bar(
            td_grp,
            x="traffic_density",
            y="fatal_rate",
            color="light_condition",
            barmode="group",
            labels={"fatal_rate": "Fatal rate (%)", "traffic_density": "Traffic density"},
        )
        st.plotly_chart(style_plotly(fig_td, height=350, title="Traffic density x lighting fatality rate (%)"), width="stretch")


# ---------------------------------------------------------------------------
# 7. MODEL EVALUATION
# ---------------------------------------------------------------------------
def render_model_evaluation(bundle: dict) -> None:
    render_page_header(
        "Model Evaluation",
        "Held-out test set comparison across XGBoost, Random Forest, and Logistic Regression.",
        meta_text=f"Test set N={bundle['n_test']:,}",
    )

    metrics_dict = bundle["metrics"]
    rows = []
    for name, m in metrics_dict.items():
        rows.append(
            {
                "Model": name,
                "Accuracy": m["accuracy"],
                "Macro Precision": m["precision_macro"],
                "Macro Recall": m["recall_macro"],
                "Macro F1": m["f1_macro"],
                "Weighted F1": m["f1_weighted"],
                "ROC-AUC (OVR)": m["roc_auc_ovr"],
            }
        )
    bench_df = pd.DataFrame(rows)
    st.dataframe(
        bench_df.style.highlight_max(
            subset=bench_df.columns[1:],
            props="background-color: #1E3A5F; color: #F8FAFC; font-weight: 600;",
        ),
        width="stretch",
        hide_index=True,
    )

    melted = bench_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig_bench = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        color_discrete_sequence=[ACCENT_PRIMARY, "#10B981", ACCENT_SECONDARY],
    )
    fig_bench.update_yaxes(range=[0, 1.05])
    st.plotly_chart(style_plotly(fig_bench, height=330, title="Multi-model benchmark comparison"), width="stretch")

    st.divider()
    selected_model = st.selectbox("Inspect model", list(metrics_dict.keys()), index=0)
    m = metrics_dict[selected_model]

    c1, c2 = st.columns(2)
    with c1:
        cm = np.array(m["confusion_matrix"])
        fig_cm = px.imshow(
            cm,
            x=SEVERITY_CLASSES,
            y=SEVERITY_CLASSES,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted label", y="True label", color="Count"),
        )
        st.plotly_chart(style_plotly(fig_cm, height=350, title=f"{selected_model} — confusion matrix"), width="stretch")

    with c2:
        fig_roc = go.Figure()
        for cls_name, curve in m["roc_curves"].items():
            fig_roc.add_trace(
                go.Scatter(
                    x=curve["fpr"],
                    y=curve["tpr"],
                    mode="lines",
                    name=f"{cls_name} (AUC = {curve['auc']:.3f})",
                    line=dict(color=SEVERITY_COLORS.get(cls_name, ACCENT_PRIMARY), width=2.5),
                )
            )
        fig_roc.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline", line=dict(dash="dash", color="#64748B"))
        )
        fig_roc.update_xaxes(title="False positive rate")
        fig_roc.update_yaxes(title="True positive rate")
        fig_roc = style_plotly(fig_roc, height=350, title=f"{selected_model} — multi-class ROC curves")
        fig_roc.update_layout(legend=dict(x=0.98, y=0.04, xanchor="right", yanchor="bottom"))
        st.plotly_chart(fig_roc, width="stretch")

    per_cls_df = (
        pd.DataFrame.from_dict(m["per_class"], orient="index")
        .reset_index()
        .rename(columns={"index": "Severity class"})
    )
    render_section_heading("Per-class classification report", icon_name="award")
    st.dataframe(per_cls_df, width="stretch", hide_index=True)

    st.download_button(
        "Download model evaluation report (JSON)",
        data=json.dumps(metrics_dict, indent=2),
        file_name="roadside_pro_model_evaluation.json",
        mime="application/json",
    )


# ---------------------------------------------------------------------------
# 8. DATASET MANAGEMENT
# ---------------------------------------------------------------------------
def render_dataset_management(df: pd.DataFrame, bundle: dict) -> None:
    render_page_header(
        "Dataset Management",
        "Upload custom CSV datasets, validate required schema columns, audit data quality, and retrain ML models.",
        meta_text="Pipeline & retraining",
    )

    missing_total = int(df.isna().sum().sum())
    trained_short = str(bundle.get("trained_at", ""))[:19].replace("T", " ")

    render_metric_strip(
        [
            {"label": "Active rows", "value": f"{len(df):,}", "delta": "Loaded in memory", "color": "#94A3B8"},
            {"label": "Columns", "value": f"{df.shape[1]}", "delta": "Features + target", "color": "#94A3B8"},
            {"label": "Missing cells", "value": f"{missing_total:,}", "delta": "Handled by imputer", "color": "#10B981" if missing_total == 0 else "#F59E0B"},
            {"label": "Last trained (UTC)", "value": trained_short, "delta": f"Test N={bundle['n_test']:,}", "color": "#94A3B8"},
        ]
    )

    up_col, tpl_col = st.columns([1.4, 1.0])
    with up_col:
        render_section_heading("Upload custom accident CSV", icon_name="upload")
        uploaded_file = st.file_uploader("Select CSV matching the Roadside Pro schema", type=["csv"])
        if uploaded_file is not None:
            try:
                raw_df = pd.read_csv(uploaded_file)
                st.caption(f"Previewing {uploaded_file.name} ({len(raw_df):,} rows x {raw_df.shape[1]} columns)")
                st.dataframe(raw_df.head(5), width="stretch", hide_index=True)
                if st.button("Validate & retrain models", type="primary"):
                    with st.spinner("Validating schema and retraining XGBoost, Random Forest, Logistic Regression, and SHAP..."):
                        ok, issues, cleaned, new_bundle = upload_and_retrain(
                            raw_df,
                            uploaded_file.name,
                            token=st.session_state.get("clerk_token"),
                        )
                    if not ok:
                        for err in issues:
                            st.error(err)
                    else:
                        for warn in issues:
                            st.warning(warn)
                        st.success(
                            f"Dataset activated ({len(cleaned):,} rows). XGBoost accuracy: {new_bundle['metrics']['XGBoost']['accuracy']*100:.1f}%"
                        )
                        _refresh_state()
            except Exception as exc:
                st.error(f"Could not read CSV file: {exc}")

    with tpl_col:
        render_section_heading("Dataset utilities", icon_name="database")
        st.caption("Required columns: " + ", ".join(REQUIRED_FEATURE_COLUMNS + ["severity"]))
        st.download_button(
            "Download sample template CSV",
            data=df.head(100).to_csv(index=False),
            file_name="roadside_pro_template.csv",
            mime="text/csv",
            width="stretch",
        )
        if st.button("Reset to default dataset (3,600 rows)", width="stretch"):
            with st.spinner("Regenerating 3,600-row dataset and retraining models..."):
                reset_to_default_dataset(token=st.session_state.get("clerk_token"))
            st.success("Default dataset restored and models retrained.")
            _refresh_state()

    st.divider()
    render_section_heading("Data quality and schema audit", icon_name="database")
    audit_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Dtype": [str(df[c].dtype) for c in df.columns],
            "Missing": [int(df[c].isna().sum()) for c in df.columns],
            "Unique values": [int(df[c].nunique()) for c in df.columns],
            "Sample value": [str(df[c].dropna().iloc[0]) if not df[c].dropna().empty else "" for c in df.columns],
        }
    )
    st.dataframe(audit_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# AUTHENTICATION GATE (CLERK)
# ---------------------------------------------------------------------------
def _handle_clerk_callback() -> None:
    params = st.query_params
    if params.get("logged_out"):
        st.session_state.pop("clerk_token", None)
        st.session_state.pop("clerk_user", None)
        st.query_params.clear()
        return

    incoming_token = params.get("clerk_token")
    if incoming_token:
        ok, user = verify_clerk_session_token(str(incoming_token))
        st.query_params.clear()
        if ok and user:
            st.session_state["clerk_token"] = str(incoming_token)
            st.session_state["clerk_user"] = user
        else:
            st.session_state["auth_error"] = "Your Clerk session could not be verified. Please sign in again."


def render_auth_gate() -> None:
    import base64

    logo_path = ROOT_DIR / "assets" / "roadside_pro_logo.png"
    logo_html = ""
    if logo_path.exists():
        b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        logo_html = (
            f'<img src="data:image/png;base64,{b64}" alt="Roadside Pro" '
            f'style="height: 46px; width: auto; display: block; margin: 0 auto 14px auto;" />'
        )

    if st.session_state.get("auth_error"):
        st.error(st.session_state.pop("auth_error"))

    check_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" '
        'fill="none" stroke="#3B82F6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        'style="flex-shrink:0; margin-top:2px;"><polyline points="20 6 9 17 4 12"/></svg>'
    )

    api_online, _ = check_api_health(timeout=0.8)
    if api_online:
        actions_html = f"""
            <div class="rp-auth-actions">
                <a href="{API_BASE_URL}/auth/login?mode=sign-in" target="_self" class="rp-btn-primary">Sign in</a>
                <a href="{API_BASE_URL}/auth/login?mode=sign-up" target="_self" class="rp-btn-secondary">Create account</a>
            </div>
        """
    else:
        actions_html = ""

    st.markdown(
        f"""
        <style>
        div[data-testid="stToolbar"] {{ display: none; }}
        .rp-auth-shell {{
            min-height: {'76vh' if api_online else '28vh'};
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 16px;
        }}
        .rp-auth-card {{
            width: 100%;
            max-width: 420px;
            background-color: #121826;
            border: 1px solid #232D42;
            border-radius: 10px;
            padding: 32px 28px 26px 28px;
        }}
        .rp-auth-tagline {{
            text-align: center;
            font-size: 0.875rem;
            color: #94A3B8;
            margin: 0 0 22px 0;
            line-height: 1.45;
        }}
        .rp-auth-divider {{
            height: 1px;
            background-color: #232D42;
            margin: 0 0 18px 0;
        }}
        .rp-auth-features {{
            list-style: none;
            padding: 0;
            margin: 0 0 24px 0;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }}
        .rp-auth-features li {{
            display: flex;
            align-items: flex-start;
            gap: 10px;
            font-size: 0.835rem;
            color: #CBD5E1;
            line-height: 1.4;
        }}
        .rp-auth-actions {{
            display: flex;
            flex-direction: column;
            gap: 10px;
        }}
        .rp-btn-primary {{
            display: flex;
            align-items: center;
            justify-content: center;
            width: 100%;
            min-height: 42px;
            background-color: #2563EB;
            color: #FFFFFF !important;
            border: 1px solid #3B82F6;
            border-radius: 6px;
            font-weight: 500;
            font-size: 0.875rem;
            text-decoration: none !important;
            transition: background-color 0.15s ease;
        }}
        .rp-btn-primary:hover {{
            background-color: #1D4ED8;
        }}
        .rp-btn-secondary {{
            display: flex;
            align-items: center;
            justify-content: center;
            width: 100%;
            min-height: 42px;
            background-color: #161E2E;
            color: #F1F5F9 !important;
            border: 1px solid #232D42;
            border-radius: 6px;
            font-weight: 500;
            font-size: 0.875rem;
            text-decoration: none !important;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        .rp-btn-secondary:hover {{
            background-color: #1D273B;
            border-color: #3B4C6B;
        }}
        .rp-auth-footer {{
            text-align: center;
            font-size: 0.75rem;
            color: #64748B;
            margin-top: 18px;
        }}
        </style>
        <div class="rp-auth-shell">
            <div class="rp-auth-card">
                {logo_html}
                <p class="rp-auth-tagline">Road Accident Severity Prediction &amp; Smart Traffic Analytics</p>
                <div class="rp-auth-divider"></div>
                <ul class="rp-auth-features">
                    <li>{check_svg}<span>Real-time XGBoost severity &amp; 0–100 risk scoring</span></li>
                    <li>{check_svg}<span>DBSCAN spatial hotspot detection &amp; GIS mapping</span></li>
                    <li>{check_svg}<span>TreeSHAP explainability &amp; multi-model evaluation</span></li>
                </ul>
                {actions_html}
                <div class="rp-auth-footer">Protected by Clerk authentication</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not api_online:
        _, form_col, _ = st.columns([1.0, 1.35, 1.0])
        with form_col:
            auth_mode = st.radio("Account action", ["Sign in", "Create account"], horizontal=True, label_visibility="collapsed")
            with st.form("cloud_clerk_auth_form"):
                full_name = st.text_input("Full name", placeholder="Alex Rivera") if auth_mode == "Create account" else ""
                email = st.text_input("Email address", placeholder="you@example.com")
                password = st.text_input("Password", type="password", placeholder="Minimum 8 characters")
                submitted = st.form_submit_button(auth_mode, type="primary", width="stretch")

            if submitted:
                if not email or len(password) < 8:
                    st.error("Enter a valid email address and a password of at least 8 characters.")
                else:
                    if auth_mode == "Create account":
                        ok, msg, token = clerk_sign_up_user(full_name, email, password)
                    else:
                        ok, msg, token = clerk_sign_in_with_password(email, password)
                    if ok and token:
                        claims = verify_clerk_token(token)
                        profile = fetch_clerk_user_profile(str(claims.get("sub", "")))
                        st.session_state["clerk_token"] = token
                        st.session_state["clerk_user"] = profile
                        st.rerun()
                    else:
                        st.error(msg)


# ---------------------------------------------------------------------------
# MAIN APP ROUTER
# ---------------------------------------------------------------------------
def main() -> None:
    _handle_clerk_callback()
    auth_cfg = get_auth_config()
    auth_enabled = bool(auth_cfg.get("enabled"))

    if auth_enabled and not st.session_state.get("clerk_user"):
        render_auth_gate()
        return

    df = load_cached_data()
    bundle = load_cached_bundle(df)
    hotspots_df = load_cached_hotspots(df)
    api_online, _ = check_api_health()

    with st.sidebar:
        logo_path = ROOT_DIR / "assets" / "roadside_pro_logo.png"
        if logo_path.exists():
            st.image(str(logo_path), width=210)
            st.markdown(
                '<div style="font-size: 0.78rem; color: #94A3B8; padding-bottom: 12px; border-bottom: 1px solid #232D42; margin-bottom: 12px;">Traffic Analytics &amp; Severity AI</div>',
                unsafe_allow_html=True,
            )
        else:
            brand_icon = svg_icon("activity", size=18, color="#3B82F6")
            st.markdown(
                f"""
                <div style="padding: 6px 4px 14px 4px; border-bottom: 1px solid #232D42; margin-bottom: 12px;">
                    <div style="display:flex; align-items:center; gap:8px; font-size: 1.15rem; font-weight: 600; color: #F1F5F9;">
                        {brand_icon}<span>Roadside Pro</span>
                    </div>
                    <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 4px;">
                        Traffic Analytics & Severity AI
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        selected_screen = st.radio(
            "Navigation",
            SCREENS,
            label_visibility="collapsed",
        )

        st.markdown("---")
        clerk_user = st.session_state.get("clerk_user")
        if auth_enabled and clerk_user:
            user_name = clerk_user.get("name") or "Signed in"
            user_email = clerk_user.get("email") or clerk_user.get("id", "")
            st.markdown(
                f"""
                <div class="rp-panel" style="padding: 10px 12px; margin-bottom: 10px;">
                    <div style="font-size: 0.75rem; color: #94A3B8;">Signed in as</div>
                    <div style="font-size: 0.85rem; font-weight: 600; color: #F1F5F9; margin-top: 2px;">{user_name}</div>
                    <div style="font-size: 0.74rem; color: #94A3B8; word-break: break-all;">{user_email}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if api_online:
                st.markdown(
                    f'<a href="{API_BASE_URL}/auth/logout" target="_self" '
                    f'style="display:flex;align-items:center;justify-content:center;width:100%;min-height:38px;'
                    f'background:#161E2E;color:#F1F5F9;border:1px solid #232D42;border-radius:6px;'
                    f'font-weight:500;font-size:0.84rem;text-decoration:none;margin-bottom:12px;">Sign out</a>',
                    unsafe_allow_html=True,
                )
            elif st.button("Sign out", width="stretch"):
                st.session_state.pop("clerk_token", None)
                st.session_state.pop("clerk_user", None)
                st.rerun()

    if selected_screen == "Command Center":
        render_command_center(df, bundle, hotspots_df)
    elif selected_screen == "Accident Explorer":
        render_accident_explorer(df)
    elif selected_screen == "Risk Prediction":
        render_risk_prediction(df, bundle)
    elif selected_screen == "Interactive GIS Map":
        render_interactive_gis_map(df)
    elif selected_screen == "SHAP Explainable AI":
        render_shap_explainability(df, bundle)
    elif selected_screen == "Traffic Analytics":
        render_traffic_analytics(df)
    elif selected_screen == "Model Evaluation":
        render_model_evaluation(bundle)
    elif selected_screen == "Dataset Management":
        render_dataset_management(df, bundle)


if __name__ == "__main__":
    main()
