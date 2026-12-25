"""Demographic forecasting dashboard page — Phase 2."""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils import OUTPUT_DIR

st.set_page_config(
    page_title="Forecasting",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
)
st.title("Demographic Forecasting")
st.caption("US enrollment and high school graduates to 2035, from actual NCES data")


@st.cache_data
def load_forecasts() -> pd.DataFrame:
    path = OUTPUT_DIR / "forecasts.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


df = load_forecasts()

if df.empty:
    st.warning("forecasts.csv not found. Run `notebooks/02_demographic_forecasting.ipynb` first.")
    st.stop()

# ── Sidebar controls ────────────────────────────────────────────────────────
st.sidebar.header("Controls")
series_options = {
    "Total Enrollment": "total_enrollment",
    "High School Graduates": "hs_graduates",
    "Race/Ethnicity Breakdown": "race_enrollment",
}
selected_label = st.sidebar.selectbox("Series", list(series_options.keys()))
selected_series = series_options[selected_label]

ci_level = st.sidebar.radio("Confidence Interval", ["80%", "95%", "Both", "None"], index=0)
show_benchmarks = st.sidebar.checkbox("Show benchmark models (SARIMA, Prophet)")

train_end = 2017
test_end = 2023

# ── Main chart ───────────────────────────────────────────────────────────────
if selected_series in ("total_enrollment", "hs_graduates"):
    sub = df[df["series"] == selected_series].copy()
    unit = 1e6
    ylabel = "Millions"
    title_map = {
        "total_enrollment": "Total Fall Enrollment in Degree-Granting Institutions",
        "hs_graduates": "US High School Graduates",
    }
    title = title_map[selected_series]

    fig = go.Figure()

    # Forecast bands and line, split where the model is refitted with 2018–2023 data
    for years, label, dash in [
        (sub["year"].between(train_end + 1, test_end), "Test prediction (trained to 2017)", "dot"),
        (sub["year"] > test_end, "Forecast (trained to 2023)", "solid"),
    ]:
        part = sub[years]
        for ci, opacity in [("95", 0.12), ("80", 0.22)]:
            if ci_level in (f"{ci}%", "Both"):
                fig.add_trace(go.Scatter(
                    x=pd.concat([part["year"], part["year"][::-1]]),
                    y=pd.concat([part[f"upper_{ci}"], part[f"lower_{ci}"][::-1]]) / unit,
                    mode="lines",
                    fill="toself",
                    fillcolor="#2563eb",
                    opacity=opacity,
                    line=dict(width=0),
                    name=f"{ci}% range",
                    legendgroup=ci,
                    showlegend=dash == "solid",
                    hoverinfo="skip",
                ))
        fig.add_trace(go.Scatter(
            x=part["year"], y=part["yhat"] / unit, mode="lines", name=label,
            line=dict(color="#2563eb", width=2, dash=dash),
        ))
        if show_benchmarks:
            for model, color in [("sarima", "#dc2626"), ("prophet", "#d97706")]:
                fig.add_trace(go.Scatter(
                    x=part["year"], y=part[f"{model}_yhat"] / unit, mode="lines",
                    name={"sarima": "SARIMA", "prophet": "Prophet"}[model],
                    legendgroup=model, showlegend=dash == "solid",
                    line=dict(color=color, width=1.5, dash="dash"),
                ))

    nces = sub.dropna(subset=["nces_projection"])
    if len(nces):
        fig.add_trace(go.Scatter(
            x=nces["year"], y=nces["nces_projection"] / unit, mode="lines",
            name="NCES projection", line=dict(color="#16a34a", width=2, dash="dash"),
        ))

    # Actual values
    actual_sub = sub.dropna(subset=["actual"])
    fig.add_trace(go.Scatter(
        x=actual_sub["year"],
        y=actual_sub["actual"] / unit,
        mode="lines+markers",
        name="Actual",
        line=dict(color="black", width=2),
        marker=dict(size=5),
    ))

    # Vertical reference lines
    for x_val, label, dash in [
        (train_end, "Train/Test split", "dot"),
        (test_end, "Forecast start", "dash"),
    ]:
        fig.add_vline(x=x_val, line_dash=dash, line_color="gray", opacity=0.6,
                      annotation_text=label, annotation_position="top right",
                      annotation_font_size=10)

    fig.update_layout(
        title=f"{title} — 1980–2035",
        xaxis_title="Year",
        yaxis_title=ylabel,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Key metrics ─────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    last_actual = sub.dropna(subset=["actual"])["actual"].iloc[-1]
    last_year = int(sub.dropna(subset=["actual"])["year"].iloc[-1])

    end = sub[sub["year"] == 2035].iloc[0]
    col1.metric(f"Last Actual ({last_year})", f"{last_actual/1e6:.2f}M")
    col2.metric("Forecast 2035", f"{end['yhat']/1e6:.2f}M")
    col3.metric("80% range, 2035", f"{end['lower_80']/1e6:.1f}–{end['upper_80']/1e6:.1f}M")
    if len(nces):
        col4.metric(
            f"NCES projection {int(nces['year'].iloc[-1])}",
            f"{nces['nces_projection'].iloc[-1]/1e6:.2f}M",
        )

    metrics_path = OUTPUT_DIR / "forecast_metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())[selected_series]
        st.subheader("How accurate is it?")
        st.dataframe(
            pd.DataFrame(
                [
                    ("Damped trend (used here)", m["damped_trend_mape"], m["damped_trend_backtest_mape"]),
                    ("Repeat the last value", m["repeat_last_mape"], m["repeat_last_backtest_mape"]),
                    ("SARIMA", m["sarima_mape"], m["sarima_backtest_mape"]),
                    ("Prophet", m["prophet_mape"], None),
                ],
                columns=["Model", "Error 2018–2023 (%)", "Average error, 27 start years (%)"],
            ).style.format("{:.1f}", na_rep="—", subset=["Error 2018–2023 (%)", "Average error, 27 start years (%)"]),
            hide_index=True,
        )
        st.caption(
            "Mean absolute percentage error over six years ahead. The trend settings were "
            "chosen on the 27-start-year test for total enrollment, which includes 2018–2023, "
            "so its scores are slightly flattering. The model extends recent enrollment and "
            "does not account for the falling number of high school graduates."
        )
    if selected_series == "hs_graduates":
        st.caption("NCES counted graduates in 2019 and 2023 and estimated 2018 and 2020–2022.")

# ── Race/Ethnicity view ─────────────────────────────────────────────────────
else:
    race_sub = df[df["series"] == "race_enrollment"].copy()
    race_groups = sorted(race_sub["segment"].unique())

    selected_groups = st.sidebar.multiselect(
        "Race/Ethnicity Groups",
        race_groups,
        default=["White", "Hispanic", "Black", "Asian"],
    )

    if not selected_groups:
        st.info("Select at least one group in the sidebar.")
        st.stop()

    fig = go.Figure()
    colors = [
        "#2563eb", "#dc2626", "#16a34a", "#d97706",
        "#7c3aed", "#db2777", "#0891b2", "#65a30d", "#9a3412",
    ]

    for i, group in enumerate(selected_groups):
        g = race_sub[race_sub["segment"] == group]
        color = colors[i % len(colors)]

        # Actual points
        actuals_g = g.dropna(subset=["actual"])
        fig.add_trace(go.Scatter(
            x=actuals_g["year"],
            y=actuals_g["actual"] / 1e6,
            mode="markers",
            name=f"{group} (actual)",
            marker=dict(color=color, size=8),
        ))

        # Straight-line trend
        fig.add_trace(go.Scatter(
            x=g["year"],
            y=g["yhat"] / 1e6,
            mode="lines",
            name=f"{group} (trend)",
            line=dict(color=color, width=1.5, dash="dash"),
            opacity=0.7,
            showlegend=False,
        ))

    fig.add_vline(x=2022, line_dash="dot", line_color="gray", opacity=0.5,
                  annotation_text="Last IPEDS data", annotation_font_size=9)
    fig.update_layout(
        title="Enrollment by Race/Ethnicity — IPEDS EFFY 2018–2022 + Linear Projections",
        xaxis_title="Year",
        yaxis_title="Enrollment (millions)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Race projections use linear trend extrapolation from 5 data points (2018–2022). "
        "Not suitable for precise forecasting — treat as directional signal only. "
        "For deeper demographic projections, integrate Census Bureau population projections."
    )

    # Composition table 2018 vs 2022
    st.subheader("Enrollment Composition: 2018 vs 2022")
    r18 = race_sub[race_sub["year"] == 2018].set_index("segment")["actual"]
    r22 = race_sub[race_sub["year"] == 2022].set_index("segment")["actual"]
    comp = pd.DataFrame({"2018": r18, "2022": r22}).dropna()
    comp["Change"] = comp["2022"] - comp["2018"]
    comp["Change %"] = ((comp["2022"] - comp["2018"]) / comp["2018"] * 100).round(1)
    comp = comp.sort_values("Change", ascending=False)
    comp = comp.map(lambda x: f"{x:,.0f}" if isinstance(x, float) and abs(x) >= 1 else x)
    st.dataframe(comp, use_container_width=True)
