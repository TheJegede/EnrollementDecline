"""Enrollment Decline & Demographic Shift AI System — entrypoint.

Page 1: Executive Overview. Other pages live in pages/.
"""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils import OUTPUT_DIR, answered_questions, expected_enrollment

st.set_page_config(
    page_title="Enrollment AI System",
    page_icon=":bar_chart:",
    layout="wide",
)

st.title("Enrollment Decline & Demographic Shift AI System")
st.caption(
    "Portfolio POC — three integrated AI modules for higher education enrollment management"
)

# ── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data
def _load_all():
    fc = lp = yp = ev = fm = None
    try:
        fc = pd.read_csv(OUTPUT_DIR / "forecasts.csv")
    except Exception:
        pass
    try:
        lp = pd.read_csv(OUTPUT_DIR / "lead_predictions.csv")
    except Exception:
        pass
    try:
        yp = pd.read_csv(OUTPUT_DIR / "yield_predictions.csv")
    except Exception:
        pass
    try:
        ev = pd.read_csv(OUTPUT_DIR / "rag_eval_raw.csv")
    except Exception:
        pass
    try:
        fm = json.loads((OUTPUT_DIR / "forecast_metrics.json").read_text())
    except Exception:
        pass
    return fc, lp, yp, ev, fm


forecasts, lead_pred, yield_pred, rag_eval, forecast_metrics = _load_all()

# ── KPI row ───────────────────────────────────────────────────────────────────

col1, col2, col3, col4 = st.columns(4)

# KPI 1 — Enrollment forecast 2030 vs last actual year
if forecasts is not None:
    enroll = forecasts[forecasts["series"] == "total_enrollment"]
    yhat_2030 = enroll[enroll["year"] == 2030]["yhat"].values
    hist = enroll[enroll["actual"].notna()]
    last_val = hist["actual"].iloc[-1] if len(hist) else None
    last_yr = int(hist["year"].iloc[-1]) if len(hist) else None

    if last_val and yhat_2030.size:
        pct = (yhat_2030[0] - last_val) / last_val * 100
        col1.metric(
            "US Enrollment Forecast 2030",
            f"{yhat_2030[0] / 1e6:.1f}M",
            delta=f"{pct:+.1f}% vs {last_yr}",
        )
    else:
        col1.metric("US Enrollment Forecast 2030", "—")
else:
    col1.metric("US Enrollment Forecast 2030", "—")

# KPI 2 — High-priority leads (score ≥ 50)
if lead_pred is not None:
    high_pri = (lead_pred["lead_score"] >= 50).sum()
    total = len(lead_pred)
    col2.metric(
        "High-Priority Leads (score ≥ 50)",
        f"{high_pri:,}",
        delta=f"{high_pri / total:.1%} of {total:,} leads",
    )
else:
    col2.metric("High-Priority Leads", "—")

# KPI 3 — Predicted enrolling class
if yield_pred is not None:
    pred_class = expected_enrollment(yield_pred["yield_probability"])
    admits = len(yield_pred)
    col3.metric(
        "Expected Enrollments",
        f"{pred_class:,}",
        delta=f"{pred_class / admits:.1%} of {admits:,} admits",
        help="Sum of every admit's enrollment probability.",
    )
else:
    col3.metric("Expected Enrollments", "—")

# KPI 4 — Chatbot answer rate
if rag_eval is not None:
    answered = answered_questions(rag_eval)
    col4.metric(
        "Chatbot Answer Rate",
        f"{answered.mean():.0%}",
        delta=f"{answered.sum()}/{len(answered)} answerable questions",
        help="Gave an answer. Whether the answers are correct has not been scored.",
    )
else:
    col4.metric("Chatbot Answer Rate", "—")

st.divider()

# ── Main charts ───────────────────────────────────────────────────────────────

left, right = st.columns([1, 1], gap="large")

# Left — Enrollment funnel
with left:
    st.subheader("Enrollment Funnel")
    st.caption("Synthetic 50k-applicant cohort — all stages")

    if lead_pred is not None and yield_pred is not None:
        n_leads = len(lead_pred)
        n_applied = int(lead_pred["inquired_to_applied"].sum())
        n_admits = len(yield_pred)
        n_enrolled = int(yield_pred["admit_to_enroll"].sum())

        funnel_fig = go.Figure(go.Funnel(
            y=["Leads", "Applicants", "Admits", "Enrolled"],
            x=[n_leads, n_applied, n_admits, n_enrolled],
            textposition="inside",
            textinfo="value+percent initial",
            marker=dict(color=["#1d4ed8", "#2563eb", "#3b82f6", "#60a5fa"]),
            connector=dict(line=dict(color="#cbd5e1", width=2)),
        ))
        funnel_fig.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(size=13),
        )
        st.plotly_chart(funnel_fig, use_container_width=True)

        fcols = st.columns(3)
        fcols[0].metric("Inquiry→Apply rate", f"{n_applied / n_leads:.1%}")
        fcols[1].metric("Apply→Admit rate", f"{n_admits / n_applied:.1%}")
        fcols[2].metric("Admit→Enroll rate", f"{n_enrolled / n_admits:.1%}")
    else:
        st.info("Run notebooks 03 and 04 to populate funnel data.")

# Right — Demographic shift
with right:
    st.subheader("Demographic Enrollment Shift")
    st.caption("Straight-line trend from 2018–2022 to 2035. Bars show how far the answer moves with the years used.")

    if forecasts is not None and forecast_metrics is not None:
        race = forecasts[forecasts["series"] == "race_enrollment"].copy()
        GROUPS = ["White", "Black", "Hispanic", "Asian", "TwoOrMore"]
        race = race[race["segment"].isin(GROUPS)]

        last_actual_yr = int(race.dropna(subset=["actual"])["year"].max())
        proj_yr = 2035

        change = forecast_metrics["race_change_2022_to_2035_pct"]
        shift_df = pd.DataFrame(
            [{"segment": g, **change[g]} for g in GROUPS]
        ).sort_values("trend")

        colors = ["#dc2626" if v < 0 else "#16a34a" for v in shift_df["trend"]]
        shift_fig = go.Figure(go.Bar(
            x=shift_df["trend"],
            y=[f"{g} ({v:+.0f}%)" for g, v in zip(shift_df["segment"], shift_df["trend"])],
            orientation="h",
            marker_color=colors,
            error_x=dict(
                type="data",
                symmetric=False,
                array=shift_df["high"] - shift_df["trend"],
                arrayminus=shift_df["trend"] - shift_df["low"],
            ),
        ))
        shift_fig.update_layout(
            height=340,
            margin=dict(l=10, r=60, t=10, b=30),
            xaxis=dict(title=f"% change {last_actual_yr}→{proj_yr}", zeroline=True),
            yaxis=dict(title=""),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(size=13),
        )
        st.plotly_chart(shift_fig, use_container_width=True)
        st.caption(
            "An illustration, not a forecast: it extends five years of data, "
            "including the pandemic, for thirteen more."
        )
    else:
        st.info("Run notebook 02 to populate forecast data.")

st.divider()

# ── Module quick links ────────────────────────────────────────────────────────

st.subheader("Modules")
m1, m2, m3, m4, m5 = st.columns(5)

def _module_card(col, icon, title, description, page_label):
    col.markdown(
        f"""
**{icon} {title}**

{description}

*→ [{page_label}]({page_label})*
""",
        unsafe_allow_html=False,
    )

with m1:
    st.markdown("**📈 Forecasting**")
    st.markdown(
        "US enrollment projected to 2035 from actual NCES data, "
        "with uncertainty ranges and benchmark models."
    )
    st.page_link("pages/1_Forecasting.py", label="Open Forecasting →")

with m2:
    st.markdown("**🎯 Lead Scoring**")
    st.markdown(
        "XGBoost classifier ranking 50k leads by inquiry-to-application "
        "probability. Top-3 SHAP per lead."
    )
    st.page_link("pages/2_Lead_Scoring.py", label="Open Lead Scoring →")

with m3:
    st.markdown("**🎓 Yield Prediction**")
    st.markdown(
        "XGBoost yield model on 8.9k admits. SMOTE + Platt calibration. "
        "Class size forecasting."
    )
    st.page_link("pages/3_Yield_Prediction.py", label="Open Yield Prediction →")

with m4:
    st.markdown("**💬 Chatbot**")
    st.markdown(
        "RAG chatbot over public admissions corpus. Groq + ChromaDB. "
        "5/5 trick question refusal."
    )
    st.page_link("pages/4_Chatbot.py", label="Open Chatbot →")

with m5:
    st.markdown("**⚖️ Model Performance**")
    st.markdown(
        "ROC-AUC, F1, calibration curves. Demographic parity + disparate "
        "impact audit across 4 protected groups."
    )
    st.page_link("pages/5_Model_Performance.py", label="Open Performance →")

st.divider()

# ── System summary ────────────────────────────────────────────────────────────

with st.expander("System overview", expanded=False):
    st.markdown("""
| Module | Model | Key metric |
|--------|-------|-----------|
| Demographic Forecasting | Damped trend | MAPE = 2.2% on 2018–2023 (repeating the last value: 3.6%) |
| Lead Scoring | XGBoost + LR | ROC-AUC = 0.665 (LR), F1 = 0.231 (LR) |
| Yield Prediction | XGBoost + LR | ROC-AUC = 0.713 (LR), F1 = 0.466 (LR) |
| RAG Chatbot | Groq llama-3.1-8b | Trick refusal 5/5 · mean latency 5.2s |

**Data:** NCES Digest tables + IPEDS 2018–2022 + 50k synthetic applicants + public admissions corpus (250 pages, 1,783 chunks).

**Bias audit:** Lead model `first_gen_flag` DI = 0.74 → a 0.47 cutoff for first-gen applicants closes the gap on the test set (2.6pp → 0.1pp). It is not applied to the scores shown here. Yield model `income_band` flagged as causal (not proxy bias) — no mitigation applied.

**Stack:** Python · Streamlit · XGBoost · sentence-transformers · ChromaDB · Groq · statsmodels · Prophet
""")
