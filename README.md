# Enrollment Decline & Demographic Shift AI System

> **Three integrated AI modules** helping higher education institutions navigate structural enrollment decline driven by demographic shifts and the 2025 demographic cliff.

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39-FF4B4B.svg)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**[Live Dashboard →] is (https://enrollementdecline.streamlit.app/)*

---

## The Problem

US colleges are losing students. Fall enrollment fell from 21.0 million in 2010 to 19.0 million in 2023, and NCES projects that high school graduates will peak at 3.87 million in 2025 and drop to 3.58 million by 2032. The mix is changing too: from 2018 to 2023, White enrollment fell 11% while Hispanic enrollment grew 10%.

This project builds a proof-of-concept AI system demonstrating how enrollment management teams can respond: forecast demand by segment, prioritize outreach to the highest-yield leads, and deploy a 24/7 chatbot to handle admissions inquiries at scale.

---

## Architecture

```
NCES / IPEDS data ──► src/forecasting.py ────────────────────────────┐
                      Damped trend + benchmarks → 2035 projections   │
                                                                      ▼
data/synthetic/    ──► src/lead_model.py  ──► models/lead_scoring.pkl ► streamlit_app.py
applicants.csv     ──► src/yield_model.py ──► models/yield_pred.pkl  ► pages/ (5 views)
                           └── SHAP explanations ──► *_predictions.csv
                                                                      ▲
data/corpus/       ──► src/rag/ingest.py  ──► data/vector_db/        │
(250 ASU pages)        ChromaDB 1783 chunks                          │
                   ──► src/rag/retrieval.py + generation.py (Groq) ──┘
```

---

## Modules

### Module 1 — Demographic Forecasting

Projects national college enrollment and high school graduates to 2035, with illustrative trends by race/ethnicity.

| | |
|--|--|
| **Model** | Damped trend: the average change over the last three years, fading by 20% a year |
| **Benchmarks** | Repeating the last value, SARIMA, Prophet |
| **Data** | NCES actual enrollment 1980–2023 |
| **Output** | `data/output/forecasts.csv` with 80% and 95% ranges, `forecast_metrics.json` |
| **Forecast** | About 19.1M students in 2035, 80% range 14.5M–23.6M |

| Error (MAPE) on total enrollment | 2018–2023, trained to 2017 | Average over 27 start years |
|---|---|---|
| **Damped trend** | **2.2%** | **5.0%** |
| Repeat the last value | 3.6% | 5.6% |
| SARIMA | 7.5% | 5.9% |
| Prophet | 17.1% | not run |

**How to read this:**
- The gain over repeating the last value is modest, and the range is wide.
- The trend settings were chosen on the 27-start-year test, which includes 2018–2023, so both scores are slightly flattering.
- The model extends recent enrollment. It does not account for the coming drop in high school graduates, which NCES projects separately (shown on the dashboard).

**Race/ethnicity:** the dashboard extends 2018–2022 in a straight line to 2035. For White enrollment that gives −39%, but anywhere from −34% to −47% depending on the years used. Treat it as an illustration, not a forecast.

### Module 2 — Lead & Yield Prediction

Two XGBoost classifiers covering the two highest-value decision points in the enrollment funnel.

| | Lead Model | Yield Model |
|--|--|--|
| **Target** | `inquired_to_applied` | `admit_to_enroll` |
| **Training set** | 50k synthetic applicants | 8.9k admitted students |
| **Class balance** | `scale_pos_weight` | SMOTE (train only) |
| **Best algorithm** | Logistic Reg. (ROC-AUC 0.665) | Logistic Reg. (ROC-AUC **0.713**) |
| **XGBoost** | ROC-AUC 0.660, F1 0.239 | ROC-AUC 0.688, F1 0.432 |
| **Calibration** | Platt scaling on held-out val set | Platt scaling on held-out val set |
| **Explainability** | Top-3 SHAP features per prediction | Top-3 SHAP features per prediction |

**These scores describe synthetic data only.** Logistic regression already scores about as high as the data allows: a model that knew the exact formula behind the data would reach 0.665 (lead) and 0.715 (yield). Over 20 random splits, the yield score averages 0.70. The dashboard shows the XGBoost scores.

**Bias audit (mandatory):**
- Lead model: `first_gen_flag` flagged — DI ratio 0.74 (below 0.80 threshold). A cutoff of 0.47 instead of 0.50 for first-gen applicants, chosen on the validation set, cut the test-set parity gap from 2.6pp to 0.1pp. **It was tested but is not applied** to the published scores or the dashboard.
- Yield model: `income_band` flagged as causal (higher aid package → higher enrollment probability), not proxy bias. No mitigation applied — removing income_band would degrade model utility.

### Module 3 — RAG Admissions Chatbot

Retrieval-augmented chatbot answering admissions FAQs grounded in an institutional knowledge corpus.

| | |
|--|--|
| **Embedding** | `all-MiniLM-L6-v2` (384-dim, local) |
| **Chunks** | 1,783 from 250 markdown pages (500 characters, 50 overlap), each stored once |
| **Vector store** | ChromaDB (persistent) + FAISS pickle fallback |
| **LLM** | Groq `llama-3.1-8b-instant` (free tier) |
| **Trick refusal** | 5/5 in the saved test |
| **Mean latency** | 5.2s (Groq free tier variable; p95 = 9.5s) |
| **Answer rate** | 21 of 25 answerable questions; 3 refused, 1 hit a rate limit |
| **Answer correctness** | Not scored yet. The saved answers, refusals and latency were recorded before repeated chunks were removed |
| **Retrieval quality** | 26/30 questions cosine score > 0.50; contact queries score 0.816 |

---

## What the Lead Model Adds

On held-out synthetic leads, 57% of the top-scoring 8% go on to apply, against 30% of all leads. That top 8% contains about 15% of everyone who applies. There is no revenue estimate: it would need real admissions data and a test of whether outreach changes decisions.

---

## Stack

| Category | Tool |
|----------|------|
| Dashboard | Streamlit 1.39 |
| Forecasting | NumPy damped trend · statsmodels SARIMA · Prophet |
| ML modeling | scikit-learn · XGBoost · imbalanced-learn (SMOTE) |
| Explainability | SHAP (TreeExplainer) |
| RAG pipeline | sentence-transformers · ChromaDB · LangChain text splitter · Groq API |
| Visualization | Plotly · matplotlib · seaborn |
| Data | NCES Digest tables 219.10 / 303.10 / 302.10 · IPEDS ADM/IC/EFFY 2018–2022 |

---

## Setup

```bash
# 1. Clone and install
git clone https://github.com/<your-username>/enrollment-ai-system.git
cd enrollment-ai-system
pip install -r requirements.txt

# 2. Set Groq API key
# Create .streamlit/secrets.toml:
echo 'GROQ_API_KEY = "gsk_..."' > .streamlit/secrets.toml

# 3. Run dashboard
streamlit run streamlit_app.py
```

**Rebuild vector index** (if `data/vector_db/` is missing):
```bash
python -m src.rag.ingest
```

**Run the tests:**
```bash
pytest
```

**Retrain ML models:**
```bash
jupyter nbconvert --to notebook --execute notebooks/03_lead_scoring.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/04_yield_prediction.ipynb --inplace
```

---

## Repo Layout

```
data/
  raw/nces/          NCES Digest tables (gitignored large IPEDS zips)
  synthetic/         applicants.csv — 50k rows, IPEDS-calibrated yield rates
  corpus/            250 ASU admissions pages as markdown
  vector_db/         ChromaDB store (rebuild with src/rag/ingest.py)
  output/            forecasts.csv, *_predictions.csv, calibration PNGs, eval CSV

src/
  forecasting.py     Damped trend, benchmarks, backtest and forecasts
  lead_model.py      Lead scoring training + inference
  yield_model.py     Yield prediction training + inference
  data_synthesis.py  Synthetic applicant generator (calibrated to IPEDS)
  rag/               embedding · ingest · retrieval · generation

notebooks/
  01_data_acquisition.ipynb
  02_demographic_forecasting.ipynb
  03_lead_scoring.ipynb
  04_yield_prediction.ipynb
  05_explainability.ipynb
  06_bias_audit.ipynb
  07_rag_evaluation.ipynb

models/              lead_scoring.pkl · yield_prediction.pkl
pages/               1_Forecasting · 2_Lead_Scoring · 3_Yield_Prediction
                     4_Chatbot · 5_Model_Performance
tests/               forecast, class size and chatbot-rate checks
docs/
  data_dictionary.md
  model_cards/       lead_scoring · yield_prediction · forecasting
  chatbot_evaluation.md
  dashboard_walkthrough.md
```

---

## Disclosures

- All demographic data is public-domain (NCES, IPEDS — US government works).
- Applicant data is **fully synthetic** — no real PII. Generation logic in `src/data_synthesis.py` and `notebooks/01_data_acquisition.ipynb`.
- Chatbot corpus is a public scrape of Arizona State University's admissions website for portfolio demonstration purposes. Institution name is redacted in public deployment. No internal or restricted data used.
- Neither ML model passes every fairness check: the lead model is flagged on first-gen status and the yield model on income band.

## License

MIT
