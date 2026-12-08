# 🎬 YouTube Trending Video — Engagement Analysis & Viral Prediction

An end-to-end data science project on the **real Kaggle YouTube Trending dataset (US)**:
exploratory analysis, content and time-series analysis, a leak-free machine-learning pipeline,
a REST API, a SQL metrics suite, and a Tableau dashboard.

---

## 🎯 What This Project Does

Predicts whether a trending YouTube video will reach the **top 25% of views among videos that
trended in the same month**, using only information available **before** it is published
(category, tags, publish time, and the channel's track record up to that moment). No likes,
views, or comments of the video itself are used as inputs.

**Deployed model:** XGBoost · TimeSeriesSplit CV AUC **0.753 ± 0.025** · test AUC **0.740** on the
latest 20% of videos · **+0.07 AUC over a category-only baseline** (0.673) · tuned decision
threshold 0.29 (recall 0.86)

### How the evaluation is kept honest

| Rule | How it is enforced |
|---|---|
| Inputs must be known before publishing | Only `PRE_PUBLISH_FEATURES` ([src/config.py](src/config.py)); a test asserts no overlap with post-publish columns |
| Channel features may only use the past | `add_channel_history_features` ([src/features.py](src/features.py)): a video sees only its channel's earlier videos **whose stats had already been recorded** (end of their stats day) when it went live. Verified against a brute-force check |
| One row per video | The Kaggle file repeats a video on every day it trends (40,949 rows → **6,351 videos**); the loader keeps one row each, so no video is on both sides of the split |
| The model is judged on the future | Time-based split: earliest 80% of videos train (→ 2018-03-28), latest 20% test (2018-03-28 → 2018-06-14) |
| The label must not drift or leak | View counts are last-trending-day snapshots, and from March 2018 videos stayed on the list ~2× longer (median views up 4–5×). So viral = top 25% **within the trending month**, computed separately inside train and test |
| No tuning on the test set | Model selection, XGBoost hyperparameters and the decision threshold all come from `TimeSeriesSplit` CV inside the training period |

> **Methodology history.** v1 computed channel averages over the whole dataset (a video's own
> views leaked into its features; reported AUC 0.771). v2 fit them on a random training split
> (AUC 0.622; training rows still saw their own views). v3 added causal as-of history and a time
> split on synthetic data (AUC 0.712 ≈ category baseline, by construction of the generator).
> v4 (current) runs on the real Kaggle data with a drift-free cohort target. Full story:
> [the project handbook](YouTube_Engagement_Viral_Prediction_Handbook.md).

---

## 📋 Key Findings (real data)

| Finding | Result |
|---|---|
| #1 predictor | The channel's past average views (SHAP 1.03 — ~6× the next feature) |
| Category | Music has the highest viral rate (45%), News & Politics the lowest (8%); category alone gives AUC 0.67 |
| Prolific ≠ viral | Channels with ≥ 5 earlier trending videos are viral **less** often: 22.0% vs 26.5% (95% CI −6.7 to −2.2 pts, χ² p = 0.0001) — shows and news outlets post many mid-sized videos |
| Publish hour | Viral rate differs by hour (χ² p = 0.0001), highest around 05:00 UTC (US evening); the classic 14–17 UTC "peak window" gives no view advantage (p = 0.83) |
| Tags | Weak positive effect: ρ = 0.05 (p < 0.001); viral rate 22% with ≤ 15 tags vs 28% with 21+; strongest in Sports (ρ = 0.34) |
| Time to trend | Fast in every category: median 1–3 days, 92–98% within a week |
| Data drift | Median final views rose 4–5× from March 2018 as videos stayed on the list longer — the reason for the monthly cohort target |
| Business value | The top 5% of videos by score are viral at 68% precision — **2.7× random**; top 10%: 58% (2.3×) |

---

## 🤖 ML Models

Test = latest 20% of videos (1,270); CV = `TimeSeriesSplit(5)` within the training period (5,081).

| Model | Test AUC | Test AP | CV AUC |
|---|---|---|---|
| Logistic Regression (one-hot category + scaling, in a Pipeline) | 0.7528 | 0.496 | 0.734 ± 0.048 |
| Random Forest | 0.7492 | 0.493 | 0.746 ± 0.025 |
| **XGBoost (deployed)** | 0.7401 | 0.481 | **0.753 ± 0.025** |
| Category-rate baseline | 0.6729 | — | — |

XGBoost is selected by CV, the pre-declared criterion; the three test AUCs are within noise of
each other on 1,270 videos. Its settings (`max_depth=2`, 200 trees, learning rate 0.03) come from
a small grid scored only with training-period CV.

| Decision threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.50 (default) | 0.426 | 0.520 | 0.468 |
| **0.29 (tuned on out-of-fold training predictions)** | 0.357 | 0.856 | **0.504** |

---

## 📊 Tableau Dashboard

**Workbook:** [`tableau/youtube_engagement_dashboard.twb`](tableau/youtube_engagement_dashboard.twb),
data source [`tableau/youtube_engagement.hyper`](tableau/youtube_engagement.hyper) (or the CSVs in `tableau/`).
Step-by-step build instructions, colours, and layout: [`tableau/TABLEAU_GUIDE.md`](tableau/TABLEAU_GUIDE.md).
A Tableau Public link has not been published yet.

| Chart | Type | Insight |
|---|---|---|
| KPI Tiles | Big number cards | Total videos · Avg views · Engagement rate · Viral rate |
| Category Breakdown | Treemap | Categories sized + coloured by views |
| Views vs Engagement | Scatter plot | High views ≠ high engagement |
| Weekly Trends | Dual-axis line + bar | New trending videos and avg views per week |
| Publish Window | Heatmap | Day × hour grid coloured by viral rate |
| Category Summary | Highlight table | All metrics, all categories, colour-coded |
| Creator Tiers | Bar + reference line | Top Tier vs Long Tail channels vs platform average |

The Tableau and SQL tables are **descriptive** (whole-period channel totals), built by one shared
function, [`src/bi.py`](src/bi.py). They are never used for training.

---

## 🗂 Project Structure

```
youtube_engagement/
├── data_loader.py              ← Kaggle downloader + loader (load_kaggle_dataset) + synthetic fallback generator
├── requirements.txt
├── YouTube_Engagement_Viral_Prediction_Handbook.md  ← Full project handbook & change log
│
├── notebooks/
│   ├── 01_eda.ipynb                  ← Distributions, categories, statistical tests
│   ├── 02_content_nlp_analysis.ipynb ← Tags, tag proxies, mutual information
│   ├── 03_time_series_analysis.ipynb ← Time-to-trend, weekly trends, drift, seasonality
│   └── 04_ml_pipeline.ipynb          ← Runs src/train.py's pipeline + SHAP, A/B test, business impact
│
├── src/
│   ├── config.py      ← Paths, features, hyperparameters, settings
│   ├── features.py    ← Feature engineering, as-of channel history, cohort target, time split
│   ├── train.py       ← Training pipeline (run_pipeline / save_artifacts) — sole writer of the summary
│   ├── predict.py     ← ViralPredictor inference class
│   └── bi.py          ← Shared descriptive table for SQL + Tableau
│
├── api/server.py      ← FastAPI REST API
├── tests/test_pipeline.py  ← 56 hermetic tests (all passing)
│
├── sql/
│   ├── metrics.sql         ← 11 SQLite queries (window functions, exact medians)
│   └── build_database.py   ← Builds data/youtube_trending.db and runs every query
│
├── tableau/
│   ├── youtube_engagement.hyper, youtube_engagement_dashboard.twb
│   ├── youtube_trending_tableau.csv + 4 summary_*.csv
│   ├── build_hyper_extract.py
│   └── TABLEAU_GUIDE.md
│
├── data/
│   ├── USvideos.csv, US_category_id.json  ← Real Kaggle US data (primary source)
│   ├── youtube_trending.csv     ← Synthetic fallback (used only if the Kaggle file is absent; also used by the tests)
│   ├── pipeline_summary.json    ← Metrics, threshold and settings from the last training run
│   └── shap_importance.csv
│
├── models/
│   ├── xgboost_viral.json
│   └── label_encoder.pkl
│
└── outputs/*.png      ← 22 charts generated by the notebooks
```

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt

python data_loader.py --kaggle     # download the real Kaggle US files into data/ (already included)
python src/train.py                # train, evaluate, save model + summary
pytest tests/ -v                   # 56 tests

uvicorn api.server:app --reload --port 8000   # API docs at http://localhost:8000/docs

python sql/build_database.py --run     # build SQLite DB and run every query
python tableau/build_hyper_extract.py  # rebuild Tableau CSVs + .hyper

jupyter notebook notebooks/            # notebooks 01 → 04
```

### API example

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"category": "Music", "tag_count": 20, "publish_hour": 15, "publish_weekday": 2,
       "channel_trending_count": 8, "channel_avg_views": 2500000, "channel_avg_engagement": 0.05}'
```

`is_weekend`, `is_peak_hour` and `is_power_creator` are derived by the server from the hour,
weekday and trending count. A new channel (`channel_trending_count = 0`) automatically gets the
platform-average fallback used in training. `GET /model/info` returns the metrics, threshold,
valid categories (16) and feature importance.

---

## 📦 Dataset

**Kaggle — Trending YouTube Video Statistics** (`datasnaek/youtube-new`), US region: 40,949 daily
trending rows for 6,351 unique videos from 2,198 channels, 16 categories, collected
Nov 2017 – Jun 2018. `python data_loader.py --kaggle` downloads the public archive from Kaggle's
official endpoint and extracts the US files.

The loader keeps **one row per video** (its final stats), records the first trending day as
`trending_date` and the day those stats were taken as `stats_date` (so channel history only counts
stats once they were observable), and counts tags from the `tags` column.

If the Kaggle files are absent, every script falls back to a **synthetic dataset** calibrated to
the Kaggle distributions (`python data_loader.py`). Its views depend on category only, so it is
useful for testing the pipeline, not for findings.

---

## 🛠 Tech Stack

Python · pandas · scikit-learn · XGBoost · SHAP · SciPy · statsmodels · FastAPI · Pydantic ·
pytest · SQLite · Tableau (Hyper API) · Jupyter

---

## 📚 References

1. Covington, P., Adams, J., & Sargin, E. (2016). *Deep Neural Networks for YouTube Recommendations.* RecSys 2016.
2. Kaggle: datasnaek/youtube-new — Trending YouTube Video Statistics.
3. YouTube Creator Academy — Publishing best practices (2024).

---

## 👤 Author

**Shalin** · MS Data Science · Arizona State University (4.0 GPA)
