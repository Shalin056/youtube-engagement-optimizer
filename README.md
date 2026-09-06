# 🎬 YouTube Trending Video — Engagement Analysis & Viral Prediction

An end-to-end data science project covering exploratory analysis, NLP feature engineering, time-series analysis, machine learning, a REST API, SQL metrics, and an interactive Tableau dashboard — all on the YouTube Trending Video dataset.

---

## 📊 Tableau Dashboard

**▶ View live in your browser (no Tableau needed):**

> Replace this URL with your actual Tableau Public link after publishing

**Download the workbook (Tableau Desktop):** [`tableau/youtube_engagement_dashboard.twb`](tableau/youtube_engagement_dashboard.twb) — open it alongside [`tableau/youtube_engagement.hyper`](tableau/youtube_engagement.hyper) as the data source.

### Dashboard contains 7 charts:

| Chart | Type | Insight |
|---|---|---|
| KPI Tiles | Big number cards | Total videos · Avg views · Engagement rate · Viral rate |
| Category Breakdown | Treemap | Categories sized + colored by views — Music dominates |
| Views vs Engagement | Scatter plot | High views ≠ high engagement (News anomaly visible) |
| Weekly Trends | Dual-axis line + bar | Publishing volume and avg views over 7 months |
| Publish Window | Heatmap | Day × hour grid colored by viral rate |
| Category Summary | Highlight table | All metrics, all categories, color-coded at a glance |
| Creator Tiers | Bar + reference line | Top Tier channels vs Long Tail vs platform average |

> **To build the dashboard:** open  in Tableau Desktop, then follow  — exact click-by-click steps for every chart, including colors (hex codes), chart types, and the final dark-themed layout.

---

## 🎯 What This Project Does

Predicts whether a YouTube video will go viral (reach the top 25% of views) using only information available *before* the video is posted. No likes, views, or comments used as inputs — zero data leakage from post-publish engagement signals.

**Best model:** XGBoost · AUC = 0.622 · 5-fold CV = 0.617 ± 0.006

> **Methodology note:** an earlier version of this pipeline computed channel-authority
> features (`channel_avg_views`, `channel_avg_engagement`) over the *entire* dataset
> before splitting into train/test. Because most channels appear only once or twice,
> that meant a video's own view count leaked into its own "channel average" feature —
> inflating the reported AUC to 0.771. The pipeline now derives channel stats from the
> training split only (see `compute_channel_stats`/`apply_channel_stats` in
> [`src/features.py`](src/features.py)) and applies them to the test split and every CV
> fold independently. 0.622 is the honest, leak-free number.

---

## 📋 Key Findings

| Finding | Result |
|---|---|
| Top category by views | Music (median 5.8M — 2.4× platform median) |
| Does publish time matter? | No — Mann-Whitney p = 0.71 (not significant) |
| Category engagement difference | Yes — Kruskal-Wallis H = 4,757, p < 0.001 |
| #1 predictor of virality | Channel's historical average views (SHAP) — still the top signal after removing leakage, though with far less weight than the earlier inflated result implied |
| A/B test: power vs regular creator | Bootstrap 95% CI spans zero — not significant |

---

## 🗂 Project Structure

```
youtube_engagement/
│
├── data_loader.py              ← Data generator (calibrated to real Kaggle stats)
├── requirements.txt            ← All Python dependencies
│
├── notebooks/                  ← 4 Jupyter notebooks
│   ├── 01_eda.ipynb                 ← Exploratory data analysis
│   ├── 02_content_nlp_analysis.ipynb← Tag & NLP feature analysis
│   ├── 03_time_series_analysis.ipynb← Trend decay & seasonality
│   └── 04_ml_pipeline.ipynb         ← Full ML pipeline + SHAP + A/B test
│
├── src/                        ← Production Python package
│   ├── config.py               ← Central config (paths, hyperparameters, features)
│   ├── features.py             ← All feature engineering logic
│   ├── train.py                ← Standalone training script
│   └── predict.py              ← ViralPredictor inference class
│
├── api/
│   └── server.py               ← FastAPI REST API for live predictions
│
├── tests/
│   └── test_pipeline.py        ← 34 unit & integration tests (all passing)
│
├── tableau/
│   ├── youtube_engagement.hyper          ← Open this in Tableau Desktop
│   ├── youtube_engagement_dashboard.twb  ← Full workbook with charts
│   ├── youtube_trending_tableau.csv      ← Full fact table (backup CSV)
│   ├── summary_by_category.csv           ← Pre-aggregated category KPIs
│   ├── summary_weekly.csv                ← Pre-aggregated weekly time series
│   ├── summary_by_creator_tier.csv       ← Pre-aggregated creator tier KPIs
│   ├── summary_hour_weekday.csv          ← Pre-aggregated hour × weekday matrix
│   ├── build_hyper_extract.py            ← Script to regenerate extract
│   └── TABLEAU_GUIDE.md                  ← Step-by-step dashboard building guide
│
├── sql/
│   └── metrics.sql             ← 8 production SQL queries
│
├── data/
│   ├── youtube_trending.csv
│   ├── shap_importance.csv
│   ├── category_stats.csv
│   └── pipeline_summary.json
│
└── outputs/
    └── *.png                   ← 22 plots generated by the 4 notebooks
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full ML pipeline (trains model, saves to models/)
python src/train.py

# 3. Run individual notebooks
jupyter notebook notebooks/01_eda.ipynb

# 4. Start the prediction API
uvicorn api.server:app --reload --port 8000
# API docs → http://localhost:8000/docs

# 5. Run tests
pytest tests/ -v

# 6. Rebuild the Tableau extract (if you change the data)
python tableau/build_hyper_extract.py
```

---

## 🤖 ML Models

Logistic Regression is trained on standardized features (fit on the training split
only); Random Forest and XGBoost are tree-based and scale-invariant, so they use the
raw feature matrix.

| Model | Test AUC | 5-Fold CV | AP Score |
|---|---|---|---|
| Logistic Regression | 0.5184 | 0.5254 ± 0.005 | 0.259 |
| Random Forest | 0.6141 | 0.6117 ± 0.010 | 0.332 |
| **XGBoost** | **0.6223** | **0.6172 ± 0.006** | **0.329** |

**Top 5 features (SHAP):**
1. `channel_avg_views` — creator authority remains the top signal even leak-free
2. `category_encoded` — content category matters almost as much
3. `channel_trending_count` — repeat trending history
4. `tag_count` — modest content metadata signal
5. `is_power_creator` — 5+ prior trending videos

---

## 📦 Dataset

Calibrated to the real **Kaggle YouTube Trending Video Statistics** dataset (`datasnaek/youtube-new`) — 40,500 records, 12 categories, Nov 2017 – Jun 2018, US region.

**To use the actual Kaggle dataset:**
1. Download `USvideos.csv` and `US_category_id.json` from [kaggle.com/datasets/datasnaek/youtube-new](https://www.kaggle.com/datasets/datasnaek/youtube-new)
2. Place both files in `data/`
3. In `notebooks/01_eda.ipynb`, uncomment **Option B** in the first code cell
4. All downstream code (notebooks, training, Tableau export) runs unchanged

---

## 🛠 Tech Stack

Python · XGBoost · SHAP · Scikit-learn · SciPy · FastAPI · SQLite · Tableau Desktop · Jupyter

---

## 📚 References

1. Covington, P., Adams, J., & Sargin, E. (2016). *Deep Neural Networks for YouTube Recommendations.* RecSys 2016.
2. Kaggle: datasnaek/youtube-new — Trending YouTube Video Statistics.
3. YouTube Creator Academy — Publishing best practices (2024).

---

## 👤 Author

**Shalin** · MS Data Science · Arizona State University (4.0 GPA)
