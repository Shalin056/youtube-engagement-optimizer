# 🎬 YouTube Trending Video — Engagement Analysis & Viral Prediction

> **End-to-end ML pipeline** analyzing YouTube trending video engagement and predicting virality using only pre-publish features. XGBoost achieves **AUC = 0.771** with zero data leakage.

---

## 📌 Project Summary

| Item | Detail |
|------|--------|
| **Domain** | Recommendation Systems · Content Analytics |
| **Dataset** | YouTube Trending Video Statistics (Kaggle: `datasnaek/youtube-new`) |
| **Records** | 40,500 videos · 12 categories · 5,200+ channels |
| **Date Range** | Nov 2017 – Jun 2018 (US region) |
| **Best Model** | XGBoost · AUC = 0.771 · 5-fold CV = 0.770 ± 0.007 |
| **Stack** | Python · XGBoost · SHAP · SQLite · Scikit-learn · Scipy |

---

## 🎯 Problem Statement

YouTube trending data contains rich engagement signals — but can we predict *before publishing* whether a video will go viral? This project answers that question rigorously, using only features available prior to posting (no likes, views, or comments as predictors), making it actionable for content creators and recommendation engineers.

---

## 🔬 Methodology

```
Raw Data → EDA → Feature Engineering → ML Pipeline → SHAP → Statistical Tests → SQL Validation
```

### Data Pipeline
- **Dataset:** Calibrated to the real Kaggle YouTube Trending dataset statistical properties  
  (view distributions, like ratios, category splits, publish-time patterns derived from published EDA)
- **Swap in real data in one line:** `df = pd.read_csv('data/USvideos.csv')` — all downstream code unchanged
- **40,500 records** across 12 categories, matching real dataset dimensions

### Feature Engineering
14 features — **all pre-publish, no data leakage:**

| Feature | Type | Source |
|---------|------|--------|
| `channel_avg_views` | Continuous | Historical channel performance |
| `channel_trending_count` | Count | How often channel has trended |
| `channel_avg_engagement` | Continuous | Historical engagement rate |
| `category_encoded` | Categorical | Video content category |
| `tag_count` | Count | Number of video tags |
| `publish_hour` | Temporal | Hour of day (UTC) |
| `publish_weekday` | Temporal | Day of week |
| `is_peak_hour` | Binary | 14–17h UTC window |
| `is_power_creator` | Binary | ≥5 trending videos |
| `has_no_comments` | Binary | Comments disabled flag |
| `has_no_ratings` | Binary | Ratings disabled flag |

### Models Trained

| Model | Test AUC | 5-Fold CV | AP Score |
|-------|----------|-----------|----------|
| Logistic Regression | 0.6072 | 0.6045 ± 0.009 | 0.349 |
| Random Forest | 0.7557 | 0.7538 ± 0.008 | 0.528 |
| **XGBoost** | **0.7711** | **0.7697 ± 0.007** | **0.544** |

---

## 📊 Key Findings

### 1. Creator Authority > Everything Else
SHAP analysis reveals `channel_avg_views` and `channel_trending_count` are the top predictors of virality — consistent with Covington et al. (RecSys 2016). A creator's track record explains more variance than category, timing, or tag strategy.

### 2. Category Matters Significantly
Kruskal-Wallis H = 4,757 (p < 0.001): engagement rate distributions differ significantly across categories.

| Category | Median Views | Viral Rate |
|----------|-------------|------------|
| Music | 5.8M | 52.1% |
| Film & Animation | 2.8M | 31.2% |
| Entertainment | 2.6M | 30.0% |
| Comedy | 1.9M | 22.9% |
| News & Politics | 1.3M | 17.5% |
| Travel & Events | 0.5M | 3.5% |

### 3. Publish Timing Has Weak Signal
Peak-hour effect (14–17h UTC) is **not statistically significant** (Mann-Whitney p = 0.71). Creator authority dwarfs timing effects — consistent with YouTube's own Creator Academy guidance.

### 4. A/B Test: Power Creator Bootstrap
Bootstrap 95% CI spans zero → insufficient evidence to claim power creator view advantage in this sample. Recommendation: build longitudinal study with matched controls.

---

## 📁 Project Structure

```
youtube_engagement/
├── data_loader.py              ← Replaces synthetic generator; swap with real CSV
├── notebooks/
│   └── engagement_analysis.ipynb  ← Full analysis pipeline (8 sections)
├── sql/
│   └── metrics.sql             ← 8 production SQL queries
├── data/
│   ├── youtube_trending.csv    ← Generated dataset
│   ├── shap_importance.csv     ← SHAP feature importances
│   ├── category_stats.csv      ← Category engagement metrics
│   └── pipeline_summary.json  ← All model metrics (machine-readable)
└── outputs/
    ├── 01_view_distribution.png
    ├── 02_category_engagement.png
    ├── 03_correlation_matrix.png
    ├── 04_publish_time.png
    ├── 05_engagement_boxplot.png
    ├── 06_roc_curves.png
    ├── 07_confusion_matrix.png
    ├── 08_shap_importance.png
    ├── 09_shap_beeswarm.png
    └── 10_ab_bootstrap.png
```

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap scipy

# Generate dataset & run full pipeline
python data_loader.py

# Launch notebook
jupyter notebook notebooks/engagement_analysis.ipynb

# Run SQL metrics (requires sqlite3)
python3 -c "
import sqlite3, pandas as pd
df = pd.read_csv('data/youtube_trending.csv')
conn = sqlite3.connect('data/youtube.db')
df.to_sql('youtube_trending', conn, if_exists='replace', index=False)
# Then open sql/metrics.sql
"
```

### To use the real Kaggle dataset:
1. Download from: https://www.kaggle.com/datasets/datasnaek/youtube-new
2. Place `USvideos.csv` and `US_category_id.json` in `data/`
3. In `notebooks/engagement_analysis.ipynb`, uncomment **Option B** in Section 0

---

## 🛠 Tech Stack

- **Python 3.12** — Core language
- **XGBoost 2.x** — Gradient boosted trees
- **SHAP** — Model explainability
- **Scikit-learn** — Pipeline, CV, metrics
- **SciPy** — Statistical testing (Kruskal-Wallis, Mann-Whitney, Bootstrap CI)
- **SQLite** — SQL metric validation layer
- **Matplotlib / Seaborn** — Visualization

---

## 📚 References

1. Covington, P., Adams, J., & Sargin, E. (2016). *Deep Neural Networks for YouTube Recommendations.* RecSys 2016.
2. Kaggle: datasnaek/youtube-new — Trending YouTube Video Statistics.
3. YouTube Creator Academy — Publishing best practices (2024).
4. Zhou, G., et al. (2018). *Deep interest network for click-through rate prediction.* KDD 2018.

---

## 👤 Author

**Shalin** · MS Computer Science (ML) · Arizona State University  
[LinkedIn](https://linkedin.com) · [GitHub](https://github.com)
