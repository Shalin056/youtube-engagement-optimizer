# 🎬 YouTube Trending Video — Engagement Analysis & Viral Prediction

An end-to-end data science project on the **real Kaggle YouTube Trending dataset (US)**:
exploratory analysis, content and time-series analysis, a leak-free machine-learning pipeline,
a REST API, a SQL metrics suite, and a Tableau dashboard.

---

## 🎯 What This Project Does

Predicts whether a trending YouTube video will reach the **top 25% of first-day views among
videos that first trended in the same month**, using only information available **before** it is
published (category, tags, publish time, and the channel's track record up to that moment). No
likes, views, or comments of the video itself are used as inputs.

**Deployed model:** mean of Logistic Regression, Random Forest and XGBoost (chosen by a rule fixed
in advance: best CV average precision) · CV AP **0.609 ± 0.041** · US test AP **0.513** (95% CI
0.462–0.569), AUC **0.718** (0.686–0.751) · **+0.105 AUC / +0.212 AP over a category-only baseline**
(95% CIs +0.067 to +0.146 / +0.167 to +0.261) · probabilities calibrated per month (Brier 0.163
vs 0.188 for a constant guess) · decision threshold 0.290

**Independent replication** (same frozen protocol, nothing re-tuned, five other countries):
Canada **0.871** · Great Britain **0.749** · and, never loaded before the final check, Germany
**0.915** · France **0.888** · India **0.914** (test AUC) — every one beats its category baseline with
95% CIs well above zero.

### How the evaluation is kept honest

| Rule | How it is enforced |
|---|---|
| Inputs must be known before publishing | Only `PRE_PUBLISH_FEATURES` ([src/config.py](src/config.py)); a test asserts no overlap with post-publish columns |
| Channel features may only use the past | `add_channel_history_features` ([src/features.py](src/features.py)): a video sees only its channel's earlier videos **whose stats had already been recorded** (end of their stats day) when it went live. Verified against a brute-force check |
| Channel features must not drift | `channel_rel_views` measures each earlier video against the platform's typical views in the 14 days before it was recorded (log scale); the trending count uses a fixed 60-day window (`channel_trending_60d`) instead of all history, which grows with the data |
| One row per video, first-day stats | The Kaggle file repeats a video on every day it trends (40,949 rows → **6,351 videos**); the loader keeps the **first** trending day, so a video's numbers don't depend on how long it stayed on the list, and no video is on both sides of the split |
| The model is judged on the future | Time-based split: earliest 80% of videos train (→ 2018-03-28), latest 20% test (2018-03-28 → 2018-06-14) |
| The label must not drift or leak | First-day views still rose over the period (monthly cutoffs 0.44 M → 1.95 M). So viral = top 25% **within the trending month**, computed separately inside train and test |
| No tuning on the test set | The protocol (v6) was written down before it was run. Model selection (mean average precision on `TimeSeriesSplit` folds 2–5), XGBoost hyperparameters and the decision threshold all come from the training period |
| The US test set is not trusted alone | It was looked at many times during development, so the verdict is a **replication on other countries** ([src/replicate.py](src/replicate.py)) — Canada and Great Britain, then Germany, France and India as a final, never-seen check — plus a monthly walk-forward evaluation |
| Claims come with uncertainty | Paired bootstrap (2,000 resamples) of every test AUC and AP and of each model-vs-model difference |
| Probabilities mean what they say | Viral is the top 25% of each month by construction, so each month's scores are shifted (one log-odds constant, no labels used) to average 25%. Adopted by a rule fixed in advance: it improved the Brier score in all three countries |

> **Methodology history.** v1 computed channel averages over the whole dataset (a video's own
> views leaked into its features; reported AUC 0.771). v2 fit them on a random training split
> (AUC 0.622; training rows still saw their own views). v3 added causal as-of history and a time
> split on synthetic data (AUC 0.712 ≈ category baseline, by construction of the generator).
> v4 moved to the real Kaggle data with a drift-free cohort target (test AUC 0.740, but its
> probabilities were no better than a constant guess, because raw channel views drifted).
> v5 measured channel views relative to their contemporaries (test 0.730, +0.058 over the baseline),
> but its final-day label mixed popularity with time spent on the list. v6 (current) uses first-day
> stats, a 60-day channel count and a pre-registered selection rule: US test 0.718 but **+0.105 over
> the baseline**, replicated in Canada and Great Britain. v7 (current) adds the monthly calibration
> shift and tested title/description features under a pre-set rule (not adopted: too small a gain).
> Full story: [the project handbook](YouTube_Engagement_Viral_Prediction_Handbook.md).

---

## 📋 Key Findings (real data)

| Finding | Result |
|---|---|
| #1 predictor | How big the channel's earlier videos were vs their contemporaries: 57% of the model's SHAP importance in the US; on its own it reaches test AUC 0.85–0.91 in Germany, France and India |
| Category | On first-day views Gaming (41% viral), Comedy (36%), Film & Animation (36%) and Music (34%) lead; News & Politics (9%) and Travel (7%) trail; category alone gives AUC 0.61 |
| Prolific ≠ viral | Channels with ≥ 5 trending videos in the previous 60 days are viral as often as others (25.8% vs 24.8%, 95% CI −1.5 to +3.5 pts, p = 0.46). *How big* past videos were matters, not *how many* |
| Publish hour | Viral rate differs by hour (χ² p = 0.0006); the classic 14–17 UTC "peak window" gives no view advantage (p = 0.99) |
| Tags | Weak positive effect: ρ = 0.085 (p < 0.001); viral rate ≈ 20% with ≤ 10 tags vs 28–30% with 21+; clear only in Sports (ρ = 0.34) |
| Title & description text | 13 simple features (length, caps, "official", "ft.", "vs", links, …) raise the training-period CV AP by only +0.003 — below the +0.005 bar set in advance, so the model doesn't use them |
| Growth while trending | Views keep growing on the list: median 1.3× the first day after 1 day, 2.0× after 5, 2.5× after 14; Music grows most (2.9×). Growth tracks time on the list (ρ = 0.64) — why the label uses first-day views ([notebook 05](notebooks/05_trending_growth.ipynb)) |
| Time to trend | Fast in every category: median 1–3 days, 92–98% within a week |
| Why first-day stats | Final-day views mixed popularity with time on the list: from March 2018 US videos stayed 9–12 days instead of 4–6, newcomers 12–16 days, and June videos were cut off when collection ended |
| Newcomers | Videos from channels with no history are under-predicted in 5 of 6 countries: by ~0.11 in the US (0.21 vs 0.32) and France (0.23 vs 0.34), ~0.03 in Canada, Germany and India, not in Great Britain. (After two countries this looked US-specific; the fresh countries showed it isn't.) The calibration shift makes it wider. A known gap, not yet modelled |
| Business value | The top 5% of videos by score are viral at 73% precision — **2.9× random**; top 10%: 63% (2.5×) |

---

## 🤖 ML Models

US test = latest 20% of videos (1,270); CV = `TimeSeriesSplit(5)` within the training period
(5,081), folds 2–5 (fold 1 is the warm-up). **The selection used only the CV column.**

| Model | CV AP | Test AP (95% CI) | Test AUC (95% CI) |
|---|---|---|---|
| Logistic Regression (one-hot category + scaling, in a Pipeline) | 0.592 ± 0.043 | 0.508 (0.454–0.565) | 0.715 (0.683–0.749) |
| Random Forest | 0.600 ± 0.031 | 0.491 (0.439–0.549) | 0.720 (0.690–0.751) |
| XGBoost (`max_depth=4`, `min_child_weight=20`, 200 trees) | 0.601 ± 0.038 | 0.502 (0.451–0.558) | 0.712 (0.680–0.744) |
| **Mean ensemble (deployed)** | **0.609 ± 0.041** | **0.513 (0.462–0.569)** | **0.718 (0.686–0.751)** |
| Category-rate baseline | — | 0.301 (0.268–0.340) | 0.613 (0.581–0.647) |

The four candidates are within noise of each other (paired differences 0.002–0.02); the gain over
the baseline is large and certain. **Monthly walk-forward** (retrain on everything known before each
month): AUC 0.740 / 0.712 / 0.761 for Apr / May / Jun 2018, pooled 0.730 (baseline 0.60–0.64).

**Replication** ([src/replicate.py](src/replicate.py), `data/replication_*.json`): the same code and
settings, nothing re-tuned. Canada and Great Britain were run once for v6 and reused for the v7
calibration verdict; **Germany, France and India were downloaded only for the final check**, with the
judging criteria written down first.

| Country | Videos | Selected by the rule | Test AUC (95% CI) | Test AP | Baseline AUC | New channels: predicted (raw) vs actual |
|---|---|---|---|---|---|---|
| US (seen many times) | 6,351 | Mean ensemble | 0.718 (0.686–0.751) | 0.513 | 0.613 | 0.21 vs 0.32 |
| Canada | 24,427 | XGBoost | **0.871** (0.861–0.883) | 0.729 | 0.627 | 0.25 vs 0.27 |
| Great Britain | 3,272 | Logistic Regression | **0.749** (0.708–0.792) | 0.513 | 0.650 | 0.25 vs 0.26 |
| **Germany** (fresh) | 29,627 | XGBoost | **0.915** (0.908–0.923) | 0.796 | 0.602 | 0.28 vs 0.31 |
| **France** (fresh) | 30,581 | Mean ensemble | **0.888** (0.879–0.897) | 0.780 | 0.624 | 0.23 vs 0.34 |
| **India** (fresh) | 16,307 | Random Forest | **0.914** (0.902–0.926) | 0.823 | 0.692 | 0.24 vs 0.28 |

The other countries score higher than the US because their lists turn over daily (median 1–2 days
on the list vs 6 in the US), so channels build long track records (median 13–27 earlier videos vs 8):
the channel-history feature alone reaches AUC 0.84 (Canada) to 0.91 (India). The rule picked four
different models across six countries — the features matter, the model family hardly does.

| Decision threshold (US) | Precision | Recall | F1 |
|---|---|---|---|
| 0.50 (default) | 0.618 | 0.279 | 0.384 |
| **0.290 (tuned on out-of-fold training predictions)** | 0.458 | 0.524 | **0.488** |

(Calibrated probabilities. Before the shift the tuned threshold was 0.310 with F1 0.495 — the shift
costs a little F1 because it is applied month by month.)

**Calibration (v7 monthly prior shift):**

| Country | Brier raw → shifted (constant guess) | Mean predicted, shifted vs actual | New channels, shifted vs actual | Established, shifted vs actual |
|---|---|---|---|---|
| US | 0.1685 → **0.1626** (0.188) | 0.250 vs 0.251 | 0.149 vs 0.325 | 0.268 vs 0.238 |
| Canada | 0.1174 → **0.1172** (0.188) | 0.250 vs 0.250 | 0.234 vs 0.275 | 0.253 vs 0.247 |
| Great Britain | 0.1608 → **0.1588** (0.188) | 0.250 vs 0.251 | 0.207 vs 0.257 | 0.270 vs 0.248 |
| Germany (fresh) | 0.1078 → **0.1021** (0.188) | 0.250 vs 0.250 | 0.174 vs 0.308 | 0.262 vs 0.241 |
| France (fresh) | 0.1230 → **0.1078** (0.188) | 0.250 vs 0.250 | 0.122 vs 0.342 | 0.270 vs 0.236 |
| India (fresh) | 0.0945 → **0.0943** (0.188) | 0.250 vs 0.251 | 0.206 vs 0.279 | 0.252 vs 0.250 |

The shift fixes the overall level (raw means were 0.26–0.34 vs 0.25) and improves Brier in all six
countries — including the three fresh ones, where France gains most (0.123 → 0.108). It cannot fix the gap between new and established channels —
that needs better features, not a different level.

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
│   ├── 04_ml_pipeline.ipynb          ← Runs src/train.py's pipeline + SHAP, A/B test, calibration, walk-forward
│   └── 05_trending_growth.ipynb      ← Daily rows: growth while trending, first- vs last-day labels
│
├── src/
│   ├── config.py      ← Paths, features, hyperparameters, settings
│   ├── features.py    ← Feature engineering, as-of channel history, cohort target, time split
│   ├── train.py       ← Training pipeline (run_pipeline / save_artifacts) — sole writer of the summary
│   ├── predict.py     ← ViralPredictor inference class
│   ├── models.py      ← MeanEnsemble (importable, so the pickled model loads anywhere)
│   ├── replicate.py   ← One-shot replication of the frozen protocol on Canada / Great Britain
│   ├── bi.py          ← Shared descriptive table for SQL + Tableau
│   └── io_utils.py    ← Atomic, retrying file writes (models, summary, charts)
│
├── api/server.py      ← FastAPI REST API
├── tests/test_pipeline.py  ← 93 tests (all passing): hermetic synthetic suite + real-data regression checks
├── .github/workflows/tests.yml  ← CI: runs the tests on every push / pull request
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
│   ├── CAvideos.csv, GBvideos.csv (+ JSON)  ← Replication data (python data_loader.py --kaggle CA GB)
│   ├── replication_{CA,GB,DE,FR,IN}.json
│   ├── youtube_trending.csv     ← Synthetic fallback (used only if the Kaggle file is absent; also used by the tests)
│   ├── pipeline_summary.json    ← Metrics, threshold and settings from the last training run
│   └── shap_importance.csv
│
├── models/
│   ├── viral_model.pkl          ← the selected model (pickled)
│   └── label_encoder.pkl
│
└── outputs/*.png      ← 25 charts generated by the notebooks
```

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt

python data_loader.py --kaggle     # download the real Kaggle US files into data/ (already included)
python src/train.py                # train, evaluate, save model + summary
python data_loader.py --kaggle CA GB DE FR IN && python src/replicate.py CA GB DE FR IN   # optional: replication (~201 MB download)
pytest tests/ -v                   # 93 tests

uvicorn api.server:app --reload --port 8000   # API docs at http://localhost:8000/docs

python sql/build_database.py --run     # build SQLite DB and run every query
python tableau/build_hyper_extract.py  # rebuild Tableau CSVs + .hyper

jupyter notebook notebooks/            # notebooks 01 → 05
```

### API example

Send the publish time and the channel's earlier trending videos, each with its **first** trending
day's numbers:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"category": "Gaming", "tag_count": 6, "publish_time": "2018-05-06T19:30:01Z",
       "channel_videos": [
         {"trending_date": "2018-01-12", "views": 3492111, "likes": 188444, "comment_count": 13708},
         {"trending_date": "2018-03-11", "views": 2656683, "likes": 178607, "comment_count": 12469}]}'
```

This returns probability 0.75, "Very High". The server computes the channel features by the same rules
as training (each past video against the platform's level **at that time**; videos not yet known at
`publish_time` are ignored). `TestTrainingServingParity` checks that every test video gets identical
features and the same score through both paths. An empty `channel_videos` list means a new channel.

**Without dates (approximate):** send `channel_trending_count`, `channel_trending_60d` (defaults to the
count), `channel_avg_views` (typical, i.e. median, first-day views) and `channel_avg_engagement`. One
number has no dates, so it is compared with the average level that recent channel histories were measured
against (≈ 0.30 M first-day views). On the US test videos this keeps the average probability right (0.233
vs 0.249) but changes the yes/no answer for 12% of them, so prefer `channel_videos`.

`is_weekend`, `is_peak_hour` and `is_power_creator` are always derived by the server. Probabilities include the calibration shift of the most recent month in the data. A new channel (`channel_trending_count = 0`)
is treated as platform level, as in training. `GET /model/info` returns the metrics,
selection rule, threshold, valid categories (16) and SHAP feature importance.

---

## 📦 Dataset

**Kaggle — Trending YouTube Video Statistics** (`datasnaek/youtube-new`), US region: 40,949 daily
trending rows for 6,351 unique videos from 2,198 channels, 16 categories, collected
Nov 2017 – Jun 2018. `python data_loader.py --kaggle` downloads the public archive from Kaggle's
official endpoint and extracts the US files.

The loader keeps **one row per video** with the stats from its **first** trending day
(`trending_date` = `stats_date`; channel history counts them from the end of that day), keeps the
final-day views and the number of days on the list as reference columns (`views_final`,
`days_on_list`; never model inputs), and counts tags from the `tags` column. Canada, Great
Britain, Germany, France and India (`--kaggle CA GB DE FR IN`) are used only for the replication
(their CSVs are git-ignored; the results are committed as JSON).

If the Kaggle files are absent, every script falls back to a **synthetic dataset** calibrated to
the Kaggle distributions (`python data_loader.py`). Its views depend on category only, so it is
useful for testing the pipeline, not for findings.

---

## 🛠 Tech Stack

Python · pandas · scikit-learn · XGBoost · SHAP · SciPy · statsmodels · FastAPI · Pydantic ·
pytest · GitHub Actions · SQLite · Tableau (Hyper API) · Jupyter

---

## 📚 References

1. Covington, P., Adams, J., & Sargin, E. (2016). *Deep Neural Networks for YouTube Recommendations.* RecSys 2016.
2. Kaggle: datasnaek/youtube-new — Trending YouTube Video Statistics.
3. YouTube Creator Academy — Publishing best practices (2024).

---

## 👤 Author

**Shalin** · MS Data Science · Arizona State University (4.0 GPA)
