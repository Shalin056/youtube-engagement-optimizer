# 📘 YouTube Engagement Analysis & Viral Prediction — Project Handbook

> **What this file is:** the complete record of this project, from its first commit to the
> latest session. It covers what the project is, why it exists, how it's built, every file,
> every feature, every result, every decision and its reason, every problem found and how it
> was fixed, and what's still open.
>
> **How it's maintained:** updated at the end of **every** working session. New work is
> appended to the [Session Log](#17--session-log). The [Current Status](#2--current-status-snapshot),
> [Issues Log](#16--issues-log), [Quality Assessment](#15--quality-assessment) and
> [Open Items](#18--open-items--next-steps) sections are rewritten so they always describe the
> present. Every number here was taken from the code, git history, `data/pipeline_summary.json`,
> executed notebook outputs or the SQL run — not from memory.
>
> **Last updated:** 2026-12-08 (end of Session 2, after the move to real data) ·
> **Previous commit:** `f344b66` · Session 2 work is committed in the commit that follows it
> ("Run the project on the real Kaggle data …").

---

## Table of Contents
1. [Project Overview](#1--project-overview)
2. [Current Status Snapshot](#2--current-status-snapshot)
3. [Tech Stack, Skills & Dependencies](#3--tech-stack-skills--dependencies)
4. [Folder Structure (every file)](#4--folder-structure-every-file)
5. [Data: Source, Kaggle Loader, Generator & Schema](#5--data-source-kaggle-loader-generator--schema)
6. [Feature Dictionary](#6--feature-dictionary)
7. [Configuration & Hyperparameters](#7--configuration--hyperparameters)
8. [End-to-End Workflow](#8--end-to-end-workflow)
9. [Key Design Decisions (and why)](#9--key-design-decisions-and-why)
10. [Notebook Guide](#10--notebook-guide)
11. [Results & Findings](#11--results--findings)
12. [API Reference](#12--api-reference)
13. [Test Suite](#13--test-suite)
14. [SQL, Tableau & Chart Outputs](#14--sql-tableau--chart-outputs)
15. [Quality Assessment](#15--quality-assessment)
16. [Issues Log](#16--issues-log)
17. [Session Log](#17--session-log)
18. [Open Items / Next Steps](#18--open-items--next-steps)
19. [Known Limitations](#19--known-limitations)
20. [Lessons Learned](#20--lessons-learned)
21. [How to Run](#21--how-to-run)

---

## 1 · Project Overview

### What it is
An end-to-end data science project on the **real Kaggle YouTube Trending dataset (US)**. At its
core is a **binary classifier that predicts whether a trending video will go "viral"** — land in
the **top 25% of views among videos that first trended in the same month** — **using only
information available before the video is published**: the content category, the tags, the
publish timing, and the channel's track record *up to that moment*.

Around the model, the project includes:
- **Exploratory and statistical analysis:** 4 Jupyter notebooks (EDA, content/tags, time series, ML pipeline)
- **Explainability** with SHAP
- **A REST API** (FastAPI) that serves live predictions
- **A SQL metrics suite** on a SQLite database, and a **Tableau dashboard** (with a rebuilt `.hyper` extract), both built from one shared descriptive table
- **An automated, hermetic test suite** (pytest, 56 tests)

### Why it's needed
Creators and marketing teams have to decide *before* posting where to spend promotion budget
and effort. Most virality analysis relies on post-publish signals (likes, comments, early
views), which arrive too late to inform that decision. This project asks **how much can be
known before hitting publish?** It tests which levers actually matter (category, channel
history, posting time, tags) and backs each answer with a statistical test.

### How the problem is framed
- **Target:** `viral = 1` if views ≥ the 75th percentile **of videos that first trended in the
  same calendar month** (the *trending cohort*), computed **separately inside the training and
  test frames**. Cohorts with fewer than 100 videos join the nearest month. Train viral rate
  25.0%, test 25.1%. Monthly cutoffs: 0.94M (Nov 2017) … 1.80M (Mar 2018) in training,
  2.63M (Apr) … 4.26M (Jun 2018) in test.
- **Why per month:** the Kaggle view counts are snapshots from each video's *last* trending day.
  From March 2018 videos stayed on the list about twice as long, so median final views rose
  4–5×. A single fixed cutoff labelled 58% of test videos "viral" — drift in the collection
  process, not in the videos. The cohort target removes that level shift.
- **Classification, not regression:** view counts are extremely long-tailed (raw skewness
  14.16), so a relative threshold gives a more stable and interpretable target.
- **Zero post-publish inputs** for the video itself. Likes, views, comments and anything
  derived from them are EDA-only.
- **Judged on the future:** the model is trained on earlier videos and tested on later ones.

---

## 2 · Current Status Snapshot

| Item | Status |
|---|---|
| Data | ✅ **Real Kaggle US data** (`data/USvideos.csv`, 40,949 daily rows → **6,351 videos**, 2,198 channels, 16 categories); downloader `python data_loader.py --kaggle` |
| ML pipeline (`src/`) | ✅ Leak-free: as-of channel history, time split, cohort-relative target per split, TimeSeriesSplit CV, OOF-tuned threshold |
| Deployed model | XGBoost · **test AUC 0.7401** · **CV AUC 0.7532 ± 0.0254** · AP 0.481 · threshold 0.29 |
| Reference baseline | Category-only rate: test AUC 0.6729 → models add **≈ +0.07 AUC** (the channel track record) |
| Test suite | ✅ **56 / 56 passing** (≈ 11 s), hermetic (trains its own small model on synthetic data in a temp folder) |
| Notebooks 01–04 | ✅ All execute end-to-end on the real data; summary cells rewritten from the outputs |
| FastAPI service / `ViralPredictor` | ✅ Uses saved threshold + fallback; derived inputs; 422 on bad input; target text updated |
| SQL | ✅ `sql/build_database.py --run`: all 11 queries run on the real data |
| Tableau | ✅ CSVs **and `.hyper` rebuilt** (`tableauhyperapi` 0.0.27579 installed); `.twb` footer and guide updated |
| README / Tableau guide | ✅ Rewritten to the real-data numbers |
| Quality rating | **9.5 / 10** (see section 15) |
| Git | Everything committed after `f344b66` (see Session Log 2.3) |

---

## 3 · Tech Stack, Skills & Dependencies

### Skills and tools used
| Area | Tools / Skills | Where |
|---|---|---|
| Language | Python (env 3.12.9; requirements say 3.10+) | everywhere |
| Data acquisition | `urllib` download of Kaggle's public dataset endpoint, `zipfile` extraction of only the US files | `data_loader.download_kaggle_us` |
| Data wrangling | pandas (incl. `merge_asof` as-of joins, cohort quantiles), NumPy | `src/features.py`, `data_loader.py` |
| Real-data ingestion | Kaggle multi-day de-duplication, tag parsing, category-JSON mapping, `stats_date` | `data_loader.load_kaggle_dataset` |
| Synthetic data (fallback / tests) | NumPy RNG, log-normal & Zipf sampling, calibration to published stats | `data_loader.generate_dataset` |
| Machine learning | scikit-learn (Pipeline, ColumnTransformer, OneHotEncoder, StandardScaler, LogisticRegression, RandomForest, TimeSeriesSplit, `clone`), **XGBoost** | `src/train.py` |
| ML methodology | **leakage prevention** (causal as-of features, time split, per-split labels), **drift-robust target** (cohort-relative), forward-chaining CV, category baseline, F1-optimal threshold from out-of-fold predictions, CV-only hyperparameter grid, ROC/PR, calibration (Brier), precision@k / lift | `src/train.py`, `src/features.py`, notebook 04 |
| Explainability | **SHAP** TreeExplainer (mean \|SHAP\|, beeswarm); XGBoost gain importance | `src/train.py`, `src/predict.py`, notebook 04 |
| Statistics | SciPy (Mann-Whitney U, Kruskal-Wallis, Spearman, chi-square), full-size bootstrap A/B, Holm multiple-comparison correction (statsmodels), mutual information, ADF, seasonal decomposition | notebooks 01–04 |
| Visualization | matplotlib, seaborn (custom dark theme) | notebooks → `outputs/*.png` |
| API / serving | **FastAPI**, Pydantic v2, uvicorn, Swagger UI | `api/server.py`, `src/predict.py` |
| SQL | **SQLite**, window functions (`ROW_NUMBER`, `NTILE`, `SUM() OVER`), CTEs, exact medians | `sql/metrics.sql`, `sql/build_database.py` |
| BI | **Tableau** (Hyper API extract, `.twb` workbook) | `tableau/` |
| Testing | pytest (unit, integration, leakage regression, brute-force cross-checks, API via `TestClient`) | `tests/test_pipeline.py` |
| Notebook tooling | Jupyter, nbformat (programmatic edits), nbconvert (headless execution) | `notebooks/` |
| Version control | Git / GitHub | repo |

### Dependencies (`requirements.txt`)
| Group | Packages (minimum versions) |
|---|---|
| Core data science | numpy ≥1.26.0, pandas ≥2.0.0, scipy ≥1.11.0, statsmodels ≥0.14.0 |
| Machine learning | scikit-learn ≥1.4.0, xgboost ≥2.0.0, shap ≥0.45.0 |
| Visualization | matplotlib ≥3.8.0, seaborn ≥0.13.0 |
| API serving | fastapi ≥0.110.0, uvicorn[standard] ≥0.27.0, pydantic ≥2.5.0 |
| Testing | pytest ≥8.0.0, pytest-cov ≥4.1.0, httpx ≥0.27.0 (for `TestClient`) |
| Notebooks | jupyter ≥1.0.0, ipykernel ≥6.29.0, nbformat ≥5.9.0, nbconvert ≥7.0.0 |
| Tableau (optional) | tableauhyperapi ≥0.0.19000 — installed (0.0.27579); only needed to rebuild the `.hyper` |

### Planned or possible (not used yet)
- **Real NLP** on titles/tags/descriptions (the Kaggle file has the text) (O-4)
- CI with GitHub Actions running the tests (O-5) · Docker image for the API (O-6)
- Probability calibration (isotonic/Platt) if calibrated probabilities are needed downstream

---

## 4 · Folder Structure (every file)

```
youtube_engagement/
│
├── YouTube_Engagement_Viral_Prediction_Handbook.md  ← this file
├── README.md                    ← public-facing summary
├── requirements.txt             ← dependencies (section 3)
├── data_loader.py               ← Kaggle downloader (download_kaggle_us, --kaggle) + loader (load_kaggle_dataset) + synthetic generator
├── .gitignore                   ← caches, checkpoints, hyperd.log, data/*.db, pytest cache
│
├── src/
│   ├── __init__.py
│   ├── config.py                ← paths, feature lists, hyperparameters, settings
│   ├── features.py              ← per-row features, as-of channel history, cohort target, period stats, time split
│   ├── train.py                 ← load_data, run_pipeline, save_artifacts (sole writer of the summary)
│   ├── predict.py               ← ViralPredictor (threshold + fallback from the summary)
│   └── bi.py                    ← shared descriptive table for SQL + Tableau
│
├── api/
│   └── server.py                ← FastAPI app (section 12)
│
├── notebooks/                   ← section 10
│   ├── 01_eda.ipynb
│   ├── 02_content_nlp_analysis.ipynb
│   ├── 03_time_series_analysis.ipynb
│   └── 04_ml_pipeline.ipynb     ← calls run_pipeline / save_artifacts
│
├── tests/
│   └── test_pipeline.py         ← 56 tests (section 13)
│
├── models/
│   ├── xgboost_viral.json       ← deployed XGBoost model (trained on real data)
│   └── label_encoder.pkl        ← category LabelEncoder (16 categories)
│
├── data/
│   ├── USvideos.csv             ← real Kaggle US data (62.8 MB, primary source)
│   ├── US_category_id.json      ← Kaggle category id → name
│   ├── youtube_trending.csv     ← synthetic fallback (40,500 × 13; used only without the Kaggle file, and by the tests)
│   ├── pipeline_summary.json    ← metrics, threshold, fallback, split + cohort cutoffs (read by the API)
│   ├── shap_importance.csv      ← SHAP ranking
│   └── youtube_trending.db      ← SQLite DB (generated, git-ignored)
│
├── sql/
│   ├── metrics.sql              ← 11 SQLite queries (section 14)
│   └── build_database.py        ← builds the DB, optionally runs every query
│
├── tableau/
│   ├── build_hyper_extract.py   ← builds CSVs + .hyper
│   ├── youtube_engagement.hyper ← Tableau extract (rebuilt on the real data, 1.3 MB)
│   ├── youtube_engagement_dashboard.twb
│   ├── TABLEAU_GUIDE.md
│   ├── youtube_trending_tableau.csv
│   ├── summary_by_category.csv · summary_by_creator_tier.csv
│   └── summary_hour_weekday.csv · summary_weekly.csv
│
└── outputs/                     ← 22 PNG charts, all produced by the current notebooks on the real data
```

**Removed in Session 2 (legacy, not produced by any code):** `outputs/06_roc_curves.png`,
`07_confusion_matrix.png`, `08_shap_importance.png`, `09_shap_beeswarm.png`,
`10_ab_bootstrap.png`, `16_engagement_decay.png`; `data/youtube_trending_full.csv` (held the
old leaky channel columns), `data/category_stats.csv`, `hour_stats.csv`, `weekday_stats.csv`;
`folder_structure.txt`; `models/scaler.pkl`.

---

## 5 · Data: Source, Kaggle Loader, Generator & Schema

### Source
- **Primary (now in use):** Kaggle *datasnaek/youtube-new* — "Trending YouTube Video
  Statistics", US region. `data/USvideos.csv` (40,949 rows = one row per video per trending
  day) + `data/US_category_id.json`. Collected 2017-11-14 → 2018-06-14.
- **Download:** `python data_loader.py --kaggle` → `download_kaggle_us()` fetches
  `https://www.kaggle.com/api/v1/datasets/download/datasnaek/youtube-new` (Kaggle's official
  public endpoint; works without an API key for this public dataset), saves the zip to a
  temporary folder and extracts only `USvideos.csv` and `US_category_id.json` into `data/`.
- **Selection:** `src/train.py:load_data()` uses the Kaggle files when `data/USvideos.csv`
  exists, else the synthetic CSV. Notebooks, SQL and Tableau all go through it.
- **Fallback:** synthetic data from `data_loader.generate_dataset()` — kept for the tests and
  for running without the download.

### Kaggle loader (`load_kaggle_dataset`)
1. Validates the required Kaggle columns (raises `ValueError` if any are missing).
2. Keeps **one row per video** (its last appearance = final stats), so no video can sit on
   both sides of the split: 40,949 → **6,351** videos.
3. `trending_date` = the **first** day the video trended (for days-to-trend and the cohort);
   `stats_date` = the day the kept stats were recorded (for as-of channel history).
4. `tag_count` from the `|`-separated `tags` column (`[none]` → 0).
5. `category` from `US_category_id.json` (unknown id → `Unknown`; no JSON → `Category <id>`).
6. Converts flags to booleans, `publish_time` to UTC, counts to int64.
7. Returns the 13 raw columns + `stats_date`.

### Raw schema (`RAW_COLUMNS`, 13 columns)
`video_id, channel_title, category, publish_time, trending_date, views, likes, dislikes,
comment_count, tag_count, comments_disabled, ratings_disabled, video_error_or_removed`
(+ `stats_date` for Kaggle).

### Descriptive stats (real data, 6,351 videos)
| Metric | Value |
|---|---|
| Channels / categories | 2,198 / 16 |
| Views: mean / median / max | 1.96M / 518K / 225M |
| Views 25th / 75th percentile (whole period) | 159K / 1.47M |
| Total views | 12.46B |
| Mean engagement rate | 0.0337 |
| Raw views skewness | 14.16 (−0.46 after log transform) |
| log_views ↔ log_likes correlation | 0.870 |
| Days to trend: median / mean | 2 / 22.5 (mean inflated by 95 videos published years before the collection window; oldest publish 2006-07-23) |
| Videos whose channel had earlier observed history | 62% (power creators, ≥ 5 earlier: 32%) |

### Synthetic generator (`data_loader.py`, seed 42) — fallback and tests only
40,500 rows, 12 categories, log-normal views per category (clipped 1K–225M), likes/comments
as category ratios, publish times 2017-11-14 → 2018-06-14 weighted to 14–16 UTC and Tue–Thu,
Zipf channel popularity (5,214 channels appear). **Views depend on category only** — no
channel or timing effect exists — so it validates the pipeline, never findings.

---

## 6 · Feature Dictionary

### Model inputs: 12 pre-publish features (`PRE_PUBLISH_FEATURES`)
| Feature | Definition | Computed in |
|---|---|---|
| `tag_count` | Number of tags | raw |
| `publish_hour` | Hour of publish time (UTC, 0–23) | `engineer_features` |
| `publish_weekday` | Day of week (0 = Mon … 6 = Sun) | `engineer_features` |
| `is_weekend` | 1 if weekday ≥ 5 | `engineer_features` |
| `is_peak_hour` | 1 if hour is 14–17 UTC (`PEAK_HOURS_UTC`) | `engineer_features` |
| `has_no_comments` | 1 if comments disabled | `engineer_features` |
| `has_no_ratings` | 1 if ratings disabled | `engineer_features` |
| `channel_trending_count` | Number of the channel's earlier videos **whose stats were already observed** at this video's publish time | `add_channel_history_features` |
| `channel_avg_views` | Mean views of those videos | `add_channel_history_features` |
| `channel_avg_engagement` | Mean engagement rate of those videos | `add_channel_history_features` |
| `is_power_creator` | 1 if `channel_trending_count` ≥ 5 | `add_channel_history_features` |
| `category_encoded` | Category label-encoded (alphabetical, 0–15) | `engineer_features` |

**"Observed"** = the end of the video's stats day (`stats_date` = last trending day for Kaggle;
`trending_date` for synthetic data) and never earlier than its own publish time. So a video
never sees its own outcome, a later video, or an *older* video whose views were only recorded
after this one went live. A channel with no observed history gets the platform-wide mean of
everything observed so far (0 at the very start); `channel_trending_count = 0` marks it.

**`publish_month` is excluded on purpose:** the data spans < 1 year, so with a time split the
test months never appear in training.

### Post-publish features (EDA only, never model inputs)
| Feature | Formula |
|---|---|
| `like_ratio` / `dislike_ratio` / `comment_ratio` | likes / dislikes / comments ÷ (views + 1) |
| `like_dislike_ratio` | likes ÷ (dislikes + 1) |
| `engagement_rate` | (likes + comments) ÷ (views + 1) |
| `virality_index` | 0.5·like_ratio + 0.3·comment_ratio + 0.2·(ldr ÷ (ldr + 1)) |
| `log_views` / `log_likes` / `log_comments` | log(1 + x) |
| `tag_count_binned` | few (0–5) / medium / many / saturated (30–75) |

### Descriptive channel columns (`add_channel_period_stats`; SQL/Tableau only)
`channel_total_trending`, `channel_period_avg_views`, `channel_period_avg_engagement`,
`is_power_channel` — whole-period totals. Fine for dashboards, **never** model inputs.

### Tag proxy features (`build_nlp_features`; notebook 02 only)
**Proxies of `tag_count`**, not text-mined (the real tag text is not used yet — O-4).

| Feature | Formula |
|---|---|
| `tag_count_log` | log(1 + tag_count) |
| `tag_avg_length` | 7 + 0.3·tag_count + Normal(0, 2) noise, clipped 3–30 |
| `tag_diversity_score` | tag_count ÷ (tag_avg_length + 1), clipped 0–5 |
| `has_brand_tags` | 1 if tag_count < 10 and tag_avg_length > 10 |

### Trend features (`build_trend_features`)
`days_to_trend` = first trending **date** − publish **date** (calendar days, ≥ 0),
`days_since_publish`, `publish_quarter`.

### Target functions
- **`add_cohort_target(df, quantile=0.75, min_cohort_size=100)` → `(df, cutoffs)`** — used by
  the pipeline, BI table and notebooks. Adds `trending_cohort` (first-trending month
  `YYYY-MM`, falling back to publish month), `viral_threshold` (the row's cohort cutoff) and
  `viral`. Cohorts smaller than `min_cohort_size` join the nearest large month
  (`_merge_small_cohorts`, distance in months). `cutoffs` is a Series indexed by cohort.
- `trending_cohort(df)` — the cohort key on its own.
- `add_target(df, quantile, threshold)` → `(df, threshold)` — the older single-cutoff target;
  kept as a utility (tested), not used by the pipeline.

---

## 7 · Configuration & Hyperparameters (`src/config.py`)

| Setting | Value |
|---|---|
| `RANDOM_SEED` | 42 |
| `N_ROWS` | 40,500 (synthetic generator only) |
| `TEST_SIZE` | 0.20 — the **most recent** 20% of videos by publish time (5,081 train / 1,270 test) |
| `VIRAL_QUANTILE` | 0.75, within each trending-month cohort, per split |
| `CV_SPLITS` | 5 (`TimeSeriesSplit`) |
| `DEFAULT_DECISION_THRESHOLD` | 0.50 (fallback only; the saved tuned value 0.29 is used) |
| `PEAK_HOURS_UTC` | (14, 17) |
| `POWER_CREATOR_MIN_VIDEOS` | 5 |
| `DEPLOYED_MODEL` | "XGBoost" |
| **XGBoost** | n_estimators 200, learning_rate 0.03, **max_depth 2, min_child_weight 1**, subsample 0.8, colsample_bytree 0.8 (CV-only grid on the real data, CV AUC 0.753) |
| **Random Forest** | n_estimators 200, max_depth 8, n_jobs −1 |
| **Logistic Regression** | C 0.1, max_iter 500, in a Pipeline: one-hot `category_encoded` + standardized others |
| Artifact paths | `models/xgboost_viral.json`, `models/label_encoder.pkl`, `data/pipeline_summary.json`, `data/shap_importance.csv`, `data/youtube_trending.db` |

---

## 8 · End-to-End Workflow

```
python data_loader.py --kaggle ──► data/USvideos.csv + US_category_id.json
                          │  src/train.py: load_data()  → load_kaggle_dataset (6,351 videos)
                          ▼
  engineer_features()            per-row features (ratios, time, flags, category code)
  add_channel_history_features() as-of channel history: only already-observed earlier videos
                          │
                          ▼
  time_split(0.20)               earliest 80% train (→ 2018-03-28) | latest 20% test
                          │
                          ▼
  add_cohort_target(train)       add_cohort_target(test)      (each split labels itself:
  top 25% per trending month     top 25% per trending month    no test info in train labels)
                          │
                          ▼
  For LR (Pipeline), RF, XGBoost:
      TimeSeriesSplit(5) inside train -> CV AUC + out-of-fold predictions
      fit on all train -> test AUC / AP
  Category-rate baseline (train viral rate per category) -> test AUC
                          │
                          ▼
  tune_threshold(OOF of XGBoost) -> F1-optimal cutoff (0.29)
  SHAP on up to 1,000 test rows
                          │
                          ▼
  save_artifacts(): model, encoder, shap_importance.csv, pipeline_summary.json
                          │
                          ▼
  src/predict.py ViralPredictor ──► api/server.py (FastAPI)

  Descriptive branch: src/bi.py build_bi_table() ──► sql/build_database.py (SQLite)
                                                  └► tableau/build_hyper_extract.py (CSVs + .hyper)
  Gate: tests/test_pipeline.py (56 tests)
```

---

## 9 · Key Design Decisions (and why)

| Decision | Why |
|---|---|
| Pre-publish features only | Usable before posting; engagement signals can't leak into the target |
| Classification at the top 25% | Views are heavily skewed; a threshold is stable and interpretable |
| **Cohort-relative target (top 25% within the first-trending month)** | Final views are last-trending-day snapshots and stays doubled from March 2018 → a fixed cutoff made 58% of test videos "viral". Ranking within a month compares like with like |
| **Labels computed separately in train and test** | Train cutoffs never see test videos; test is labelled by its own months, as it would be in deployment |
| Merge cohorts < 100 videos into the nearest month | The split falls mid-month, leaving tiny edge cohorts (train Apr 2018 n = 5, test Mar 2018 n = 32) whose 75th percentile is noise |
| **As-of channel history** (`merge_asof` on stats-observation time) | The only version of "channel authority" that is truly knowable at publish time; leak-free under any split |
| **Time-based split** | A model meant for future videos must be judged on future videos; a random split mixes them |
| **TimeSeriesSplit** CV | Every fold trains on the past and validates on the next block, matching deployment |
| **Category-rate baseline** reported | Shows how much the model adds beyond the obvious signal; keeps claims honest |
| **F1-tuned threshold on OOF predictions** | 0.50 is a poor cutoff at a 25% base rate; tuning on test would be leakage |
| LR as a Pipeline with one-hot category | A linear model can't use an arbitrary integer code; the pipeline refits per fold |
| XGBoost hyperparameters from a CV-only grid (re-run on real data) | Depth-2 trees won on the real data (CV 0.753); the test set is never used |
| **XGBoost deployed** | Best CV AUC — the pre-declared criterion. LR's slightly higher test AUC (0.753 vs 0.740) is within noise on 1,270 videos and would be test-set selection |
| Drop `publish_month` | < 1 year of data → test months unseen in training |
| Commit the raw Kaggle CSV (62.8 MB) | The user asked to commit everything; makes the repo runnable offline. Under GitHub's 100 MB hard limit (above the 50 MB warning) |
| Downloader uses Kaggle's public endpoint | No Kaggle API key on the machine; the public dataset downloads anonymously |
| `run_pipeline` + `save_artifacts` shared by script and notebook 04 | One implementation, one summary schema, no drift |
| Shared `src/bi.py` for SQL + Tableau | Both BI outputs come from one definition |
| Descriptive tables use whole-period stats | Right for reporting; clearly documented as never used for training |
| Weekly/monthly BI views keyed on **first trending date** | Publish dates reach back to 2006 (112 weeks of mostly-empty buckets); trending date is the collection window |
| API derives `is_weekend` / `is_peak_hour` / `is_power_creator` | Clients can't send contradictory inputs |
| API tiers by lift over base rate | Probabilities rarely approach 1 at a 25% base rate |
| FastAPI over Flask | Built-in validation (Pydantic) and auto-generated docs |
| Holm correction for families of tests | Avoids reporting chance "significant" results |
| Hermetic tests on synthetic data | Tests never depend on, or overwrite, the real artifacts, and don't need the 63 MB file |

---

## 10 · Notebook Guide

| Notebook | Sections | Charts |
|---|---|---|
| **01_eda** | Setup & loading (`load_data`) · overview · view distribution · category engagement · correlation matrix · publish-time patterns · engagement boxplot · virality index · statistical tests (a)–(e) · summary | 01–06 |
| **02_content_nlp_analysis** | Loading (+ as-of channel history, cohort target) · tag strategy · category profile matrix · tag proxies viral vs non-viral (Holm) · mutual information · tag × category Spearman (Holm) · brand-tag proxy · summary | 07–11 |
| **03_time_series_analysis** | Loading · days-to-trend by category · weekly trends · weekday × hour heatmap + chi-square tests · ADF · seasonal decomposition · empirical time-to-trend curves · summary | 12–16 |
| **04_ml_pipeline** | `run_pipeline()` · feature list · time split & class balance · model table + baseline · ROC/PR · threshold, report, confusion matrix · SHAP importance · SHAP beeswarm · full-size bootstrap A/B on viral rate + chi-square (views secondary) · calibration (Brier) · model-based business impact (top-k) · `save_artifacts()` · summary | 17–22 |

All four were executed headless on the real data with 0 errors. Running notebook 04 rewrites
the same artifacts as `src/train.py`, with identical content (same code, deterministic seeds).

---

## 11 · Results & Findings

All numbers are from the real Kaggle US data.

### Model performance (time split; CV = TimeSeriesSplit(5) on the training period)
| Model | Test AUC | Test AP | CV AUC |
|---|---|---|---|
| Logistic Regression (one-hot + scaling) | 0.7528 | 0.4959 | 0.7339 ± 0.0484 |
| Random Forest | 0.7492 | 0.4925 | 0.7456 ± 0.0250 |
| **XGBoost (deployed)** | **0.7401** | **0.4814** | **0.7532 ± 0.0254** |
| Category-rate baseline | 0.6729 | — | — |

Train 5,081 videos (publish ≤ 2018-03-28), test 1,270 (2018-03-28 → 2018-06-14). Brier score
of the deployed model on test: 0.189.

**History of the headline number:** v1 0.7711 (leaky: whole-data channel stats, synthetic) →
v2 0.6223 (train-split channel stats, still self-inclusive in training; random split) →
v3 0.7118 (as-of history, time split; synthetic, ≈ category baseline by construction) →
**v4 0.7401 test / 0.7532 CV (real data, cohort target; +0.07 over baseline).**

### Decision threshold (XGBoost, test period)
| Threshold | Flagged | True positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 0.50 (default) | 390 | 166 | 0.426 | 0.520 | 0.468 |
| **0.29 (tuned on OOF)** | 764 | 273 | 0.357 | 0.856 | **0.504** |

Classification report at 0.29: Non-viral precision 0.91 / recall 0.48; Viral 0.36 / 0.86;
accuracy 0.58 (1,270 test videos, 319 viral).

### Business impact (model-based, test period; base rate 0.251)
| Review top … by score | Videos | Precision | Lift vs random | Share of all viral found | Median views |
|---|---|---|---|---|---|
| **5%** | 63 | 0.683 | **2.72×** | 13.5% | 4.66M |
| 10% | 127 | 0.583 | 2.32× | 23.2% | 4.02M |
| 20% | 254 | 0.488 | 1.94× | 38.9% | 3.20M |
| 30% | 381 | 0.428 | 1.70× | 51.1% | 2.74M |

(Median views of all test videos: 1.37M.)

### Feature importance (deployed XGBoost)
| Rank | SHAP (mean \|value\|) | Gain (normalized) |
|---|---|---|
| 1 | `channel_avg_views` 1.027 | `channel_avg_views` 0.454 |
| 2 | `channel_avg_engagement` 0.164 | `category_encoded` 0.111 |
| 3 | `category_encoded` 0.116 | `publish_hour` 0.096 |
| 4 | `tag_count` 0.093 | `channel_avg_engagement` 0.084 |
| 5 | `channel_trending_count` 0.059 | `tag_count` 0.069 |
| 6 | `publish_hour` 0.049 | `channel_trending_count` 0.061 |

`is_weekend`, `has_no_comments`, `has_no_ratings`: SHAP 0 (never split on by the depth-2 trees).
Mutual information (notebook 02): `channel_avg_views` 0.077, `category_encoded` 0.031,
`channel_avg_engagement` 0.016; weekend/peak flags ≈ 0.

### Statistical tests (executed notebook outputs)
| Question | Test | Result |
|---|---|---|
| Category vs engagement rate | Kruskal-Wallis | **Yes**: H = 1,207, p ≈ 1e-248 |
| Peak hours (14–17 UTC) → more views? | Mann-Whitney U (one-sided) | **No**: p = 0.83 |
| Weekday vs views | Kruskal-Wallis | **Yes, small**: p = 0.0004 |
| Viral rate vs hour | Chi-square | **Yes**: p = 0.0001 (highest ≈ 05:00 UTC, US evening) |
| Viral rate vs weekday | Chi-square | **No**: p = 0.064 |
| Music vs News engagement | Mann-Whitney U | Music 2.75× higher median, p ≈ 1e-82 |
| Tag count vs viral | Spearman | **Yes, weak**: ρ = 0.052, p < 0.001 (viral 22% at ≤ 15 tags → 28% at 21+) |
| Tag proxies, viral vs non-viral | Mann-Whitney + Holm | Significant except `has_brand_tags` (expected: proxies are functions of `tag_count`) |
| Tag count vs viral per category (16 tests) | Spearman + Holm | Significant only for **Sports** (ρ = 0.34) and **Film & Animation** (ρ = 0.19) |
| Brand-style tags → views / viral rate | Mann-Whitney / rates | Higher mean views (p = 0.0003) but same viral rate (25.1% vs 25.0%) |
| **Power creators (≥ 5 earlier observed) vs others — viral rate** | Bootstrap (full group sizes) + chi-square | **Lower**: 22.0% vs 26.5%, diff −4.5 pts, 95% CI [−6.7, −2.2], χ² p = 0.0001 (n = 2,041 vs 4,310) |
| Same, raw views (secondary) | Mann-Whitney | Median 674K vs 435K (p = 4e-22) but mean 1.62M vs 2.12M — the groups differ in era and shape, so viral rate is the primary metric |
| Daily new-trending volume stationary? | ADF | **No**: p = 0.12 (fewer new entrants from March 2018; trend 36% of variance) |
| Weekly seasonality | seasonal_decompose | 7-day component ≈ 4.7% of variance |

### Category profile (whole period, cohort viral rate)
| Category | Videos | Median views | Mean engagement | Viral rate |
|---|---|---|---|---|
| Music | 801 | 1,096,158 | 0.0449 | 45.3% |
| Film & Animation | 320 | 910,970 | 0.0287 | 36.6% |
| Gaming | 103 | 1,316,002 | 0.0392 | 35.9% |
| Comedy | 544 | 790,546 | 0.0425 | 32.9% |
| Entertainment | 1,621 | 606,048 | 0.0289 | 24.7% |
| Autos & Vehicles | 71 | 378,901 | 0.0169 | 23.9% |
| People & Blogs | 495 | 403,844 | 0.0417 | 23.2% |
| Sports | 449 | 405,781 | 0.0157 | 20.7% |
| Science & Technology | 381 | 429,830 | 0.0324 | 19.7% |
| Travel & Events | 59 | 402,402 | 0.0214 | 17.0% |
| Pets & Animals | 140 | 434,946 | 0.0363 | 16.4% |
| Howto & Style | 594 | 426,985 | 0.0467 | 16.0% |
| Nonprofits & Activism | 14 | 36,964 | 0.0358 | 14.3% |
| Education | 251 | 370,450 | 0.0380 | 10.0% |
| News & Politics | 504 | 178,852 | 0.0185 | 7.7% |
| Shows | 4 | 765,522 | 0.0248 | 0.0% |

Platform median 518,107 views. Music's median is 2.1× the platform median; News & Politics 0.35×.

### Time to trend (median calendar days)
1 day: Comedy, Gaming, Music, News & Politics, Sports · 2 days: most other categories ·
3 days: Nonprofits & Activism. 92–98% of videos trend within 7 days in every category.

### SQL creator tiers (whole-period trending count; descriptive)
Long Tail (1 video) viral rate 0.199 · Rising (2–4) 0.278 · Mid (5–9) 0.275 · Top (10+) 0.253.
Consistent with the A/B: the very prolific channels are not the most viral.

### Takeaways
1. **The channel's track record is the signal.** Past average views of the channel dominate
   SHAP (≈ 6× the next feature) and lift the models ≈ 0.07 AUC above a category-only baseline.
2. **How big, not how many.** Channels with many earlier trending videos are viral *less* often
   (22% vs 26.5%) — shows and news outlets trend often with mid-sized videos.
3. **Category matters** (Music 45% viral vs News 8%), timing a little (hour significant,
   weekday not for viral rate, the "14–17 UTC peak" myth not supported), tags weakly.
4. **The collection process drifts**, so labels must be relative to their cohort.
5. **Practical value:** the top 5% by score are viral at 2.7× the base rate.

---

## 12 · API Reference (`api/server.py`, `src/predict.py`)

Start with `uvicorn api.server:app --reload --port 8000`; Swagger docs at `/docs`. Version 2.0.0.

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Health check |
| GET | `/model/info` | Deployed model, split info, **target definition**, test metrics, baseline AUC, decision threshold, valid categories, features, gain importance, top SHAP features |
| POST | `/predict` | Score one video |
| POST | `/predict/batch` | Score 1–100 videos (one vectorized model call) |

**Request fields** (all optional): `category` (default Entertainment; must be one of the 16
categories the model knows — else **422**) · `tag_count` 0–500 (10) · `publish_hour` 0–23 (15) ·
`publish_weekday` 0–6 (2) · `has_no_comments` bool · `has_no_ratings` bool ·
`channel_trending_count` ≥ 0 (0) · `channel_avg_views` ≥ 0 (optional) ·
`channel_avg_engagement` 0–1 (optional).

**Derived by the server:** `is_weekend`, `is_peak_hour`, `is_power_creator`. If
`channel_trending_count` is 0 (or the averages are omitted), the averages are replaced by the
training fallback (platform mean: 1,962,117 views, 0.0337 engagement) — the same rule used in training.

**Response:** `viral_probability`, `viral_prediction` (probability ≥ saved threshold 0.29),
`likelihood_tier`, `lift_vs_base_rate`, `threshold_used`, `interpretation` (phrased as "top 25%
of its month's trending videos").

**Likelihood tiers (lift = probability ÷ training viral rate 0.25):** Very High ≥ 2.0 ·
High ≥ 1.5 · Moderate ≥ 1.0 · Low ≥ 0.5 · Very Low < 0.5.

**Verified (real-data model):** Music, 20 tags, 15:00 Wednesday, 8 trending videos, 2.5M avg
views → probability **0.803**, lift 3.2×, "Very High". Same video as Travel & Events → 0.717
(the strong channel history dominates). All defaults (Entertainment, new channel) → 0.498,
"High" — consistent with the data: in the test period, videos from channels with no observed
history were viral 41% of the time (vs 22% for others), and the model's mean prediction for
them was 0.42.

**Errors:** bad input → 422; model files missing → 503.

---

## 13 · Test Suite (`tests/test_pipeline.py`, 56 tests, ≈ 11 s)

Hermetic: a session fixture trains a small model (4,000 synthetic rows) and saves it to a temp
folder; predictor and API tests use that, so nothing depends on or overwrites `models/` or `data/`.

| Class | # | What it checks |
|---|---|---|
| `TestDataLoading` | 7 | exact raw schema, no negatives, views 1K–250M, all 12 synthetic categories, trending ≥ publish date, likes ≤ views, reproducible |
| `TestKaggleLoader` | 4 | on a fabricated Kaggle-format CSV + JSON: one row per video with final stats, first `trending_date`, `stats_date`; tag parsing, category mapping, flags; runs through the feature pipeline (as-of rule excludes a not-yet-observed video); missing columns raise |
| `TestFeatureEngineering` | 8 | ratio bounds, log transforms, temporal ranges, derived flags consistent, no NaN in model features, no post-publish overlap, `get_feature_matrix` errors, calendar-day `days_to_trend` |
| `TestChannelHistory` | 6 | never uses own / unobserved videos (hand-computed example), later videos don't change earlier features, own views don't affect own features, platform fallback, brute-force cross-check on 60 random rows, idempotent and order-preserving |
| `TestSplitAndTarget` | 6 | split strictly chronological and disjoint, bad `test_size` rejected, **cohort labels computed within each split**, **small cohorts merged into the nearest month**, **cohort target removes a level drift** (equal viral rates despite a 5× view shift), explicit threshold reused by `add_target` |
| `TestTraining` | 6 | all models beat random, CV folds are forward-chaining, `tune_threshold` correctness, LR pipeline has one-hot prep, summary schema + JSON-serializable, saved summary matches the run |
| `TestPredictor` | 8 | output keys/ranges, uses saved threshold, derived flags, new-channel fallback, unknown category rejected, batch = single, Music > Travel, missing model raises |
| `TestAPI` | 6 | health, predict, defaults, 422 validation (hour 24, count −1, bad category), batch (incl. empty and 101 rejected), `/model/info` |
| `TestSQL` | 1 | builds a SQLite DB and runs **every** query in `metrics.sql`; all return rows |
| `TestTableau` | 1 | fact-table columns and the 4 summary tables |
| `TestConfig` | 3 | unique features, `publish_month` not a feature, settings valid |

Run with `pytest tests/ -v`.

---

## 14 · SQL, Tableau & Chart Outputs

### SQL (`sql/metrics.sql` on SQLite table `youtube_trending`)
Built by `python sql/build_database.py` (columns from `src/bi.py`; ISO dates; indexes on
category and channel). `--run` executes every query. `viral` uses the same monthly-cohort
definition as the model (whole-period table, descriptive).

| # | Query | Highlights (real data) |
|---|---|---|
| 1 | Platform summary | 6,351 videos, 12.46B views, avg 1.96M, engagement 3.37%, viral rate 0.25 |
| 2 | Category engagement | **exact median** via `ROW_NUMBER()` window CTE; Gaming 1.32M and Music 1.10M top medians |
| 3 | Creator tiers | Top 0.253 · Mid 0.275 · Rising 0.278 · Long Tail 0.199 viral rate |
| 4a / 4b | Publish hour / weekday | peak-window flag; 09:00 UTC 0.41 and 05:00 UTC 0.38 viral rate |
| 5 | Virality-index quartiles | data-driven `NTILE(4)` |
| 6 | Tag strategy | ordered buckets |
| 7 | Comments/ratings disabled | |
| 8 | Category × power channel | lift % with `NULLIF` guard |
| 9 | Monthly trend | grouped by **trending month** (8 rows, 2017-11 → 2018-06): avg views rise ≈ 1.1M → 4.7M while viral rate stays 0.25 — the drift, visible |
| 10 | Time to trend by category | share within 1 / 7 days |

### Tableau (`tableau/`)
- **Builder:** `build_hyper_extract.py` → `build_fact_table()` (from `src/bi.py`, readable
  column names, adds `First Trending Date`) → 4 summaries → CSVs → `.hyper`.
- **Extract:** `youtube_engagement.hyper` rebuilt on the real data (Videos table 6,351 rows).
- **Weekly summary** keyed on the first-trending week (31 weeks), not publish week.
- **Workbook:** `youtube_engagement_dashboard.twb`; footer reads
  "Test AUC: 0.740 (time split) | Dataset: 6,351 videos (Kaggle US)". XML validated.
- **Dashboard (7 charts):** KPI tiles · category treemap · views vs engagement scatter ·
  weekly trends · day × hour heatmap · category highlight table · creator tiers.
- No Tableau Public link has been published yet (O-3).

### Chart outputs (`outputs/`, 22 files, all regenerated on the real data)
| Notebook | Files |
|---|---|
| 01 | `01_view_distribution`, `02_category_engagement`, `03_correlation_matrix`, `04_publish_time`, `05_engagement_boxplot`, `06_virality_distribution` |
| 02 | `07_tag_analysis`, `08_category_profile_matrix`, `09_nlp_features`, `10_mutual_information`, `11_tag_category_interaction` |
| 03 | `12_days_to_trend`, `13_weekly_trends`, `14_publish_heatmap`, `15_ts_decomposition`, `16_time_to_trend_curves` |
| 04 | `17_roc_pr_curves`, `18_confusion_cv`, `19_shap_importance`, `20_shap_beeswarm`, `21_ab_bootstrap`, `22_calibration` |

---

## 15 · Quality Assessment

Honest rating against what a senior data-science reviewer would check.

| Dimension | Start of Session 2 | After 2.2 (synthetic) | Now (real data) | Notes |
|---|---|---|---|---|
| Methodology / leakage | 4 | 9.5 | **9.5** | As-of features, time split, per-split cohort labels, forward CV, OOF threshold, baseline |
| Statistical rigour | 5 | 9 | **9** | Correct tests, Holm, full-size bootstrap; A/B on viral rate (drift-robust) |
| Code quality & structure | 6 | 9 | **9** | One pipeline for script + notebook, one summary writer, shared BI table |
| Testing | 5 | 9 | **9** | 56 hermetic tests incl. brute-force, cohort-target and API/SQL/Tableau/Kaggle coverage |
| Reproducibility | 6 | 9 | **9.5** | Deterministic; notebooks execute; downloader; `.hyper` rebuilt; raw data committed |
| Documentation honesty | 5 | 9.5 | **9.5** | README, guide, notebooks and handbook match the outputs |
| Data realism | 5 | 5 | **9** | Real Kaggle data; drift found and handled. Limits: trending-only population, one snapshot per video |
| **Overall** | **≈ 5.5** | **9** | **9.5 / 10** | |

**What separates 9.5 from 10:** CI (O-5), real text features from titles/tags (O-4), and a
published Tableau Public dashboard (O-3).

---

## 16 · Issues Log

| ID | Issue | Severity | Status | Fix |
|---|---|---|---|---|
| I-1 | Channel aggregates computed on the full dataset before the split (own views in own feature) → AUC inflated to 0.771 | 🔴 High | ✅ Fixed | Session 1 train-only stats (`0c89be3`), superseded by as-of history (I-18) |
| I-2 | Leaky channel columns baked into the CSV; `engineer_features` skipped recomputing them | 🔴 High | ✅ Fixed | Raw-only CSV · `0c89be3` |
| I-3 | Leakage test only compared feature names | 🟠 Medium | ✅ Fixed | Behavioural leakage tests (6 in `TestChannelHistory`) |
| I-4 | LR on unscaled features; unused `SCALER_PATH` | 🟠 Medium | ✅ Fixed | Pipeline (I-28); `scaler.pkl`/`SCALER_PATH` removed |
| I-5 | Dead `feature_engineering()` / `high_engagement` in `data_loader.py` | 🟡 Low | ✅ Fixed | `0c89be3` |
| I-6 | "NLP features" are proxies of `tag_count` | 🟡 Low | ✅ Documented | Docstring, notebook 02, README; real text is O-4 |
| I-7 | `→` in `print()` crashed the Windows cp1252 console | 🟠 Medium | ✅ Fixed | ASCII output · `0c89be3` |
| I-8 | README template placeholders, wrong `.twbx` name | 🟡 Low | ✅ Fixed | README rewritten |
| I-9 | `hyperd.log` committed | 🟡 Low | ✅ Fixed | `0c89be3` |
| I-10 | Notebook 02 KeyError after the I-1 refactor | 🟠 Medium | ✅ Fixed | `f344b66` |
| I-11 | Notebook 04 KeyError + still leaky | 🔴 High | ✅ Fixed | `f344b66`; now calls `run_pipeline` |
| I-12 | Tableau builder would KeyError; hard `tableauhyperapi` import | 🟠 Medium | ✅ Fixed | Uses `src/bi.py`; lazy import |
| I-13 | `metrics.sql` expected missing columns; no loader; PostgreSQL-only `PERCENTILE_CONT` | 🟠 Medium | ✅ Fixed | `sql/build_database.py`; SQLite-native queries; tested |
| I-14 | README "2.4×" (actual 3.0×) and stale test count | 🟡 Low | ✅ Fixed | README rewritten |
| I-15 | Notebook summaries contradicted their outputs | 🟡 Low | ✅ Fixed | Summaries rewritten from executed outputs (twice: synthetic, then real) |
| I-16 | Legacy/orphaned files incl. a CSV with old leaky columns | 🟡 Low | ✅ Fixed | 12 files removed (section 4) |
| I-17 | Two writers of `pipeline_summary.json`, different schemas, absolute path | 🟡 Low | ✅ Fixed | Single writer `save_artifacts`; relative `model_path` |
| I-18 | **Within-train self-inclusion:** each training row's channel average contained its own views | 🔴 High | ✅ Fixed | Causal `add_channel_history_features` |
| I-19 | **Random split** → training used channel history from after test videos | 🔴 High | ✅ Fixed | `time_split` |
| I-20 | Viral cutoff computed on the full dataset | 🟠 Medium | ✅ Fixed | Per-split labels (now cohort-based, I-38) |
| I-21 | **Observation look-ahead:** an earlier video's views counted before they were recorded | 🟠 Medium | ✅ Fixed | As-of join on stats day; Kaggle `stats_date` |
| I-22 | Kaggle path broken (multi-day duplicates, no `tag_count`, schema mismatch) | 🟠 Medium | ✅ Fixed | `load_kaggle_dataset` + 4 tests |
| I-23 | `days_to_trend` off by one (datetime vs date) | 🟡 Low | ✅ Fixed | Calendar-day difference + test |
| I-24 | Notebook 03 plotted simulated decay curves as findings | 🟠 Medium | ✅ Fixed | Empirical time-to-trend curves (chart 16) |
| I-25 | Business "11.1× view lift" was a tautology | 🟠 Medium | ✅ Fixed | Model-based precision@k / lift |
| I-26 | Bootstrap A/B resampled 500 per group → CI ~10× too wide | 🟡 Low | ✅ Fixed | Full group sizes |
| I-27 | API: contradictory inputs, fixed 0.50 threshold, silent unknown category, useless tiers, hard-coded categories | 🟠 Medium | ✅ Fixed | Derived flags, saved threshold, 422, lift tiers, categories from encoder |
| I-28 | LR treated label-encoded category as a number | 🟡 Low | ✅ Fixed | One-hot in Pipeline |
| I-29 | `publish_month` as a feature under a time split | 🟡 Low | ✅ Fixed | Removed |
| I-30 | 0.50 decision threshold at a 25% base rate | 🟡 Low | ✅ Fixed | OOF F1-tuned (now 0.29, recall 0.86) |
| I-31 | Families of tests without multiple-comparison correction | 🟡 Low | ✅ Fixed | Holm in notebook 02 |
| I-32 | MI treated a high-cardinality count as discrete | 🟡 Low | ✅ Fixed | Correct discrete mask |
| I-33 | Notebook 01 printed "significant" unconditionally | 🟡 Low | ✅ Fixed | Conditional verdicts + test (e) |
| I-34 | Tests depended on saved artifacts; no API/SQL/Tableau/Kaggle tests | 🟠 Medium | ✅ Fixed | Hermetic suite (now 56) |
| I-35 | Tableau guide and `.twb` footer showed AUC 0.771 | 🟡 Low | ✅ Fixed | Now 0.740 / 6,351 videos |
| I-36 | `httpx` and `nbconvert` missing from requirements | 🟡 Low | ✅ Fixed | Added |
| I-37 | XGBoost untuned (depth 5 overfit weak features) | 🟡 Low | ✅ Fixed | CV-only grid; re-run on real data → depth 2, min_child_weight 1 |
| I-38 | **Label drift on real data:** final views are last-trending-day snapshots; stays doubled from March 2018, so a fixed train cutoff labelled 58% of test videos viral | 🔴 High | ✅ Fixed | `add_cohort_target`: top 25% within the first-trending month, per split; test viral rate 0.251 |
| I-39 | Tiny edge cohorts at the split boundary (train Apr 2018 n = 5, test Mar 2018 n = 32) → noisy cutoffs | 🟠 Medium | ✅ Fixed | `_merge_small_cohorts` (min 100, nearest month) + test |
| I-40 | A/B on raw views confounded by era (power creators concentrated in different months) | 🟠 Medium | ✅ Fixed | Primary metric = cohort viral rate (bootstrap + χ²); views secondary |
| I-41 | Notebook 04 A/B cell KeyError `viral` (`run["df"]` has no labels) | 🟡 Low | ✅ Fixed | Uses the labelled train + test frames |
| I-42 | Tableau weekly summary had 112 publish-weeks (publish dates back to 2006) | 🟡 Low | ✅ Fixed | Keyed on first-trending week (31) |
| I-43 | SQL monthly query grouped by publish month (63 rows) | 🟡 Low | ✅ Fixed | Grouped by trending month (8 rows) |
| I-44 | No way to fetch the real data (no Kaggle credentials) | 🟠 Medium | ✅ Fixed | `download_kaggle_us()` / `--kaggle` via the public endpoint |
| I-45 | `.hyper` extract stale (package not installed) | 🟡 Low | ✅ Fixed | `tableauhyperapi` installed; extract rebuilt |

---

## 17 · Session Log

### Before the working sessions: initial build (Shalin)
- **2026-06-18** · `0afa619` add `.gitignore` · `f40f6bb` initial commit: YouTube virality
  prediction pipeline with XGBoost, NLP, SHAP.
- **2026-07-08** · `6050bfc` README and requirements updated; data and Tableau files added.

### Session 1: 2026-09-05 → 2026-09-06 (understand, audit, fix)
- **1.1** Explained the project in plain technical terms (goal, data, pipeline, model and library choices).
- **1.2** Audited the codebase; found I-1 to I-9. Confirmed I-1: `engineer_features` ran on
  the full data before `train_test_split` and the group mean included each row's own views;
  the generator has no channel effect, so "creator authority dominates" was mostly the leak.
- **1.3** Fixes: train-only channel stats, `cross_val_leakfree`, LR scaling, raw-only CSV,
  regression tests, README corrections, `hyperd.log` removed. Retrained: AUC 0.771 → 0.622.
  **Committed `0c89be3`.**
- **1.4** Explained the end-to-end workflow.
- **1.5** Fixed the notebook 02 KeyError (I-10) and notebook 04 (I-11). **Committed `f344b66`.**

### Session 2: 2026-12-08 (handbook → remediation to 9/10 → real data, 9.5/10)
**2.1 Handbook.** Created this living document at the user's request, renamed it to
`YouTube_Engagement_Viral_Prediction_Handbook.md`, and expanded it to cover everything.
While verifying facts, found I-12 to I-17. Saved a memory note so future sessions keep the
handbook updated.

**2.2 Request: "fix every problem… rate the work out of 10 and keep fixing until at least 9/10".**
A deeper review found I-18 to I-37. Work done, in order:
1. `src/config.py` rewritten (dead settings removed; `SUMMARY_PATH`, `SHAP_PATH`,
   `SQLITE_PATH`, `CV_SPLITS`, `DEPLOYED_MODEL`, `DEFAULT_DECISION_THRESHOLD`,
   `PEAK_HOURS_UTC` added; `publish_month` dropped).
2. `src/features.py` rewritten: per-row `engineer_features`; causal as-of
   `add_channel_history_features` (`merge_asof` on stats-observation time); BI period stats;
   `time_split`; strict `get_feature_matrix`; `days_to_trend` fix. Verified by brute force.
3. `data_loader.py`: `RAW_COLUMNS`, `load_kaggle_dataset` (+ `stats_date`).
4. `src/train.py` rewritten (`run_pipeline` / `save_artifacts`, baseline, OOF threshold, CV grid).
5. `src/predict.py` and `api/server.py` rewritten (I-27).
6. `src/bi.py` (new), `sql/metrics.sql` rewritten, `sql/build_database.py` (new).
7. Tableau builder fixed; CSVs rebuilt; `.twb` footer and guide updated.
8. Tests rewritten (54, hermetic). 9. Notebooks patched/rebuilt and executed headless.
10. 12 legacy files removed; requirements and `.gitignore` updated. 11. README + handbook.
12. Shell heredocs mangled `\n` in two generated edits — caught by `py_compile`, fixed by hand.

Result on synthetic data: test AUC 0.7118 ≈ category baseline 0.7117 (by construction). Rated 9/10.

**2.3 Request: "use the real data and install whatever you need to and commit all".**
1. **Data:** no Kaggle credentials on the machine → added `download_kaggle_us()` and
   `python data_loader.py --kaggle`, using Kaggle's public download endpoint (redirects to
   cloud storage, no key needed). Extracted only the US files into `data/` (62.8 MB CSV).
2. **Install:** `tableauhyperapi` 0.0.27579.
3. **First real-data run exposed label drift (I-38):** the train-learned cutoff labelled 58% of
   test videos viral. Investigation: views are last-trending-day snapshots; from March 2018 the
   median trending stay doubled and median views rose 4–5×. → New `add_cohort_target`
   (top 25% within the first-trending month, per split). Edge cohorts were tiny (I-39) →
   `_merge_small_cohorts`. `train.py`, `bi.py`, the API text and the summary schema
   (`target`, `train_cohort_cutoffs`, `test_cohort_cutoffs`) updated. 3 new tests (56 total).
4. **XGBoost re-tuned** with a CV-only grid on the real data → depth 2, min_child_weight 1
   (CV 0.753). A grid-script unpacking error (3 vs 4 return values) was fixed on the way.
5. **Notebooks 01–04** patched for the real data and executed headless (0 errors). Fixes along
   the way: notebook 04 A/B KeyError (I-41) and the A/B switched to viral rate (I-40); one
   transient `OSError: [Errno 22]` writing a PNG in notebook 01 (file lock) — re-run succeeded.
   All four summary cells rewritten from the executed outputs.
6. **BI:** Tableau builder adds `First Trending Date`, weekly summary by trending week (I-42);
   CSVs and `.hyper` rebuilt (I-45); `.twb` footer + guide updated. SQL monthly query by
   trending month (I-43); header text updated; all queries run.
7. **Training artifacts** regenerated (`models/`, `pipeline_summary.json`, `shap_importance.csv`).
   One transient traceback on a first `train.py` run could not be reproduced (two clean re-runs).
8. **Docs:** README rewritten for the real data; this handbook updated in full.
9. **Verification:** 56/56 tests pass; API predictor checked by hand (section 12); new-channel
   behaviour checked against the data (41% viral in test, mean prediction 0.42).
10. **Committed everything** (including the raw Kaggle CSV, at the user's request).

**Rating:** ≈ 5.5/10 → 9/10 (synthetic) → **9.5/10** on real data (section 15).

---

## 18 · Open Items / Next Steps

| ID | Item | Needs | Priority |
|---|---|---|---|
| O-3 | Publish the dashboard to Tableau Public and link it in the README | user's Tableau account | Nice-to-have |
| O-4 | Real NLP features from title/tag/description text (in `USvideos.csv`) | — | Medium (most promising next signal) |
| O-5 | GitHub Actions CI running `pytest` | — | Low |
| O-6 | Dockerfile for the API | — | Low |
| O-8 | Consider Git LFS (or a download-on-demand only policy) for `data/USvideos.csv` if the repo grows | — | Low |
| O-9 | Other regions (CA, GB, …) from the same Kaggle archive to test generalization | — | Nice-to-have |

Closed in Session 2: O-1 (`.hyper` rebuilt), O-2 (real data), O-7 (commit).

---

## 19 · Known Limitations

| ID | Limitation |
|---|---|
| L-1 | **Trending-only population:** every video already trended. The model ranks trending videos within their month; it does not predict whether an arbitrary upload will trend. |
| L-2 | **One snapshot per video** (last trending day): no daily view history, so post-trending decay can't be measured, and the target is relative to the month by necessity. |
| L-3 | **Tag "NLP" features are proxies** of `tag_count` (O-4). |
| L-4 | The descriptive SQL/Tableau tables use whole-period channel stats (by design; documented). |
| L-5 | Probabilities are XGBoost's raw outputs (Brier 0.189); calibrate if downstream use needs exact probabilities. |
| L-6 | **New-channel fallback drifts:** a channel with no history gets the platform mean observed so far, which rises over time (≈ 1.2M in training, 1.35–1.85M in test, 1.96M served by the API). The model therefore partly reads "era" through it for new channels; predictions for them were still well calibrated on test (0.42 predicted vs 0.41 actual). |
| L-7 | US region only, Nov 2017 – Jun 2018; test set 1,270 videos, so model-to-model AUC differences of ≈ 0.01 are within noise. |
| L-8 | Publish-hour effect may partly reflect *which channels* post at which hours, not timing itself. |

The synthetic-data limitation (old L-1) is resolved: the project now runs on the real data.

---

## 20 · Lessons Learned
1. **Group aggregates are a classic leak.** Per-group statistics must use only information
   available at prediction time — including *when a value was observed*.
2. **Leakage hides in training too.** A training row that sees its own value teaches the model
   to trust a feature that won't hold at test time.
3. **Split by time when the model predicts the future.**
4. **Always report a simple baseline.**
5. **Test behaviour, not names** — and cross-check clever code with a brute-force loop.
6. **After a refactor, check every consumer:** notebooks, scripts, SQL, BI, docs.
7. **Summary text drifts from results.** Rewrite narrative from the executed outputs.
8. **Never present simulated curves or tautologies as findings.**
9. **Windows consoles (cp1252) can't print many Unicode symbols.** Keep script output ASCII.
10. **Generated code via shell heredocs can mangle escapes** — write files with a file tool.
11. **Check the label's base rate on the test set.** A viral rate of 58% instead of 25% was the
    first sign that the data-collection process, not the videos, had changed.
12. **Snapshot data needs cohort-relative labels.** If the measurement window changes over
    time, compare items only with items measured the same way.
13. **Synthetic data validates code, not conclusions.** The real data reversed the main
    finding (channel history went from "adds nothing" to the top signal).

---

## 21 · How to Run

```bash
pip install -r requirements.txt
python data_loader.py --kaggle                 # download the real Kaggle US files (already in data/)
python src/train.py                            # train, evaluate, save artifacts
pytest tests/ -v                               # 56 tests
uvicorn api.server:app --reload --port 8000    # API → http://localhost:8000/docs
python sql/build_database.py --run             # SQLite DB + every query
python tableau/build_hyper_extract.py          # Tableau CSVs + .hyper
jupyter notebook notebooks/                    # explore 01 → 04
jupyter nbconvert --to notebook --execute --inplace notebooks/04_ml_pipeline.ipynb  # headless
```

On Windows, set `PYTHONIOENCODING=utf-8` before headless notebook runs. Without the Kaggle
files, every script falls back to the synthetic data (`python data_loader.py` regenerates it).
