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
> **Last updated:** 2026-12-29 (end of Session 6: API / training parity) · **Latest commit on `main`:**
> `b12c98a` (merge of pull request #3, Session 5; CI green). Session 6 is committed on branch `protocol-v7-calibration`, not pushed yet.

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
the **top 25% of first-trending-day views among videos that first trended in the same month** — **using only
information available before the video is published**: the content category, the tags, the
publish timing, and the channel's track record *up to that moment*.

Around the model, the project includes:
- **Exploratory and statistical analysis:** 5 Jupyter notebooks (EDA, content/tags/text, time series, ML pipeline, growth while trending)
- **Explainability** with SHAP
- **A REST API** (FastAPI) that serves live predictions
- **A SQL metrics suite** on a SQLite database, and a **Tableau dashboard** (with a rebuilt `.hyper` extract), both built from one shared descriptive table
- **An automated test suite** (pytest, 93 tests: hermetic synthetic-data tests + real-data regression checks) run by **GitHub Actions CI**
- **A replication** of the frozen protocol on five other countries (`src/replicate.py`): Canada and Great Britain (v6 verdict, reused for the v7 calibration verdict), then **Germany, France and India, never loaded before the final check**
- **Calibrated probabilities** (v7): each month's scores are shifted so they average the label's 25% rate

### Why it's needed
Creators and marketing teams have to decide *before* posting where to spend promotion budget
and effort. Most virality analysis relies on post-publish signals (likes, comments, early
views), which arrive too late to inform that decision. This project asks **how much can be
known before hitting publish?** It tests which levers actually matter (category, channel
history, posting time, tags) and backs each answer with a statistical test.

### How the problem is framed
- **Target (protocol v6):** `viral = 1` if the video's views **on its first trending day** are
  ≥ the 75th percentile **of videos that first trended in the same calendar month** (the
  *trending cohort*), computed **separately inside the training and test frames**. Cohorts with
  fewer than 100 videos join the nearest month. Train viral rate 25.0%, test 25.1%. Monthly
  cutoffs: 0.44M (Jan 2018) … 0.86M (Mar 2018) in training, 1.35M (Apr) … 1.95M (Jun 2018) in test.
- **Why first-day views (Session 4):** the last-day views used until v5 mixed popularity with how
  long a video stayed on the list (from March 2018 stays grew from 4–6 to 9–12 days, newcomers
  12–16) and were cut off when collection ended in June. First-day views are measured at the same
  point in every video's life.
- **Why still per month:** first-day views also rose over the period (the platform and the list
  changed), so each video is compared with its contemporaries. (Under the old last-day label a
  single fixed cutoff had labelled 58% of test videos "viral".)
- **Classification, not regression:** view counts are extremely long-tailed (raw skewness
  14.16), so a relative threshold gives a more stable and interpretable target.
- **Zero post-publish inputs** for the video itself. Likes, views, comments and anything
  derived from them are EDA-only.
- **Judged on the future:** the model is trained on earlier videos and tested on later ones.

---

## 2 · Current Status Snapshot

| Item | Status |
|---|---|
| Data | ✅ **Real Kaggle US data** (`data/USvideos.csv`, 40,949 daily rows → **6,351 videos**, 2,198 channels, 16 categories), **stats from each video's first trending day**; Canada and Great Britain downloaded for the replication (`python data_loader.py --kaggle CA GB`) |
| Protocol | ✅ **v7, written down before running** (section 9c) on top of v6 (9b): first-day label, 60-day channel count, 4 candidates, selection by CV AP on folds 2–5 **+ monthly prior-shift calibration (adopted)**; 13 text features tested and **not adopted** |
| ML pipeline (`src/`) | ✅ Leak-free: as-of channel history relative to contemporaries, time split, cohort target per split, TimeSeriesSplit CV, OOF-tuned threshold, paired-bootstrap CIs (AUC and AP), calibration, **monthly walk-forward**, model-agnostic SHAP |
| Deployed model | **Mean ensemble** (LR + RF + XGBoost) · CV AP **0.609 ± 0.041** · US test AP **0.513** (0.462–0.569), AUC **0.718** (0.686–0.751) · **calibrated: Brier 0.163** (raw 0.169, constant 0.188), mean 0.250 vs 0.251 actual · threshold 0.290 (F1 0.488) |
| Gain over baseline | Category-only: AUC 0.613 / AP 0.301 → **+0.105 AUC (CI +0.067 to +0.146), +0.212 AP (CI +0.167 to +0.261)** |
| **Replication (verdict)** | Same frozen code, nothing re-tuned: **Canada AUC 0.871**, **Great Britain 0.749**; fresh final check: **Germany 0.915**, **France 0.888**, **India 0.914** — all five beat their baselines with gain CIs far from 0; calibration shift better on Brier in all five |
| Known gaps | **Newcomers under-predicted in 5 of 6 countries** (raw: US and France by ~0.11, Canada / Germany / India ~0.03, GB none); the shift fixes the level but widens this gap (US 0.15 vs 0.32 after the shift). Earlier "US-specific" conclusion withdrawn (I-66) |
| Test suite | ✅ **93 / 93 passing**: hermetic synthetic suite (84, incl. `TestTrainingServingParity`) + `TestRealData` (9) |
| CI | ✅ `.github/workflows/tests.yml` (GitHub Actions, Python 3.12) — **green on GitHub**: branch push, pull-request and merged-`main` (`a12b2b9`) runs all succeeded |
| Notebooks 01–05 | ✅ All five executed on the v7 code (0 errors); new **notebook 05** (growth while trending, daily rows); notebook 02 gained a text-feature section, notebook 04 the calibration shift; summaries 02, 04, 05 written from the outputs |
| FastAPI service / `ViralPredictor` | ✅ **Channel features identical to training** when `channel_videos` + `publish_time` are sent (Session 6, I-67). Loads any pickled model; `channel_trending_60d` field; SHAP importance from the summary; **applies the saved monthly shift** (δ = −0.406); `/model/info` shows the calibration |
| SQL / Tableau | ✅ DB, CSVs and `.hyper` rebuilt on first-day stats; all 11 queries run; footer updated |
| README / Tableau guide | ✅ README updated to v7 (calibration table, text and growth findings, 93 tests) and the Session 6 API section; Tableau footer unchanged (AUC/AP did not change) |
| Quality rating | **9 / 10** (unchanged number, firmer evidence — section 15) |
| Git | Sessions 1–5 on GitHub `main` (pull requests #1–#3, merged by the user; `main` at `b12c98a`, CI green). Session 6 (with `EXPLANATION.md`) is committed on branch `protocol-v7-calibration`, not pushed yet |

---

## 3 · Tech Stack, Skills & Dependencies

### Skills and tools used
| Area | Tools / Skills | Where |
|---|---|---|
| Language | Python (env 3.12.9; requirements say 3.10+) | everywhere |
| Data acquisition | `urllib` download of Kaggle's public dataset endpoint, `zipfile` extraction of only the requested countries | `data_loader.download_kaggle` |
| Data wrangling | pandas (incl. `merge_asof` as-of joins, cohort quantiles), NumPy | `src/features.py`, `data_loader.py` |
| Real-data ingestion | Kaggle multi-day de-duplication (first or last day), tag parsing, category-JSON mapping, `stats_date`, `views_final`, `days_on_list`, first-day title / description / tags text | `data_loader.load_kaggle_dataset` |
| Text features | regex-based title / description / tag features (`add_text_features`), tested under a pre-registered adoption rule | `src/features.py`, notebook 02 |
| Synthetic data (fallback / tests) | NumPy RNG, log-normal & Zipf sampling, calibration to published stats | `data_loader.generate_dataset` |
| Machine learning | scikit-learn (Pipeline, ColumnTransformer, OneHotEncoder, StandardScaler, LogisticRegression, RandomForest, TimeSeriesSplit, `clone`, custom `BaseEstimator` ensemble), **XGBoost** | `src/train.py`, `src/models.py` |
| ML methodology | **leakage prevention** (causal as-of features, time split, per-split labels), **drift-robust target and features** (first-day, cohort-relative label; contemporaries-relative channel views; fixed-window counts), **pre-registered protocol**, forward-chaining CV with a warm-up fold excluded, selection by average precision, category baseline, F1-optimal threshold from out-of-fold predictions, CV-only hyperparameter grid, **paired bootstrap CIs** for AUC/AP and model differences, calibration (Brier vs constant, per-group) and **label-free monthly prior-shift recalibration** (log-odds shift solved with `scipy.optimize.brentq`), **monthly walk-forward**, **cross-country replication**, ROC/PR, precision@k / lift | `src/train.py`, `src/models.py`, `src/features.py`, `src/replicate.py`, notebook 04 |
| Explainability | **SHAP** permutation explainer on the probability scale (model-agnostic, works for the ensemble; mean \|SHAP\|, beeswarm) | `src/train.py`, notebook 04 |
| Statistics | SciPy (Mann-Whitney U, Kruskal-Wallis, Spearman, chi-square), full-size bootstrap A/B, Holm multiple-comparison correction (statsmodels), mutual information, ADF, seasonal decomposition, Cohen's kappa (label agreement) | notebooks 01–05 |
| Visualization | matplotlib, seaborn (custom dark theme) | notebooks → `outputs/*.png` |
| API / serving | **FastAPI**, Pydantic v2, uvicorn, Swagger UI | `api/server.py`, `src/predict.py` |
| SQL | **SQLite**, window functions (`ROW_NUMBER`, `NTILE`, `SUM() OVER`), CTEs, exact medians | `sql/metrics.sql`, `sql/build_database.py` |
| BI | **Tableau** (Hyper API extract, `.twb` workbook) | `tableau/` |
| Testing | pytest (unit, integration, leakage regression, brute-force cross-checks, API via `TestClient`, real-data regression + artifact-freshness checks) | `tests/test_pipeline.py` |
| CI | GitHub Actions (install requirements, run pytest on every push / PR) | `.github/workflows/tests.yml` |
| Robust I/O | atomic temp-file + `os.replace` writes with retry (Windows file locks) | `src/io_utils.py` |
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
- Richer text models (embeddings, TF-IDF) — the simple text features added too little to adopt (section 11)
- Docker image for the API (O-6)

---

## 4 · Folder Structure (every file)

```
youtube_engagement/
│
├── YouTube_Engagement_Viral_Prediction_Handbook.md  ← this file
├── README.md                    ← public-facing summary
├── EXPLANATION.md               ← personal study guide (Session 6)
├── requirements.txt             ← dependencies (section 3)
├── data_loader.py               ← Kaggle downloader (download_kaggle, --kaggle [CA GB]) + loader (load_kaggle_dataset) + synthetic generator
├── .gitignore                   ← caches, checkpoints, hyperd.log, data/*.db, CA/GB CSVs, pytest cache, atomic-write temp files
├── .github/workflows/tests.yml  ← CI: pytest on every push / pull request
│
├── src/
│   ├── __init__.py
│   ├── config.py                ← paths, feature lists (BASE / TEXT), hyperparameters, v7 switches
│   ├── features.py              ← per-row + text features, as-of channel history, cohort target, period stats, time split
│   ├── train.py                 ← load_data, run_pipeline, walk_forward, explain, save_artifacts (sole writer of the summary)
│   ├── models.py                ← MeanEnsemble + logit / apply_logit_shift / prior_shift_delta (shared by training and the API)
│   ├── replicate.py             ← one-shot replication of the frozen protocol on CA / GB
│   ├── predict.py               ← ViralPredictor (pickled model + threshold + platform level from the summary)
│   ├── bi.py                    ← shared descriptive table for SQL + Tableau
│   └── io_utils.py              ← atomic_write / save_fig (retry on Windows file locks)
│
├── api/
│   └── server.py                ← FastAPI app (section 12)
│
├── notebooks/                   ← section 10
│   ├── 01_eda.ipynb
│   ├── 02_content_nlp_analysis.ipynb
│   ├── 03_time_series_analysis.ipynb
│   ├── 04_ml_pipeline.ipynb     ← calls run_pipeline / save_artifacts
│   └── 05_trending_growth.ipynb ← daily rows: growth while trending, first- vs last-day labels (descriptive)
│
├── tests/
│   └── test_pipeline.py         ← 93 tests (section 13)
│
├── models/
│   ├── viral_model.pkl          ← the selected model, pickled (v6: the mean ensemble)
│   └── label_encoder.pkl        ← category LabelEncoder (16 categories)
│
├── data/
│   ├── USvideos.csv             ← real Kaggle US data (62.8 MB, primary source)
│   ├── US_category_id.json      ← Kaggle category id → name
│   ├── {CA,GB,DE,FR,IN}videos.csv  ← replication data (51–64 MB each, git-ignored; re-download with --kaggle CA GB DE FR IN)
│   ├── {CA,GB,DE,FR,IN}_category_id.json
│   ├── replication_{CA,GB,DE,FR,IN}.json  ← replication summaries (same schema + a `replication` verdict block)
│   ├── youtube_trending.csv     ← synthetic fallback (40,500 × 13; used only without the Kaggle file, and by the tests)
│   ├── pipeline_summary.json    ← metrics + CIs, calibration, threshold, platform level, cohort cutoffs, library versions (read by the API)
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
└── outputs/                     ← 25 PNG charts, all produced by the current notebooks on the real data
```

**Removed in Session 2 (legacy, not produced by any code):** `outputs/06_roc_curves.png`,
`07_confusion_matrix.png`, `08_shap_importance.png`, `09_shap_beeswarm.png`,
`10_ab_bootstrap.png`, `16_engagement_decay.png`; `data/youtube_trending_full.csv` (held the
old leaky channel columns), `data/category_stats.csv`, `hour_stats.csv`, `weekday_stats.csv`;
`folder_structure.txt`; `models/scaler.pkl`. **Removed in Session 4:** `models/xgboost_viral.json`
(the deployed model is now whichever candidate the rule selects, saved as `viral_model.pkl`).

---

## 5 · Data: Source, Kaggle Loader, Generator & Schema

### Source
- **Primary (now in use):** Kaggle *datasnaek/youtube-new* — "Trending YouTube Video
  Statistics", US region. `data/USvideos.csv` (40,949 rows = one row per video per trending
  day) + `data/US_category_id.json`. Collected 2017-11-14 → 2018-06-14.
- **Download:** `python data_loader.py --kaggle [REGIONS]` → `download_kaggle(regions)` fetches
  `https://www.kaggle.com/api/v1/datasets/download/datasnaek/youtube-new` (Kaggle's official
  public endpoint; works without an API key; the archive is 210,575,746 bytes ≈ 201 MB with all
  10 countries), saves it to a temporary folder and extracts only the requested countries'
  `<R>videos.csv` and `<R>_category_id.json` into `data/` (default US).
- **Replication data (downloaded with the user's approval):** Session 4 — Canada
  (`CAvideos.csv`, 24,427 unique videos, median 1 day on the list) and Great Britain
  (`GBvideos.csv`, 3,272 unique videos, median 10 days). Session 5 — Germany (`DEvideos.csv`,
  29,627 videos, median 1 day), France (`FRvideos.csv`, 30,581, 1 day) and India (`INvideos.csv`,
  16,307, 2 days), loaded for the first time by the final check. All git-ignored; run by
  `src/replicate.py`.
- **Selection:** `src/train.py:load_data()` uses the Kaggle files when `data/USvideos.csv`
  exists, else the synthetic CSV. Notebooks, SQL and Tableau all go through it.
- **Fallback:** synthetic data from `data_loader.generate_dataset()` — kept for the tests and
  for running without the download.

### Kaggle loader (`load_kaggle_dataset`)
1. Validates the required Kaggle columns (raises `ValueError` if any are missing).
2. Keeps **one row per video** so no video can sit on both sides of the split: 40,949 →
   **6,351** videos. `stats="first"` (default since v6, `KAGGLE_STATS`) keeps the **first**
   trending day's views, likes, dislikes and comments; `stats="last"` keeps the final day (v1–v5).
3. `trending_date` = the first day the video trended (for days-to-trend and the cohort);
   `stats_date` = the day the kept stats were recorded (= `trending_date` under v6), used for
   as-of channel history. Reference columns, never model inputs: `views_final` (last-day views)
   and `days_on_list` (number of trending days; US median 6, final/first views median ratio 1.63).
4. `tag_count` from the `|`-separated `tags` column (`[none]` → 0).
5. `category` from `US_category_id.json` (unknown id → `Unknown`; no JSON → `Category <id>`).
6. Converts flags to booleans, `publish_time` to UTC, counts to int64.
7. Returns the 13 raw columns + `stats_date`, `views_final`, `days_on_list` + the text columns
   `title`, `description`, `tags_text` (first-day values; missing → "", `[none]` tags → "") — 19 columns.

### Raw schema (`RAW_COLUMNS`, 13 columns)
`video_id, channel_title, category, publish_time, trending_date, views, likes, dislikes,
comment_count, tag_count, comments_disabled, ratings_disabled, video_error_or_removed`
(+ `stats_date`, `views_final`, `days_on_list`, `title`, `description`, `tags_text` for Kaggle).

### Descriptive stats (real data, 6,351 videos, first-trending-day stats)
| Metric | Value |
|---|---|
| Channels / categories | 2,198 / 16 |
| Views: mean / median / max | 758K / 271K / 48.4M (last-day stats were 1.96M / 518K / 225M) |
| Views 25th / 75th percentile (whole period) | 84K / 751K |
| Total views | 4.82B |
| Mean engagement rate | 0.0459 |
| Raw views skewness | 11.00 (−0.50 after log transform) |
| log_views ↔ log_likes correlation | 0.861 |
| Days to trend: median / mean | 2 / 22.5 (mean inflated by 95 videos published years before the collection window; oldest publish 2006-07-23) |
| Days on the trending list: median | 6 (US) · 1 (Canada) · 10 (Great Britain) · 1 (Germany) · 1 (France) · 2 (India) |
| Videos whose channel had earlier known history | 64% (power creators, ≥ 5 in the previous 60 days: 25%) |

### Synthetic generator (`data_loader.py`, seed 42) — fallback and tests only
40,500 rows, 12 categories, log-normal views per category (clipped 1K–225M), likes/comments
as category ratios, publish times 2017-11-14 → 2018-06-14 weighted to 14–16 UTC and Tue–Thu,
Zipf channel popularity (5,214 channels appear). **Views depend on category only** — no
channel or timing effect exists — so it validates the pipeline, never findings.

---

## 6 · Feature Dictionary

### Model inputs: 12 pre-publish features (`PRE_PUBLISH_FEATURES` = `BASE_FEATURES`)
| Feature | Definition | Computed in |
|---|---|---|
| `tag_count` | Number of tags | raw |
| `publish_hour` | Hour of publish time (UTC, 0–23) | `engineer_features` |
| `publish_weekday` | Day of week (0 = Mon … 6 = Sun) | `engineer_features` |
| `is_weekend` | 1 if weekday ≥ 5 | `engineer_features` |
| `is_peak_hour` | 1 if hour is 14–17 UTC (`PEAK_HOURS_UTC`) | `engineer_features` |
| `has_no_comments` | 1 if comments disabled | `engineer_features` |
| `has_no_ratings` | 1 if ratings disabled | `engineer_features` |
| `channel_trending_60d` | Number of the channel's earlier videos **whose first-day stats became known in the 60 days before** this video's publish time (`CHANNEL_COUNT_WINDOW_DAYS`) | `add_channel_history_features` |
| `channel_rel_views` | Mean over all the channel's known earlier videos of log1p(first-day views) − the platform's mean log1p(views) in the **14 days before each was known** (0 = platform level, +1 ≈ 2.7× bigger). New channel → 0 | `add_channel_history_features` (`_trailing_level`) |
| `channel_avg_engagement` | Mean engagement rate of those videos | `add_channel_history_features` |
| `is_power_creator` | 1 if `channel_trending_60d` ≥ 5 | `add_channel_history_features` |
| `category_encoded` | Category label-encoded (alphabetical, 0–15) | `engineer_features` |

**"Known" / "observed"** = the end of the video's stats day (`stats_date` = first trending day
for Kaggle under v6; `trending_date` for synthetic data) and never earlier than its own publish
time. So a video never sees its own outcome, a later video, or an *older* video whose stats were
only recorded after this one went live. `channel_trending_count` (all known history; not a model
input since v6) = 0 marks a channel with no history; such a channel gets `channel_rel_views` = 0
and the platform mean engagement.

**Why a 60-day count (v6):** the all-history count grows with the length of the data window, so
the same channel looks "more prolific" later in the data for no reason. A fixed window means the
same thing in every month. 60 days was fixed in the pre-registration, not tuned.

**Why relative, not raw, channel views (Session 3):** raw `channel_avg_views` (still computed,
for EDA) doubled between the training and test periods for established channels (median 541K →
1.14M) only because videos stayed on the list longer. The model read that as "bigger channel"
and over-predicted (mean probability 0.39 vs 0.25 actual; Brier no better than a constant). The
relative version compares each past video with its contemporaries, mirroring the cohort target.
Window 14 days was chosen over 28 and 56 by training-period CV (0.760 / 0.758 / 0.758 in the
screening run). Verified exactly (max error 1.6e-13) against a brute-force loop on 150 real rows.

**`publish_month` is excluded on purpose:** the data spans < 1 year, so with a time split the
test months never appear in training.

### Text features (`TEXT_FEATURES`, 13; computed always, **not model inputs** — v7 rule)
`add_text_features` (called by `engineer_features`; the same function would serve the API):
`title_length`, `title_word_count`, `title_caps_ratio` (upper-case share of letters, 0 if none),
`title_has_question` (?), `title_has_exclaim` (!), `title_has_number` (a digit),
`title_has_brackets` ( `(` or `[` ), `title_promo` (official / trailer / music video / lyric),
`title_has_feat` (ft / feat as words), `title_has_vs` (vs as a word), `desc_length`,
`desc_link_count` ("http" occurrences), `tags_mean_len` (mean characters per tag). All 0 when the
text is missing (synthetic data). Real-data means: title length 49.8, promo 10.4%, links 7.6,
tag length 10.8. Adding them raised CV AP by only +0.0027 (rule: +0.005), so
`USE_TEXT_FEATURES = False` (section 11).

### Post-publish features (EDA only, never model inputs)
| Feature | Formula |
|---|---|
| `like_ratio` / `dislike_ratio` / `comment_ratio` | likes / dislikes / comments ÷ (views + 1) |
| `like_dislike_ratio` | likes ÷ (dislikes + 1) |
| `engagement_rate` | (likes + comments) ÷ (views + 1) |
| `virality_index` | 0.5·like_ratio + 0.3·comment_ratio + 0.2·(ldr ÷ (ldr + 1)) |
| `log_views` / `log_likes` / `log_comments` | log(1 + x) |
| `tag_count_binned` | few (0–5) / medium / many / saturated (30–75) |

### Descriptive channel columns
`channel_avg_views` (as-of mean raw views; EDA only). `channel_trending_count` (all known history;
marks new channels; used for the new/established calibration split).
`add_channel_period_stats` (SQL/Tableau only):
`channel_total_trending`, `channel_period_avg_views`, `channel_period_avg_engagement`,
`is_power_channel` — whole-period totals. Fine for dashboards, **never** model inputs.

### Tag proxy features (`build_nlp_features`; notebook 02 only)
**Proxies of `tag_count`**, not text-mined. Kept for notebook 02's history; the real text features
are in the previous subsection.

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
| `CV_SPLITS` / `CV_SKIP_FOLDS` | 5 (`TimeSeriesSplit`) / 1 — fold 1 is the warm-up, reported but excluded from selection and the OOF threshold |
| `SELECTION_METRIC` | `"ap"` — mean CV average precision decides the deployed model (replaces `DEPLOYED_MODEL`) |
| `ENSEMBLE_NAME` | "Mean ensemble" |
| `KAGGLE_STATS` | `"first"` (first trending day) |
| `CHANNEL_COUNT_WINDOW_DAYS` | 60 (`channel_trending_60d`; fixed in advance) |
| `N_BOOTSTRAP` | 2,000 paired resamples of the test videos |
| `CHANNEL_REL_WINDOW_DAYS` | 14 (window for the platform reference level; CV-chosen) |
| `DEFAULT_DECISION_THRESHOLD` | 0.50 (fallback only; the saved tuned value 0.290 is used) |
| `BASE_FEATURES` / `TEXT_FEATURES` | 12 v6 features / 13 text features |
| `USE_TEXT_FEATURES` | **False** — v7 rule: CV AP gain +0.0027 < +0.005 required |
| `APPLY_PRIOR_SHIFT` | **True** — v7 verdict: Brier improved in US, CA and GB (3 of 3) |
| `PEAK_HOURS_UTC` | (14, 17) |
| `POWER_CREATOR_MIN_VIDEOS` | 5 |
| **XGBoost** | n_estimators 200, learning_rate 0.03, **max_depth 4, min_child_weight 20**, subsample 0.8, colsample_bytree 0.8 (v6 grid of 18 settings scored by mean CV AP on folds 2–5: 0.6005; the top six settings are within 0.003) |
| **Random Forest** | n_estimators 200, max_depth 8, n_jobs −1 |
| **Logistic Regression** | C 0.1, max_iter 500, in a Pipeline: one-hot `category_encoded` + standardized others |
| Artifact paths | `models/viral_model.pkl`, `models/label_encoder.pkl`, `data/pipeline_summary.json`, `data/shap_importance.csv`, `data/youtube_trending.db`, `data/replication_<R>.json` |

---

## 8 · End-to-End Workflow

```
python data_loader.py --kaggle ──► data/USvideos.csv + US_category_id.json
                          │  src/train.py: load_data()  → load_kaggle_dataset (6,351 videos, first-day stats)
                          ▼
  engineer_features()            per-row features (ratios, time, flags, category code)
  add_channel_history_features() as-of channel history: only already-known earlier videos (+ 60-day count)
                          │
                          ▼
  time_split(0.20)               earliest 80% train (→ 2018-03-28) | latest 20% test
                          │
                          ▼
  add_cohort_target(train)       add_cohort_target(test)      (each split labels itself:
  top 25% per trending month     top 25% per trending month    no test info in train labels)
                          │
                          ▼
  For LR (Pipeline), RF, XGBoost, Mean ensemble:
      TimeSeriesSplit(5) inside train -> AP and AUC per fold; means and OOF from folds 2-5
      fit on all train -> test AUC / AP
  Category-rate baseline (train viral rate per category) -> test AUC / AP
  selected = highest mean CV AP  (rule fixed in advance)
                          │
                          ▼
  bootstrap_compare(): paired 95% CIs (AUC and AP) for every scorer and selected-minus-others
  calibration_summary(): Brier vs constant, mean prediction overall / new / established channels
  monthly_prior_shift(): per test month, one log-odds shift -> month mean 0.25 (no labels); reported
      raw and shifted; OOF shifted per fold-month too
  tune_threshold(shifted OOF of the selected model) -> F1-optimal cutoff (0.290; 0.310 on raw)
  walk_forward(): for each test month, retrain on all earlier months, score that month (raw + shifted Brier)
  explain(): permutation SHAP (probability scale) on 300 test rows
                          │
                          ▼
  save_artifacts(): model, encoder, shap_importance.csv, pipeline_summary.json (incl. prior_shift.api_logit_shift)
                          │
                          ▼
  src/predict.py ViralPredictor ──► api/server.py (FastAPI)

  Descriptive branch: src/bi.py build_bi_table() ──► sql/build_database.py (SQLite)
                                                  └► tableau/build_hyper_extract.py (CSVs + .hyper)
  Replication: src/replicate.py ──► the same run_pipeline on CAvideos.csv / GBvideos.csv ──► data/replication_<R>.json
  Gate: tests/test_pipeline.py (93 tests), run by GitHub Actions on every push
```

---

## 9 · Key Design Decisions (and why)

| Decision | Why |
|---|---|
| Pre-publish features only | Usable before posting; engagement signals can't leak into the target |
| Classification at the top 25% | Views are heavily skewed; a threshold is stable and interpretable |
| **First-trending-day stats (v6)** | Last-day views mixed popularity with time on the list (newcomers stayed 12–16 days vs 7–9 from March 2018) and were truncated at the end of collection. The first day is the same point in every video's life |
| **Cohort-relative target (top 25% within the first-trending month)** | First-day views still rose over the period (cutoffs 0.44M → 1.95M); ranking within a month compares like with like. (With last-day views a fixed cutoff made 58% of test videos "viral") |
| **Labels computed separately in train and test** | Train cutoffs never see test videos; test is labelled by its own months, as it would be in deployment |
| Merge cohorts < 100 videos into the nearest month | The split falls mid-month, leaving tiny edge cohorts (train Apr 2018 n = 5, test Mar 2018 n = 32) whose 75th percentile is noise |
| **As-of channel history** (`merge_asof` on stats-observation time) | The only version of "channel authority" that is truly knowable at publish time; leak-free under any split |
| **Channel views relative to contemporaries** (`channel_rel_views`, 14-day reference window) | Raw past views inherit the stay-length drift; relative views are on the same footing in every month. Chosen by CV (0.756 vs 0.753 raw); it also fixed the calibration (Brier 0.189 → 0.168). Test AUC moved 0.740 → 0.730 (inside the CI) — reported, not used to decide |
| **Time-based split** | A model meant for future videos must be judged on future videos; a random split mixes them |
| **TimeSeriesSplit** CV | Every fold trains on the past and validates on the next block, matching deployment |
| **Category-rate baseline** reported | Shows how much the model adds beyond the obvious signal; keeps claims honest |
| **F1-tuned threshold on OOF predictions** | 0.50 is a poor cutoff at a 25% base rate; tuning on test would be leakage |
| LR as a Pipeline with one-hot category | A linear model can't use an arbitrary integer code; the pipeline refits per fold |
| XGBoost hyperparameters from a CV-only grid (re-run after each protocol change) | v6: depth 4, min_child_weight 20 (CV AP 0.6005); the test set is never used |
| **Pre-registration (v6)** | After the US test set had been looked at many times, any further change chosen while looking at it would be test-set selection. Writing the rules down first (section 9b) and judging on never-seen countries removes that |
| **Selection by average precision, folds 2–5** | The task is finding the top 25%, which AP measures directly; fold 1 trains on the first weeks of collection, when 83% of channels look "new" only because the data had just started |
| **Mean ensemble as a candidate** | Averaging LR, RF and XGBoost probabilities is a standard, parameter-free way to reduce variance; it competes under the same rule |
| **Mean ensemble deployed (US)** | Best CV AP (0.609 vs 0.592–0.601). The candidates are within noise on test, so the choice matters little; the rule picked XGBoost in Canada and LR in Great Britain |
| **Model-agnostic SHAP** | TreeExplainer can't explain the ensemble; a permutation explainer on the probability scale explains any selected model the same way (2 permutations per row, 300 rows) |
| **Pickled model** (`viral_model.pkl`) | The deployed model can be any sklearn-style estimator; `MeanEnsemble` lives in `src/models.py` so unpickling works outside the training script |
| **Replication on CA/GB, run once** | A fresh, independent dataset is the only test that the development process cannot have tuned to |
| **Paired bootstrap for model comparisons** | Unpaired CIs overlap heavily on 1,270 videos; pairing (same resampled videos for every model) is what can separate a real 0.017 gap from noise |
| **Monthly prior shift (v7)** | The label fixes each month's viral rate at 25%, so the right mean probability for a month is known in advance. Shifting log-odds by one constant per month uses no labels and keeps the ranking within the month. Chosen over Platt/isotonic on the OOF predictions because the training-period check showed only ~0.02 of over-prediction there — the problem appears in the later months |
| **API uses the most recent month's shift** | One video is scored at a time, so there is no month batch to solve for; the latest month's δ (−0.406) is the best available estimate |
| **Text features not adopted** | The pre-registered rule required +0.005 CV AP; they gave +0.0027. Kept in the code (computed, tested) so the decision can be revisited on fresh data without new code |
| **Notebook 05 descriptive only** | The growth curves use the whole period and views after the first day, so nothing from it may feed the model |
| Report calibration, not just AUC | AUC only checks ranking; the API returns probabilities and tiers, so their level must be checked (Brier vs a constant guess, per-group means) |
| Atomic, retrying writes (`src/io_utils.py`) | Windows antivirus/file watchers briefly lock fresh files; overwriting then fails ("Invalid argument"). Reproduced 1 in 3 runs before the fix, 0 in 6 after |
| Real-data tests skip the exact-artifact check across library versions | Exact numbers can shift between xgboost/sklearn versions; the check must catch stale artifacts, not version noise (versions are saved in the summary) |
| Drop `publish_month` | < 1 year of data → test months unseen in training |
| Commit the raw Kaggle CSV (62.8 MB) | The user asked to commit everything; makes the repo runnable offline. Under GitHub's 100 MB hard limit (above the 50 MB warning) |
| **Don't commit the CA/GB CSVs** (117 MB) | They are only needed to re-run the replication, which re-downloads them in one command; the results are committed as `replication_*.json` |
| Downloader uses Kaggle's public endpoint | No Kaggle API key on the machine; the public dataset downloads anonymously |
| `run_pipeline` + `save_artifacts` shared by script and notebook 04 | One implementation, one summary schema, no drift |
| Shared `src/bi.py` for SQL + Tableau | Both BI outputs come from one definition |
| Descriptive tables use whole-period stats | Right for reporting; clearly documented as never used for training |
| Weekly/monthly BI views keyed on **first trending date** | Publish dates reach back to 2006 (112 weeks of mostly-empty buckets); trending date is the collection window |
| API derives `is_weekend` / `is_peak_hour` / `is_power_creator` | Clients can't send contradictory inputs (`channel_trending_60d` must be ≤ `channel_trending_count`) |
| API tiers by lift over base rate | Probabilities rarely approach 1 at a 25% base rate |
| FastAPI over Flask | Built-in validation (Pydantic) and auto-generated docs |
| Holm correction for families of tests | Avoids reporting chance "significant" results |
| Hermetic tests on synthetic data **plus** real-data regression tests | The synthetic suite never depends on or overwrites artifacts; `TestRealData` (skipped without the Kaggle file) guards the actual results |

---

## 9b · Protocol v6 — written down BEFORE running (Session 4, 2026-12-08)

Recorded before any v6 code was run, so the results cannot shape the rules. Motivation: the
Session 3 diagnostics (section 17, Session 4 entry) showed that the final-day label mixes
popularity with time spent on the list and is cut off at the end of the data.

| Item | Rule (fixed in advance) |
|---|---|
| Video stats | From the video's **first trending day** (the daily Kaggle rows), not its last. Final-day views and days on the list are kept as extra columns for reference only |
| Target | viral = first-day views ≥ the 75th percentile of first-day views among videos that **first trended in the same month**; computed separately inside train and test; cohorts < 100 videos join the nearest month |
| When a past video's stats count as known | End of its first trending day (not when it left the list) |
| Channel features | `channel_rel_views` (mean, over the channel's known earlier videos, of log1p(first-day views) minus the platform's mean in the 14 days before each was known) · `channel_avg_engagement` (all known history) · **`channel_trending_60d`** = number of the channel's videos that became known in the last 60 days (replaces the all-history count, which grows with the data window) · `is_power_creator` = `channel_trending_60d` ≥ 5 |
| Other features | Unchanged: tag_count, publish_hour, publish_weekday, is_weekend, is_peak_hour, has_no_comments, has_no_ratings, category_encoded |
| Candidates | Logistic Regression (pipeline), Random Forest, XGBoost (hyperparameters from the same 18-setting grid, re-scored by the rule below), and the **mean of the three models' probabilities** |
| Selection rule | Highest mean **average precision** over TimeSeriesSplit(5) folds **2–5** of the training period (fold 1 is the warm-up: its training data has 83% "new" channels only because collection had just started). AUC is reported alongside, never used to choose |
| Decision threshold | F1-optimal on the selected model's out-of-fold predictions (folds 2–5) |
| Reporting | US test set (latest 20%) with paired-bootstrap CIs for AUC and AP — **labelled as already seen many times**; plus monthly walk-forward (retrain on everything known before each test month, predict that month) |
| Verdict | A one-shot replication of this exact protocol on the never-seen Canada and Great Britain data (needs the user's download approval). Whatever it shows is reported |
| Fallback (only if the newcomer gap survives the replication) | A causal newcomer-strength feature or recency weighting — not added now |

**Outcome (applied exactly as written):** the code was run once per country. Both replications beat
their category baselines with 95% CIs far from 0 (section 11). The newcomer gap did **not**
survive (Canada 0.25 predicted vs 0.27 actual, Great Britain 0.25 vs 0.26), so the fallback was
**not** triggered. One deviation, recorded: the XGBoost grid's best setting changed (depth 2 → 4),
as the rule required re-scoring; nothing else was tuned.

---

## 9c · Protocol v7 — written down BEFORE running (Session 5, 2026-12-08)

Covers the open items O-13 (probabilities run high), O-4 (text features) and O-14 (growth while
trending). Looked at before writing this, on **training-period data only**: forward-CV calibration
of the v6 ensemble per fold (folds 2–5 pooled ≈ 0.28 predicted vs 0.26 actual; fold 5 alone
0.32 vs 0.26). No text feature had been computed or compared with the label.

| Item | Rule (fixed in advance) |
|---|---|
| **Text features (O-4)** | 13 hand-built, pre-publish features from the first-trending-day title, description and tags: `title_length`, `title_word_count`, `title_caps_ratio` (upper-case share of letters), `title_has_question`, `title_has_exclaim`, `title_has_number`, `title_has_brackets` ( `(` or `[` ), `title_promo` (official / trailer / music video / lyric), `title_has_feat` (ft. / feat), `title_has_vs` (vs / vs.), `desc_length`, `desc_link_count` (http links), `tags_mean_len` (mean characters per tag). Same function for training and the API |
| Adoption rule | Run the full v6 selection (4 candidates, mean CV AP, folds 2–5) with and without the text features on the US **training period only**. Adopt them if the best CV AP rises by **≥ 0.005** and the winning setup's AP is higher in **≥ 3 of the 4** folds. Otherwise keep v6 features and report the result |
| **Calibration (O-13): monthly prior shift** | The label is "top 25% within the trending month", so the correct mean probability of any month's videos is exactly 0.25. When a month's videos are scored, add one constant δ to all their log-odds so their mean probability is 0.25. Uses only the videos' features, never their labels. Ranking within a month is unchanged |
| Where it applies | US test months, walk-forward months, replication test months; the OOF predictions (shifted per validation month) before tuning the threshold. The API applies the δ of the most recent month in the data (saved in the summary) |
| Calibration verdict | Report Brier, mean predicted vs actual, and new vs established channels, before and after, on US test, walk-forward, Canada and Great Britain. Keep the shift if Brier improves on at least 2 of the 3 countries' test sets |
| **Growth while trending (O-14)** | Descriptive only (new notebook 05) from the daily rows: views growth curves by day on the list, by category and new vs established channels; rank agreement between first-day and last-day views within each month; how many first-day "viral" videos are also last-day "viral" |
| Verdict data | Canada and Great Britain have now been used once (v6 replication), so they are a second look. Fresh countries from the same archive (e.g. DE, FR, IN) only with the user's download approval |
| Everything else | Unchanged from v6 (section 9b): candidates, selection metric, folds, XGBoost settings, threshold method |

**Outcome (applied exactly as written):**
- **Text features: not adopted.** Best CV AP 0.6089 → 0.6117 (+0.0027; rule +0.005); higher in 3 of 4
  folds (the second condition was met, the first was not). Both best setups were the mean ensemble.
- **Monthly prior shift: kept.** Brier improved on all three test sets: US 0.1685 → 0.1626,
  Canada 0.1174 → 0.1172, GB 0.1608 → 0.1588 (3 of 3; rule ≥ 2). The Canada gain is negligible
  (it was already calibrated). Walk-forward Brier improved in every US month (pooled 0.1643 → 0.1599),
  Canada (0.1174 → 0.1171) and GB (0.1583 → 0.1567).
- **Growth while trending:** notebook 05 (section 11).
- Fresh countries: see the addendum below.

**Addendum — fresh-country check, written down BEFORE downloading (Session 5, after the user approved
the download of Germany, France and India):** the frozen v7 code (`src/replicate.py`, nothing
re-tuned) is run once on each of DE, FR and IN, which have never been loaded in this project.
Reported whatever they show:
1. **Core claim:** the selected model beats the category baseline with paired-bootstrap 95% CIs for
   both the AUC and the AP gain excluding 0 — in how many of the 3 countries.
2. **Calibration:** the monthly shift improves Brier on the test set — kept as the project setting
   if it holds in at least 2 of 3 (the 9c rule); if it fails in 2 or more, the shift is reported
   as not generalising and `APPLY_PRIOR_SHIFT` is set back to False.
3. **Newcomer gap:** new-channel mean prediction vs actual rate, raw and shifted (answers O-10).
4. **Text features:** not re-decided (the US rule stands); the CV AP with and without them on each
   country's training period is reported as a descriptive check.

**Outcome (run once per country, as written):**
1. **Core claim: 3 of 3.** Gain CIs (AUC / AP): Germany +0.296…+0.331 / +0.447…+0.490; France
   +0.248…+0.281 / +0.421…+0.464; India +0.204…+0.241 / +0.380…+0.440.
2. **Calibration: 3 of 3** → the shift stays. Brier raw → shifted: Germany 0.1078 → 0.1021, France
   0.1230 → 0.1078, India 0.0945 → 0.0943 (negligible). Raw mean predictions were 0.308, 0.337 and
   0.278 vs 0.250 — the over-prediction was general, not a US quirk.
3. **Newcomer gap: present in all three** (raw predicted vs actual: Germany 0.281 vs 0.308, France
   0.232 vs 0.342, India 0.245 vs 0.279); after the shift wider (0.174, 0.122, 0.206). With France
   showing the same ~0.11 gap as the US, the v6 conclusion "US-specific" is withdrawn (I-66, O-10).
4. **Text features (descriptive):** best CV AP with vs without text — Germany +0.0092 (higher in
   4 / 4 folds), France +0.0100 (4 / 4), India +0.0029 (3 / 4). Germany and France would pass the US
   adoption rule; India would not. Not acted on (the rule was decided on the US); recorded as O-17.

---

## 10 · Notebook Guide

| Notebook | Sections | Charts |
|---|---|---|
| **01_eda** | Setup & loading (`load_data`) · overview · view distribution · category engagement · correlation matrix · publish-time patterns · engagement boxplot · virality index · statistical tests (a)–(e) · summary | 01–06 |
| **02_content_nlp_analysis** | Loading (+ as-of channel history, cohort target) · tag strategy · category profile matrix · tag proxies viral vs non-viral (Holm) · mutual information · tag × category Spearman (Holm) · brand-tag proxy · **real text features (v7): viral rates, Spearman, mutual information, adoption result** · summary | 07–11 |
| **03_time_series_analysis** | Loading · days-to-trend by category · weekly trends · weekday × hour heatmap + chi-square tests · ADF · seasonal decomposition · empirical time-to-trend curves · summary | 12–16 |
| **04_ml_pipeline** | `run_pipeline()` · feature list · time split & class balance · model table (CV AP/AUC per fold, test AP/AUC with **bootstrap CIs + paired differences**) · ROC/PR (4 candidates) · threshold, report, confusion matrix · CV-vs-test AP chart · SHAP importance · SHAP beeswarm · full-size bootstrap A/B on viral rate + chi-square (views secondary) · calibration (new vs established channels, **raw and after the monthly shift**) · business impact (top-k, deployed scores) · **monthly walk-forward** (raw and shifted Brier) · `save_artifacts()` · summary | 17–22 |
| **05_trending_growth** | Daily rows (40,899 after de-duplicating same-day repeats) · growth curves by day on the list · stay length by month and new vs established · growth by category · first-day vs last-day label agreement (Spearman, Cohen's κ, overlap, newcomer share) · summary | 23–25 |

All five were executed headless on the real data with 0 errors (last run: Session 5, v7 code). Charts are
saved with `save_fig` (atomic, retrying). Running notebook 04 rewrites
the same artifacts as `src/train.py`, with identical content (same code, deterministic seeds).

---

## 11 · Results & Findings

All numbers are from the real Kaggle data, protocol v7 (= v6 features and model + monthly
calibration shift; first-trending-day stats). AUC and AP are those of the raw model scores; the shift
changes probabilities, not the within-month ranking.
**The US test set was inspected many times during development** (Sessions 2–4), so its numbers
are optimistic; the replication below is the independent check.

### Model performance, US (time split; CV = TimeSeriesSplit(5), folds 2–5)
| Model | CV AP | CV AUC | Test AP (95% CI) | Test AUC (95% CI) |
|---|---|---|---|---|
| Logistic Regression (one-hot + scaling) | 0.5918 ± 0.0425 | 0.7659 | 0.5076 (0.454–0.565) | 0.7154 (0.683–0.749) |
| Random Forest | 0.6001 ± 0.0312 | 0.7593 | 0.4909 (0.439–0.549) | 0.7201 (0.690–0.751) |
| XGBoost (depth 4, mcw 20) | 0.6005 ± 0.0379 | 0.7633 | 0.5023 (0.451–0.558) | 0.7122 (0.680–0.744) |
| **Mean ensemble (selected)** | **0.6089 ± 0.0413** | **0.7683** | **0.5131 (0.462–0.569)** | **0.7182 (0.686–0.751)** |
| Category-rate baseline | — | — | 0.3014 (0.268–0.340) | 0.6132 (0.581–0.647) |

Train 5,081 videos (publish ≤ 2018-03-28), test 1,270 (2018-03-28 → 2018-06-14). Fold 1 (warm-up,
reported only): AP 0.40 (XGBoost) to 0.55 (ensemble).

**Paired bootstrap (2,000 resamples), ensemble minus:**
| Compared with | AP diff (95% CI) | AUC diff (95% CI) | Reading |
|---|---|---|---|
| Category baseline | **+0.212** (+0.167 to +0.261) | **+0.105** (+0.067 to +0.146) | Large, certain gain |
| Logistic Regression | +0.005 (−0.014 to +0.024) | +0.003 (−0.005 to +0.011) | Noise |
| Random Forest | +0.021 (+0.002 to +0.041) | −0.002 (−0.009 to +0.005) | Level on AUC |
| XGBoost | +0.011 (−0.002 to +0.024) | +0.006 (+0.001 to +0.011) | Tiny |

The v5 problem "Random Forest measurably better than the deployed model" is gone: under v6 all
candidates are within ~0.02 of each other, and the gain over the baseline nearly doubled
(v5 +0.058 AUC → v6 +0.105), because the first-day label no longer rewards a video simply for
staying on the list.

### Replication: the verdict (Canada and Great Britain, run once)
`python src/replicate.py` — identical code and settings; nothing re-tuned.

| Country | Videos (train / test) | Selected by the rule | Test AUC (95% CI) | Test AP (95% CI) | Baseline AUC / AP | Gain CIs (AUC / AP) |
|---|---|---|---|---|---|---|
| US (seen many times) | 6,351 (5,081 / 1,270) | Mean ensemble | 0.718 (0.686–0.751) | 0.513 (0.462–0.569) | 0.613 / 0.301 | +0.067…+0.146 / +0.167…+0.261 |
| **Canada** | 24,427 (19,542 / 4,885) | XGBoost | **0.871** (0.861–0.883) | 0.729 (0.706–0.754) | 0.627 / 0.344 | +0.227…+0.263 / +0.359…+0.409 |
| **Great Britain** | 3,272 (2,618 / 654) | Logistic Regression | **0.749** (0.708–0.792) | 0.513 (0.435–0.594) | 0.650 / 0.347 | +0.055…+0.141 / +0.109…+0.231 |
| **Germany** (fresh) | 29,627 (23,702 / 5,925) | XGBoost | **0.915** (0.908–0.923) | 0.796 (0.777–0.814) | 0.602 / 0.326 | +0.296…+0.331 / +0.447…+0.490 |
| **France** (fresh) | 30,581 (24,465 / 6,116) | Mean ensemble | **0.888** (0.879–0.897) | 0.780 (0.761–0.799) | 0.624 / 0.337 | +0.248…+0.281 / +0.421…+0.464 |
| **India** (fresh) | 16,307 (13,046 / 3,261) | Random Forest | **0.914** (0.902–0.926) | 0.823 (0.798–0.845) | 0.692 / 0.411 | +0.204…+0.241 / +0.380…+0.440 |

| Country | Brier raw → shifted (constant) | Mean predicted raw / shifted vs actual | New channels raw / shifted vs actual | Established raw / shifted vs actual | Walk-forward pooled AUC |
|---|---|---|---|---|---|
| US | 0.1685 → **0.1626** (0.188) | 0.317 / 0.250 vs 0.251 | 0.207 / 0.149 vs 0.325 (n = 194) | 0.337 / 0.268 vs 0.238 | 0.730 |
| Canada | 0.1174 → **0.1172** (0.188) | 0.258 / 0.250 vs 0.250 | 0.247 / 0.234 vs 0.275 | 0.260 / 0.253 vs 0.247 | 0.872 |
| Great Britain | 0.1608 → **0.1588** (0.188) | 0.296 / 0.250 vs 0.251 | 0.255 / 0.207 vs 0.257 | 0.315 / 0.270 vs 0.248 | 0.762 |
| Germany (fresh) | 0.1078 → **0.1021** (0.188) | 0.308 / 0.250 vs 0.250 | 0.281 / 0.174 vs 0.308 | 0.312 / 0.262 vs 0.241 | 0.916 |
| France (fresh) | 0.1230 → **0.1078** (0.188) | 0.337 / 0.250 vs 0.250 | 0.232 / 0.122 vs 0.342 | 0.353 / 0.270 vs 0.236 | 0.890 |
| India (fresh) | 0.0945 → **0.0943** (0.188) | 0.278 / 0.250 vs 0.251 | 0.245 / 0.206 vs 0.279 | 0.279 / 0.252 vs 0.250 | 0.909 |

Tuned thresholds and F1 (raw → shifted scores): US 0.310 → 0.290, F1 0.495 → 0.488; Canada
0.380 → 0.435, F1 0.662 → 0.646; GB 0.320 → 0.210, F1 0.525 → 0.516. The shift costs a little F1
everywhere: it is set per month, so one cutoff no longer means exactly the same thing across months.
Deployed F1 in the fresh countries: Germany 0.704 (threshold 0.410), France 0.667 (0.355), India
0.748 (0.285). Walk-forward Brier improved in every Germany and France month; India's April got
0.0002 worse (0.1035 → 0.1037), May and June improved slightly.

**Why Canada, Germany, France and India score so much higher (checked, not a leak):** their lists
turn over daily (median 1–2 days on the list vs 6 in the US and 10 in GB; Canada 1.7 rows per video
vs 6.4 US), so channels build long track records. Median earlier videos for test videos with
history: Canada 19, Germany 16, France 13, India 27 (US 8, GB 5); share of test videos with history:
Germany 87%, France 87%, India 97%. The causal `channel_rel_views` alone reaches test AUC 0.841
(Canada), 0.873 (Germany), 0.848 (France), 0.905 (India) vs 0.681 (US) and 0.696 (GB). The feature
passes the same brute-force and hand-case tests as in the US.

**Reading:** the pipeline's core claim — pre-publish channel track record plus category beats
category alone by a wide, certain margin — holds in **six countries**, three of them never loaded
until the final check. The rule picked four different models across the six, which is consistent
with the candidates being close: the features matter, the model family hardly does.

### Monthly walk-forward, US (retrain on everything known before each month)
| Month | Train videos | Test videos | AUC | AP | Baseline AUC | Mean pred vs actual | New channels: pred vs actual |
|---|---|---|---|---|---|---|---|
| 2018-04 | 5,108 | 534 | 0.740 | 0.548 | 0.623 | 0.320 vs 0.251 | 0.199 vs 0.277 (n = 94) |
| 2018-05 | 5,642 | 543 | 0.712 | 0.498 | 0.597 | 0.298 vs 0.251 | 0.227 vs 0.338 (n = 68) |
| 2018-06 | 6,185 | 166 | 0.761 | 0.589 | 0.643 | 0.302 vs 0.253 | 0.253 vs 0.414 (n = 29) |
| Pooled | | 1,243 | 0.730 | 0.527 | | | |

Brier raw → shifted per month: April 0.1645 → 0.1583, May 0.1670 → 0.1638, June 0.1544 → 0.1524
(pooled 0.1643 → 0.1599). Raw scores over-predict by ~0.05–0.07 in every month; the shift removes
that, but not the newcomer gap (shifted newcomers: 0.141 / 0.181 / 0.200 vs 0.277 / 0.338 / 0.414).
Canada: May 0.867, June 0.884; GB: April 0.805, May 0.736, June 0.734.

### Calibration (selected ensemble, US test period)
| | Mean predicted, raw | After the monthly shift (deployed) | Actual viral rate |
|---|---|---|---|
| All 1,270 videos | 0.317 | **0.250** | 0.251 |
| Established channels (1,076) | 0.337 | 0.268 | 0.238 |
| Channels with no known history (194) | 0.207 | 0.149 | 0.325 |

Brier 0.169 raw → **0.163** shifted, vs 0.188 for always predicting the base rate. Shifts per test
month: April −0.438, May −0.361, June −0.406 (log-odds). The shift fixes the overall level (the v6
problem, I-61); it makes the newcomer gap *wider* (0.149 vs 0.325), because it lowers every video
by the same log-odds — a gap between groups needs features, not a level correction.

### Text features (v7 adoption test, US training period, CV AP folds 2–5)
| Candidate | v6 features | v6 + 13 text features |
|---|---|---|
| Logistic Regression | 0.5918 | 0.5888 |
| Random Forest | 0.6001 | 0.6058 |
| XGBoost | 0.6005 | 0.6005 |
| **Mean ensemble (best in both)** | **0.6089** | **0.6117** |

Gain +0.0027 (rule +0.005) → **not adopted**; folds 2–5 ensemble 0.650 / 0.540 / 0.616 / 0.630 →
0.643 / 0.549 / 0.617 / 0.638. Descriptively (notebook 02, whole data): promo titles ("official",
"trailer", …) are viral 39.5% vs 23.4%, brackets 34% vs 23%, "ft." 38% vs 25%, "vs" 38% vs 25%;
but mutual information is ≤ 0.014 for every text feature (`channel_rel_views` 0.081) — the signal
mostly duplicates what channel and category already say (official music videos come from big
channels in Music).

### Growth while trending (notebook 05, US daily rows, descriptive)
| Finding | Number |
|---|---|
| Median views vs the first trending day (videos still on the list) | 1.31× after 1 day · 1.67× after 3 · 1.97× after 5 · 2.09× after 7 · 2.54× after 14 · 2.68× after 21 |
| Videos still on the list | 6,351 on day 0 → 3,256 on day 5 → 441 on day 14 |
| Median final / first-day views | 1.63× (stay median 6 days; 200 videos still on the list at the end of collection, excluded from stays) |
| Stays by month, established vs new channels (median days) | Nov–Feb 4–6 for both · Mar 10 vs 12 · Apr 8.5 vs 13.5 · May 9 vs 15 |
| Growth vs time on the list | Spearman ρ = 0.64 |
| Category growth (final / first) | Music 2.93× (7 days) · Film 1.85× · … · News 1.43× · Sports 1.26× (4 days) |
| First- vs last-day views, same month | Spearman 0.94 (Nov 2017) → 0.88 (Apr–May 2018) |
| Viral labels, first-day vs last-day | Cohen's κ 0.78 (Nov) → 0.68 (Apr); 74–84% of first-day viral videos are also last-day viral |
| New channels' share of viral videos, first-day vs last-day label | Larger under the last-day label in every month from December (e.g. Apr 19% vs 26%, May 17% vs 22%) |

**Reading:** the last-day label (v1–v5) partly measured *how long* a video stayed on the list, and
from March 2018 new channels stayed longest — the full daily data confirms the Session 4 reason for
switching to first-day views. Growth *before* trending is not in the data.

**History of the headline number:** v1 0.7711 (leaky: whole-data channel stats, synthetic) →
v2 0.6223 (train-split channel stats, still self-inclusive in training; random split) →
v3 0.7118 (as-of history, time split; synthetic, ≈ category baseline by construction) →
v4 0.7401 test (real data, cohort target, raw channel views; Brier no better than a constant) →
v5 0.7300 test, +0.058 over baseline (channel views relative to contemporaries; last-day label) →
**v6 0.7182 test, +0.105 over baseline (first-day label, 60-day count, AP selection,
pre-registered); replicated: Canada 0.871, Great Britain 0.749.** A lower AUC with a larger gain
is not a contradiction: the first-day label is harder for category alone (baseline 0.673 → 0.613).

### Decision threshold (ensemble, US test period)
Deployed (shifted) scores:

| Threshold | Flagged | True positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 0.50 (default) | 144 | 89 | 0.618 | 0.279 | 0.384 |
| **0.290 (tuned on shifted OOF, folds 2–5)** | 365 | 167 | 0.458 | 0.524 | **0.488** |

Classification report at 0.290: Non-viral precision 0.83 / recall 0.79; Viral 0.46 / 0.52;
accuracy 0.72 (1,270 test videos, 319 viral). Raw scores (v6) at 0.310 gave precision 0.405,
recall 0.636, F1 0.495.

### Business impact (deployed scores, US test period; base rate 0.251)
| Review top … by score | Videos | Precision | Lift vs random | Share of all viral found | Median first-day views |
|---|---|---|---|---|---|
| **5%** | 63 | 0.730 | **2.91×** | 14.4% | 2.33M |
| 10% | 127 | 0.630 | 2.51× | 25.1% | 1.97M |
| 20% | 254 | 0.520 | 2.07× | 41.4% | 1.47M |
| 30% | 381 | 0.459 | 1.83× | 54.9% | 1.36M |

(Raw scores: top 5% at 0.746 / 2.97×. The month-by-month shift reorders a few videos across months.)

(Median first-day views of all test videos: 0.75M.)

### Feature importance (selected ensemble; share of mean |SHAP|, probability scale)
| Rank | Feature | Share | | Rank | Feature | Share |
|---|---|---|---|---|---|---|
| 1 | `channel_rel_views` | 57.4% | | 7 | `is_peak_hour` | 2.2% |
| 2 | `category_encoded` | 12.9% | | 8 | `is_weekend` | 2.1% |
| 3 | `tag_count` | 8.6% | | 9 | `publish_weekday` | 1.7% |
| 4 | `channel_avg_engagement` | 5.4% | | 10 | `is_power_creator` | 1.3% |
| 5 | `publish_hour` | 4.4% | | 11 | `has_no_comments` | 0.9% |
| 6 | `channel_trending_60d` | 2.9% | | 12 | `has_no_ratings` | 0.2% |

`channel_rel_views` is also first in Canada and Great Britain. Mutual information (notebook 02):
`channel_rel_views` 0.081, `category_encoded` 0.021, `channel_avg_engagement` 0.018,
`channel_trending_60d` 0.010; weekend/peak/power flags ≈ 0.

### Statistical tests (executed notebook outputs, first-day stats)
| Question | Test | Result |
|---|---|---|
| Category vs engagement rate | Kruskal-Wallis | **Yes**: H = 1,524, p < 1e-300 |
| Peak hours (14–17 UTC) → more views? | Mann-Whitney U (one-sided) | **No**: p = 0.99 (peak median 263K vs 280K) |
| Weekday vs views | Kruskal-Wallis | **Yes, small**: H = 16.2, p = 0.013 |
| Viral rate vs hour | Chi-square | **Yes**: p = 0.0006 (highest-looking 09:00 UTC) |
| Viral rate vs weekday | Chi-square | **No**: p = 0.46 |
| Music vs News engagement | Mann-Whitney U | Music 4.06× higher median, p ≈ 1e-126 |
| Tag count vs viral | Spearman | **Yes, weak**: ρ = 0.085, p < 0.001 (≈ 20% at ≤ 10 tags → 28–30% at 21+) |
| Tag proxies, viral vs non-viral | Mann-Whitney + Holm | Significant except `has_brand_tags` (expected: proxies are functions of `tag_count`) |
| Tag count vs viral per category (14 tests) | Spearman + Holm | Significant only for **Sports** (ρ = 0.34) |
| Brand-style tags → views / viral rate | Mann-Whitney / rates | Different distribution (p < 0.001), similar means, lower viral rate (21.6% vs 25.3%) |
| **Power creators (≥ 5 known in the previous 60 days) vs others — viral rate** | Bootstrap (full group sizes) + chi-square | **No difference**: 25.8% vs 24.8%, +1.0 pt, 95% CI [−1.5, +3.5], χ² p = 0.46 (n = 1,587 vs 4,764) |
| Same, raw first-day views (secondary) | Mann-Whitney | Median 358K vs 239K (p = 8e-16) but mean 0.67M vs 0.79M |
| Daily new-trending volume stationary? | ADF | **No**: p = 0.12 (fewer new entrants from March 2018; trend 36% of variance) |
| Weekly seasonality | seasonal_decompose | 7-day component ≈ 4.7% of variance |

The v5 finding "prolific channels are viral *less* often (22.0% vs 26.5%)" does not survive v6:
it came from the all-history count and the last-day label (prolific channels' videos left the
list sooner, so their last-day views were smaller).

### Category profile (whole period, first-day views, cohort viral rate)
| Category | Videos | Median views | Mean engagement | Viral rate |
|---|---|---|---|---|
| Gaming | 103 | 652,300 | 0.0529 | 40.8% |
| Comedy | 547 | 468,522 | 0.0555 | 36.2% |
| Film & Animation | 318 | 371,257 | 0.0388 | 35.9% |
| Music | 799 | 360,001 | 0.0807 | 34.2% |
| Entertainment | 1,619 | 319,412 | 0.0368 | 26.8% |
| Sports | 451 | 305,899 | 0.0193 | 25.5% |
| Autos & Vehicles | 70 | 169,928 | 0.0216 | 24.3% |
| People & Blogs | 498 | 224,029 | 0.0530 | 22.9% |
| Science & Technology | 380 | 236,786 | 0.0410 | 21.6% |
| Howto & Style | 595 | 242,099 | 0.0584 | 17.3% |
| Nonprofits & Activism | 14 | 28,776 | 0.0452 | 14.3% |
| Education | 250 | 230,945 | 0.0472 | 12.8% |
| Pets & Animals | 138 | 155,169 | 0.0504 | 10.9% |
| News & Politics | 505 | 84,428 | 0.0223 | 8.9% |
| Travel & Events | 60 | 185,496 | 0.0299 | 6.7% |
| Shows | 4 | 383,648 | 0.0348 | 0.0% |

Platform median 270,902 first-day views. With last-day stats Music led (45% viral, median 1.10M):
Music videos stay on the list longest and keep gathering views; on the first day Gaming, Comedy
and Film are ahead.

### Time to trend (median calendar days)
1 day: Comedy, Gaming, Music, News & Politics, Sports · 2 days: most other categories ·
3 days: Nonprofits & Activism. 92–98% of videos trend within 7 days in every category.

### SQL creator tiers (whole-period trending count; descriptive)
Long Tail (1 video) viral rate 0.164 · Rising (2–4) 0.246 · Mid (5–9) 0.269 · Top (10+) 0.292.
(With last-day stats the Top tier was *below* Rising/Mid; descriptive whole-period counts, so not
comparable with the causal 60-day A/B above.)

### Takeaways
1. **The channel's track record is the signal, in six countries.** How big the channel's earlier
   videos were versus their contemporaries is 57% of the US model's SHAP importance and alone gives
   test AUC 0.84–0.91 in the high-turnover countries; the model beats a category-only baseline by
   +0.105 AUC (US), +0.245 (Canada), +0.099 (GB), +0.314 (Germany), +0.264 (France) and +0.222
   (India), every CI excluding 0.
2. **How big, not how many.** Recent trending volume (60-day count) adds little, and power creators
   are viral as often as others.
3. **Category matters** (Gaming 41% viral vs News 9%), timing a little (hour significant, weekday not
   for viral rate, the "14–17 UTC peak" myth not supported), tags weakly.
4. **Measure every item at the same point in its life.** First-day stats removed the
   time-on-list confound and doubled the measurable gain over the baseline.
5. **Practical value:** the top 5% by score are viral at 2.9× the base rate (73% precision).
6. **Probabilities now mean what they say on average** (monthly shift; Brier better in all six
   countries). **New channels are under-predicted in 5 of 6 countries** (≈ 0.11 in the US and France)
   — a general gap, not a US quirk, and the next modelling target.
7. **Simple title text adds almost nothing in the US** (+0.003 CV AP) but about +0.01 in Germany and
   France — where it might be worth a new pre-registered test (O-17).
8. **Views keep growing for weeks on the list** (2.5× by day 14), and how long a video stays drives
   that growth — the reason the label uses the first day.

---

## 12 · API Reference (`api/server.py`, `src/predict.py`)

Start with `uvicorn api.server:app --reload --port 8000`; Swagger docs at `/docs`. Version 2.1.0.

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Health check |
| GET | `/model/info` | Deployed model name, split info, **target definition**, test metrics (AUC/AP, CV), category baseline, selection rule, calibration (raw and shifted), **prior shift** (method, per-month δ, API δ, thresholds), decision threshold, valid categories, features, SHAP importance |
| POST | `/predict` | Score one video |
| POST | `/predict/batch` | Score 1–100 videos (one vectorized model call) |

**Request fields** (all optional): `publish_time` (ISO, UTC if no offset; replaces hour and weekday) ·
`channel_videos` (up to 1,000 objects with `trending_date`, `views`, `likes`, `comment_count`, all from each
video's first trending day; needs `publish_time`; can't be combined with the `channel_*` summary fields — else 422) · `category` (default Entertainment; must be one of the 16
categories the model knows — else **422**) · `tag_count` 0–500 (10) · `publish_hour` 0–23 (15) ·
`publish_weekday` 0–6 (2) · `has_no_comments` bool · `has_no_ratings` bool ·
`channel_trending_count` ≥ 0 (0) · `channel_trending_60d` ≥ 0 (optional; defaults to
`channel_trending_count`; must not exceed it — else 422) · `channel_avg_views` ≥ 0 (optional) ·
`channel_avg_engagement` 0–1 (optional).

**Derived by the server:** `is_weekend`, `is_peak_hour`, `is_power_creator` (from
`channel_trending_60d` ≥ 5), and the channel features, in one of two ways:
- **Exact (`channel_videos` + `publish_time`):** `features.channel_features_at_publish` applies the training
  rules: only videos whose first trending day ended before `publish_time`; each one's log views minus the
  platform level of **its own** time; the count over the last 60 days. The daily levels (214 days) are saved
  by training in the summary as `platform_history`. After the data ends, the last level is used.
- **Approximate (summary fields, no dates):** `channel_rel_views = log1p(channel_avg_views) −
  history_log_views_level` (12.598 ≈ 0.30M first-day views: the mean level the latest month's channel
  histories were measured against). Send the channel's **typical (median) first-day** views.

A new channel (empty `channel_videos`, or `channel_trending_count` 0) gets `channel_rel_views = 0`. Its
engagement is the platform mean known at `publish_time`, or the overall mean (0.0459) without one. training. The model is loaded from `models/viral_model.pkl` (any pickled sklearn-style classifier).
**Calibration:** the predictor adds the saved `prior_shift.api_logit_shift` (−0.406, the most recent
test month's δ) to the model's log-odds when `prior_shift.applied` is true — the same
`apply_logit_shift` used in training (`src/models.py`).

**Response:** `viral_probability` (calibrated), `viral_prediction` (probability ≥ saved threshold 0.290),
`likelihood_tier`, `lift_vs_base_rate`, `threshold_used`, `interpretation` (phrased as "top 25%
of its month's trending videos").

**Likelihood tiers (lift = probability ÷ training viral rate 0.25):** Very High ≥ 2.0 ·
High ≥ 1.5 · Moderate ≥ 1.0 · Low ≥ 0.5 · Very Low < 0.5.

**Verified (Session 6):** "Nintendo Labo" (videogamedunkey, 2018-05-06) with its channel's dated videos →
**0.748**, "Very High" (pipeline 0.756; the only difference is the June instead of the May calibration
shift; before Session 6 the API gave 0.351). Undated example (Music, 20 tags, 15:00 Wednesday, 8 trending
videos, engagement 0.05): typical views 10M → 0.775, 1M → 0.430, 300K → 0.167; new channel → 0.160.

**Errors:** bad input → 422; model files missing → 503.

---

## 13 · Test Suite (`tests/test_pipeline.py`, 93 tests)

Hermetic core: a session fixture trains a small model (4,000 synthetic rows) and saves it to a
temp folder; predictor and API tests use that, so nothing depends on or overwrites `models/` or
`data/`. `TestRealData` runs the full pipeline once on the real file (skipped if it is absent).
CI: `.github/workflows/tests.yml` runs everything on every push / pull request.

| Class | # | What it checks |
|---|---|---|
| `TestDataLoading` | 7 | exact raw schema, no negatives, views 1K–250M, all 12 synthetic categories, trending ≥ publish date, likes ≤ views, reproducible |
| `TestKaggleLoader` | 7 | on a fabricated Kaggle-format CSV + JSON: one row per video with **first-day** stats, `views_final`, `days_on_list`; **text columns taken from the first day** (not an edited later title), `[none]` / missing → ""; `stats="last"` option and invalid value; region file names; tag parsing, category mapping, flags; runs through the feature pipeline (as-of rule excludes a not-yet-observed video); missing columns raise |
| `TestFeatureEngineering` | 10 | ratio bounds, log transforms, temporal ranges, derived flags consistent (power creator from the 60-day count; 60d ≤ total), no NaN in model features, no post-publish overlap, `get_feature_matrix` errors, calendar-day `days_to_trend`, **text-feature hand cases** ("Versus" is not "vs", caps ratio, links, tag lengths, missing text), **text features 0 without text** |
| `TestChannelHistory` | 8 | never uses own / unobserved videos (hand-computed raw **and relative** values), relative views use only the 14-day trailing window, **60-day count drops older videos** (hand case), later videos don't change earlier features, own views don't affect own features, new-channel fallback (rel = 0), brute-force cross-check of count, 60-day count, raw and relative views on 60 random rows, idempotent and order-preserving |
| `TestSplitAndTarget` | 6 | split strictly chronological and disjoint, bad `test_size` rejected, **cohort labels computed within each split**, **small cohorts merged into the nearest month**, **cohort target removes a level drift** (equal viral rates despite a 5× view shift), explicit threshold reused by `add_target` |
| `TestTraining` | 16 | all models beat random, CV folds are forward-chaining, `tune_threshold` correctness, LR pipeline has one-hot prep, **4 candidates and the selection rule** (selected = best CV AP), **warm-up fold excluded** from means and OOF, **ensemble = mean of members and survives pickling**, **walk-forward trains only on earlier months**, summary schema (CIs contain the AUC and AP, SHAP shares sum to 1) + JSON-serializable, **paired bootstrap** sanity for AUC and AP, calibration summary on a hand case, **monthly prior shift** (each month's mean = 0.25, direction of δ, ranking within a month unchanged), **shift applied consistently** (threshold, API δ = last month's), **threshold metrics computed on the deployed probabilities**, replication needs the region file, saved summary matches the run |
| `TestPredictor` | 12 | output keys/ranges, uses saved threshold, **applies the saved shift**, derived flags, **power creator from the 60-day count** (default and > total rejected), **SHAP importance and model name from the summary**, new-channel fallback, relative views use the saved platform level, unknown category rejected, batch = single, Music > Travel, missing model raises |
| `TestTrainingServingParity` | 5 | **every test video gives identical features (1e-9) and the same probability through the pipeline and the predictor** (requests include later videos, which must be ignored), the same over HTTP, a hand case for each video's own-time level, publish time converted to UTC, contradictory or incomplete history rejected |
| `TestAPI` | 6 | health, predict, defaults, 422 validation (hour 24, count −1, 60d −1, 60d > count, bad category), batch (incl. empty and 101 rejected), `/model/info` (model name, AP/AUC, features = SHAP keys) |
| `TestSQL` | 1 | builds a SQLite DB and runs **every** query in `metrics.sql`; all return rows |
| `TestTableau` | 1 | fact-table columns and the 4 summary tables |
| `TestConfig` | 5 | unique features, `publish_month` not a feature, settings valid (**v6: AP selection, first-day stats, `.pkl` model path**), raw `channel_avg_views` not a model feature, **v7 decisions** (text not adopted, shift applied, feature lists disjoint) |
| `TestRealData` | 9 | **the same parity check on all 1,270 US test videos**; undated history keeps the mean probability within 0.05 of the actual rate; loader → 6,351 unique videos, 16 categories, first-day stats (`stats_date` = `trending_date`, final ≥ first views for > 99%); viral rate 0.24–0.26 per split and 0.22–0.28 in every cohort; selected model CV AP ≥ 0.57, test AP ≥ 0.46, AUC ≥ 0.69 and **both gain CIs (AUC, AP) exclude 0**; **walk-forward beats the baseline every month**, pooled AUC ≥ 0.70; Brier beats the constant and mean prediction within 0.08; **the shift improves Brier** (test and walk-forward) and centres the mean within 0.01; **committed model + summary match a fresh run** (skipped if library versions differ) |

Run with `pytest tests/ -v`.

---

## 14 · SQL, Tableau & Chart Outputs

### SQL (`sql/metrics.sql` on SQLite table `youtube_trending`)
Built by `python sql/build_database.py` (columns from `src/bi.py`; ISO dates; indexes on
category and channel). `--run` executes every query. `views` etc. are **first-trending-day**
stats and `viral` uses the same monthly-cohort definition as the model (whole-period table,
descriptive).

| # | Query | Highlights (real data) |
|---|---|---|
| 1 | Platform summary | 6,351 videos, 4.82B first-day views, avg 0.758M, engagement 4.59%, viral rate 0.25 |
| 2 | Category engagement | **exact median** via `ROW_NUMBER()` window CTE; Gaming 0.65M and Comedy 0.47M top medians |
| 3 | Creator tiers | Top 0.292 · Mid 0.269 · Rising 0.246 · Long Tail 0.164 viral rate |
| 4a / 4b | Publish hour / weekday | peak-window flag; 09:00 UTC 0.39 and 06:00 UTC 0.35 viral rate |
| 5 | Virality-index quartiles | data-driven `NTILE(4)` |
| 6 | Tag strategy | ordered buckets |
| 7 | Comments/ratings disabled | |
| 8 | Category × power channel | lift % with `NULLIF` guard |
| 9 | Monthly trend | grouped by **trending month** (8 rows, 2017-11 → 2018-06): avg first-day views rise ≈ 0.46–0.60M → 1.76M while viral rate stays 0.25 — the drift, visible |
| 10 | Time to trend by category | share within 1 / 7 days |

### Tableau (`tableau/`)
- **Builder:** `build_hyper_extract.py` → `build_fact_table()` (from `src/bi.py`, readable
  column names, adds `First Trending Date`) → 4 summaries → CSVs → `.hyper`.
- **Extract:** `youtube_engagement.hyper` rebuilt on the real data (Videos table 6,351 rows).
- **Weekly summary** keyed on the first-trending week (31 weeks), not publish week.
- **Workbook:** `youtube_engagement_dashboard.twb`; footer reads
  "Model: Mean ensemble (LR+RF+XGB) | Test AUC: 0.718, AP: 0.513 (time split) | Dataset: 6,351
  videos (Kaggle US)"; cached row counts 6,351. XML validated. Extract rebuilt on first-day stats.
- **Dashboard (7 charts):** KPI tiles · category treemap · views vs engagement scatter ·
  weekly trends · day × hour heatmap · category highlight table · creator tiers.
- No Tableau Public link has been published yet (O-3).

### Chart outputs (`outputs/`, 25 files; 01–22 regenerated in Session 5, 23–25 new)
| Notebook | Files |
|---|---|
| 01 | `01_view_distribution`, `02_category_engagement`, `03_correlation_matrix`, `04_publish_time`, `05_engagement_boxplot`, `06_virality_distribution` |
| 02 | `07_tag_analysis`, `08_category_profile_matrix`, `09_nlp_features`, `10_mutual_information`, `11_tag_category_interaction` |
| 03 | `12_days_to_trend`, `13_weekly_trends`, `14_publish_heatmap`, `15_ts_decomposition`, `16_time_to_trend_curves` |
| 04 | `17_roc_pr_curves`, `18_confusion_cv` (now at the deployed threshold on calibrated scores), `19_shap_importance`, `20_shap_beeswarm`, `21_ab_bootstrap`, `22_calibration` (raw scores) |
| 05 | `23_growth_curves`, `24_days_on_list`, `25_label_agreement` |

---

## 15 · Quality Assessment

Honest rating against what a senior data-science reviewer would check. Every score points to
evidence (a test, a CI or a measured number).

| Dimension | Start of S2 | After S3 | After S4 | After S5 | Evidence / what holds it back |
|---|---|---|---|---|---|
| Methodology / leakage | 4 | 9.5 | 9.5 | **9.5** | As-of + drift-free features, first-day label, per-split cohort labels, forward CV, OOF threshold, **two pre-registered protocols** (v6, v7) applied as written, including a "don't adopt" outcome |
| Statistical rigour | 5 | 9.5 | 9.5 | **9.5** | Paired bootstrap CIs for AUC and AP; Holm; A/B on viral rate; walk-forward; calibration judged on three countries |
| Code quality & structure | 6 | 9 | 9 | **9** | Shift helpers shared by training and API (`src/models.py`); one feature function for text. A notebook bug (threshold on the wrong scores) slipped in and was caught by checking outputs against the summary — now tested |
| Testing | 5 | 9.5 | 9.5 | **9.5** | 93 tests (86 at the end of S5; the missing API-vs-pipeline check was added in S6): text-feature hand cases, shift unit tests (mean, direction, ranking), deployed-probability consistency, real-data shift check |
| Reproducibility | 6 | 9 | 9.5 | **9.5** | Deterministic; one command each for training, replication, notebooks. Session 5 pushed; CI on it to be confirmed once the pull request runs |
| Documentation honesty | 5 | 9.5 | 9.5 | **9.5** | Rejected text features reported with numbers; shift's F1 cost and wider newcomer gap stated; CA/GB marked as a second look |
| Data realism | 5 | 8.5 | 9 | **9** | Six countries, first-day stats, daily growth analysed; still trending-only and the same 7 months everywhere |
| Model results & robustness | — | 7.5 | 8.5 | **9** | Core claim and calibration both hold on **three never-loaded countries** (gain CIs from +0.20 AUC upward; Brier better 3 / 3), judged by criteria written down before the download. Held back by: modest US AUC (0.72) and a newcomer gap now shown in 5 of 6 countries and widened by the shift |
| **Overall** | **≈ 5.5** | **9 / 10** | **9 / 10** | **9 / 10** | Stronger evidence than ever for the core claim, but the fresh data also exposed a general weakness (newcomers) — the number stays |

**Why not higher:** new channels are under-predicted in 5 of 6 countries (≈ 0.11 in the US and
France) and the calibration shift makes it worse for them; US AUC is modest (0.72, CI 0.69–0.75);
all six countries cover the same 7 months; the population is trending videos only (L-1).
The Session 2 "9.5" was too generous (see the Session 3 log); this rating deliberately does not
move just because more work was done.

---

## 16 · Issues Log

| ID | Issue | Severity | Status | Fix |
|---|---|---|---|---|
| I-1 | Channel aggregates computed on the full dataset before the split (own views in own feature) → AUC inflated to 0.771 | 🔴 High | ✅ Fixed | Session 1 train-only stats (`0c89be3`), superseded by as-of history (I-18) |
| I-2 | Leaky channel columns baked into the CSV; `engineer_features` skipped recomputing them | 🔴 High | ✅ Fixed | Raw-only CSV · `0c89be3` |
| I-3 | Leakage test only compared feature names | 🟠 Medium | ✅ Fixed | Behavioural leakage tests (6 in `TestChannelHistory`) |
| I-4 | LR on unscaled features; unused `SCALER_PATH` | 🟠 Medium | ✅ Fixed | Pipeline (I-28); `scaler.pkl`/`SCALER_PATH` removed |
| I-5 | Dead `feature_engineering()` / `high_engagement` in `data_loader.py` | 🟡 Low | ✅ Fixed | `0c89be3` |
| I-6 | "NLP features" are proxies of `tag_count` | 🟡 Low | ✅ Resolved | Real text features added and tested under a pre-registered rule (v7, not adopted); proxies kept only as notebook 02 history |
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
| I-30 | 0.50 decision threshold at a 25% base rate | 🟡 Low | ✅ Fixed | OOF F1-tuned (now 0.285) |
| I-31 | Families of tests without multiple-comparison correction | 🟡 Low | ✅ Fixed | Holm in notebook 02 |
| I-32 | MI treated a high-cardinality count as discrete | 🟡 Low | ✅ Fixed | Correct discrete mask |
| I-33 | Notebook 01 printed "significant" unconditionally | 🟡 Low | ✅ Fixed | Conditional verdicts + test (e) |
| I-34 | Tests depended on saved artifacts; no API/SQL/Tableau/Kaggle tests | 🟠 Medium | ✅ Fixed | Hermetic suite (now 56) |
| I-35 | Tableau guide and `.twb` footer showed AUC 0.771 | 🟡 Low | ✅ Fixed | Now 0.730 / 6,351 videos |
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
| I-46 | **Raw channel views drift** (median for established channels 541K train → 1.14M test): model over-predicted (mean 0.39 vs 0.25), Brier 0.189 ≥ constant 0.188; new-channel "calibration" came from extrapolating a rising raw fallback | 🔴 High | ✅ Fixed | `channel_rel_views` (vs 14-day platform level); Brier 0.168, mean 0.29 |
| I-47 | `train.py` crashed ~1 in 3 runs saving the model ("Invalid argument", Windows file lock); earlier dismissed as transient, same cause as the notebook PNG error | 🟠 Medium | ✅ Fixed | `src/io_utils.py` atomic + retry writes for model, summary, SHAP, charts; 6/6 clean runs |
| I-48 | No uncertainty on headline numbers (test set 1,270 videos) | 🟠 Medium | ✅ Fixed | Paired bootstrap CIs in `run_pipeline`, summary, notebook 04, README |
| I-49 | Tests ran only on synthetic data; nothing guarded real results or artifact freshness | 🟠 Medium | ✅ Fixed | `TestRealData` (5 tests) |
| I-50 | No CI | 🟡 Low | ✅ Fixed | GitHub Actions workflow (verify after push, O-12) |
| I-51 | Self-rating 9.5 without evidence for calibration, uncertainty or real-data tests | 🟠 Medium | ✅ Corrected | Re-assessed to 9 with evidence (section 15) |
| I-52 | Stale usage docstring in `src/features.py` (old `add_target` flow); stale `DEPLOYED_MODEL` comment | 🟡 Low | ✅ Fixed | Updated |
| I-53 | Random Forest beat the deployed XGBoost on the v5 test period (−0.017, CI excludes 0) | 🟠 Medium | ✅ Resolved | Protocol v6 (pre-registered): candidates now within noise (ensemble − RF AUC −0.002, CI −0.009 to +0.005); replication picks different models per country |
| I-54 | Newcomer under-prediction (US test: 0.24 predicted vs 0.41 actual under v5) | 🟠 Medium | ⏳ Open (see I-66) | Partly a label artefact (newcomers stayed longer on the list); under v6 still 0.21 vs 0.32 in the US and in every walk-forward month, but **not** in Canada (0.25 vs 0.27) or GB (0.25 vs 0.26) → US-specific; pre-registered fallback not triggered (L-6) |
| I-55 | **Last-day label mixed popularity with time on the list** (stays 4–6 → 9–12 days from March 2018; newcomers 12–16) and was truncated at the end of collection | 🔴 High | ✅ Fixed | `stats="first"` in `load_kaggle_dataset`; observation at the end of the first trending day |
| I-56 | All-history channel count grows with the data window (same channel looks more prolific later) | 🟠 Medium | ✅ Fixed | `channel_trending_60d` (fixed 60-day window) + hand-case and brute-force tests |
| I-57 | Selection by CV AUC over all folds, including fold 1 (83% "new" channels only because collection had just started) | 🟡 Low | ✅ Fixed | Mean CV AP over folds 2–5 (`SELECTION_METRIC`, `CV_SKIP_FOLDS`) |
| I-58 | US test set inspected many times → its numbers are optimistic and any further choice made on it would be test-set selection | 🟠 Medium | ✅ Mitigated | Pre-registration (9b) + one-shot CA/GB replication + walk-forward; stated in the summary, README and notebook |
| I-59 | Handbook L-2 and notebook 03 said the data has "no daily view history" — wrong: the raw file has one row per trending day | 🟡 Low | ✅ Fixed | Text corrected; growth-while-trending analysis is O-14 |
| I-60 | SHAP TreeExplainer can't explain a non-tree selected model | 🟡 Low | ✅ Fixed | Permutation explainer on the probability scale; API importance read from the summary |
| I-61 | US probabilities systematically high (mean 0.32 vs 0.25; established channels 0.34 vs 0.24), in every walk-forward month | 🟠 Medium | ✅ Fixed (level) | Monthly prior shift (v7): mean 0.250 vs 0.251, Brier 0.169 → 0.163; better in CA and GB too. The newcomer gap is separate (L-6) |
| I-62 | v5 A/B finding "prolific channels are viral less often" did not survive the first-day label and the 60-day definition | 🟡 Low | ✅ Retracted | Notebook 04, README and section 11 now report no difference (p = 0.46) |
| I-63 | A shell heredoc turned the regex `\b` in `add_text_features` into backspace characters (lesson 10, again) | 🟠 Medium | ✅ Fixed | Rewritten with a Python script; checked no backspace characters remain; hand-case tests now guard it |
| I-64 | Notebook 04 applied the new threshold (0.290, tuned on shifted scores) to the **raw** probabilities: its classification report and confusion matrix showed viral precision 0.39 / recall 0.67 instead of the deployed 0.46 / 0.52 | 🟠 Medium | ✅ Fixed | `run_pipeline` returns `proba_deployed`; notebook cells 14 and 27 use it; test `test_threshold_metrics_use_the_deployed_probabilities` |
| I-65 | Kaggle loader dropped the title / description text, so no real text feature was possible | 🟡 Low | ✅ Fixed | `TEXT_COLUMNS` kept from the first trending day + loader test |
| I-66 | The v6 conclusion "the newcomer gap is US-specific" rested on two countries; the fresh countries show it in France (0.23 vs 0.34, as large as the US) and smaller in Germany and India | 🟠 Medium | ✅ Corrected | Withdrawn in README, section 2, 11, 19; O-10 raised to Medium (the v6 fallback — a causal newcomer-strength feature — now has evidence behind it) |
| I-67 | **Training-serving skew:** training compares each past video of a channel with the platform level of its own time, but the API compared `channel_avg_views` with one level (13.791, June 2018). Live probabilities ran low: mean 0.120 vs 0.249, 50 vs 365 videos flagged, yes/no answer different for 317 of 1,270 US test videos (ranking unaffected). New channels' engagement fallback differed slightly too. No test compared the two paths | 🔴 High | ✅ Fixed | `channel_videos` + `publish_time`, computed by `channel_features_at_publish` from the saved `platform_history`: max feature difference 4e-16, 0 decisions differ at the same shift. Undated fields now use `history_log_views_level` (mean 0.233; 153 decisions still differ). Parity tests on synthetic and real data |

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

**Rating claimed at the end of Session 2:** 9.5/10 — later judged too generous (Session 3).

### Session 3: 2026-12-08 (honest re-rating, then fixes)
**3.1** The user asked whether the handbook was updated (yes) and whether the project was really
9.5/10. Answer: no — about 8.5–9, with seven concrete reasons (no real-data tests, no CIs, deployed
model below LR on test, fragile new-channel fallback, unexplained crash, raw CSV in plain git / no
CI, trending-only data).

**3.2 Request: "fix whatever you need to fix" (with an offer to run commands the assistant can't).**
None were needed. Work, in order:
1. **Channel-feature experiment** (scratch scripts, test set only *reported*): A raw views (current),
   B ratio to the expanding platform mean, C ratio for views only, D log views relative to a
   trailing 14/28/56-day platform window. Found I-46: v4 probabilities were no better than a
   constant guess. Found I-54 by tabulating new-vs-established viral rates per month.
2. **Adopted D with 14 days** (best by CV, 0.760 in screening; implemented strictly causally →
   0.756): `_trailing_level`, `platform_view_level`, `channel_rel_views` in `src/features.py`;
   `CHANNEL_REL_WINDOW_DAYS`, `N_BOOTSTRAP` in config; raw `channel_avg_views` kept for EDA only.
   Brute-force check on 150 real rows: max error 1.6e-13.
3. **Re-ran the CV-only XGBoost grid** (18 settings): depth 2 / 200 trees still best.
4. **`src/train.py`:** `bootstrap_auc` (paired), `calibration_summary`, `library_versions`;
   summary gains `bootstrap`, `calibration`, `environment`, `channel_fallback.platform_log_views_level`.
5. **`src/predict.py` / API:** relative views from the saved platform level; field description updated.
6. **Crash (I-47) reproduced** (run 3 of 3 failed in `save_model`), traced to Windows file locks
   (same as the notebook PNG error) → `src/io_utils.py` (`atomic_write`, `save_fig`); `train.py` and
   all 22 notebook chart saves use it; `.gitignore` covers the temp files. 6/6 clean runs after.
7. **Tests 56 → 66**: relative-feature hand cases and window test, brute force extended, bootstrap
   and calibration unit tests, predictor level test, config guard, and `TestRealData` (5).
8. **CI:** `.github/workflows/tests.yml`.
9. **Notebook 04:** model table with CIs and paired differences; calibration printout incl. new vs
   established channels. All 4 notebooks re-executed (0 errors); summaries 02 and 04 rewritten.
10. **Docs:** README, Tableau footer (0.730) in guide + `.twb`, config comments, this handbook.

Result: test AUC 0.740 → **0.730** (inside its CI; reported, not used to decide), CV 0.753 → **0.756**,
Brier 0.189 → **0.168**, top-5% precision 0.68 → **0.75**. New honest finding: RF is measurably
better on the test period (I-53).

**Rating:** ≈ 5.5/10 (start of S2) → 9.5 claimed (end of S2, too generous) → **9/10** re-assessed
with evidence (end of S3).

### Session 4: 2026-12-08 (diagnose the RF / newcomer problems → protocol v6 → replication)
**4.1 Request: "how can we solve this problem? think very carefully… question every decision".**
Diagnostics (scratch scripts; nothing changed in the project):
- **D1** A fixed 60-day "newcomer" definition confirmed the newcomer shift was real under the
  last-day label (Apr–May newcomers 33–39% viral vs established 20–22%).
- **D2** The RF − XGBoost test gap was AUC-only (AP tied 0.498 / 0.498; XGBoost better at the top,
  P@5% 0.734 vs 0.656) and came from established channels; both models under-predicted newcomers.
- **D3** CV fold 1 trains on a period where 83% of channels look "new"; XGBoost ≥ RF in every fold;
  without fold 1, LR ≈ XGBoost.
- **diag2** The label was the root problem: median stay rose from 4–6 to 9–12 days (newcomers 12–16
  vs 7–9), June videos were truncated, and with **first-day** views the newcomer advantage mostly
  disappears until May–June (Mar 0.237 vs 0.255; Apr 0.250 vs 0.251).
Answer: change the label to first-day stats, fix the count's window, choose by AP without the
warm-up fold, add an ensemble candidate — and write all of it down **before** running, then judge
on never-seen countries.

**4.2 Request: "alright do it. but why do you need Canada and Great Britain data?"** Answered in
plain terms: the US test set had been looked at ~10 times, like an exam whose questions were seen
in advance; Canada and Great Britain are a fresh exam. Work, in order:
1. **Pre-registration** written into section 9b before any v6 code ran.
2. `data_loader.py`: `load_kaggle_dataset(..., stats="first")` with `views_final` and
   `days_on_list`; `kaggle_region_files`, `download_kaggle(regions)`, `--kaggle CA GB`.
3. `src/features.py`: `channel_trending_60d`; `is_power_creator` from it.
4. `src/config.py`: `KAGGLE_STATS`, `CHANNEL_COUNT_WINDOW_DAYS`, `CV_SKIP_FOLDS`,
   `SELECTION_METRIC`, `ENSEMBLE_NAME`, `MODEL_PATH = viral_model.pkl`; `DEPLOYED_MODEL` removed.
5. `src/models.py` (new): `MeanEnsemble`. `src/train.py` rewritten: 4 candidates, CV with AP and
   AUC per fold and OOF from folds 2–5, selection by CV AP, `bootstrap_compare` (AUC + AP, paired),
   `walk_forward`, model-agnostic `explain` (permutation SHAP), pickled model.
6. **XGBoost grid re-scored** by CV AP (18 settings): depth 4, min_child_weight 20 (0.6005).
7. `src/predict.py` / `api/server.py`: pickled model, `channel_trending_60d`, SHAP importance.
   `src/bi.py`, `sql/metrics.sql` docs: first-day stats.
8. Tests 66 → 77 (one of my new expectations was wrong — the 60-day hand case; the code was right
   and the test was corrected after checking the dates by hand).
9. Retrained; `models/xgboost_viral.json` removed; SQL DB, Tableau CSVs and `.hyper` rebuilt;
   all four notebooks re-executed and their summaries rewritten; notebook 04 got a walk-forward
   section; notebook 03's "no daily history" text corrected (I-59).
10. **Replication** (the user approved the 201 MB download): `src/replicate.py` run once.
    Canada AUC 0.871, Great Britain 0.749, both far above their baselines; newcomer gap absent →
    fallback not triggered. Canada's high score checked against the data's structure (daily
    turnover, long channel histories), not a leak. CA/GB CSVs git-ignored; results committed as JSON.
11. README, Tableau footer and guide, this handbook updated.

Result: US test AUC 0.730 → **0.718** but gain over baseline **+0.058 → +0.105**; RF gap gone;
replicated in two countries. Calibration got slightly worse (mean 0.29 → 0.32; O-13).

**4.3 Request: commit.** Sessions 3 and 4 committed together as `c8f2abf` on a new branch
`protocol-v6-replication` (work is branched off `main` rather than committed to it directly);
The CA/GB CSVs stay out of git (`.gitignore`).

**4.4 Request: push.** The first attempt failed mid-upload (TLS "bad record mac", nothing reached
GitHub); the retry with a larger HTTP buffer over HTTP/1.1 (command-line only, no config change)
succeeded. GitHub warned that `data/USvideos.csv` (59.85 MB) is above its 50 MB recommendation
(hard limit 100 MB; see O-8). Both CI runs on the branch (push, pull request) **passed** — the
first time the suite ran on GitHub (Linux, fresh library installs). The user then merged pull
request #1 on GitHub (`a12b2b9`); local `main` was fast-forwarded to it, and the CI run on
the merged `main` passed too.

**Rating:** **9/10** — unchanged number, firmer evidence (section 15).

**4.5 Handbook follow-up.** The CI and merge notes were committed on a branch
`handbook-ci-merge-notes` and merged by the user as pull request #2 (`2061069`); both work branches
were then deleted locally and on GitHub.

### Session 5: 2026-12-08 (protocol v7: calibration, text features, growth while trending)
**5.1 Request: "complete it"** — the three open items O-13 (probabilities run high), O-4 (text
features) and O-14 (growth while trending). Work, in order:
1. **Training-period check first** (scratch script): OOF calibration of the v6 ensemble per fold —
   folds 2–4 close, fold 5 0.318 vs 0.255. So Platt scaling fitted on OOF predictions would correct
   only ~0.02; a correction based on the label's known monthly rate was chosen instead.
2. **Pre-registration** written into section 9c before any v7 result was seen.
3. `data_loader.py`: `TEXT_COLUMNS` (first-day `title`, `description`, `tags_text`).
   `src/features.py`: `add_text_features`, called by `engineer_features`. The first version was
   written through a shell heredoc that turned `\b` into backspace characters (I-63); rewritten
   with a Python script and checked on hand cases and the real data.
   `src/config.py`: `BASE_FEATURES`, `TEXT_FEATURES`, `USE_TEXT_FEATURES`, `APPLY_PRIOR_SHIFT`.
4. **Text adoption test** (US training CV only): best CV AP 0.6089 → 0.6117 (+0.0027 < +0.005) →
   **not adopted**.
5. **Monthly prior shift:** `logit`, `apply_logit_shift`, `prior_shift_delta` (`brentq`) in
   `src/models.py`; `monthly_prior_shift` in `src/train.py`; CV returns OOF positions and folds so
   the OOF scores are shifted per fold-month before threshold tuning; walk-forward reports raw and
   shifted Brier; summary gains `calibration_shifted`, `prior_shift`, `text_features_used`;
   `src/predict.py` applies the saved δ; `api/server.py` shows it; `src/replicate.py` verdict block
   gains the shifted numbers.
6. **Calibration verdict run** (US, then `src/replicate.py` on CA and GB): Brier better on 3 of 3 →
   `APPLY_PRIOR_SHIFT = True`. Retrained; replication re-run so its files match.
7. **Tests 77 → 86** (loader text columns, text hand cases, text zeros, shift unit test, shift
   consistency, deployed-probability consistency, predictor shift, v7 config, real-data shift check).
8. **Notebook 05** (new; charts 23–25) built and executed; notebook 02 got a text-feature section,
   notebook 04 the shift; all five notebooks re-executed; summaries 02, 04, 05 written from outputs.
9. **Bug caught while checking outputs (I-64):** notebook 04 printed a classification report for the
   shifted threshold on raw scores. Fixed (`proba_deployed`) and tested; notebook 04 re-run. This
   also moved the top-5% precision from 0.746 to 0.730 (deployed scores).
10. README updated (calibration table, text and growth findings, test count, API example);
    this handbook updated.

**5.2 Question: "what is there in readme and handbook? which is more useful?"** Answered: README is
the 2-minute front page for visitors; the handbook is the full record (why, what broke, what's
next) — more useful for working on or defending the project.

Result: AUC/AP unchanged (0.718 / 0.513); **Brier 0.169 → 0.163**, mean prediction 0.317 → 0.250
(actual 0.251); threshold 0.310 → 0.290, F1 0.495 → 0.488; text features rejected by rule; growth
analysis confirms the first-day label.

**5.3 Questions: resume bullets.** The user asked which document is better for X-Y-Z resume
bullets (answer: this handbook, which has the measurements and methods) — drafted in chat only,
per the standing rule that no resume content goes into this file.

**5.4 Request: commit and push, and download DE / FR / IN (approved).** Work, in order:
1. The judging criteria for the fresh countries written into section 9c **before** downloading;
   `.gitignore` extended to the three CSVs.
2. `python data_loader.py --kaggle DE FR IN` (the same ≈ 201 MB archive; only the three countries'
   files kept). `python src/replicate.py DE FR IN`, once.
3. Results: core claim 3 / 3, calibration 3 / 3 (shift stays), newcomer gap in all three (France as
   large as the US) → the "US-specific" conclusion withdrawn (I-66); text features would pass the US
   rule in Germany and France (descriptive, O-17).
4. A check script hit lesson 10 once more (a shell heredoc broke an f-string); rewritten with the
   file tool. README and this handbook updated.
5. **Committed** as `0b236ce` on a new branch `protocol-v7-calibration` (31 files; the three new
   country CSVs stay git-ignored, their results are committed as JSON) and **pushed** to GitHub
   (first try). This note is a small follow-up commit on the same branch.

**Rating:** **9/10** (section 15).

### Session 6: 2026-12-29 (study guide, then API / training parity)
**6.1 Request: a personal study guide.** Read the whole project and wrote `EXPLANATION.md`. Tracing one
real video through both paths gave 0.756 in the pipeline and 0.351 in the API → found I-67.

**6.2 Request: "Align the API's channel feature with training and add a parity test".** Work, in order:
1. **Checked first:** all US stats become known at a midnight, so one saved level per day is exact.
   For undated requests, the level histories were measured against (12.598) beat the old level (13.791).
2. `src/features.py`: `_level_before` (shared by training and serving), `platform_history`,
   `channel_features_at_publish`, descriptive column `channel_ref_level`.
3. `src/train.py`: summary gains `platform_history` and `channel_fallback.history_log_views_level`.
   `src/replicate.py` drops the history (only the US model is served).
4. `src/predict.py` / `api/server.py` (2.1.0): `channel_videos`, `publish_time`; contradictory input → 422.
5. Retrained with `src/train.py`: model file byte-identical, all metrics unchanged; the artifacts now
   record numpy 2.3.5.
6. **Tests 86 → 93.** Sanity check: putting the single old level back changes `channel_rel_views` for
   all 1,076 test videos with history, so the parity test catches it.

Result: with dated history the API equals the pipeline apart from the calibration shift (the API uses the
latest month's shift; each month's own shift changes 18 of 1,270 decisions, see L-5).

**Rating:** **9/10**, unchanged: a real serving bug was fixed, but the newcomer gap remains.

---

## 18 · Open Items / Next Steps

| ID | Item | Needs | Priority |
|---|---|---|---|
| O-10 | **Newcomer gap** — under-predicted in 5 of 6 countries, widened by the shift: pre-register and test a causal newcomer-strength feature (the v6 fallback) or a separate shift for new channels; judge on countries not yet used (the archive also has JP, KR, MX, RU) | download approval for a fresh judge | **Medium** |
| O-17 | Text features: +0.009 / +0.010 CV AP in Germany / France (would pass the US rule), +0.003 in the US and India — a new pre-registered test pooled across countries could settle it | — | Low |
| O-6 | Dockerfile for the API | — | Low |
| O-8 | Consider Git LFS (or a download-on-demand only policy) for `data/USvideos.csv` if the repo grows | — | Low |
| O-3 | Publish the dashboard to Tableau Public and link it in the README | user's Tableau account | Nice-to-have |

Closed in Session 2: O-1 (`.hyper` rebuilt), O-2 (real data), O-7 (commit). Closed in Session 3:
O-5 (CI workflow added). Closed in Session 4: O-9 (Canada and Great Britain replication),
O-11 (RF vs XGBoost resolved by the pre-registered protocol), O-12 (CI green on GitHub).
Closed in Session 5: O-4 (text features built and tested; not adopted by rule), O-13 (monthly prior
shift adopted), O-14 (notebook 05), O-15 (fresh-country check: Germany, France, India).
Closed since: O-16 (pull request #3 merged 2026-12-09, CI green).

---

## 19 · Known Limitations

| ID | Limitation |
|---|---|
| L-1 | **Trending-only population:** every video already trended. The model ranks trending videos within their month; it does not predict whether an arbitrary upload will trend. |
| L-2 | **One row per video in the pipeline** (first trending day since v6). The daily rows are analysed descriptively in notebook 05. Videos are only seen once trending, so there is no pre-trending view history. |
| L-3 | **Text features are simple** (lengths, keywords, links) and not used by the model (+0.003 CV AP). Richer text models (embeddings) are untested. |
| L-4 | The descriptive SQL/Tableau tables use whole-period channel stats (by design; documented). |
| L-5 | **Calibration is a level correction only.** The test months' shifts are solved from each whole month's batch (as pre-registered); a live system sees a month gradually, so the API uses the last month's δ (−0.406) — realistic but not re-validated on a later month. Group gaps are not corrected. |
| L-6 | **Newcomer gap:** videos from channels with no history are under-predicted in 5 of 6 countries — raw by ≈ 0.11 in the US (0.21 vs 0.32) and France (0.23 vs 0.34), ≈ 0.03 in Canada, Germany and India, not in Great Britain — and the calibration shift widens it (US 0.15, France 0.12). |
| L-7 | Model development on the US (Nov 2017 – Jun 2018; test set 1,270 videos, AUC CI ≈ ±0.03); replicated on five other countries over the same months. Other years untested. |
| L-9 | The US test set was inspected many times; its numbers are optimistic (the replication is the independent check). Canada and Great Britain have now been used twice (v6 verdict, v7 calibration verdict); Germany, France and India once (final check). |
| L-10 | **Undated channel history is approximate.** `channel_avg_views` has no dates, so 12% of US test decisions differ from the pipeline (153 of 1,270). Send `channel_videos` for exact features. |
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
14. **AUC is not enough.** A ranking can be good while the probabilities are no better than a
    constant. Check Brier against the constant guess and the mean prediction per group.
15. **Features drift too, not just labels.** If the label is made relative to a cohort, the
    inputs built from the same measurement need the same treatment.
16. **"Correct" by extrapolation is luck.** A feature value outside the training range can
    happen to give the right answer; it is not a mechanism to rely on.
17. **"Transient" errors deserve a reproduction attempt.** Running the script three times turned a
    dismissed one-off into a reproducible, fixable bug.
18. **Self-ratings need evidence.** Every point of a quality score should point to a test, a CI
    or a measured number.
19. **Measure every item at the same point in its life.** A "final" value depends on how long the
    item was observed; the first-day value does not.
20. **Once a test set has been looked at many times, write the rules down first and get fresh
    data.** Pre-registration plus a one-shot replication is what makes the next result believable.
21. **When candidates are within noise, the model choice hardly matters.** The selection rule
    picked three different models in three countries; the features carried the result.
22. **A surprising good result needs the same scrutiny as a bad one.** Canada's 0.87 was checked
    against the data's structure before it was believed.
23. **Check your own test expectations by hand.** The one failing new test had the wrong expected
    value, not the code.
24. **Use what you know about the label.** When the label fixes each month's positive rate, the right
    mean probability is known in advance — a one-parameter, label-free correction beats fitting a
    calibrator on data that doesn't show the problem.
25. **A pre-registered "no" is a result.** The text features looked useful in isolation (promo titles
    viral 40% vs 23%) but added +0.003 once channel and category were in; the rule kept that from
    becoming a quiet adoption.
26. **When you change what a model outputs, check every consumer of the old output.** The new
    threshold was applied to the old scores in one notebook cell; comparing the notebook's numbers
    with the summary caught it.
27. **A level fix can widen a group gap.** Shifting everyone down corrected the average but pushed the
    already under-predicted newcomers further from their true rate — always report per group.
28. **Two countries is a small sample for "it doesn't replicate".** The newcomer gap looked US-only
    after Canada and Great Britain; France showed it at full size. Absence of a problem needs as much
    evidence as its presence.

29. **Test training against serving on the same example.** Both paths had tests and both passed; only
    sending one real video through both showed they disagreed.

---

## 21 · How to Run

```bash
pip install -r requirements.txt
python data_loader.py --kaggle                 # download the real Kaggle US files (already in data/)
python src/train.py                            # train, evaluate, save artifacts
python data_loader.py --kaggle CA GB DE FR IN  # replication data (~201 MB archive; keeps only these)
python src/replicate.py CA GB DE FR IN         # replication -> data/replication_<R>.json
pytest tests/ -v                               # 93 tests (CI runs the same on push)
uvicorn api.server:app --reload --port 8000    # API → http://localhost:8000/docs
python sql/build_database.py --run             # SQLite DB + every query
python tableau/build_hyper_extract.py          # Tableau CSVs + .hyper
jupyter notebook notebooks/                    # explore 01 → 05
jupyter nbconvert --to notebook --execute --inplace notebooks/04_ml_pipeline.ipynb  # headless
```

On Windows, set `PYTHONIOENCODING=utf-8` before headless notebook runs. Without the Kaggle
files, every script falls back to the synthetic data (`python data_loader.py` regenerates it).
