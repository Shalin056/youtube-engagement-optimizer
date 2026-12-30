# EXPLANATION: YouTube Engagement Analysis & Viral Prediction

A personal study guide. It explains the whole project, from the first commit to today.

**How to read it**

- First time: read sections 1 to 6 in order.
- Before an interview: read section 1, section 11 and section 12.
- **Likely reason** means the project does not record why a choice was made. It is a best guess.
- **Measured for this guide** means the number came from a one-off check on the current code. It is not saved in the repo.
- All other numbers come from the code, `data/pipeline_summary.json`, `data/replication_*.json`, the executed notebooks, or the [project handbook](YouTube_Engagement_Viral_Prediction_Handbook.md).

## Table of contents

1. [Project in 30 seconds](#1-project-in-30-seconds)
2. [The problem](#2-the-problem)
3. [The solution](#3-the-solution)
4. [Tools and languages](#4-tools-and-languages)
5. [Architecture](#5-architecture)
6. [Project flow](#6-project-flow)
7. [File-by-file guide](#7-file-by-file-guide)
8. [Key concepts](#8-key-concepts)
9. [Project journey](#9-project-journey)
10. [Current status](#10-current-status)
11. [Interview questions](#11-interview-questions)
12. [Quick revision sheet](#12-quick-revision-sheet)

---

## 1. Project in 30 seconds

Say this out loud:

> "I built an end-to-end machine learning project on real YouTube trending data. It predicts whether a trending video will land in the top 25% of first-day views for its month, using only what is known before the video is published: the category, the tags, the publish time, and the channel's past record.
>
> The hard part was honest evaluation. My first version scored 0.77 AUC, but that came from data leakage. I rebuilt it with time-aware features, a time-based split and a label that does not drift. On US data the final model scores 0.72 AUC against 0.61 for a category-only baseline. I then ran the same frozen code on five other countries, and it beat the baseline in all five.
>
> It is served through a FastAPI service, with SQL queries, a Tableau workbook, 93 tests and CI."

Four words in that summary, explained:

- **Model**: a program that learns patterns from past examples and then makes predictions.
- **AUC** (area under the ROC curve): the chance that the model scores a random viral video above a random non-viral one. 0.5 is guessing. 1.0 is perfect.
- **Data leakage**: the model sees information in training that it would not have in real life. Scores look great but are fake.
- **Baseline**: a very simple method you must beat to prove the model is useful.

**Remember this:** it ranks *trending* videos by their chance of a top-25% first day, using only pre-publish information.

---

## 2. The problem

**What it is.** A creator or marketing team must decide where to spend promotion money *before* a video goes live. Most "virality" analysis uses likes, comments and early views. Those signals arrive after the decision is made.

**Who has it.** Creators, marketing teams and promotion teams with a limited budget. (The handbook names creators and marketing teams.)

**Why it matters.** If you can only promote a few videos, you want to pick the ones most likely to do well. In the US test period, a random pick was viral 25% of the time. The model's top 5% of picks were viral 73% of the time.

**The exact question the project answers:**

> Among videos that reach the trending list, will this one be in the top 25% of first-trending-day views for the month it first trended?

**What it does not answer.** It does not say whether a normal upload will reach the trending list. Every video in the data already trended. This is the most important limit to say out loud.

**Remember this:** the decision happens before publishing, so the inputs must also exist before publishing.

---

## 3. The solution

**What it does.** The project learns from past trending videos. For a new video it returns a **probability** (a number from 0 to 1 that says how likely something is).

**How it solves the problem, step by step:**

1. Load real Kaggle data: 40,949 daily rows for the US.
2. Keep one row per video, with its first trending day's numbers. That gives 6,351 videos.
3. Build 12 **features** (input values for the model). All are known before publishing.
4. Split by time. Older videos train the model and newer videos test it.
5. Label each video "viral" if it is in the top 25% of its own month.
6. Train four candidate models. Pick one with a rule fixed in advance.
7. Correct the probabilities so each month averages 25%.
8. Save the model and serve it through an **API** (a way for other programs to ask for a prediction).

**Real-life analogy: predicting exam results.**

- You want to guess which students will finish in the top 25% of the class.
- You may use their *past* exam scores. You may not peek at today's paper. That is **no leakage**.
- One exam is easier than another. So you compare each student with classmates who sat the *same* exam. That is the **monthly label**.
- You judge your guesses on *future* exams, not on ones you have already seen. That is the **time split**.
- Finally, you try the same method in five other schools without changing it. That is the **replication**.

**Remember this:** use only the past, compare like with like, judge on the future.

---

## 4. Tools and languages

"Why chosen" is documented only where it says so.

| Tool | What it does here | Why it was chosen | Alternatives |
|---|---|---|---|
| **Python** (CI uses 3.12) | All code | Likely reason: the standard language for data science | R, Julia, Scala |
| **pandas** | Loads tables, groups them, and does time-aware joins (`merge_asof`) | Likely reason: 6,351 rows fit easily in memory | Polars, Spark, DuckDB |
| **NumPy** | Fast array maths | Likely reason: pandas and scikit-learn build on it | JAX, plain Python |
| **SciPy** | Statistical tests; `brentq` solves the calibration shift | Likely reason: standard and tested | statsmodels, custom code |
| **statsmodels** | Holm correction, ADF test, seasonal decomposition (notebooks) | Likely reason: SciPy lacks some of these | R, Prophet |
| **scikit-learn** | Logistic Regression, Random Forest, pipelines, time-series cross-validation, metrics | Likely reason: one interface for all models | PyTorch, H2O |
| **XGBoost** | One of the candidate models (boosted trees) | Likely reason: strong on table data | LightGBM, CatBoost |
| **SHAP** | Explains which features drive predictions | Documented: the permutation version can explain any model, including the ensemble | Permutation importance, LIME |
| **matplotlib, seaborn** | The 25 charts in `outputs/` | Likely reason: standard in notebooks | Plotly, Altair |
| **Jupyter** | Five analysis notebooks | Likely reason: code, charts and notes together | Quarto, scripts |
| **FastAPI** | The REST API | Documented: built-in validation and automatic docs, compared with Flask | Flask, Django, BentoML |
| **Pydantic** | Checks API inputs | Comes with FastAPI | marshmallow, manual checks |
| **uvicorn** | Runs the API | Likely reason: the usual server for FastAPI | Hypercorn, Gunicorn |
| **SQLite** | Small database for 11 reporting queries | Likely reason: one file, no server to install | PostgreSQL, DuckDB |
| **Tableau** (+ Hyper API) | Dashboard workbook and its data extract | Likely reason: common business dashboard tool | Power BI, Looker |
| **pytest** (+ httpx) | 93 automated tests | Likely reason: standard and simple | unittest |
| **GitHub Actions** | Runs the tests on every push and pull request | Likely reason: built into GitHub | GitLab CI, Jenkins |
| **pickle** | Saves the trained model | Documented: the chosen model can be any scikit-learn-style object | joblib, ONNX, skops |

**Remember this:** pandas prepares, scikit-learn and XGBoost learn, SHAP explains, FastAPI serves, pytest protects.

---

## 5. Architecture

```
                 data/USvideos.csv  (Kaggle, one row per video per trending day)
                          |
                  data_loader.py          one row per video, first-day stats
                          |
                  src/features.py         features, labels, time split
                          |
          +---------------+----------------------+
          |  MODEL BRANCH                        |  REPORTING BRANCH
          v                                      v
    src/train.py                             src/bi.py
    4 models, selection,                     one descriptive table
    calibration, SHAP                            |
          |                              +-------+--------+
          v                              v                v
    models/*.pkl                sql/build_database.py   tableau/build_hyper_extract.py
    data/pipeline_summary.json     SQLite + 11 queries    CSVs + .hyper extract
          |
          v
    src/predict.py  -->  api/server.py  -->  JSON answer to the caller

    Same pipeline, other countries:  src/replicate.py --> data/replication_<COUNTRY>.json
    Settings for everything:         src/config.py
    Safety net:                      tests/test_pipeline.py, run by GitHub Actions
```

**What each part does**

| Part | Job | Connects to |
|---|---|---|
| Loader | Reads and cleans raw data | Gives a standard table to `features.py` |
| Features | Turns rows into model inputs and labels | Used by training, notebooks and reporting |
| Training | Trains, compares, selects, calibrates, explains | Writes the model and the summary JSON |
| Model files | The saved "brain" and its settings | Read by `predict.py` |
| Predictor | Turns one request into features, then a probability | Used by the API |
| API | Receives web requests and checks inputs | Calls the predictor |
| Reporting | Builds tables for people to read | Never feeds the model |
| Replication | Reruns the same pipeline on other countries | Calls `run_pipeline` |

**Three design ideas to remember**

1. **One pipeline.** The script, notebook 04, the replication and the tests all call `run_pipeline`. They cannot drift apart.
2. **Two branches.** Reporting tables use whole-period channel totals. That is fine for a dashboard but would be leakage in a model. So they are kept apart.
3. **The summary JSON is a contract.** `save_artifacts` writes the threshold, the calibration shift and the platform level. The API reads them. The numbers are not typed in twice.

**Remember this:** one loader, one feature module, then two branches: a leak-free one for the model and a descriptive one for reports.

---

## 6. Project flow

We follow one real video from the US test set.

> **"Nintendo Labo"** by **videogamedunkey**. Category: Gaming. Published Sunday 2018-05-06 at 19:30 UTC. Video ID `Of9GOMM9HPg`.

The values below were **measured for this guide** by running the current code.

### Part A: training and evaluation

**Step 1. Load.** `load_data()` in `src/train.py` finds `data/USvideos.csv` and calls `load_kaggle_dataset()` in `data_loader.py`.

- This video has **22 rows**, one per trending day.
- The loader keeps the **first** day, 2018-05-08: **1,979,840 views**, 112,759 likes, 8,165 comments.
- It also saves `views_final` = 2,703,619 and `days_on_list` = 22. These are for reference only. The model never sees them.
- It counts **6 tags** and maps category ID 20 to "Gaming".

**Step 2. Row features.** `build_features()` calls `engineer_features()` in `src/features.py`.

- `publish_hour` = 19, `publish_weekday` = 6 (Sunday), `is_weekend` = 1.
- `is_peak_hour` = 0, because the peak window is 14 to 17 UTC.
- `category_encoded` = 5 (Gaming's number in the alphabetical list).

**Step 3. Channel history.** `add_channel_history_features()` looks for the channel's *earlier* videos whose numbers were *already recorded* when this one went live. It finds two:

| Earlier video | Recorded at | Views | Log views | Platform level then | Difference |
|---|---|---|---|---|---|
| Dunkey's Best of 2017 | 2018-01-13 | 3,492,111 | 15.066 | 11.763 | 3.303 |
| Super Smash Bros - Trailer Analysis | 2018-03-12 | 2,656,683 | 14.793 | 12.555 | 2.238 |

- `channel_rel_views` = average of 3.303 and 2.238 = **2.770**. That means about 16 times the platform's typical size (e^2.77 ≈ 16).
- `channel_trending_60d` = **1**. Only the March video falls in the last 60 days.
- `is_power_creator` = 0, because it needs 5 or more.
- `channel_avg_engagement` = 0.0649.
- This video's own views are **not** used anywhere here.

**Step 4. Split and label.** `split_and_label()` calls two functions.

- `time_split()` puts the earliest 80% (5,081 videos) in training and the latest 20% (1,270) in test. This video lands in **test**.
- `add_cohort_target()` labels each side separately. The May 2018 cutoff is **1,559,394 views**. 1,979,840 is higher, so the true answer is **viral = 1**.

**Step 5. Train and select.** `run_pipeline()` builds four models with `make_models()`. `time_series_cv()` scores each one inside the training period only. The **mean ensemble** has the best score, so it is selected.

**Step 6. Score.** The ensemble averages three probabilities for this video:

| Logistic Regression | Random Forest | XGBoost | Average |
|---|---|---|---|
| 0.837 | 0.762 | 0.850 | **0.816** |

**Step 7. Calibrate.** `monthly_prior_shift()` moves all May videos by the same amount (−0.3614 on the log-odds scale) so that May averages 25%. This video goes from 0.816 to **0.756**.

**Step 8. Decide.** `tune_threshold()` had chosen a cutoff of **0.290** from training data. 0.756 is above it, so the prediction is **viral**. That is correct. The video ranks 24th of 1,270.

**Step 9. Report and save.** The pipeline also computes confidence intervals (`bootstrap_compare`), calibration (`calibration_summary`), a monthly test (`walk_forward`) and explanations (`explain`). `save_artifacts()` then writes the four output files using `atomic_write()`.

### Part B: a live API request

1. A client sends `POST /predict` to `api/server.py`.
2. `VideoFeatures` (Pydantic) checks the input. Hour 24 would return error **422** (invalid input).
3. `get_predictor()` loads the model on the first request only.
4. `ViralPredictor._encode_input()` in `src/predict.py` builds the 12 features. For the channel ones it calls `channel_features_at_publish()`. It derives the weekend, peak-hour and power-creator flags itself.
5. `_proba()` runs the model and applies the saved shift (−0.4058, the most recent month's).
6. `_likelihood_tier()` turns the result into words such as "Very High".
7. `_to_response()` returns JSON.

Our video, sent with its channel's two dated earlier videos, returns:

```json
{"viral_probability": 0.7477, "viral_prediction": 1, "likelihood_tier": "Very High",
 "lift_vs_base_rate": 2.99, "threshold_used": 0.29}
```

The pipeline said 0.756. The small gap has one cause: the API uses the latest month's shift (June), not May's.

### The bug that was here: training-serving skew

**Training-serving skew** means the live system computes a feature differently from training. Before the fix, the API scored this same video **0.351**.

| | How past views were compared |
|---|---|
| Training | Each past video against the platform level **when that video trended** (11.8 and 12.6 here) |
| Old API | Typical past views against **one saved level** from June 2018 (13.791) |

The platform level rose over time. So the old API made past successes look small: 1.147 instead of 2.770.

**The fix, in three parts:**

1. Training saves the platform level for each of 214 days (`platform_history()`).
2. The API accepts the channel's past videos *with dates* (`channel_videos`) and the exact `publish_time`.
3. `channel_features_at_publish()` applies the training rules to them. A **parity test** checks that both paths give the same answer.

A caller without dates can still send one typical view count. That is only an approximation.

**Remember this:** load → features → history → split → label → select → score → shift → threshold → save → serve.

---

## 7. File-by-file guide

```
youtube_engagement/
├── data_loader.py            download, clean, or generate data
├── requirements.txt          dependencies
├── README.md                 public summary
├── YouTube_Engagement_Viral_Prediction_Handbook.md   full record
├── .gitignore                files Git should skip
├── .github/workflows/tests.yml   CI
├── src/                      core code
│   ├── __init__.py, config.py, features.py, models.py, train.py
│   └── predict.py, replicate.py, bi.py, io_utils.py
├── api/server.py             web API
├── tests/test_pipeline.py    93 tests
├── notebooks/01 … 05         analysis
├── sql/                      build_database.py, metrics.sql
├── tableau/                  extract builder, workbook, guide, CSVs
├── data/                     inputs and result files
├── models/                   saved model and encoder
└── outputs/                  25 charts (generated)
```

### Root

**`data_loader.py`**
- **Purpose:** get data into one standard shape.
- **Key functions:**
  - `load_kaggle_dataset()` keeps one row per video and cleans it.
  - `download_kaggle()` downloads chosen countries. `download_kaggle_us()` is a US shortcut.
  - `generate_dataset()` makes 40,500 fake rows. It is a fallback and test data.
  - Helpers: `kaggle_region_files()`, `_to_bool()`, `_make_video_id()`.
- **Works with:** `src/train.py`, `src/replicate.py`, the tests.

**`requirements.txt`** lists packages with *minimum* versions (`>=`). There is no lock file, so exact versions can differ between machines.

**`README.md`** is the front page. **The handbook** is the full history: decisions, 66 logged issues and lessons.

**`.gitignore`** skips caches, the SQLite database and the five large replication CSVs.

**`.github/workflows/tests.yml`** installs dependencies on Ubuntu with Python 3.12 and runs pytest on every push and pull request.

### `src/`

**`config.py`**
- **Purpose:** one place for paths, feature lists, model settings and switches.
- **Key values:** `BASE_FEATURES` (12), `TEXT_FEATURES` (13, unused), `USE_TEXT_FEATURES = False`, `APPLY_PRIOR_SHIFT = True`, `VIRAL_QUANTILE = 0.75`, `TEST_SIZE = 0.20`, `SELECTION_METRIC = "ap"`.
- **Works with:** almost every file.

**`features.py`** (the heart of the project)
- **Purpose:** all feature, label and split logic.
- **Key functions:**
  - `engineer_features()`: values that need only the row itself.
  - `add_text_features()` (with helper `_tags_mean_len()`): 13 title, description and tag features. Computed, but not used by the model.
  - `add_channel_history_features()`: the leak-free channel record.
  - `_stats_observed_time()`: when a video's numbers became known.
  - `_asof_totals()`: totals of everything known before a moment.
  - `_level_before()`, `_trailing_level()` and `platform_view_level()`: the platform's typical views in the last 14 days.
  - `platform_history()` and `channel_features_at_publish()`: the same channel rules for one live request.
  - `add_cohort_target()`, `trending_cohort()`, `_merge_small_cohorts()`: the monthly label.
  - `time_split()` and `get_feature_matrix()`: split, then a strict input check.
  - `add_channel_period_stats()`: whole-period totals, for reports only.
  - `build_nlp_features()`: old stand-in tag features for notebook 02. `build_trend_features()`: days to trend.
  - `add_target()`: the older fixed-cutoff label. Only a test uses it now.
- **Works with:** `train.py`, `bi.py`, the notebooks, the tests.

**`models.py`**
- **Purpose:** code that a saved model needs when it is loaded.
- **Key items:** `MeanEnsemble` (averages models), `logit()`, `apply_logit_shift()`, `prior_shift_delta()`.
- **Works with:** `train.py`, `predict.py`.

**`train.py`**
- **Purpose:** the full training and evaluation pipeline.
- **Key functions:** `load_data()`, `build_features()`, `split_and_label()`, `make_models()`, `time_series_cv()`, `monthly_prior_shift()`, `tune_threshold()`, `metrics_at()`, `bootstrap_compare()`, `calibration_summary()`, `walk_forward()`, `explain()`, `run_pipeline()`, `save_artifacts()`, `train()`. Small helpers: `library_versions()` and `_relative()`.
- **Works with:** `config`, `features`, `models`, `io_utils`, `data_loader`. Its output feeds `predict.py`.

**`predict.py`**
- **Purpose:** score new videos.
- **Key class:** `ViralPredictor`, with `predict_single()`, `predict_batch()`, `_encode_input()`, `_channel_features()`, `_proba()`, `_likelihood_tier()`, `get_feature_importance()`.
- **Works with:** `models/*.pkl`, `data/pipeline_summary.json`, `api/server.py`.

**`replicate.py`**
- **Purpose:** run the frozen pipeline on another country.
- **Key functions:** `replicate()`, `main()`. It saves a JSON result but no model.
- **Works with:** `train.run_pipeline`, `data_loader`.

**`bi.py`**
- **Purpose:** one shared reporting table.
- **Key function:** `build_bi_table()`.
- **Works with:** the SQL and Tableau builders.

**`io_utils.py`**
- **Purpose:** safe file writing.
- **Key functions:** `atomic_write()` (write a temp file, then swap it in, with retries) and `save_fig()`.
- **Works with:** `train.py`, `replicate.py`, the notebooks.

**`__init__.py`** marks `src` as a package. It holds one comment.

### `api/`

**`server.py`**
- **Purpose:** the web service.
- **Schemas:** `VideoFeatures`, `ChannelVideo`, `BatchRequest`, `PredictionResponse`, `BatchResponse`.
- **Endpoints** (URLs you can call): `GET /` (`health_check()`), `GET /model/info` (`model_info()`), `POST /predict`, `POST /predict/batch` (1 to 100 videos), and automatic docs at `/docs`.
- **Works with:** `src/predict.py`.

### `tests/`

**`test_pipeline.py`** has 93 tests in 13 classes:

| Class | Tests | Protects |
|---|---|---|
| `TestDataLoading` | 7 | Fake-data shape and ranges |
| `TestKaggleLoader` | 7 | One row per video, first-day stats, tags, text |
| `TestFeatureEngineering` | 10 | Feature values, no post-publish inputs |
| `TestChannelHistory` | 8 | No leakage; checked against a slow brute-force version |
| `TestSplitAndTarget` | 6 | Time order, monthly labels |
| `TestTraining` | 16 | Selection rule, bootstrap, calibration, walk-forward |
| `TestPredictor` | 12 | Saved threshold, shift, fallbacks |
| `TestTrainingServingParity` | 5 | The API gives the same features and score as training |
| `TestAPI` | 6 | Endpoints and 422 errors |
| `TestSQL` / `TestTableau` | 1 / 1 | Every query runs; tables have the right columns |
| `TestConfig` | 5 | Settings match the recorded decisions |
| `TestRealData` | 9 | Parity on real videos; real results do not quietly get worse |

### `notebooks/`

| Notebook | What it shows |
|---|---|
| `01_eda` | Distributions, categories, publish time, basic statistical tests |
| `02_content_nlp_analysis` | Tags, text features, mutual information |
| `03_time_series_analysis` | Time to trend, weekly trends, seasonality |
| `04_ml_pipeline` | Runs the real pipeline: curves, SHAP, A/B check, calibration, business value |
| `05_trending_growth` | How views grow while a video is on the list |

They use `src/` code and save charts to `outputs/`. Running notebook 04 also overwrites the saved model files.

### `sql/`

- **`build_database.py`**: `build_database()` makes `data/youtube_trending.db`. `run_all_queries()` runs every query. `split_statements()` separates them. `to_sql_frame()` makes the values SQLite-friendly.
- **`metrics.sql`**: 11 queries, numbered 1 to 10 with 4a and 4b. It uses window functions (calculations across related rows) for medians and quartiles.

### `tableau/`

- **`build_hyper_extract.py`**: `build_fact_table()`, `build_summaries()`, `save_csvs()`, `build_hyper()`.
- **`youtube_engagement_dashboard.twb`**: the workbook, with 10 sheets and 1 dashboard.
- **`TABLEAU_GUIDE.md`**: click-by-click build steps.
- **Generated:** `youtube_engagement.hyper`, `youtube_trending_tableau.csv`, `summary_by_category.csv`, `summary_by_creator_tier.csv`, `summary_hour_weekday.csv` and `summary_weekly.csv`.

### `data/` and `models/`

| File | What it is |
|---|---|
| `USvideos.csv`, `US_category_id.json` | Real US data and category names |
| `CA/DE/FR/GB/IN_category_id.json` | Category names for the other countries |
| `youtube_trending.csv` | Synthetic fallback data |
| `pipeline_summary.json` | All metrics and settings. The API reads it |
| `shap_importance.csv` | Feature ranking |
| `replication_*.json` | Results for five countries |
| `viral_model.pkl` | The deployed ensemble |
| `label_encoder.pkl` | Turns category names into numbers |

**Remember this:** if you can explain `features.py` and `train.py`, you can explain the project.

---

## 8. Key concepts

### Framing the problem

**Binary classification.** Predicting one of two answers. *Why here:* view counts are extremely uneven (skewness 11.0), so predicting the exact number is unstable. A yes/no target is easier to use. *Where:* `viral` in `add_cohort_target()`.

**Cohort-relative label.** A cohort is a group that shares something, here the first trending month. *Why:* typical views rose over time. The monthly cutoff went from about 0.44 million to 1.95 million. One fixed cutoff would call most later videos viral. *How:* each video is compared only with its own month. Months with fewer than 100 videos join the nearest month. *Where:* `add_cohort_target()`.

**Feature.** One input value. The model has 12: `tag_count`, `publish_hour`, `publish_weekday`, `is_weekend`, `is_peak_hour`, `has_no_comments`, `has_no_ratings`, `channel_trending_60d`, `channel_rel_views`, `channel_avg_engagement`, `is_power_creator`, `category_encoded`.

**Engagement rate.** (likes + comments) ÷ (views + 1). The +1 avoids dividing by zero. A video's own rate is never an input. Only the channel's past average is.

### Avoiding false results

**Data leakage.** Using information you would not have at prediction time. *Two forms were found here:* a video's own views inside its channel average, and future videos inside past features.

**As-of join.** For each row, find only what was known *before* a given time. *How:* pandas `merge_asof` with exact matches not allowed. *Where:* `_asof_totals()`:

```python
# src/features.py
out = pd.merge_asof(q, ev, left_on="_pub", right_on="_obs", by=by,
                    direction="backward", allow_exact_matches=False)
```

`_pub` is when the new video is published. `_obs` is when an older video's numbers became known.

**Time-based split.** Train on the past and test on the future. *Why:* a random split lets the model learn from videos published after the ones it is tested on. *Where:* `time_split()`.

**Drift.** Data changes its meaning over time. *Fixes here:* monthly labels, channel views measured against the platform at that time, and a fixed 60-day count.

**Log transform.** Replacing a number with its logarithm so that huge values do not dominate. *Where:* `np.log1p(views)`, which is log(1 + views).

### The models

**Logistic Regression.** Adds up weighted inputs and turns the sum into a probability. Simple and stable. It needs two preparations:
- **One-hot encoding:** one yes/no column per category, because category number 5 is not "more" than number 2.
- **Standard scaling:** putting numbers on a similar scale.

**Random Forest.** Many decision trees, each trained on a random sample. Their answers are averaged. Settings: 200 trees, depth 8.

**XGBoost.** Trees built one after another. Each new tree fixes earlier mistakes. Settings: 200 trees, depth 4, learning rate 0.03.

**Ensemble.** A combination of models. `MeanEnsemble` averages the three probabilities. *Why:* averaging smooths out individual errors.

**Hyperparameter.** A setting you choose before training, such as tree depth. The handbook says 18 XGBoost settings were compared using training data only.

### Choosing and measuring

**Cross-validation (CV).** Testing a model several times inside the training data. **TimeSeriesSplit** always trains on earlier rows and checks on later ones. Five folds are used. Fold 1 is ignored because the data had just started, so 83% of channels looked new. *Where:* `time_series_cv()`.

**Out-of-fold (OOF) prediction.** A prediction for a row made by a model that did not train on it. Used to tune the threshold fairly.

**Precision and recall.**
- Precision: of the videos we flagged, how many were viral? (0.458)
- Recall: of all viral videos, how many did we flag? (0.524)
- **F1** combines both. (0.488)

**Confusion matrix** at the 0.290 threshold on the US test set:

| | Predicted viral | Predicted not viral |
|---|---|---|
| **Actually viral** | 167 | 152 |
| **Actually not viral** | 198 | 753 |

**Average precision (AP).** Summarises precision across all cutoffs. Random guessing scores about 0.25 here. *Why it picks the model:* the job is finding good videos at the top of a list. AUC is reported but does not decide.

**Decision threshold.** The cutoff that turns a probability into yes or no. *Why not 0.50:* only 25% of videos are viral, so 0.50 misses too many. *Where:* `tune_threshold()`.

**Bootstrap confidence interval (CI).** A likely range for a score. *How:* resample the test videos 2,000 times and recalculate. **Paired** means every model is scored on the same resample, so differences are fair. *Where:* `bootstrap_compare()`.

**Walk-forward test.** Retrain each month on everything earlier, then score that month. It copies real use. *Where:* `walk_forward()`.

**Lift.** How many times better than random. The top 5% have 2.9 times the normal viral rate.

### Trustworthy probabilities

**Calibration.** If the model says 30%, about 30% should really happen. A model can rank well and still have wrong probabilities.

**Brier score.** The average squared error of probabilities. Lower is better. US: 0.1626, against 0.1881 for always guessing the average.

**Prior shift correction.** *What:* one constant is added to every video's **log-odds** (another way to write a probability, where adding is safe). *Why it works:* the label makes 25% of each month viral by definition, so the right average is known. *How:* `prior_shift_delta()` finds the constant with `brentq`, a root finder. No labels are used. Order within a month does not change.

### Explaining and proving

**SHAP.** Shares out a prediction between features. The top US feature is `channel_rel_views` (57%), then category (13%) and tag count (9%). It shows what the *model* uses, not what *causes* views. *Where:* `explain()`.

**Pre-registration.** Writing the rules down before seeing results, so you cannot bend them later. Handbook sections 9b and 9c.

**Replication.** Testing the same frozen method on new data. *Where:* `replicate.py`.

**Statistical tests** (notebooks). They ask, "Could this difference be luck?" The **p-value** is the chance of seeing a difference this large if nothing real is going on. The project uses Mann-Whitney, Kruskal-Wallis, chi-square and Spearman tests. **Holm correction** makes the bar stricter when many tests are run.

### Engineering

**REST API.** Programs talk over web addresses and exchange **JSON** (a simple text format).

**Lazy loading.** The model loads on first use. If files are missing, the API returns 503 (service unavailable).

**Atomic write.** Write to a temporary file, then swap it in at once. Readers never see half a file. *Why:* Windows sometimes locks new files, and that crashed training.

**Parity test.** Sends the same example through two paths and checks the answers match. *Where:* `TestTrainingServingParity`.

**CI (continuous integration).** Tests run automatically on each push.

**Hermetic test.** A test that needs nothing outside itself. Most tests train a small model in a temporary folder.

**Remember this:** leakage, drift and calibration are the three ideas behind almost every decision here.

---

## 9. Project journey

Dates are from Git. Version details are from the handbook.

| Version | What changed | Test AUC | What was learned |
|---|---|---|---|
| **v1** (Jun 2026) | First pipeline, synthetic data, random split | 0.771 | The score was inflated by leakage |
| **v2** (Sep 2026) | Channel averages from training rows only | 0.622 | Better, but training rows still saw their own views |
| **v3** (Dec 2026) | As-of history, time split | 0.712 | Equal to the category baseline. In fake data, views depend only on category |
| **v4** | Real Kaggle data, monthly label | 0.740 | Good ranking, but probabilities no better than a constant guess |
| **v5** | Channel views relative to their time | 0.730 | Calibration fixed. The label still rewarded long stays on the list |
| **v6** | First-day label, 60-day count, four candidates, fixed rules | 0.718 | Lower AUC, but the gain over baseline rose from +0.058 to **+0.105** |
| **v7** (current) | Monthly calibration; text features tested | 0.718 | Brier 0.169 → 0.163. Text features rejected |

These scores come from different data and labels, so do not read them as one trend line.

**Commits:** `f40f6bb` (v1), `0c89be3` and `f344b66` (v2), `5a9204a` (v3 and v4), `c8f2abf` (v5 and v6), `0b236ce` (v7).

### The main challenges, told as stories

**1. The leak.** *Problem:* channel averages were calculated on all data before splitting. A one-video channel's average *was* its own views. *Fix:* first training-only averages, then a true as-of join. *Result:* AUC dropped from 0.771 to 0.622, and the number became honest.

**2. 58% of test videos were "viral".** *Problem:* on real data, a cutoff learned from early months marked 58% of later videos viral instead of 25%. Videos were staying on the list longer and collecting more views. *Fix:* compare videos within their own month.

**3. Good ranking, bad probabilities.** *Problem:* the v4 Brier score was no better than guessing. Raw channel views had drifted upwards. *Fix:* measure each past video against the platform level of its own time.

**4. The wrong label.** *Problem:* last-day views mixed popularity with time on the list. *Fix:* use first-day views, the same point in every video's life.

**5. The worn-out test set.** *Problem:* the US test set had been looked at many times. *Fix:* write rules first, then judge on other countries. Canada and Great Britain came first, then Germany, France and India.

**6. A "random" crash.** *Problem:* saving the model failed in about 1 of 3 runs. It was first dismissed as a glitch. *Fix:* it was reproduced and traced to Windows file locks, then fixed with `atomic_write()`.

**7. Saying no to a feature.** 13 text features improved CV AP by only 0.0027. The rule needed 0.005. They were not adopted.

**8. Withdrawing a claim.** After two countries, the new-channel problem looked "US only". Three more countries showed it was not. The claim was corrected.

**9. The API disagreed with training.** *Problem:* the live API scored videos with a different channel formula, so probabilities were far too low. All tests passed, because none compared the two paths. *Fix (2026-12-29):* dated channel history, shared rules and a parity test. The model itself did not change.

**Remember this:** the score went *down* as the project got *better*, because each fix removed something false.

---

## 10. Current status

### What works

- The full pipeline runs on real data. A fresh run for this guide gave exactly the same model metrics as the saved summary.
- Tests: all 93 pass (2026-12-29). A fresh run matches the saved model files.
- v7 is merged into GitHub `main` (pull request 3, 2026-12-09) and CI passed there. The API fix came later and is not on `main` yet.
- The API, SQL queries, Tableau files and five notebooks are all in place.

**US results**

| Model | CV AP | Test AP | Test AUC |
|---|---|---|---|
| Logistic Regression | 0.592 | 0.508 | 0.715 |
| Random Forest | 0.600 | 0.491 | 0.720 |
| XGBoost | 0.601 | 0.502 | 0.712 |
| **Mean ensemble (deployed)** | **0.609** | **0.513** | **0.718** |
| Category baseline | – | 0.301 | 0.613 |

The gain over baseline is +0.105 AUC (95% CI 0.067 to 0.146).

**Other countries (same frozen code)**

| Country | Videos | Selected model | Test AUC | Baseline |
|---|---|---|---|---|
| Canada | 24,427 | XGBoost | 0.871 | 0.627 |
| Great Britain | 3,272 | Logistic Regression | 0.749 | 0.650 |
| Germany | 29,627 | XGBoost | 0.915 | 0.602 |
| France | 30,581 | Mean ensemble | 0.888 | 0.624 |
| India | 16,307 | Random Forest | 0.914 | 0.692 |

Each country trains its own model. The *method* transfers. The US model itself was not used abroad.

### Known limitations

1. **Trending videos only.** It cannot say if a normal upload will trend.
2. **The API is exact only with dated history.** With `channel_videos`, features match training. Without dates it is an approximation. **Measured** on the 1,270 US test videos:

   | | Pipeline | API with dates | API without dates | Old API |
   |---|---|---|---|---|
   | Average probability (true rate 0.251) | 0.249 | 0.249 | 0.233 | 0.120 |
   | Videos flagged viral | 365 | 365 | 310 | 50 |
   | Brier score (lower is better) | 0.163 | 0.163 | 0.162 | 0.183 |
   | Yes/no answers that differ | – | 0 | 153 | 317 |

   All columns use the API's single calibration shift. The API uses the latest month's shift for everyone. Using each month's own shift changes 18 answers.
3. **New channels are scored too low** in five of six countries before calibration (US: 0.207 predicted, 0.325 actual). The calibration shift made the gap wider (US: 0.149 predicted).
4. **Modest US score.** 0.718 AUC is useful for ranking but far from certain.
5. **Old data, short window.** November 2017 to June 2018 only.
6. **The US test set was seen many times**, so its scores may be optimistic.
7. **Inputs are captured slightly late.** Tags, category and the comment/rating flags come from the first trending day, not the moment of publishing. If a creator edited them in between, the model sees the edited version.
8. **Not production-ready.** No login, rate limit, monitoring, request logging, Docker file or automatic retraining.

### Smaller mismatches in the repo

- Setting `USE_TEXT_FEATURES = True` breaks the API. `_encode_input()` does not build text features, so it raises a `KeyError`.
- The scripts for the XGBoost settings search and the text-feature test are not in the repo. Only their results are recorded.
- The `build_nlp_features()` comment says the data has no titles or tag text. That is true only for the synthetic data.
- `replication_*.json` says `stats_day: "n/a"`, but first-day stats were used. The code only fills that field when the source is exactly `"kaggle"`.
- `train.py` still prints "protocol v6", while the summary says v7.
- Notebook 03 still says growth analysis is open. Notebook 05 has done it. The notebook 02 introduction has a similar old note about text.

### Next steps

1. Fix the new-channel gap with a new feature, judged on unused countries (handbook O-10).
2. Test text features again across countries (O-17).
3. Add a Docker file for the API (O-6).
4. Consider Git LFS for the 62.8 MB CSV (O-8).
5. Publish the dashboard to Tableau Public (O-3).

**Remember this:** the method is well proven offline. The biggest open problem is new channels.

---

## 11. Interview questions

↳ marks a difficult follow-up.

### Basics

**Q1. What does the project do?**
It predicts whether a trending YouTube video will be in the top 25% of first-day views for its month. It uses only information known before publishing.

**Q2. Where is the data from?**
Kaggle's `datasnaek/youtube-new` dataset. The US file has 40,949 daily rows for 6,351 videos from 2,198 channels, November 2017 to June 2018.

**Q3. Why classification and not predicting views?**
Views are extremely skewed. A few huge videos would dominate a regression. A relative yes/no target is more stable and easier to act on.

**Q4. What is the most important feature?**
`channel_rel_views`: how big the channel's past videos were compared with the platform at that time. It carries 57% of SHAP importance in the US.

↳ **Does that mean big channels cause virality?**
No. SHAP shows what the model relies on, not cause and effect. I would need an experiment to claim a cause.

**Q5. What result are you most confident in?**
That channel history plus basic video details beats category alone. The confidence interval for the gain excludes zero in all six countries.

### Design decisions

**Q6. Why top 25% within the month?**
Views rose during the period. A fixed cutoff labelled 58% of test videos viral. Comparing within a month keeps the rate at 25%.

↳ **You only know the monthly cutoff after the month ends. Is that a problem?**
Not for predicting, because the cutoff is not an input. It does delay the true labels until the month is over. So retraining and monitoring lag by up to a month.

↳ **Is there any leftover leakage in cross-validation?**
A small one. Labels are made once for the whole training period. So a fold that ends mid-month uses a cutoff that includes later videos from that month. It affects labels, not features, and the final test set is labelled separately.

**Q7. Why first-day views, not final views?**
Final views depend on how long a video stayed on the list. First-day views are measured at the same point for every video.

**Q8. Why a time-based split?**
The model will be used on future videos. A random split would let it learn from the future.

**Q9. Why average precision to select the model?**
The use case is acting on the top of a ranked list. AP measures that directly. The metric was fixed before running v6.

**Q10. Why an ensemble?**
It had the best cross-validation AP: 0.609 against 0.592 to 0.601.

↳ **Is it really better than Logistic Regression?**
Not clearly. The test AP difference is 0.005, with an interval from −0.014 to 0.024. That includes zero. If simplicity mattered more, I would happily deploy Logistic Regression.

**Q11. Why a 0.290 threshold?**
It gives the best F1 on out-of-fold training predictions. F1 treats both error types in a balanced way. With real costs, I would tune for cost instead.

**Q12. Why FastAPI?**
It validates inputs and creates documentation automatically.

### Leakage and evaluation

**Q13. Tell me about the leak you found.**
Channel averages were calculated on the whole dataset before splitting. Each video's own views were inside its own feature. AUC fell from 0.771 to 0.622 after the first fix.

↳ **How did you prove it is gone?**
Tests check behaviour, not names. Changing a video's own views does not change its features. Adding later videos does not change earlier ones. A brute-force loop also gives the same values on random rows.

↳ **Are your inputs truly known before publishing?**
By nature, yes. But the dataset records tags and flags on the first trending day. If someone edited them after publishing, I would see the edited version. I cannot measure that with this data.

↳ **Which leak is easiest to miss?**
Observation time. An older video may exist before yours, but its view count may be recorded after yours went live. The code uses the time the count became *known*.

**Q14. How do you know the result is not luck?**
Paired bootstrap intervals, a monthly walk-forward test and five other countries.

**Q15. The US AUC is only 0.72. Is that good?**
It is modest. But it uses no post-publish data and beats a 0.61 baseline. The top 5% of picks are viral 73% of the time, against 25% at random.

**Q16. Why do other countries score up to 0.915?**
Their lists change daily, so channels appear more often and build longer histories. The median number of earlier videos is 13 to 27 in the four high-scoring countries and 8 in the US.

↳ **Did you suspect a leak there?**
Yes, a surprisingly good score deserves the same check as a bad one. The handbook records that the channel feature alone scores 0.84 to 0.91 there, and the same leak tests cover that code.

**Q17. Can you prove the rules were written before the results?**
Not from Git. The rules and the results were committed together. The handbook records the order, but that is my own record. Next time I would commit the rules first, so the timestamp proves it.

**Q18. What is the difference between AUC and calibration?**
AUC checks order. Calibration checks whether the numbers mean what they say. In v4 the ranking was good, but the probabilities were no better than a constant guess.

**Q19. How does the monthly shift work without labels?**
By definition, 25% of each month is viral. So I shift all log-odds by one constant until the average is 25%.

↳ **How can that work live, before the month is complete?**
It cannot exactly. The API reuses the last month's shift. That is an approximation and has not been validated on a later month.

↳ **Did it hurt anything?**
Yes. F1 fell slightly, from 0.495 to 0.488. New channels moved further from their true rate.

### API, scaling and security

**Q20. What happens when a request arrives?**
Pydantic validates it. The predictor builds 12 features, runs the model, applies the shift and the threshold, and returns JSON.

**Q21. What is training-serving skew, and did you have it?**
It is when the live system computes a feature differently from training. Yes, I had it. Training compared past videos with the platform level of their own time. The API compared them with one level from June 2018. The yes/no answer was different for 317 of 1,270 test videos.

↳ **How did you fix it?**
Training now saves the platform level for each day. The API accepts the channel's past videos with dates and applies the training rules. A parity test sends every test video through both paths and requires the same features and score.

↳ **Why did the old tests miss it?**
They checked that the API followed *its own* formula. No test compared the API with the pipeline on the same video.

↳ **How do you know the new test works?**
I put the old single level back on purpose. The channel feature then changed for all 1,076 test videos with history, which the test would reject.

↳ **Is anything still different?**
Yes. A caller without dates gets an approximation. And the API uses the latest month's calibration shift for everyone.

**Q22. How would you scale it to millions of videos?**
None of this is built. I would move feature building to a warehouse or Spark, precompute channel history in a feature store, and run several API copies behind a load balancer. The features are already in batch form, which helps.

**Q23. Is the API secure?**
It validates input ranges, rejects unknown categories and limits batches to 100. It has no login, rate limit or encryption of its own. I would put it behind a gateway with HTTPS and API keys.

↳ **What is risky about pickle?**
Loading a pickle can run code. It is safe only for files you trust. I would verify a checksum, or use a safer format such as ONNX or skops.

**Q24. What happens with a new channel?**
It gets a neutral value (0, meaning platform level) and average engagement, just as in training. These channels are scored too low in five of six countries.

**Q25. How would you monitor it?**
I would track input drift, the average prediction (it should be near 25%), the share of new channels, and AP and Brier once labels arrive. Retraining monthly would match the walk-forward test. None of this exists yet.

### Testing and failures

**Q26. How is it tested?**
There are 93 tests. Most use synthetic data and a small model saved in a temporary folder. Nine use the real data and fail if results drop, the API disagrees with the pipeline, or saved files are out of date.

↳ **Can CI hide a problem?**
Yes. The check for out-of-date model files skips itself when library versions differ from the saved ones. Versions are not pinned, so that check may not run in CI.

**Q27. What if files are missing or corrupt?**
Missing Kaggle data means falling back to synthetic data. A missing model returns 503. A corrupt model file is not handled and would give a 500 error.

↳ **Is the silent fallback dangerous?**
It could be. Someone could train on fake data without noticing, although the source is printed and saved in the summary. In production I would make it fail loudly.

**Q28. Describe a bug that taught you something.**
Training crashed in about one of three runs. It looked random. Running it repeatedly showed that Windows was locking new files. I fixed it by writing to a temporary file, swapping it in, and retrying.

### Trade-offs and improvement

**Q29. Why reject the text features?**
The rule required +0.005 CV AP. They gave +0.0027. Extra inputs add maintenance cost, so a tiny gain is not enough. In Germany and France the gain was about 0.01, so it is worth a new test.

**Q30. Why synthetic data at all?**
It lets tests run without the download. But its views depend only on category, so it can check code, never findings.

**Q31. Do publish time and posting often matter?**
Little. The viral rate varies by hour, but the "14 to 17 UTC peak" gives no view advantage (p = 0.99). Channels with 5 or more recent trending videos are viral about as often as others (25.8% against 24.8%).

**Q32. What would you improve first?**
The new-channel gap, because it hurts the people who most need help. Then newer data. Then the production basics: login, monitoring and retraining.

**Q33. What is the biggest weakness?**
Selection bias. Every video already trended. To predict trending itself, I would need a sample of ordinary uploads.

**Q34. Could this be unfair to small creators?**
Yes. The main feature rewards past success, and new channels are already under-scored. If money followed the scores, big channels would keep winning. I would report results by group and reserve some budget for newcomers.

**Q35. Did you use AI tools?**
Answer this truthfully in your own words. The Git history shows it: 8 of the 13 commits on the v7 branch list Claude as co-author. Be ready to say what you decided, what you checked, and to explain any function. This guide is for that.

**Q36. What did you learn?**
A higher score is not always a better model. The most valuable work was finding out why a number was too good.

**Remember this:** state the limit before the interviewer finds it, then say how you would fix it.

---

## 12. Quick revision sheet

**One line:** predict whether a *trending* video reaches the top 25% of first-day views for its month, from pre-publish data only.

**Numbers to know**

| What | Value |
|---|---|
| US data | 40,949 rows → 6,351 videos, 2,198 channels, 16 categories |
| Split | 5,081 train / 1,270 test, cut at 2018-03-28 |
| Features / candidates | 12 / 4 |
| Deployed model | Mean of Logistic Regression, Random Forest and XGBoost |
| CV AP / test AP / test AUC | 0.609 / 0.513 / 0.718 |
| Baseline AUC / gain | 0.613 / +0.105 (CI 0.067 to 0.146) |
| Brier | 0.163, against 0.188 for a constant guess |
| Threshold | 0.290 → precision 0.46, recall 0.52, F1 0.49 |
| Top 5% of picks | 73% viral, 2.9× random |
| Other countries' AUC | CA 0.871, GB 0.749, DE 0.915, FR 0.888, IN 0.914 |
| Top feature | `channel_rel_views`, 57% of SHAP |
| Tests | 93 |

**Flow:** `load_kaggle_dataset` → `engineer_features` → `add_channel_history_features` → `time_split` → `add_cohort_target` → `time_series_cv` → select by AP → `monthly_prior_shift` → `tune_threshold` → `save_artifacts` → `ViralPredictor` → FastAPI

**Five decisions and why**

1. First-day views: same point in every video's life.
2. Monthly label: views drift upwards.
3. As-of history: only what was known at publish time.
4. Time split: the model is for the future.
5. Rules fixed first, then other countries: the US test set was worn out.

**Story in one breath:** 0.771 was a leak → honest 0.622 → real data → fixed label drift → fixed calibration → first-day label → replicated in five countries.

**Admit these first**

1. Only videos that already trended.
2. The API matches training only when the caller sends dated channel history.
3. New channels are under-scored (0.149 predicted, 0.325 actual in the US).
4. Data is from 2017 to 2018.
5. No login, monitoring, Docker or automatic retraining.

**Commands**

```bash
python src/train.py                      # train and save
python src/replicate.py CA               # another country (download its data first)
pytest tests/ -v                         # tests
uvicorn api.server:app --port 8000       # API, docs at /docs
python sql/build_database.py --run       # SQL
```

**Remember this:** use only the past, compare like with like, judge on the future, and be honest about the gaps.
