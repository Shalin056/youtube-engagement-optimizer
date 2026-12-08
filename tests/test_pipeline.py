"""
tests/test_pipeline.py — Unit & Integration Tests
===================================================
Covers data loading (synthetic + Kaggle format), feature engineering, the
leak-free channel history, the time split, training, inference, the API,
the SQL database and the Tableau table.

The tests are hermetic: they train a small model into a temporary folder,
so they never depend on (or overwrite) the artifacts in models/ and data/.

Run:
    pytest tests/ -v
"""

import json
import sqlite3
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def raw_df():
    from data_loader import generate_dataset
    return generate_dataset(n_rows=1500, seed=0)


@pytest.fixture(scope="session")
def featured_df(raw_df):
    from src.train import build_features
    df, le = build_features(raw_df)
    return df, le


@pytest.fixture(scope="session")
def small_run():
    """A full (small) training run, as produced by src/train.py."""
    from data_loader import generate_dataset
    from src.train import run_pipeline
    raw = generate_dataset(n_rows=4000, seed=1)
    return run_pipeline(verbose=False, raw=raw, source="synthetic-test")


@pytest.fixture(scope="session")
def artifacts(small_run, tmp_path_factory):
    """Save the small run's artifacts to a temp folder."""
    from src.train import save_artifacts
    d = tmp_path_factory.mktemp("artifacts")
    paths = dict(model_path=d / "model.json", le_path=d / "le.pkl",
                 shap_path=d / "shap.csv", summary_path=d / "summary.json")
    save_artifacts(small_run, verbose=False, **paths)
    return paths


@pytest.fixture(scope="session")
def predictor(artifacts):
    from src.predict import ViralPredictor
    return ViralPredictor(model_path=artifacts["model_path"], le_path=artifacts["le_path"],
                          summary_path=artifacts["summary_path"])


@pytest.fixture()
def client(predictor, monkeypatch):
    from fastapi.testclient import TestClient
    import api.server as server
    monkeypatch.setattr(server, "_predictor", predictor)
    return TestClient(server.app)


def _history_frame(rows):
    """Tiny frame for channel-history tests: (channel, publish, trending yy.dd.mm, views, eng)."""
    df = pd.DataFrame(rows, columns=["channel_title", "publish_time", "trending_date",
                                     "views", "engagement_rate"])
    df["publish_time"] = pd.to_datetime(df["publish_time"], utc=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 1. Data loading
# ─────────────────────────────────────────────────────────────────────────────

class TestDataLoading:

    def test_schema(self, raw_df):
        from data_loader import RAW_COLUMNS
        assert list(raw_df.columns) == RAW_COLUMNS
        assert len(raw_df) == 1500

    def test_no_negative_counts(self, raw_df):
        for col in ["views", "likes", "dislikes", "comment_count", "tag_count"]:
            assert (raw_df[col] >= 0).all(), col

    def test_views_range(self, raw_df):
        assert raw_df["views"].min() >= 1_000
        assert raw_df["views"].max() <= 250_000_000

    def test_all_categories_present(self, raw_df):
        from src.config import CATEGORIES
        assert set(CATEGORIES) <= set(raw_df["category"].unique())

    def test_trending_not_before_publish(self, raw_df):
        td = pd.to_datetime(raw_df["trending_date"], format="%y.%d.%m")
        pub = pd.to_datetime(raw_df["publish_time"]).dt.tz_localize(None).dt.normalize()
        assert (td >= pub).all()

    def test_likes_le_views(self, raw_df):
        assert (raw_df["likes"] <= raw_df["views"]).all()

    def test_reproducible(self):
        from data_loader import generate_dataset
        pd.testing.assert_frame_equal(generate_dataset(200, seed=9), generate_dataset(200, seed=9))


class TestKaggleLoader:
    """load_kaggle_dataset on a tiny file in the real Kaggle USvideos.csv format."""

    @pytest.fixture()
    def kaggle_files(self, tmp_path):
        rows = [
            # video A trends on 3 days; stats grow; must collapse to ONE row
            ("A", "18.14.01", "Chan1", 10, "2018-01-13T10:00:00.000Z", "a|b|c", 100, 10, 1, 5, "False", "False", "False"),
            ("A", "18.15.01", "Chan1", 10, "2018-01-13T10:00:00.000Z", "a|b|c", 300, 20, 2, 9, "False", "False", "False"),
            ("A", "18.16.01", "Chan1", 10, "2018-01-13T10:00:00.000Z", "a|b|c", 500, 30, 3, 12, "False", "False", "False"),
            ("B", "18.20.01", "Chan2", 24, "2018-01-19T22:00:00.000Z", "[none]", 1000, 50, 5, 7, "True", "False", "False"),
            ("C", "18.21.01", "Chan2", 99, "2018-01-20T08:00:00.000Z", "x", 50, 1, 0, 0, "False", "True", "False"),
        ]
        cols = ["video_id", "trending_date", "channel_title", "category_id", "publish_time", "tags",
                "views", "likes", "dislikes", "comment_count",
                "comments_disabled", "ratings_disabled", "video_error_or_removed"]
        csv = tmp_path / "USvideos.csv"
        pd.DataFrame(rows, columns=cols).to_csv(csv, index=False)
        js = tmp_path / "US_category_id.json"
        js.write_text(json.dumps({"items": [
            {"id": "10", "snippet": {"title": "Music"}},
            {"id": "24", "snippet": {"title": "Entertainment"}},
        ]}), encoding="utf-8")
        return csv, js

    def test_one_row_per_video_with_final_stats(self, kaggle_files):
        from data_loader import load_kaggle_dataset
        df = load_kaggle_dataset(*kaggle_files).set_index("video_id")
        assert len(df) == 3
        assert df.loc["A", "views"] == 500                 # last appearance
        assert df.loc["A", "trending_date"] == "18.14.01"  # FIRST trending day
        assert df.loc["A", "stats_date"] == "18.16.01"     # day the stats were recorded

    def test_tags_categories_flags(self, kaggle_files):
        from data_loader import load_kaggle_dataset
        df = load_kaggle_dataset(*kaggle_files).set_index("video_id")
        assert df.loc["A", "tag_count"] == 3
        assert df.loc["B", "tag_count"] == 0               # "[none]"
        assert df.loc["A", "category"] == "Music"
        assert df.loc["C", "category"] == "Unknown"        # id 99 not in the JSON
        assert bool(df.loc["B", "comments_disabled"]) is True
        assert bool(df.loc["C", "ratings_disabled"]) is True

    def test_runs_through_feature_pipeline(self, kaggle_files):
        from data_loader import load_kaggle_dataset
        from src.train import build_features
        from src.features import get_feature_matrix
        from src.config import PRE_PUBLISH_FEATURES
        df, _ = build_features(load_kaggle_dataset(*kaggle_files))
        X = get_feature_matrix(df, PRE_PUBLISH_FEATURES)
        assert X.shape == (3, len(PRE_PUBLISH_FEATURES))
        # Chan2's video C (published 01-20 08:00) may use video B only once B's
        # stats were observed: end of 18.20.01 = 2018-01-21 00:00 > 01-20 08:00.
        c = df.set_index("video_id").loc["C"]
        assert c["channel_trending_count"] == 0

    def test_missing_columns_raise(self, tmp_path):
        from data_loader import load_kaggle_dataset
        bad = tmp_path / "bad.csv"
        pd.DataFrame({"video_id": ["x"]}).to_csv(bad, index=False)
        with pytest.raises(ValueError):
            load_kaggle_dataset(bad)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureEngineering:

    def test_ratios_bounded(self, featured_df):
        df, _ = featured_df
        assert df["engagement_rate"].between(0, 1).all()
        assert df["virality_index"].between(0, 1).all()

    def test_log_transforms_non_negative(self, featured_df):
        df, _ = featured_df
        for col in ["log_views", "log_likes", "log_comments"]:
            assert (df[col] >= 0).all()

    def test_temporal_ranges(self, featured_df):
        df, _ = featured_df
        assert df["publish_hour"].between(0, 23).all()
        assert df["publish_weekday"].between(0, 6).all()
        assert df["publish_month"].between(1, 12).all()

    def test_derived_flags_consistent(self, featured_df):
        from src.config import PEAK_HOURS_UTC, POWER_CREATOR_MIN_VIDEOS
        df, _ = featured_df
        assert (df["is_weekend"] == (df["publish_weekday"] >= 5)).all()
        assert (df["is_peak_hour"] == df["publish_hour"].between(*PEAK_HOURS_UTC)).all()
        assert (df["is_power_creator"] == (df["channel_trending_count"] >= POWER_CREATOR_MIN_VIDEOS)).all()

    def test_model_features_complete(self, featured_df):
        from src.config import PRE_PUBLISH_FEATURES
        from src.features import get_feature_matrix
        df, _ = featured_df
        X = get_feature_matrix(df, PRE_PUBLISH_FEATURES)
        assert not X.isna().any().any()

    def test_no_post_publish_features_in_model(self):
        from src.config import PRE_PUBLISH_FEATURES, POST_PUBLISH_FEATURES
        assert not set(PRE_PUBLISH_FEATURES) & set(POST_PUBLISH_FEATURES)
        assert not {"views", "likes", "dislikes", "comment_count", "viral"} & set(PRE_PUBLISH_FEATURES)

    def test_get_feature_matrix_errors(self, featured_df):
        from src.features import get_feature_matrix
        df, _ = featured_df
        with pytest.raises(KeyError):
            get_feature_matrix(df, ["not_a_column"])
        bad = df.copy()
        bad.loc[bad.index[0], "tag_count"] = np.nan
        with pytest.raises(ValueError):
            get_feature_matrix(bad, ["tag_count"])

    def test_days_to_trend_uses_calendar_days(self):
        from src.features import build_trend_features
        df = pd.DataFrame({"publish_time": ["2018-01-01T23:30:00Z"], "trending_date": ["18.02.01"]})
        assert build_trend_features(df)["days_to_trend"].iloc[0] == 1


class TestChannelHistory:
    """add_channel_history_features must only use information known at publish time."""

    def test_never_uses_own_or_unobserved_videos(self):
        from src.features import add_channel_history_features
        df = _history_frame([
            ("A", "2018-01-01 10:00", "18.01.01", 100.0, 0.10),  # observed from 01-02 00:00
            ("A", "2018-01-01 20:00", "18.03.01", 200.0, 0.20),  # observed from 01-04 00:00
            ("A", "2018-01-03 12:00", "18.03.01", 400.0, 0.40),  # sees only video 0
            ("A", "2018-01-10 12:00", "18.10.01", 800.0, 0.80),  # sees videos 0, 1, 2
        ])
        out = add_channel_history_features(df)
        assert out["channel_trending_count"].tolist() == [0, 0, 1, 3]
        assert out.loc[2, "channel_avg_views"] == 100.0           # NOT 150 (video 1 unobserved)
        assert out.loc[3, "channel_avg_views"] == pytest.approx(700 / 3)
        assert out.loc[3, "channel_avg_engagement"] == pytest.approx(0.7 / 3)

    def test_later_videos_do_not_change_earlier_features(self):
        from src.features import add_channel_history_features
        rows = [("A", "2018-01-01 10:00", "18.01.01", 100.0, 0.1),
                ("A", "2018-01-05 10:00", "18.05.01", 300.0, 0.3)]
        before = add_channel_history_features(_history_frame(rows))
        after = add_channel_history_features(_history_frame(rows + [
            ("A", "2018-01-09 10:00", "18.09.01", 9e9, 0.9)]))
        pd.testing.assert_frame_equal(before, after.iloc[:2])

    def test_own_views_do_not_affect_own_features(self):
        from src.features import add_channel_history_features
        rows = [("A", "2018-01-01 10:00", "18.01.01", 100.0, 0.1),
                ("A", "2018-01-05 10:00", "18.05.01", 300.0, 0.3)]
        a = add_channel_history_features(_history_frame(rows))
        rows[1] = ("A", "2018-01-05 10:00", "18.05.01", 9e9, 0.9)
        b = add_channel_history_features(_history_frame(rows))
        cols = ["channel_trending_count", "channel_avg_views", "channel_avg_engagement"]
        pd.testing.assert_frame_equal(a[cols], b[cols])

    def test_new_channel_gets_platform_prior_mean(self):
        from src.features import add_channel_history_features
        df = _history_frame([
            ("A", "2018-01-01 10:00", "18.01.01", 100.0, 0.1),
            ("B", "2018-01-01 12:00", "18.01.01", 300.0, 0.3),
            ("C", "2018-01-05 10:00", "18.05.01", 5000.0, 0.5),
        ])
        out = add_channel_history_features(df)
        assert out.loc[0, "channel_avg_views"] == 0.0              # nothing observed yet
        assert out.loc[2, "channel_trending_count"] == 0
        assert out.loc[2, "channel_avg_views"] == pytest.approx(200.0)
        assert out.loc[2, "channel_avg_engagement"] == pytest.approx(0.2)

    def test_matches_brute_force_on_synthetic_data(self, featured_df):
        from src.features import _stats_observed_time
        df, _ = featured_df
        obs = _stats_observed_time(df)
        rng = np.random.default_rng(3)
        for i in rng.choice(len(df), 60, replace=False):
            seen = (df["channel_title"] == df["channel_title"].iloc[i]) & (obs < df["publish_time"].iloc[i])
            assert df["channel_trending_count"].iloc[i] == seen.sum()
            if seen.sum():
                assert df["channel_avg_views"].iloc[i] == pytest.approx(df.loc[seen, "views"].mean())

    def test_idempotent_and_order_preserving(self, featured_df):
        from src.features import add_channel_history_features
        df, _ = featured_df
        again = add_channel_history_features(df)
        assert (again["video_id"].values == df["video_id"].values).all()
        pd.testing.assert_series_equal(again["channel_avg_views"], df["channel_avg_views"])


# ─────────────────────────────────────────────────────────────────────────────
# 3. Split & target
# ─────────────────────────────────────────────────────────────────────────────

class TestSplitAndTarget:

    def test_time_split_is_strictly_chronological(self, featured_df):
        from src.features import time_split
        df, _ = featured_df
        train, test = time_split(df, test_size=0.2)
        assert train["publish_time"].max() < test["publish_time"].min()
        assert len(train) + len(test) == len(df)
        assert not set(train["video_id"]) & set(test["video_id"])
        assert abs(len(test) / len(df) - 0.2) < 0.02

    def test_time_split_rejects_bad_size(self, featured_df):
        from src.features import time_split
        with pytest.raises(ValueError):
            time_split(featured_df[0], test_size=0)

    def test_cohort_labels_computed_within_each_split(self, featured_df):
        from src.train import split_and_label
        from src.features import add_cohort_target
        df, _ = featured_df
        train, test, train_cut, test_cut = split_and_label(df)
        # train labels depend only on train rows: relabelling train alone gives the same result
        again, _ = add_cohort_target(train.drop(columns=["viral", "viral_threshold"]))
        assert (again["viral"] == train["viral"]).all()
        for cohort, cut in train_cut.items():
            rows = train[train["trending_cohort"] == cohort]
            assert cut == pytest.approx(rows["views"].quantile(0.75))
            assert (rows["viral"] == (rows["views"] >= cut)).all()
        assert 0.22 <= train["viral"].mean() <= 0.28
        assert 0.22 <= test["viral"].mean() <= 0.28

    def test_small_cohorts_merged_into_nearest(self):
        from src.features import add_cohort_target
        df = pd.DataFrame({
            "views": np.arange(1, 311),
            "trending_date": ["18.15.01"] * 150 + ["18.15.02"] * 150 + ["18.15.04"] * 10,
            "publish_time": pd.to_datetime(["2018-01-10"] * 310, utc=True),
        })
        out, cut = add_cohort_target(df, min_cohort_size=100)
        assert set(cut.index) == {"2018-01", "2018-02"}               # the 10-video April cohort...
        assert (out["trending_cohort"].iloc[-10:] == "2018-02").all()  # ...joins the nearest month

    def test_cohort_target_removes_level_drift(self):
        """A month where every video has 10x the views must not become 'all viral'."""
        from src.features import add_cohort_target
        rng = np.random.default_rng(0)
        v = rng.lognormal(13, 1, 400)
        df = pd.DataFrame({
            "views": np.concatenate([v[:200], v[200:] * 10]),
            "trending_date": ["18.15.01"] * 200 + ["18.15.04"] * 200,
            "publish_time": pd.to_datetime(["2018-01-14"] * 200 + ["2018-04-14"] * 200, utc=True),
        })
        out, cut = add_cohort_target(df)
        assert set(cut.index) == {"2018-01", "2018-04"}
        rates = out.groupby("trending_cohort")["viral"].mean()
        assert rates.between(0.24, 0.26).all()

    def test_add_target_reuses_given_threshold(self):
        from src.features import add_target
        df = pd.DataFrame({"views": [1, 5, 10]})
        out, thr = add_target(df, threshold=5)
        assert thr == 5 and out["viral"].tolist() == [0, 1, 1]


# ─────────────────────────────────────────────────────────────────────────────
# 4. Training
# ─────────────────────────────────────────────────────────────────────────────

class TestTraining:

    def test_all_models_beat_random(self, small_run):
        for name, r in small_run["results"].items():
            assert r["auc"] > 0.6, f"{name} AUC {r['auc']:.3f}"

    def test_cv_is_forward_chaining(self, small_run):
        from sklearn.model_selection import TimeSeriesSplit
        from src.config import CV_SPLITS
        X = small_run["X_train"]
        for tr, va in TimeSeriesSplit(CV_SPLITS).split(X):
            assert tr.max() < va.min()
        assert small_run["df_train"]["publish_time"].is_monotonic_increasing

    def test_tune_threshold_picks_f1_optimum(self):
        from src.train import tune_threshold
        y = np.array([0, 0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.6, 0.7])
        t = tune_threshold(y, p)
        assert 0.3 < t <= 0.6

    def test_lr_pipeline_one_hot_encodes_category(self):
        from src.train import make_models
        lr = make_models()["Logistic Regression"]
        assert "prep" in lr.named_steps

    def test_summary_schema(self, small_run):
        s = small_run["summary"]
        for key in ["dataset", "split", "models", "category_baseline_auc", "deployed_model",
                    "decision_threshold", "test_metrics", "channel_fallback", "top_features"]:
            assert key in s, key
        assert 0.05 <= s["decision_threshold"] <= 0.95
        tm = s["test_metrics"]["tuned"]
        assert tm["flagged"] >= tm["true_positives"]
        json.dumps(s)  # must be JSON-serialisable

    def test_saved_summary_matches_run(self, artifacts, small_run):
        saved = json.loads(Path(artifacts["summary_path"]).read_text(encoding="utf-8"))
        assert saved["decision_threshold"] == small_run["summary"]["decision_threshold"]
        assert Path(artifacts["model_path"]).exists() and Path(artifacts["le_path"]).exists()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Inference
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE = {"category": "Music", "tag_count": 20, "publish_hour": 15, "publish_weekday": 2,
          "has_no_comments": False, "has_no_ratings": False,
          "channel_trending_count": 8, "channel_avg_views": 2_500_000.0, "channel_avg_engagement": 0.05}


class TestPredictor:

    def test_output_structure(self, predictor):
        r = predictor.predict_single(SAMPLE)
        assert set(r) == {"viral_probability", "viral_prediction", "likelihood_tier",
                          "lift_vs_base_rate", "threshold_used"}
        assert 0.0 <= r["viral_probability"] <= 1.0
        assert r["likelihood_tier"] in {"Very High", "High", "Moderate", "Low", "Very Low"}

    def test_uses_saved_threshold(self, predictor, small_run):
        assert predictor.threshold == small_run["summary"]["decision_threshold"]
        r = predictor.predict_single(SAMPLE)
        assert r["viral_prediction"] == int(r["viral_probability"] >= predictor.threshold)

    def test_derived_flags(self, predictor):
        X = predictor._encode_input({**SAMPLE, "publish_weekday": 6, "publish_hour": 16})
        assert X["is_weekend"].iloc[0] == 1 and X["is_peak_hour"].iloc[0] == 1
        assert X["is_power_creator"].iloc[0] == 1
        X = predictor._encode_input({**SAMPLE, "publish_weekday": 1, "publish_hour": 3,
                                     "channel_trending_count": 2})
        assert X["is_weekend"].iloc[0] == 0 and X["is_peak_hour"].iloc[0] == 0
        assert X["is_power_creator"].iloc[0] == 0

    def test_new_channel_uses_fallback(self, predictor):
        X = predictor._encode_input({**SAMPLE, "channel_trending_count": 0,
                                     "channel_avg_views": 1e9})
        assert X["channel_avg_views"].iloc[0] == pytest.approx(predictor.fallback_views)

    def test_unknown_category_rejected(self, predictor):
        with pytest.raises(ValueError):
            predictor.predict_single({**SAMPLE, "category": "Not A Category"})

    def test_batch_matches_single(self, predictor):
        batch = predictor.predict_batch([SAMPLE, {**SAMPLE, "category": "Travel & Events"}])
        assert batch[0] == predictor.predict_single(SAMPLE)
        assert predictor.predict_batch([]) == []

    def test_music_scores_above_travel(self, predictor):
        music = predictor.predict_single(SAMPLE)["viral_probability"]
        travel = predictor.predict_single({**SAMPLE, "category": "Travel & Events"})["viral_probability"]
        assert music > travel

    def test_missing_model_raises(self, tmp_path):
        from src.predict import ViralPredictor
        with pytest.raises(FileNotFoundError):
            ViralPredictor(model_path=tmp_path / "nope.json")


# ─────────────────────────────────────────────────────────────────────────────
# 6. API
# ─────────────────────────────────────────────────────────────────────────────

class TestAPI:

    def test_health(self, client):
        assert client.get("/").json()["status"] == "healthy"

    def test_predict(self, client):
        r = client.post("/predict", json=SAMPLE)
        assert r.status_code == 200
        body = r.json()
        assert 0 <= body["viral_probability"] <= 1 and "interpretation" in body

    def test_predict_defaults_only(self, client):
        assert client.post("/predict", json={}).status_code == 200

    def test_validation_errors(self, client):
        assert client.post("/predict", json={"publish_hour": 24}).status_code == 422
        assert client.post("/predict", json={"channel_trending_count": -1}).status_code == 422
        assert client.post("/predict", json={"category": "Nope"}).status_code == 422

    def test_batch(self, client):
        r = client.post("/predict/batch", json={"videos": [SAMPLE, SAMPLE, {}]})
        assert r.status_code == 200 and r.json()["count"] == 3
        assert client.post("/predict/batch", json={"videos": []}).status_code == 422
        assert client.post("/predict/batch", json={"videos": [{}] * 101}).status_code == 422

    def test_model_info(self, client, predictor):
        info = client.get("/model/info").json()
        assert info["decision_threshold"] == predictor.threshold
        assert info["categories"] == predictor.categories
        assert "auc" in info["test_metrics"]


# ─────────────────────────────────────────────────────────────────────────────
# 7. SQL & Tableau
# ─────────────────────────────────────────────────────────────────────────────

class TestSQL:

    def test_every_query_runs(self, raw_df, tmp_path):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sql"))
        from build_database import build_database, run_all_queries, split_statements, SQL_FILE
        db = build_database(tmp_path / "t.db", df=raw_df)
        results = run_all_queries(db, verbose=False)
        assert len(results) == len(split_statements(SQL_FILE.read_text(encoding="utf-8")))
        assert len(results) >= 10
        assert all(len(r) > 0 for r in results)
        with sqlite3.connect(db) as con:
            n = con.execute("SELECT COUNT(*) FROM youtube_trending").fetchone()[0]
        assert n == len(raw_df)


class TestTableau:

    def test_fact_table_columns(self, raw_df):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tableau"))
        from build_hyper_extract import build_fact_table, build_summaries
        t = build_fact_table(raw_df)
        for col in ["Video ID", "Category", "Views", "Channel Trending Count",
                    "Creator Tier", "Days to Trend", "Is Viral (Top 25% Views)"]:
            assert col in t.columns
        assert len(t) == len(raw_df)
        assert set(build_summaries(t)) == {"summary_by_category", "summary_weekly",
                                           "summary_by_creator_tier", "summary_hour_weekday"}


# ─────────────────────────────────────────────────────────────────────────────
# 8. Config
# ─────────────────────────────────────────────────────────────────────────────

class TestConfig:

    def test_features_unique_and_non_empty(self):
        from src.config import PRE_PUBLISH_FEATURES
        assert PRE_PUBLISH_FEATURES and len(PRE_PUBLISH_FEATURES) == len(set(PRE_PUBLISH_FEATURES))

    def test_publish_month_not_a_model_feature(self):
        from src.config import PRE_PUBLISH_FEATURES
        assert "publish_month" not in PRE_PUBLISH_FEATURES

    def test_settings_valid(self):
        from src.config import VIRAL_QUANTILE, TEST_SIZE, CV_SPLITS, DEPLOYED_MODEL
        assert 0.5 <= VIRAL_QUANTILE < 1 and 0 < TEST_SIZE < 0.5 and CV_SPLITS >= 2
        assert DEPLOYED_MODEL == "XGBoost"
