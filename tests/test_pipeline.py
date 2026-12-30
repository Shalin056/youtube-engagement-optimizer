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
    return run_pipeline(verbose=False, raw=raw, source="synthetic-test", shap_sample=60)


@pytest.fixture(scope="session")
def artifacts(small_run, tmp_path_factory):
    """Save the small run's artifacts to a temp folder."""
    from src.train import save_artifacts
    d = tmp_path_factory.mktemp("artifacts")
    paths = dict(model_path=d / "model.pkl", le_path=d / "le.pkl",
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
        frame = pd.DataFrame(rows, columns=cols)
        frame["title"] = ["Song (Official Video)", "Song (Official Video) edited", "Song", "WHY? vs", None]
        frame["description"] = ["http://a http://b", "", "", None, "x"]
        csv = tmp_path / "USvideos.csv"
        frame.to_csv(csv, index=False)
        js = tmp_path / "US_category_id.json"
        js.write_text(json.dumps({"items": [
            {"id": "10", "snippet": {"title": "Music"}},
            {"id": "24", "snippet": {"title": "Entertainment"}},
        ]}), encoding="utf-8")
        return csv, js

    def test_one_row_per_video_with_first_day_stats(self, kaggle_files):
        from data_loader import load_kaggle_dataset
        df = load_kaggle_dataset(*kaggle_files).set_index("video_id")
        assert len(df) == 3
        assert df.loc["A", "views"] == 100                 # FIRST appearance (protocol v6)
        assert df.loc["A", "likes"] == 10
        assert df.loc["A", "trending_date"] == "18.14.01"  # first trending day
        assert df.loc["A", "stats_date"] == "18.14.01"     # day the stats were recorded
        assert df.loc["A", "views_final"] == 500           # reference only, never a feature
        assert df.loc["A", "days_on_list"] == 3
        assert df.loc["B", "days_on_list"] == 1

    def test_last_day_stats_option(self, kaggle_files):
        from data_loader import load_kaggle_dataset
        df = load_kaggle_dataset(*kaggle_files, stats="last").set_index("video_id")
        assert df.loc["A", "views"] == 500 and df.loc["A", "stats_date"] == "18.16.01"
        assert df.loc["A", "trending_date"] == "18.14.01"
        with pytest.raises(ValueError):
            load_kaggle_dataset(*kaggle_files, stats="middle")

    def test_text_columns_from_the_same_day_as_the_stats(self, kaggle_files):
        from data_loader import load_kaggle_dataset, TEXT_COLUMNS
        df = load_kaggle_dataset(*kaggle_files).set_index("video_id")
        assert set(TEXT_COLUMNS) <= set(df.columns)
        assert df.loc["A", "title"] == "Song (Official Video)"         # first day, not the edited title
        assert df.loc["A", "tags_text"] == "a|b|c"
        assert df.loc["B", "tags_text"] == "" and df.loc["B", "description"] == ""   # "[none]" / missing
        assert df.loc["C", "title"] == ""

    def test_region_file_names(self):
        from data_loader import kaggle_region_files
        assert kaggle_region_files("gb") == ("GBvideos.csv", "GB_category_id.json")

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
        assert (df["is_power_creator"] == (df["channel_trending_60d"] >= POWER_CREATOR_MIN_VIDEOS)).all()
        assert (df["channel_trending_60d"] <= df["channel_trending_count"]).all()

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

    def test_text_features_hand_cases(self):
        from src.features import add_text_features
        from src.config import TEXT_FEATURES
        df = pd.DataFrame({
            "title": ["Beck - Fix Me (Official Video) ft. X", "WHY?? vs 2!", "Versus softly", None],
            "description": ["see http://a http://b", "", None, "x"],
            "tags_text": ['"ab"|"cdef"', "", "", '"x"'],
        })
        out = add_text_features(df)
        assert list(out["title_length"]) == [36, 11, 13, 0]
        assert list(out["title_promo"]) == [1, 0, 0, 0]
        assert list(out["title_has_feat"]) == [1, 0, 0, 0]
        assert list(out["title_has_vs"]) == [0, 1, 0, 0]          # "Versus" is not "vs"
        assert list(out["title_has_question"]) == [0, 1, 0, 0]
        assert list(out["title_has_number"]) == [0, 1, 0, 0]
        assert list(out["title_has_brackets"]) == [1, 0, 0, 0]
        assert out["title_caps_ratio"].iloc[1] == pytest.approx(3 / 5)
        assert list(out["desc_link_count"]) == [2, 0, 0, 0]
        assert list(out["tags_mean_len"]) == [3.0, 0.0, 0.0, 1.0]
        assert not out[TEXT_FEATURES].isna().any().any()

    def test_text_features_default_to_zero_without_text(self, featured_df):
        from src.config import TEXT_FEATURES
        df, _ = featured_df                                       # synthetic data has no text
        assert (df[TEXT_FEATURES] == 0).all().all()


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
        # relative views: video 0 has no earlier platform data -> 0; videos 1 and 2
        # (observed 01-04) are compared with the only earlier observation, video 0
        rel1, rel2 = np.log1p(200) - np.log1p(100), np.log1p(400) - np.log1p(100)
        assert out.loc[2, "channel_rel_views"] == pytest.approx(0.0)
        assert out.loc[3, "channel_rel_views"] == pytest.approx((0 + rel1 + rel2) / 3)

    def test_rel_views_use_only_the_trailing_window(self):
        from src.features import add_channel_history_features
        df = _history_frame([
            ("P", "2018-01-01 10:00", "18.01.01", 1e6, 0.1),   # observed 01-02: outside 14-day window
            ("P", "2018-01-20 10:00", "18.20.01", 1e2, 0.1),   # observed 01-21: inside the window
            ("A", "2018-01-25 10:00", "18.25.01", 1e4, 0.1),   # observed 01-26
            ("A", "2018-02-01 10:00", "18.01.02", 5e4, 0.1),   # sees video 2 only
        ])
        out = add_channel_history_features(df)
        # video 2's reference level = mean log1p(views) observed in [01-12, 01-26) = video 1 only
        assert out.loc[3, "channel_rel_views"] == pytest.approx(np.log1p(1e4) - np.log1p(1e2))

    def test_trending_60d_counts_only_the_last_60_days(self):
        from src.features import add_channel_history_features
        df = _history_frame([
            ("A", "2018-01-01 10:00", "18.01.01", 100.0, 0.1),   # observed 01-02
            ("A", "2018-02-01 10:00", "18.01.02", 100.0, 0.1),   # observed 02-02
            ("A", "2018-03-10 10:00", "18.10.03", 100.0, 0.1),   # observed 03-11; window from 01-09
            ("A", "2018-03-15 10:00", "18.15.03", 100.0, 0.1),   # window from 01-14
        ])
        out = add_channel_history_features(df)
        assert out["channel_trending_count"].tolist() == [0, 1, 2, 3]
        # video 2 sees 0 and 1, but 0 (01-02) is older than 60 days; video 3 sees 1 and 2
        assert out["channel_trending_60d"].tolist() == [0, 1, 1, 2]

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
        cols = ["channel_trending_count", "channel_trending_60d", "channel_avg_views",
                "channel_rel_views", "channel_avg_engagement"]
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
        assert out.loc[2, "channel_rel_views"] == 0.0              # new channel = platform level

    def test_matches_brute_force_on_synthetic_data(self, featured_df):
        from src.features import _stats_observed_time
        from src.config import CHANNEL_REL_WINDOW_DAYS, CHANNEL_COUNT_WINDOW_DAYS
        df, _ = featured_df
        obs = _stats_observed_time(df)
        lv = np.log1p(df["views"].astype(float))
        window = pd.Timedelta(days=CHANNEL_REL_WINDOW_DAYS)

        def rel(j):  # views of video j relative to the platform just before it was observed
            t = obs.iloc[j]
            win = (obs < t) & (obs >= t - window)
            ref = lv[win].mean() if win.any() else (lv[obs < t].mean() if (obs < t).any() else lv.iloc[j])
            return lv.iloc[j] - ref

        rng = np.random.default_rng(3)
        for i in rng.choice(len(df), 60, replace=False):
            seen = (df["channel_title"] == df["channel_title"].iloc[i]) & (obs < df["publish_time"].iloc[i])
            assert df["channel_trending_count"].iloc[i] == seen.sum()
            recent = seen & (obs >= df["publish_time"].iloc[i] - pd.Timedelta(days=CHANNEL_COUNT_WINDOW_DAYS))
            assert df["channel_trending_60d"].iloc[i] == recent.sum()
            if seen.sum():
                assert df["channel_avg_views"].iloc[i] == pytest.approx(df.loc[seen, "views"].mean())
                expected = np.mean([rel(j) for j in np.flatnonzero(seen.to_numpy())])
                assert df["channel_rel_views"].iloc[i] == pytest.approx(expected)
            else:
                assert df["channel_rel_views"].iloc[i] == 0.0

    def test_idempotent_and_order_preserving(self, featured_df):
        from src.features import add_channel_history_features
        df, _ = featured_df
        again = add_channel_history_features(df)
        assert (again["video_id"].values == df["video_id"].values).all()
        pd.testing.assert_series_equal(again["channel_avg_views"], df["channel_avg_views"])
        pd.testing.assert_series_equal(again["channel_rel_views"], df["channel_rel_views"])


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

    def test_four_candidates_and_selection_rule(self, small_run):
        from src.config import ENSEMBLE_NAME, SELECTION_METRIC
        res = small_run["results"]
        assert set(res) == {"Logistic Regression", "Random Forest", "XGBoost", ENSEMBLE_NAME}
        # the selected model is the one with the best CV score on the pre-registered metric
        best = max(res, key=lambda n: res[n]["cv"][SELECTION_METRIC])
        assert small_run["selected"] == best == small_run["summary"]["deployed_model"]

    def test_cv_skips_warmup_fold(self, small_run):
        from sklearn.model_selection import TimeSeriesSplit
        from src.config import CV_SPLITS, CV_SKIP_FOLDS
        cv = small_run["results"]["XGBoost"]["cv"]
        assert len(cv["fold_ap"]) == len(cv["fold_auc"]) == CV_SPLITS
        assert cv["ap"] == pytest.approx(np.mean(cv["fold_ap"][CV_SKIP_FOLDS:]), abs=1e-4)
        folds = list(TimeSeriesSplit(CV_SPLITS).split(small_run["X_train"]))
        assert len(cv["oof_y"]) == sum(len(va) for _, va in folds[CV_SKIP_FOLDS:])

    def test_mean_ensemble_averages_members_and_pickles(self, small_run):
        import pickle
        from src.models import MeanEnsemble
        from src.config import ENSEMBLE_NAME
        ens = small_run["results"][ENSEMBLE_NAME]["model"]
        assert isinstance(ens, MeanEnsemble) and len(ens.estimators_) == 3
        X = small_run["X_test"].head(50)
        members = np.mean([e.predict_proba(X)[:, 1] for e in ens.estimators_], axis=0)
        np.testing.assert_allclose(ens.predict_proba(X)[:, 1], members)
        again = pickle.loads(pickle.dumps(ens))
        np.testing.assert_allclose(again.predict_proba(X), ens.predict_proba(X))

    def test_walk_forward_trains_only_on_earlier_months(self, small_run):
        wf = small_run["summary"]["walk_forward"]
        months = [m["month"] for m in wf["months"]]
        assert months == sorted(months) and len(months) >= 1
        sizes = [m["train_videos"] for m in wf["months"]]
        assert sizes == sorted(sizes)
        df = small_run["df"]
        from src.features import trending_cohort
        cohort = trending_cohort(df)
        for m in wf["months"]:
            assert m["train_videos"] == int((cohort < m["month"]).sum())
            assert 0.5 < m["auc"] <= 1.0

    def test_summary_schema(self, small_run):
        s = small_run["summary"]
        for key in ["protocol", "dataset", "split", "selection", "models", "category_baseline",
                    "bootstrap", "calibration", "calibration_shifted", "prior_shift", "text_features_used",
                    "walk_forward", "deployed_model", "decision_threshold",
                    "test_metrics", "channel_fallback", "platform_history", "feature_importance", "top_features"]:
            assert key in s, key
        dep = s["deployed_model"]
        ci = s["bootstrap"]["results"][dep]
        assert ci["auc_ci"][0] <= s["models"][dep]["test_auc"] <= ci["auc_ci"][1]
        assert ci["ap_ci"][0] <= s["models"][dep]["test_ap"] <= ci["ap_ci"][1]
        assert "diff_vs_Category baseline" in ci
        assert s["feature_importance"] and abs(sum(s["feature_importance"].values()) - 1) < 0.01
        assert "platform_log_views_level" in s["channel_fallback"]
        assert 0.05 <= s["decision_threshold"] <= 0.95
        tm = s["test_metrics"]["tuned"]
        assert tm["flagged"] >= tm["true_positives"]
        json.dumps(s)  # must be JSON-serialisable

    def test_bootstrap_compare_is_paired_and_sensible(self):
        from src.train import bootstrap_compare
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 400)
        good = y + rng.normal(0, 0.5, 400)          # informative scorer
        noise = rng.normal(0, 1, 400)               # random scorer
        out = bootstrap_compare(y, {"good": good, "noise": noise}, reference="good", n_boot=300)
        lo, hi = out["good"]["auc_ci"]
        assert lo < hi and lo > 0.8
        for metric in ("auc", "ap"):
            d = out["good"]["diff_vs_noise"][metric]
            assert d["ci"][0] > 0 and d["p_le_0"] == 0.0
        same = bootstrap_compare(y, {"a": good, "b": good}, reference="a", n_boot=50)
        for metric in ("auc", "ap"):   # identical scorers: the paired difference is exactly 0
            assert same["a"]["diff_vs_b"][metric]["ci"] == [0.0, 0.0]

    def test_calibration_summary(self):
        from src.train import calibration_summary
        y = np.array([0, 0, 0, 1])
        out = calibration_summary(y, np.full(4, 0.25), {"first_two": np.array([1, 1, 0, 0], bool)})
        assert out["brier"] == out["brier_constant_base_rate"] == pytest.approx(0.1875)
        assert out["mean_predicted"] == 0.25 and out["actual_rate"] == 0.25
        assert out["first_two"] == {"n": 2, "mean_predicted": 0.25, "actual_rate": 0.0}

    def test_monthly_prior_shift_sets_each_month_to_the_base_rate(self):
        from src.train import monthly_prior_shift
        rng = np.random.default_rng(0)
        p = np.concatenate([rng.uniform(0.2, 0.6, 300), rng.uniform(0.01, 0.3, 200)])
        g = np.array(["2018-04"] * 300 + ["2018-05"] * 200)
        out, deltas = monthly_prior_shift(p, g)
        for month in ("2018-04", "2018-05"):
            assert out[g == month].mean() == pytest.approx(0.25, abs=1e-6)
        assert deltas["2018-04"] < 0 < deltas["2018-05"]          # too high -> down, too low -> up
        for month in ("2018-04", "2018-05"):                      # ranking within a month unchanged
            m = g == month
            assert (np.argsort(out[m]) == np.argsort(p[m])).all()

    def test_prior_shift_applied_consistently(self, small_run):
        from src.config import APPLY_PRIOR_SHIFT
        s = small_run["summary"]
        ps, cs = s["prior_shift"], s["calibration_shifted"]
        assert ps["applied"] == APPLY_PRIOR_SHIFT
        assert cs["mean_predicted"] == pytest.approx(0.25, abs=0.002)
        expected = ps["threshold_shifted"] if APPLY_PRIOR_SHIFT else ps["threshold_raw"]
        assert s["decision_threshold"] == expected
        if APPLY_PRIOR_SHIFT:
            last = max(s["split"]["test_cohort_cutoffs"])
            assert ps["api_logit_shift"] == ps["test_month_deltas"][last]

    def test_threshold_metrics_use_the_deployed_probabilities(self, small_run):
        from src.train import metrics_at
        s = small_run["summary"]
        m = metrics_at(small_run["y_test"].to_numpy(), small_run["proba_deployed"],
                       s["decision_threshold"], small_run["df_test"]["views"])
        assert m == s["test_metrics"]["tuned"]

    def test_replication_needs_the_region_file(self, tmp_path):
        from src.replicate import replicate
        with pytest.raises(FileNotFoundError):
            replicate("CA", data_dir=tmp_path, verbose=False)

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

    def test_power_creator_uses_the_60_day_count(self, predictor):
        X = predictor._encode_input(SAMPLE)                          # 60d defaults to the total
        assert X["channel_trending_60d"].iloc[0] == SAMPLE["channel_trending_count"]
        X = predictor._encode_input({**SAMPLE, "channel_trending_60d": 1})
        assert X["channel_trending_60d"].iloc[0] == 1 and X["is_power_creator"].iloc[0] == 0
        with pytest.raises(ValueError):                              # cannot exceed the total
            predictor._encode_input({**SAMPLE, "channel_trending_60d": 99})

    def test_predictor_applies_the_saved_shift(self, predictor):
        from src.models import apply_logit_shift
        X = predictor._encode_input(SAMPLE)
        raw = predictor.model.predict_proba(X)[0, 1]
        expected = apply_logit_shift(raw, predictor.logit_shift) if predictor.logit_shift else raw
        assert predictor.predict_single(SAMPLE)["viral_probability"] == pytest.approx(expected, abs=1e-4)

    def test_feature_importance_from_saved_shap(self, predictor, small_run):
        assert predictor.get_feature_importance() == small_run["summary"]["feature_importance"]
        assert predictor.model_name == small_run["selected"]

    def test_new_channel_uses_fallback(self, predictor):
        X = predictor._encode_input({**SAMPLE, "channel_trending_count": 0,
                                     "channel_avg_views": 1e9, "channel_avg_engagement": 0.9})
        assert X["channel_rel_views"].iloc[0] == 0.0
        assert X["channel_avg_engagement"].iloc[0] == pytest.approx(predictor.fallback_engagement)

    def test_undated_channel_views_use_the_saved_history_level(self, predictor, small_run):
        level = small_run["summary"]["channel_fallback"]["history_log_views_level"]
        assert predictor.history_level == pytest.approx(level)
        # = the mean level the latest month's channel histories were measured against
        test = small_run["df_test"]
        last = test[test["trending_cohort"] == test["trending_cohort"].max()]
        assert level == pytest.approx(last["channel_ref_level"].mean(), abs=1e-5)
        X = predictor._encode_input(SAMPLE)
        assert X["channel_rel_views"].iloc[0] == pytest.approx(np.log1p(2_500_000) - level)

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
            ViralPredictor(model_path=tmp_path / "nope.pkl")


def _requests_from_pipeline(run, test_rows):
    """
    The API request a caller would send for each test video: its own facts plus
    ALL of its channel's videos, later ones included (the server must ignore
    those that were not known yet at publish time).
    """
    df = run["df"]
    by_channel = {c: g for c, g in df.groupby("channel_title")}
    requests = []
    for r in test_rows.itertuples():
        past = by_channel[r.channel_title]
        days = pd.to_datetime(past["trending_date"], format="%y.%d.%m").dt.strftime("%Y-%m-%d")
        requests.append({
            "category": r.category, "tag_count": int(r.tag_count),
            "publish_time": r.publish_time.isoformat(),
            "has_no_comments": bool(r.has_no_comments), "has_no_ratings": bool(r.has_no_ratings),
            "channel_videos": [
                {"trending_date": d, "views": int(v), "likes": int(l), "comment_count": int(c)}
                for d, v, l, c in zip(days, past["views"], past["likes"], past["comment_count"])],
        })
    return requests


def _assert_parity(run, predictor):
    """Same video through training and through the predictor: same features, same probability."""
    from src.models import apply_logit_shift
    test = run["df_test"]
    requests = _requests_from_pipeline(run, test)
    X_api = pd.concat([predictor._encode_input(q) for q in requests], ignore_index=True)
    pd.testing.assert_frame_equal(X_api, run["X_test"].reset_index(drop=True),
                                  check_dtype=False, rtol=0, atol=1e-9)
    # both branches must be exercised, or the comparison proves little
    has_history = (test["channel_trending_count"] > 0).to_numpy()
    assert has_history.sum() > 50 and (~has_history).sum() > 50

    api = np.array([r["viral_probability"] for r in predictor.predict_batch(requests)])
    raw = run["results"][run["selected"]]["proba"]
    np.testing.assert_allclose(api, apply_logit_shift(raw, predictor.logit_shift), atol=1e-4)
    # the API applies the latest month's calibration shift, so for that month's
    # videos its answer is the pipeline's deployed answer
    last = (test["trending_cohort"] == test["trending_cohort"].max()).to_numpy()
    np.testing.assert_allclose(api[last], run["proba_deployed"][last], atol=2e-4)


class TestTrainingServingParity:
    """The API must compute the channel features exactly as training does."""

    def test_every_test_video_matches_the_pipeline(self, small_run, predictor):
        _assert_parity(small_run, predictor)

    def test_http_request_matches_the_pipeline(self, small_run, client, predictor):
        from src.models import apply_logit_shift
        test = small_run["df_test"]
        i = int(test["channel_trending_count"].to_numpy().argmax())
        r = client.post("/predict", json=_requests_from_pipeline(small_run, test.iloc[[i]])[0])
        assert r.status_code == 200
        raw = small_run["results"][small_run["selected"]]["proba"][i]
        assert r.json()["viral_probability"] == pytest.approx(
            apply_logit_shift(raw, predictor.logit_shift), abs=1e-4)

    def test_past_views_are_compared_with_their_own_time(self):
        """Hand case: the platform level doubles in log terms; each video uses its own day's level."""
        from src.features import channel_features_at_publish
        history = {"first_day": "2018-01-02", "log_views_level": [None, 5.0, 9.0],
                   "avg_engagement": [None, 0.1, 0.2]}
        video = lambda day, views: {"trending_date": day, "views": views, "likes": 10, "comment_count": 5}
        out = channel_features_at_publish(
            [video("2018-01-01", 100),     # known 01-02: no earlier data -> relative 0, as in training
             video("2018-01-02", 999),     # known 01-03: level 5
             video("2018-01-20", 999),     # known 01-21: after the data -> last level 9
             video("2018-03-10", 999)],    # known 03-11 00:00, not strictly before publishing -> ignored
            "2018-03-11T00:00:00Z", history)
        log1000 = np.log(1000)
        assert out["channel_trending_count"] == 3
        assert out["channel_trending_60d"] == 1                    # window starts 01-10
        assert out["channel_rel_views"] == pytest.approx((0 + (log1000 - 5) + (log1000 - 9)) / 3)
        assert out["channel_avg_engagement"] == pytest.approx((15 / 101 + 15 / 1000 + 15 / 1000) / 3)
        new = channel_features_at_publish([], "2018-01-02T12:00:00Z", history)
        assert new == {"channel_trending_count": 0, "channel_trending_60d": 0,
                       "channel_rel_views": 0.0, "channel_avg_engagement": 0.1}

    def test_publish_time_is_converted_to_utc(self, predictor):
        X = predictor._encode_input({"category": "Music", "publish_time": "2018-05-06T22:30:00-03:00"})
        assert X["publish_hour"].iloc[0] == 1 and X["publish_weekday"].iloc[0] == 0    # Monday 01:30 UTC

    def test_contradictory_or_incomplete_history_rejected(self, client):
        video = {"trending_date": "2018-05-01", "views": 1000, "likes": 10, "comment_count": 1}
        ok = {"publish_time": "2018-05-06T12:00:00Z", "channel_videos": [video]}
        assert client.post("/predict", json=ok).status_code == 200
        assert client.post("/predict", json={"channel_videos": [video]}).status_code == 422       # no publish_time
        assert client.post("/predict", json={**ok, "channel_trending_count": 3}).status_code == 422
        assert client.post("/predict", json={**ok, "channel_avg_views": 5}).status_code == 422
        assert client.post("/predict", json={**ok, "channel_videos": [{**video, "views": -1}]}).status_code == 422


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
        assert client.post("/predict", json={"channel_trending_60d": -1}).status_code == 422
        assert client.post("/predict", json={"channel_trending_count": 1,
                                             "channel_trending_60d": 5}).status_code == 422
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
        assert "test_auc" in info["test_metrics"] and "test_ap" in info["test_metrics"]
        assert info["model"] == predictor.model_name
        assert set(info["features"]) == set(info["feature_importance_shap"])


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
        from src.config import (VIRAL_QUANTILE, TEST_SIZE, CV_SPLITS, CV_SKIP_FOLDS, SELECTION_METRIC,
                                KAGGLE_STATS, MODEL_PATH)
        assert 0.5 <= VIRAL_QUANTILE < 1 and 0 < TEST_SIZE < 0.5 and CV_SPLITS >= 2
        assert 0 <= CV_SKIP_FOLDS < CV_SPLITS - 1
        assert SELECTION_METRIC == "ap" and KAGGLE_STATS == "first"   # protocol v6 (pre-registered)
        assert MODEL_PATH.suffix == ".pkl"

    def test_v7_decisions(self):
        """Pre-registered outcomes (handbook 9c): text features not adopted, prior shift applied."""
        from src.config import (USE_TEXT_FEATURES, APPLY_PRIOR_SHIFT, PRE_PUBLISH_FEATURES,
                                TEXT_FEATURES, BASE_FEATURES)
        assert USE_TEXT_FEATURES is False and APPLY_PRIOR_SHIFT is True
        assert PRE_PUBLISH_FEATURES == BASE_FEATURES
        assert len(TEXT_FEATURES) == 13 and not set(TEXT_FEATURES) & set(BASE_FEATURES)

    def test_raw_channel_views_not_a_model_feature(self):
        """Raw channel_avg_views drifts with trending-stay length; the model uses channel_rel_views."""
        from src.config import PRE_PUBLISH_FEATURES
        assert "channel_rel_views" in PRE_PUBLISH_FEATURES
        assert "channel_avg_views" not in PRE_PUBLISH_FEATURES


# ─────────────────────────────────────────────────────────────────────────────
# 9. Real Kaggle data (skipped when data/USvideos.csv is absent)
# ─────────────────────────────────────────────────────────────────────────────

_KAGGLE = Path(__file__).resolve().parent.parent / "data" / "USvideos.csv"
real_data = pytest.mark.skipif(not _KAGGLE.exists(), reason="real Kaggle file not present")


@pytest.fixture(scope="module")
def real_run():
    from src.train import run_pipeline
    return run_pipeline(verbose=False)


@real_data
class TestRealData:
    """Guards the real-data results and the committed artifacts against silent regressions."""

    def test_loader_dedupes_to_one_row_per_video(self):
        from data_loader import load_kaggle_dataset
        df = load_kaggle_dataset(_KAGGLE, _KAGGLE.with_name("US_category_id.json"))
        assert len(df) == 6351 and df["video_id"].is_unique
        assert df["category"].nunique() == 16 and not (df["category"] == "Unknown").any()
        assert (df["stats_date"] == df["trending_date"]).all()         # first-day stats
        assert (df["views_final"] >= df["views"]).mean() > 0.99      # views only grow (rare recounts)
        assert df["days_on_list"].min() >= 1

    def test_labels_have_no_drift(self, real_run):
        for frame in (real_run["df_train"], real_run["df_test"]):
            assert 0.24 <= frame["viral"].mean() <= 0.26
            rates = frame.groupby("trending_cohort")["viral"].mean()
            assert rates.between(0.22, 0.28).all(), rates.to_dict()

    def test_model_beats_category_baseline_with_confidence(self, real_run):
        s = real_run["summary"]
        dep = s["deployed_model"]
        # v6 run: CV AP 0.609, test AP 0.513, test AUC 0.718 (floors leave a margin)
        assert s["models"][dep]["cv_ap"] >= 0.57 and s["models"][dep]["test_ap"] >= 0.46
        assert s["models"][dep]["test_auc"] >= 0.69
        gain = s["bootstrap"]["results"][dep]["diff_vs_Category baseline"]
        assert gain["ap"]["ci"][0] > 0 and gain["auc"]["ci"][0] > 0, gain   # 95% CIs exclude 0

    def test_walk_forward_beats_baseline_every_month(self, real_run):
        wf = real_run["summary"]["walk_forward"]
        assert len(wf["months"]) >= 3 and wf["pooled"]["auc"] >= 0.70
        for m in wf["months"]:
            assert m["auc"] > m["baseline_auc"], m

    def test_probabilities_beat_constant_guess(self, real_run):
        c = real_run["summary"]["calibration"]
        assert c["brier"] < c["brier_constant_base_rate"]
        assert abs(c["mean_predicted"] - c["actual_rate"]) < 0.08

    def test_prior_shift_improves_brier(self, real_run):
        s = real_run["summary"]
        assert s["calibration_shifted"]["brier"] < s["calibration"]["brier"]          # v7: 0.1685 -> 0.1626
        assert abs(s["calibration_shifted"]["mean_predicted"] - s["calibration_shifted"]["actual_rate"]) < 0.01
        wf = s["walk_forward"]["pooled"]
        assert wf["brier_shifted"] < wf["brier"]

    def test_api_matches_the_pipeline_on_every_real_test_video(self, real_run, tmp_path):
        from src.predict import ViralPredictor
        from src.train import save_artifacts
        paths = dict(model_path=tmp_path / "m.pkl", le_path=tmp_path / "le.pkl",
                     shap_path=tmp_path / "s.csv", summary_path=tmp_path / "s.json")
        save_artifacts(real_run, verbose=False, **paths)
        paths.pop("shap_path")
        _assert_parity(real_run, ViralPredictor(**paths))

    def test_undated_history_keeps_the_probability_level(self, real_run):
        """The approximate path (typical views, no dates) must not drift far from the pipeline."""
        from src.models import apply_logit_shift
        s, test = real_run["summary"], real_run["df_test"]
        df, X = real_run["df"], real_run["X_test"].copy()
        obs = pd.to_datetime(df["trending_date"], format="%y.%d.%m").dt.tz_localize("UTC") + pd.Timedelta(days=1)
        groups = df.groupby("channel_title").groups
        rel = []
        for r in test.itertuples():
            idx = groups[r.channel_title]
            known = df.loc[idx, "views"][obs.loc[idx] < r.publish_time]
            rel.append(np.log1p(known.median()) - s["channel_fallback"]["history_log_views_level"]
                       if len(known) else 0.0)
        X["channel_rel_views"] = rel
        model = real_run["results"][real_run["selected"]]["model"]
        p = apply_logit_shift(model.predict_proba(X)[:, 1], s["prior_shift"]["api_logit_shift"])
        assert abs(p.mean() - test["viral"].mean()) < 0.05          # was 0.120 vs 0.251 before the fix

    def test_committed_artifacts_match_a_fresh_run(self, real_run):
        """Fails if models/ or data/pipeline_summary.json are stale: re-run src/train.py."""
        import pickle
        from src.config import SUMMARY_PATH, MODEL_PATH
        saved = json.loads(Path(SUMMARY_PATH).read_text(encoding="utf-8"))
        fresh = real_run["summary"]
        if saved.get("environment") != fresh["environment"]:
            pytest.skip(f"artifacts were built with {saved.get('environment')}; this environment is "
                        f"{fresh['environment']} - exact numbers can differ across library versions")
        assert saved["models"] == fresh["models"]
        assert saved["decision_threshold"] == fresh["decision_threshold"]
        assert saved["channel_fallback"] == json.loads(json.dumps(fresh["channel_fallback"]))
        assert saved["platform_history"] == json.loads(json.dumps(fresh["platform_history"]))
        assert saved["deployed_model"] == fresh["deployed_model"]
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        np.testing.assert_allclose(model.predict_proba(real_run["X_test"])[:, 1],
                                   real_run["results"][fresh["deployed_model"]]["proba"], atol=1e-6)
