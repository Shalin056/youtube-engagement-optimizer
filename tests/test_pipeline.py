"""
tests/test_pipeline.py — Unit & Integration Tests
===================================================
Tests for data loading, feature engineering, model training,
prediction, and API endpoints.

Run:
    pytest tests/ -v
    pytest tests/ -v --tb=short   # compact tracebacks
    pytest tests/ -v -k "features"  # run only feature tests
"""

import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def raw_df():
    """Load a small calibrated dataset once for all tests."""
    from data_loader import generate_dataset
    return generate_dataset(n_rows=500, seed=0)


@pytest.fixture(scope="session")
def engineered_df(raw_df):
    """
    Fixture: engineered feature set, including channel stats.

    For these structural/range checks (not a leakage test), channel stats are
    computed and applied over the whole small fixture dataset — equivalent to
    treating it as a single "training set". The dedicated leakage test below
    exercises compute_channel_stats/apply_channel_stats across a real split.
    """
    from src.features import engineer_features, add_target, compute_channel_stats, apply_channel_stats
    df, le = engineer_features(raw_df)
    stats = compute_channel_stats(df)
    df = apply_channel_stats(df, stats)
    df = add_target(df)
    return df, le


@pytest.fixture(scope="session")
def trained_model():
    """Train and return a model (uses small data for speed), following the
    same leak-free split -> channel-stats order as src/train.py."""
    from data_loader import generate_dataset
    from src.features import (
        engineer_features, add_target, get_feature_matrix,
        compute_channel_stats, apply_channel_stats,
    )
    from src.config import PRE_PUBLISH_FEATURES, XGBOOST_PARAMS
    import xgboost as xgb
    from sklearn.model_selection import train_test_split

    df = generate_dataset(n_rows=2000, seed=42)
    df, le = engineer_features(df)
    df = add_target(df)

    df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["viral"])
    stats = compute_channel_stats(df_train)
    df_train = apply_channel_stats(df_train, stats)
    df_test  = apply_channel_stats(df_test,  stats)

    X_train, y_train = get_feature_matrix(df_train, PRE_PUBLISH_FEATURES), df_train["viral"]
    X_test,  y_test  = get_feature_matrix(df_test,  PRE_PUBLISH_FEATURES), df_test["viral"]

    model = xgb.XGBClassifier(**XGBOOST_PARAMS)
    model.fit(X_train, y_train)
    return model, le, X_test, y_test


# ─────────────────────────────────────────────────────────────────────────────
# 1. Data Loading Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDataLoading:

    def test_dataset_shape(self, raw_df):
        """Dataset should have expected number of rows and required columns."""
        assert len(raw_df) == 500
        required = ["video_id", "channel_title", "category", "publish_time",
                    "views", "likes", "dislikes", "comment_count", "tag_count"]
        for col in required:
            assert col in raw_df.columns, f"Missing column: {col}"

    def test_no_negative_values(self, raw_df):
        """Engagement counts must be non-negative."""
        for col in ["views", "likes", "dislikes", "comment_count"]:
            assert (raw_df[col] >= 0).all(), f"Negative values in {col}"

    def test_views_range(self, raw_df):
        """Views should be in a realistic range (1K – 250M)."""
        assert raw_df["views"].min() >= 1_000
        assert raw_df["views"].max() <= 250_000_000

    def test_category_coverage(self, raw_df):
        """All 12 expected categories should be present."""
        from src.config import CATEGORIES
        present = set(raw_df["category"].unique())
        for cat in CATEGORIES:
            assert cat in present, f"Category missing: {cat}"

    def test_timestamps_valid(self, raw_df):
        """publish_time should be parseable and within expected range."""
        times = pd.to_datetime(raw_df["publish_time"], utc=True, errors="coerce")
        assert times.isna().sum() == 0, "Some timestamps failed to parse"
        assert times.min().year >= 2017
        assert times.max().year <= 2019

    def test_likes_le_views(self, raw_df):
        """Likes should not exceed views (sanity check)."""
        assert (raw_df["likes"] <= raw_df["views"]).all()

    def test_reproducibility(self):
        """Same seed must produce identical data."""
        from data_loader import generate_dataset
        df1 = generate_dataset(n_rows=100, seed=99)
        df2 = generate_dataset(n_rows=100, seed=99)
        pd.testing.assert_frame_equal(df1[["views", "likes"]], df2[["views", "likes"]])


# ─────────────────────────────────────────────────────────────────────────────
# 2. Feature Engineering Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureEngineering:

    def test_engagement_rate_bounds(self, engineered_df):
        """Engagement rate must be between 0 and 1."""
        df, _ = engineered_df
        assert (df["engagement_rate"] >= 0).all()
        assert (df["engagement_rate"] <= 1).all()

    def test_log_transforms_positive(self, engineered_df):
        """Log-transformed features must be non-negative."""
        df, _ = engineered_df
        for col in ["log_views", "log_likes", "log_comments"]:
            assert (df[col] >= 0).all(), f"{col} has negative values"

    def test_temporal_features_range(self, engineered_df):
        """Temporal features must be within valid ranges."""
        df, _ = engineered_df
        assert df["publish_hour"].between(0, 23).all()
        assert df["publish_weekday"].between(0, 6).all()
        assert df["publish_month"].between(1, 12).all()

    def test_binary_features(self, engineered_df):
        """Binary features must only contain 0 or 1."""
        df, _ = engineered_df
        for col in ["is_weekend", "is_peak_hour", "has_no_comments",
                    "has_no_ratings", "is_power_creator"]:
            unique_vals = set(df[col].unique())
            assert unique_vals.issubset({0, 1}), f"{col} has non-binary values: {unique_vals}"

    def test_channel_features_non_negative(self, engineered_df):
        """Channel aggregate features must be non-negative."""
        df, _ = engineered_df
        assert (df["channel_trending_count"] >= 1).all()
        assert (df["channel_avg_views"] >= 0).all()
        assert (df["channel_avg_engagement"] >= 0).all()

    def test_no_nulls_in_features(self, engineered_df):
        """No NaN values in model input features after engineering."""
        from src.config import PRE_PUBLISH_FEATURES
        df, _ = engineered_df
        null_counts = df[PRE_PUBLISH_FEATURES].isnull().sum()
        assert null_counts.sum() == 0, f"NaN values found:\n{null_counts[null_counts > 0]}"

    def test_target_class_balance(self, engineered_df):
        """Viral rate should be close to 25% (top quartile definition)."""
        df, _ = engineered_df
        rate = df["viral"].mean()
        assert 0.20 <= rate <= 0.30, f"Viral rate {rate:.3f} outside expected 20–30%"

    def test_virality_index_range(self, engineered_df):
        """Virality index must be between 0 and 1."""
        df, _ = engineered_df
        assert (df["virality_index"] >= 0).all()
        assert (df["virality_index"] <= 1).all()


# ─────────────────────────────────────────────────────────────────────────────
# 3. Model Training Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestModelTraining:

    def test_model_trains_without_error(self, trained_model):
        """Model should train and return predictions without error."""
        model, le, X_test, y_test = trained_model
        preds = model.predict(X_test)
        assert len(preds) == len(y_test)

    def test_probabilities_in_range(self, trained_model):
        """Predicted probabilities must be between 0 and 1."""
        model, le, X_test, y_test = trained_model
        proba = model.predict_proba(X_test)[:, 1]
        assert (proba >= 0).all()
        assert (proba <= 1).all()

    def test_auc_above_baseline(self, trained_model):
        """AUC should be meaningfully above random (0.5).

        Threshold is intentionally modest (0.55, not 0.65+): once channel
        stats are computed leak-free from the training split only, the
        genuine signal in this dataset is real but far weaker than the
        pre-fix, leaky AUC (~0.77) implied. See README methodology note.
        """
        from sklearn.metrics import roc_auc_score
        model, le, X_test, y_test = trained_model
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        assert auc > 0.55, f"AUC {auc:.4f} is too close to random baseline"

    def test_feature_count_matches(self, trained_model):
        """Model must have been trained on exactly PRE_PUBLISH_FEATURES."""
        from src.config import PRE_PUBLISH_FEATURES
        model, le, X_test, y_test = trained_model
        assert X_test.shape[1] == len(PRE_PUBLISH_FEATURES)

    def test_predictions_are_binary(self, trained_model):
        """Hard predictions must only be 0 or 1."""
        model, le, X_test, y_test = trained_model
        preds = model.predict(X_test)
        assert set(preds).issubset({0, 1}), "Predictions contain non-binary values"

    def test_no_data_leakage(self):
        """
        Training features must not include post-publish signals.
        Verifies that views, likes, comments are NOT in feature set.
        """
        from src.config import PRE_PUBLISH_FEATURES, POST_PUBLISH_FEATURES
        leaky = set(PRE_PUBLISH_FEATURES) & set(POST_PUBLISH_FEATURES)
        assert len(leaky) == 0, f"Data leakage: {leaky} in both feature sets"

    def test_channel_stats_no_self_leakage(self):
        """
        Regression test for the original leakage bug: a channel's
        channel_avg_views must come only from OTHER rows used to fit the
        stats, never from the row's own `views` value.

        Previously, channel-level aggregates were computed over the whole
        dataset before any split, so a channel appearing once had
        channel_avg_views == its own views (100% leakage of the label-
        determining variable). compute_channel_stats/apply_channel_stats
        must keep held-out rows from influencing their own feature.
        """
        from src.features import compute_channel_stats, apply_channel_stats

        df = pd.DataFrame({
            "channel_title":   ["A", "A", "B"],
            "views":           [1_000_000, 3_000_000, 500_000],
            "engagement_rate": [0.05, 0.04, 0.03],
        })
        train = df.iloc[[0, 2]]   # channel A's first video + channel B
        held_out = df.iloc[[1]]  # channel A's second video, NOT in train

        stats = compute_channel_stats(train)
        held_out_applied = apply_channel_stats(held_out, stats)

        assert held_out_applied["channel_avg_views"].iloc[0] == 1_000_000, (
            "channel_avg_views for the held-out row must come from the "
            "training row only (1,000,000), not include its own views (3,000,000)"
        )

    def test_unseen_channel_gets_global_fallback(self):
        """
        A channel absent from the training split (e.g. it only appears in
        the test split) must fall back to the training-set global average,
        not leak any information derived from its own row.
        """
        from data_loader import generate_dataset
        from src.features import engineer_features, compute_channel_stats, apply_channel_stats

        df = generate_dataset(n_rows=3000, seed=7)
        df, _ = engineer_features(df)

        test_only_channel = df["channel_title"].iloc[0]
        train_df = df[df["channel_title"] != test_only_channel]
        test_df  = df[df["channel_title"] == test_only_channel].copy()

        stats = compute_channel_stats(train_df)
        test_df = apply_channel_stats(test_df, stats)

        expected_fallback = stats["channel_avg_views"].mean()
        assert np.isclose(test_df["channel_avg_views"].iloc[0], expected_fallback)
        assert not np.isclose(test_df["channel_avg_views"].iloc[0], test_df["views"].iloc[0])


# ─────────────────────────────────────────────────────────────────────────────
# 4. Prediction Interface Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPredictInterface:
    """Tests for the ViralPredictor class — requires trained model saved to disk."""

    SAMPLE_INPUT = {
        "category":               "Music",
        "tag_count":              20,
        "publish_hour":           15,
        "publish_weekday":        2,
        "publish_month":          3,
        "is_weekend":             0,
        "is_peak_hour":           1,
        "has_no_comments":        0,
        "has_no_ratings":         0,
        "channel_trending_count": 8,
        "channel_avg_views":      2_500_000.0,
        "channel_avg_engagement": 0.055,
        "is_power_creator":       1,
    }

    def test_prediction_output_structure(self):
        """Prediction must return required keys."""
        try:
            from src.predict import ViralPredictor
            predictor = ViralPredictor()
        except FileNotFoundError:
            pytest.skip("Model not trained yet — run python src/train.py first")

        result = predictor.predict_single(self.SAMPLE_INPUT)
        required_keys = ["viral_probability", "viral_prediction", "confidence_tier"]
        for k in required_keys:
            assert k in result, f"Missing key: {k}"

    def test_probability_is_float_in_range(self):
        """Probability must be a float between 0 and 1."""
        try:
            from src.predict import ViralPredictor
            predictor = ViralPredictor()
        except FileNotFoundError:
            pytest.skip("Model not trained yet")

        result = predictor.predict_single(self.SAMPLE_INPUT)
        p = result["viral_probability"]
        assert isinstance(p, float)
        assert 0.0 <= p <= 1.0

    def test_confidence_tier_is_valid(self):
        """Confidence tier must be one of the expected strings."""
        try:
            from src.predict import ViralPredictor
            predictor = ViralPredictor()
        except FileNotFoundError:
            pytest.skip("Model not trained yet")

        result = predictor.predict_single(self.SAMPLE_INPUT)
        valid_tiers = {"Very High", "High", "Moderate", "Low", "Very Low"}
        assert result["confidence_tier"] in valid_tiers

    def test_batch_prediction_count(self):
        """Batch prediction should return same count as input."""
        try:
            from src.predict import ViralPredictor
            predictor = ViralPredictor()
        except FileNotFoundError:
            pytest.skip("Model not trained yet")

        batch = [self.SAMPLE_INPUT] * 5
        results = predictor.predict_batch(batch)
        assert len(results) == 5

    def test_music_scores_higher_than_travel(self):
        """
        Music should generally score higher than Travel & Events.
        Validates model captures real category signal.
        """
        try:
            from src.predict import ViralPredictor
            predictor = ViralPredictor()
        except FileNotFoundError:
            pytest.skip("Model not trained yet")

        music_score  = predictor.predict_single({**self.SAMPLE_INPUT, "category": "Music"})
        travel_score = predictor.predict_single({**self.SAMPLE_INPUT, "category": "Travel & Events"})
        assert music_score["viral_probability"] >= travel_score["viral_probability"], \
            "Music should score ≥ Travel & Events (category signal not captured)"


# ─────────────────────────────────────────────────────────────────────────────
# 5. SQL / Data Integrity Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDataIntegrity:

    def test_category_distribution_realistic(self, raw_df):
        """Top category (Entertainment) should have 15–25% of records."""
        dist = raw_df["category"].value_counts(normalize=True)
        entertainment_share = dist.get("Entertainment", 0)
        assert 0.15 <= entertainment_share <= 0.30, \
            f"Entertainment share {entertainment_share:.3f} outside expected 15–30%"

    def test_median_views_realistic(self, raw_df):
        """Median views should be in realistic range for trending videos."""
        median = raw_df["views"].median()
        assert 500_000 <= median <= 5_000_000, \
            f"Median views {median:,.0f} outside realistic range"

    def test_music_higher_views_than_education(self, raw_df):
        """Music should have higher median views than Education (real-world pattern)."""
        music_med = raw_df[raw_df["category"] == "Music"]["views"].median()
        edu_med   = raw_df[raw_df["category"] == "Education"]["views"].median()
        assert music_med > edu_med, \
            f"Music median ({music_med:,.0f}) ≤ Education median ({edu_med:,.0f})"

    def test_engagement_rate_realistic(self, engineered_df):
        """Mean engagement rate should match YouTube industry benchmark (~4–5%)."""
        df, _ = engineered_df
        mean_eng = df["engagement_rate"].mean()
        assert 0.02 <= mean_eng <= 0.10, \
            f"Mean engagement {mean_eng:.4f} outside realistic 2–10% range"


# ─────────────────────────────────────────────────────────────────────────────
# 6. Config Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestConfig:

    def test_feature_list_non_empty(self):
        from src.config import PRE_PUBLISH_FEATURES
        assert len(PRE_PUBLISH_FEATURES) > 0

    def test_no_duplicate_features(self):
        from src.config import PRE_PUBLISH_FEATURES
        assert len(PRE_PUBLISH_FEATURES) == len(set(PRE_PUBLISH_FEATURES)), \
            "Duplicate features in PRE_PUBLISH_FEATURES"

    def test_paths_are_path_objects(self):
        from src.config import DATA_DIR, OUTPUT_DIR, MODEL_DIR
        from pathlib import Path
        for p in [DATA_DIR, OUTPUT_DIR, MODEL_DIR]:
            assert isinstance(p, Path)

    def test_viral_quantile_valid(self):
        from src.config import VIRAL_QUANTILE
        assert 0.5 <= VIRAL_QUANTILE <= 0.95, \
            f"VIRAL_QUANTILE {VIRAL_QUANTILE} should be between 0.5 and 0.95"
