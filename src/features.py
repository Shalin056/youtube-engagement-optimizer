"""
features.py — Feature Engineering Module
==========================================
All feature engineering logic in one place.
Used by notebooks, training scripts, and the API.

Usage:
    from src.features import engineer_features, build_nlp_features
    df = engineer_features(raw_df)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── Core engagement feature engineering ──────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all derived features from raw YouTube trending data.
    Designed to work with both the calibrated dataset and real Kaggle CSV.
    """
    df = df.copy()

    # ── Safety: ensure required columns exist ──────────────────────────
    required = ["views", "likes", "dislikes", "comment_count",
                "tag_count", "publish_time", "channel_title", "category"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # ── Engagement ratios ─────────────────────────────────────────────
    df["like_ratio"]        = df["likes"]         / (df["views"] + 1)
    df["dislike_ratio"]     = df["dislikes"]       / (df["views"] + 1)
    df["comment_ratio"]     = df["comment_count"]  / (df["views"] + 1)
    df["like_dislike_ratio"]= df["likes"]          / (df["dislikes"] + 1)

    # Industry-standard engagement rate: (likes + comments) / views
    df["engagement_rate"]   = (df["likes"] + df["comment_count"]) / (df["views"] + 1)

    # Virality index: weighted composite (EDA only — not used as model input)
    df["virality_index"] = (
        0.5 * df["like_ratio"] +
        0.3 * df["comment_ratio"] +
        0.2 * (df["like_dislike_ratio"] / (df["like_dislike_ratio"] + 1))
    )

    # ── Log transforms ────────────────────────────────────────────────
    df["log_views"]    = np.log1p(df["views"])
    df["log_likes"]    = np.log1p(df["likes"])
    df["log_comments"] = np.log1p(df["comment_count"])

    # ── Temporal features ─────────────────────────────────────────────
    df["publish_time"] = pd.to_datetime(df["publish_time"], utc=True, errors="coerce")
    df["publish_hour"]    = df["publish_time"].dt.hour
    df["publish_weekday"] = df["publish_time"].dt.dayofweek
    df["publish_month"]   = df["publish_time"].dt.month
    df["is_weekend"]      = (df["publish_weekday"] >= 5).astype(int)
    df["is_peak_hour"]    = df["publish_hour"].between(14, 17).astype(int)

    # ── Content flags ─────────────────────────────────────────────────
    df["has_no_comments"] = df.get("comments_disabled", pd.Series(False, index=df.index)).astype(int)
    df["has_no_ratings"]  = df.get("ratings_disabled",  pd.Series(False, index=df.index)).astype(int)

    # NOTE: channel-level authority features (channel_avg_views, channel_avg_engagement,
    # channel_trending_count, is_power_creator) are intentionally NOT computed here.
    # They must be derived only from training-set rows (see compute_channel_stats /
    # apply_channel_stats below) — computing them on the full dataset before a
    # train/test split would leak each row's own views into its own features.

    # ── Category encoding ─────────────────────────────────────────────
    le = LabelEncoder()
    df["category_encoded"] = le.fit_transform(df["category"].fillna("Unknown"))

    # ── Tag binning ───────────────────────────────────────────────────
    df["tag_count_binned"] = pd.cut(
        df["tag_count"],
        bins=[0, 5, 15, 30, 75],
        labels=["few", "medium", "many", "saturated"],
        include_lowest=True,
    )

    return df, le


def compute_channel_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-channel authority stats (avg views, avg engagement, trending
    count) from the given rows ONLY.

    Call this on the TRAINING split alone, never on the full dataset — a
    channel's stats must not be built from the same row(s) whose target
    they'll be used to predict, or the row's own `views` leaks straight
    into its own feature (channel_avg_views == views for a channel that
    appears only once, which is leakage of the target itself).
    """
    return df.groupby("channel_title").agg(
        channel_trending_count=("channel_title", "count"),
        channel_avg_views=("views", "mean"),
        channel_avg_engagement=("engagement_rate", "mean"),
    ).reset_index()


def apply_channel_stats(df: pd.DataFrame, channel_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Merge previously-computed channel stats onto df (e.g. apply train-set
    stats to both the train and test splits). Channels not present in
    `channel_stats` (unseen at fit time) fall back to the global average
    across known channels, with a trending_count of 1 (never-seen creator).
    """
    from src.config import POWER_CREATOR_MIN_VIDEOS

    df = df.copy()
    df = df.merge(channel_stats, on="channel_title", how="left")

    fallback_views      = channel_stats["channel_avg_views"].mean()
    fallback_engagement = channel_stats["channel_avg_engagement"].mean()

    df["channel_trending_count"] = df["channel_trending_count"].fillna(1)
    df["channel_avg_views"]      = df["channel_avg_views"].fillna(fallback_views)
    df["channel_avg_engagement"] = df["channel_avg_engagement"].fillna(fallback_engagement)

    df["is_power_creator"] = (
        df["channel_trending_count"] >= POWER_CREATOR_MIN_VIDEOS
    ).astype(int)

    return df


def build_nlp_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build tag-derived proxy features standing in for real NLP signal.

    IMPORTANT: this dataset has no raw tag strings, titles, or descriptions
    (only `tag_count`), so these are NOT text-mined features — they are
    synthetic proxies deterministically derived from `tag_count` plus fixed
    random noise, meant to illustrate where real NLP features (tag text
    diversity, brand-name detection, title sentiment, etc.) would plug into
    the pipeline if raw text were available. Treat their SHAP/importance
    values accordingly — they encode little real signal beyond tag_count.
    """
    df = df.copy()

    # Tag diversity: unique chars in tag space / total chars (proxy for specificity)
    # We simulate this from tag_count since we don't have raw tag strings
    df["tag_count_log"] = np.log1p(df["tag_count"])

    # Tag avg length proxy (correlated with tag_count in our dataset)
    # In real data: df["tag_avg_length"] = df["tags"].apply(lambda t: np.mean([len(x) for x in t.split("|")]) if t != "[none]" else 0)
    rng = np.random.default_rng(42)
    df["tag_avg_length"] = np.clip(
        7 + 0.3 * df["tag_count"] + rng.normal(0, 2, len(df)), 3, 30
    )

    # Has brand-style tags (short 1–3 word tags dominate branded content)
    # In real data: detect tags like "Nike", "FIFA", "Marvel"
    df["tag_diversity_score"] = np.clip(
        df["tag_count"] / (df["tag_avg_length"] + 1), 0, 5
    )

    # Power brand flag (proxy: few but long tags = corporate, many short = creator)
    df["has_brand_tags"] = (
        (df["tag_count"] < 10) & (df["tag_avg_length"] > 10)
    ).astype(int)

    return df


def build_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute time-series trend features for temporal analysis.
    Requires trending_date column to compute days_to_trend.
    """
    df = df.copy()

    df["publish_time"]  = pd.to_datetime(df["publish_time"],  utc=True, errors="coerce")

    if "trending_date" in df.columns:
        # Parse trending_date format "yy.dd.mm" (Kaggle format)
        try:
            df["trending_dt"] = pd.to_datetime(df["trending_date"], format="%y.%d.%m", errors="coerce")
        except Exception:
            df["trending_dt"] = pd.to_datetime(df["trending_date"], errors="coerce")

        df["days_to_trend"] = (
            df["trending_dt"] - df["publish_time"].dt.tz_localize(None)
        ).dt.days.clip(lower=0)
    else:
        df["days_to_trend"] = np.nan

    # Recency signal: days since publish relative to dataset end
    dataset_end = df["publish_time"].max()
    df["days_since_publish"] = (dataset_end - df["publish_time"]).dt.days

    # Quarter (seasonal signal)
    df["publish_quarter"] = df["publish_time"].dt.quarter

    return df


def add_target(df: pd.DataFrame, quantile: float = 0.75) -> pd.DataFrame:
    """Add binary target: top-quartile views = viral (1), else 0."""
    threshold = df["views"].quantile(quantile)
    df = df.copy()
    df["viral"] = (df["views"] >= threshold).astype(int)
    df["viral_threshold"] = threshold
    return df


def get_feature_matrix(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """Return cleaned feature matrix ready for sklearn."""
    X = df[features].copy()
    # Fill any remaining NaN with column median
    for col in X.select_dtypes(include=[np.number]).columns:
        X[col] = X[col].fillna(X[col].median())
    return X
