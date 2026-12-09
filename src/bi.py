"""
bi.py — Shared descriptive (BI) table
======================================
One definition of the analysis table used by BOTH the SQL database
(sql/build_database.py) and the Tableau extract (tableau/build_hyper_extract.py),
so the two can never disagree.

This table is DESCRIPTIVE, covering the whole period:
  * channel columns are whole-period totals (add_channel_period_stats),
  * `views`, `likes`, ... are the video's FIRST trending day stats (on the
    real Kaggle data, protocol v6), and `viral` = top 25% of those views
    within the video's trending month (cohort), computed over the whole dataset.
It is for dashboards and SQL reporting, never for model training (the model
uses causal channel history and cohort cutoffs computed separately inside
the train and test periods; see src/train.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import VIRAL_QUANTILE
from src.features import (
    engineer_features, build_nlp_features, build_trend_features,
    add_channel_period_stats, add_cohort_target,
)

# Columns written to the SQLite table `youtube_trending`.
SQL_COLUMNS = [
    "video_id", "channel_title", "category", "publish_time", "trending_date",
    "views", "likes", "dislikes", "comment_count", "tag_count",
    "like_ratio", "dislike_ratio", "comment_ratio", "engagement_rate", "virality_index",
    "publish_hour", "publish_weekday", "publish_month", "is_weekend", "is_peak_hour",
    "has_no_comments", "has_no_ratings", "days_to_trend",
    "channel_total_trending", "channel_period_avg_views", "channel_period_avg_engagement",
    "is_power_channel", "viral",
]


def build_bi_table(raw: pd.DataFrame = None) -> pd.DataFrame:
    """Raw data -> descriptive analysis table (all engineered columns kept)."""
    if raw is None:
        from src.train import load_data
        raw, _ = load_data(verbose=False)
    df, _ = engineer_features(raw)
    df = build_nlp_features(df)
    df = build_trend_features(df)
    df = add_channel_period_stats(df)
    df, _ = add_cohort_target(df, quantile=VIRAL_QUANTILE)
    return df
