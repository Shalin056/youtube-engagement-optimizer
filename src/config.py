"""
config.py — Central project configuration
==========================================
Single source of truth for all paths, model hyperparameters,
feature lists, and thresholds used across the pipeline.
"""

from pathlib import Path

# ── Project root ──────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent

# ── Paths ─────────────────────────────────────────────────────────────────
DATA_DIR   = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR  = ROOT / "models"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

RAW_CSV      = DATA_DIR / "youtube_trending.csv"
KAGGLE_CSV   = DATA_DIR / "USvideos.csv"            # Real Kaggle file (drop-in)
KAGGLE_JSON  = DATA_DIR / "US_category_id.json"     # Real Kaggle category map
SUMMARY_PATH = DATA_DIR / "pipeline_summary.json"
SHAP_PATH    = DATA_DIR / "shap_importance.csv"
SQLITE_PATH  = DATA_DIR / "youtube_trending.db"     # built by sql/build_database.py

MODEL_PATH = MODEL_DIR / "xgboost_viral.json"
LE_PATH    = MODEL_DIR / "label_encoder.pkl"

# ── Dataset / evaluation parameters ───────────────────────────────────────
RANDOM_SEED    = 42
N_ROWS         = 40_500
TEST_SIZE      = 0.20   # the most recent 20% of videos (time-based split)
VIRAL_QUANTILE = 0.75   # top 25% by views (cutoff learned on the training period)
CV_SPLITS      = 5      # TimeSeriesSplit folds inside the training period

# ── Feature groups ────────────────────────────────────────────────────────
# Pre-publish features: known BEFORE a video goes live. The four channel
# features are computed only from the channel's videos published strictly
# earlier (see src/features.py::add_channel_history_features).
PRE_PUBLISH_FEATURES = [
    "tag_count",
    "publish_hour",
    "publish_weekday",
    # publish_month is deliberately excluded: the data covers < 1 year, so with a
    # time-based split the test months (e.g. June) never appear in training.
    "is_weekend",
    "is_peak_hour",
    "has_no_comments",
    "has_no_ratings",
    "channel_trending_count",
    "channel_avg_views",
    "channel_avg_engagement",
    "is_power_creator",
    "category_encoded",
]

# Post-publish features: only known after the video is live (EDA only)
POST_PUBLISH_FEATURES = [
    "log_views", "log_likes", "log_comments",
    "like_ratio", "dislike_ratio", "comment_ratio",
    "engagement_rate", "virality_index",
    "like_dislike_ratio",
]

# Tag-derived proxy features (notebook 02 only; NOT model inputs)
NLP_FEATURES = [
    "tag_count",
    "tag_count_log",
    "tag_avg_length",
    "tag_diversity_score",
    "has_brand_tags",
]

# ── Model hyperparameters ─────────────────────────────────────────────────
# XGBoost settings chosen by a small grid (max_depth 2-4, min_child_weight
# 1/20/50, 200/400 trees) scored ONLY with TimeSeriesSplit CV on the training
# period of the real Kaggle data; shallow trees did best (CV AUC 0.753).
XGBOOST_PARAMS = {
    "n_estimators":     200,
    "learning_rate":    0.03,
    "max_depth":        2,
    "min_child_weight": 1,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "eval_metric":      "auc",
    "random_state":     RANDOM_SEED,
    "verbosity":        0,
}

RF_PARAMS = {
    "n_estimators": 200,
    "max_depth":    8,
    "random_state": RANDOM_SEED,
    "n_jobs":       -1,
}

LR_PARAMS = {
    "C":            0.1,
    "max_iter":     500,
    "random_state": RANDOM_SEED,
}

# The model saved to MODEL_PATH and served by the API. XGBoost is kept even when
# another model edges it on CV (differences are within one CV std): it handles
# non-linear interactions on real data, needs no scaling, and has exact SHAP values.
DEPLOYED_MODEL = "XGBoost"

# ── Thresholds ────────────────────────────────────────────────────────────
DEFAULT_DECISION_THRESHOLD = 0.50   # fallback if no tuned threshold has been saved
PEAK_HOURS_UTC             = (14, 17)
POWER_CREATOR_MIN_VIDEOS   = 5      # earlier trending videos needed to count as a power creator

# ── Visualization ─────────────────────────────────────────────────────────
YT_RED  = "#FF0000"
PALETTE = [
    "#FF0000", "#FF4444", "#FF6B6B", "#FF8888", "#FF9999", "#FFAAAA",
    "#FFBBBB", "#FFCCCC", "#888888", "#999999", "#aaaaaa", "#bbbbbb",
]
DARK_BG = {
    "figure.facecolor": "#0f0f0f",
    "axes.facecolor":   "#1a1a1a",
    "axes.edgecolor":   "#333333",
    "axes.labelcolor":  "#cccccc",
    "xtick.color":      "#999999",
    "ytick.color":      "#999999",
    "text.color":       "#cccccc",
    "grid.color":       "#2a2a2a",
    "grid.linestyle":   "--",
    "font.family":      "monospace",
    "axes.titlecolor":  "#ffffff",
}

# ── Categories ────────────────────────────────────────────────────────────
CATEGORIES = [
    "Entertainment", "Music", "How-to & Style", "Comedy", "Sports",
    "News & Politics", "Film & Animation", "Gaming",
    "Science & Technology", "People & Blogs", "Travel & Events", "Education",
]
