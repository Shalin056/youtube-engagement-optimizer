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
DATA_DIR    = ROOT / "data"
OUTPUT_DIR  = ROOT / "outputs"
MODEL_DIR   = ROOT / "models"
NOTEBOOK_DIR= ROOT / "notebooks"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

RAW_CSV     = DATA_DIR / "youtube_trending.csv"
KAGGLE_CSV  = DATA_DIR / "USvideos.csv"          # Real Kaggle file (drop-in)
KAGGLE_JSON = DATA_DIR / "US_category_id.json"   # Real Kaggle category map

MODEL_PATH  = MODEL_DIR / "xgboost_viral.json"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
LE_PATH     = MODEL_DIR / "label_encoder.pkl"

# ── Dataset parameters ────────────────────────────────────────────────────
RANDOM_SEED  = 42
N_ROWS       = 40_500
TEST_SIZE    = 0.20
VIRAL_QUANTILE = 0.75        # Top 25% by views = "viral"

# ── Feature groups ────────────────────────────────────────────────────────
# Pre-publish features: available BEFORE a video goes live (zero leakage)
PRE_PUBLISH_FEATURES = [
    "tag_count",
    "publish_hour",
    "publish_weekday",
    "publish_month",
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

# Post-publish features: available after the video is live (for EDA only)
POST_PUBLISH_FEATURES = [
    "log_views", "log_likes", "log_comments",
    "like_ratio", "dislike_ratio", "comment_ratio",
    "engagement_rate", "virality_index",
    "like_dislike_ratio",
]

# NLP features (generated in notebook 02)
NLP_FEATURES = [
    "tag_diversity_score",
    "tag_avg_length",
    "has_brand_tags",
    "tag_count_log",
]

ALL_FEATURES = PRE_PUBLISH_FEATURES + NLP_FEATURES

# ── Model hyperparameters ─────────────────────────────────────────────────
XGBOOST_PARAMS = {
    "n_estimators":     300,
    "learning_rate":    0.03,
    "max_depth":        5,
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
    "C":        0.1,
    "max_iter": 500,
    "random_state": RANDOM_SEED,
}

# ── Thresholds ────────────────────────────────────────────────────────────
VIRAL_SCORE_THRESHOLD  = 0.50   # Probability cutoff for "viral" prediction
HIGH_ENGAGEMENT_THRESHOLD = 0.05  # Engagement rate above 5% = high engagement
POWER_CREATOR_MIN_VIDEOS  = 5     # Minimum trending appearances = power creator

# ── Visualization ─────────────────────────────────────────────────────────
PLOT_DPI    = 150
PLOT_STYLE  = "dark"
YT_RED      = "#FF0000"
PALETTE     = [
    "#FF0000", "#FF4444", "#FF6B6B", "#FF8888", "#FF9999", "#FFAAAA",
    "#FFBBBB", "#FFCCCC", "#888888", "#999999", "#aaaaaa", "#bbbbbb",
]
DARK_BG     = {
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
