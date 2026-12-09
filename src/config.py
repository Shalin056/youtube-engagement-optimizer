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

MODEL_PATH = MODEL_DIR / "viral_model.pkl"         # the selected model (any of the candidates)
LE_PATH    = MODEL_DIR / "label_encoder.pkl"

# ── Dataset / evaluation parameters ───────────────────────────────────────
RANDOM_SEED    = 42
N_ROWS         = 40_500
TEST_SIZE      = 0.20   # the most recent 20% of videos (time-based split)
VIRAL_QUANTILE = 0.75   # top 25% by views within each trending-month cohort, per split
CV_SPLITS      = 5      # TimeSeriesSplit folds inside the training period
CV_SKIP_FOLDS  = 1      # fold 1 = warm-up (83% "new" channels only because collection just
                        # started); excluded from model selection and threshold tuning
N_BOOTSTRAP    = 2000   # resamples for test-set confidence intervals

# Video stats are taken from each video's FIRST trending day (protocol v6): the
# final-day views mix popularity with how long a video stayed on the list and are
# cut off when collection ended. See data_loader.load_kaggle_dataset(stats=...).
KAGGLE_STATS = "first"

# channel_rel_views compares each earlier video of a channel with the platform's
# typical (mean log) views in this many days before it was observed. 14 was
# chosen over 28 and 56 by TimeSeriesSplit CV on the training period only.
CHANNEL_REL_WINDOW_DAYS = 14

# channel_trending_60d counts the channel's videos that became known in this many
# days before publishing. A fixed window: the all-history count grows with the
# data window itself, so its meaning drifts over the collection period.
CHANNEL_COUNT_WINDOW_DAYS = 60

# ── Feature groups ────────────────────────────────────────────────────────
# Pre-publish features: known BEFORE a video goes live. The channel features
# use only the channel's earlier videos whose stats were already observed
# (see src/features.py::add_channel_history_features).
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
    "channel_trending_60d",    # fixed window; the all-history count drifts with the data window
    "channel_rel_views",       # relative to contemporaries; raw channel_avg_views drifts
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
# period of the real Kaggle data, by the selection metric below (mean AP on
# folds 2-5). Re-run the grid whenever the target or features change.
XGBOOST_PARAMS = {
    "n_estimators":     200,
    "learning_rate":    0.03,
    "max_depth":        4,    # v6 grid winner: CV AP 0.6005 (top settings within 0.002)
    "min_child_weight": 20,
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

# Model selection (protocol v6, fixed before running): the candidate with the
# highest mean AVERAGE PRECISION over TimeSeriesSplit folds 2-5 of the training
# period is saved to MODEL_PATH and served by the API. AP matches the use case
# (acting on the top of the ranking); AUC is reported but never used to choose.
# The test set is never used to choose anything.
SELECTION_METRIC = "ap"
ENSEMBLE_NAME    = "Mean ensemble"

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
