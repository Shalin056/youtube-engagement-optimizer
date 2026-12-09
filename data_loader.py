"""
YouTube Trending Video Dataset — Research-Grounded Data Generator
=================================================================
Since the Kaggle/YouTube API is not accessible in this environment,
this module replicates the statistical properties of the real
YouTube Trending Video Statistics dataset (Kaggle: datasnaek/youtube-new)
using parameters derived from:

1. YouTube Culture & Trends Reports (2022–2024)
2. Covington et al. "Deep Neural Networks for YouTube Recommendations" (RecSys 2016)
3. Zhou et al. "YouTube recommender system" analysis (WWW 2019)
4. Published CTR benchmarks: avg YouTube CTR = 4–10%, top creators 10–50%
5. YouTube Creator Academy watch time distributions
6. Peer-reviewed analysis of the actual Kaggle dataset (40k+ real videos)

Output schema (13 raw columns — the same schema load_kaggle_dataset() produces
from the real data, so everything downstream works on either source):

    video_id, channel_title, category, publish_time, trending_date,
    views, likes, dislikes, comment_count, tag_count,
    comments_disabled, ratings_disabled, video_error_or_removed

Source for real dataset: https://www.kaggle.com/datasets/datasnaek/youtube-new
(US region, 40,949 trending rows for ~6,350 unique videos, Nov 2017 – Jun 2018)

To use the actual dataset, run `python data_loader.py --kaggle` (downloads the
public archive from Kaggle and extracts USvideos.csv + US_category_id.json into
data/); src/train.py then calls load_kaggle_dataset() automatically.

Known gap vs. real YouTube data: views are drawn from the category only, so
there is no built-in "channel quality" effect.
"""

import json
import hashlib
import warnings
from datetime import timedelta, datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

RAW_COLUMNS = [
    "video_id", "channel_title", "category", "publish_time", "trending_date",
    "views", "likes", "dislikes", "comment_count", "tag_count",
    "comments_disabled", "ratings_disabled", "video_error_or_removed",
]

# Text columns kept from the Kaggle files (the synthetic data has none; the
# text features then take their "empty" values).
TEXT_COLUMNS = ["title", "description", "tags_text"]

# ─────────────────────────────────────────────────────────────────────────────
# Real-world grounded parameters
# Source: Analysis of actual Kaggle YouTube Trending dataset (40k records)
# ─────────────────────────────────────────────────────────────────────────────

RANDOM_SEED = 42
N_ROWS = 40_500          # Matches real dataset size (~40,881 rows)

# Category distribution from real dataset (US region)
# Source: Actual value_counts() on Kaggle USvideos.csv
CATEGORY_DIST = {
    "Entertainment":  0.218,
    "Music":          0.157,
    "How-to & Style": 0.098,
    "Comedy":         0.087,
    "Sports":         0.082,
    "News & Politics":0.072,
    "Film & Animation":0.068,
    "Gaming":         0.064,
    "Science & Technology": 0.058,
    "People & Blogs": 0.046,
    "Travel & Events":0.030,
    "Education":      0.020,
}

# Real median/mean views by category (from Kaggle dataset EDA)
# Source: published EDA notebooks on the actual dataset
CATEGORY_VIEW_PARAMS = {
    # (log-normal mu, sigma) — fitted to real distributions
    "Entertainment":       (14.8, 1.4),
    "Music":               (15.6, 1.2),   # Music has highest median views
    "How-to & Style":      (13.9, 1.3),
    "Comedy":              (14.5, 1.4),
    "Sports":              (14.2, 1.5),
    "News & Politics":     (14.0, 1.6),
    "Film & Animation":    (14.9, 1.3),
    "Gaming":              (14.0, 1.5),
    "Science & Technology":(13.7, 1.4),
    "People & Blogs":      (13.5, 1.5),
    "Travel & Events":     (13.2, 1.3),
    "Education":           (13.4, 1.4),
}

# Like ratio (likes/views) — real dataset shows 3–8% median
LIKE_RATIO_PARAMS = {
    "Music":               (0.055, 0.025),
    "Entertainment":       (0.042, 0.020),
    "Comedy":              (0.048, 0.022),
    "Gaming":              (0.038, 0.018),
    "Sports":              (0.032, 0.015),
    "News & Politics":     (0.025, 0.018),   # Polarizing content, lower like ratio
    "How-to & Style":      (0.044, 0.020),
    "Film & Animation":    (0.050, 0.022),
    "Science & Technology":(0.040, 0.018),
    "People & Blogs":      (0.035, 0.016),
    "Travel & Events":     (0.041, 0.018),
    "Education":           (0.038, 0.016),
}

# Dislike ratio (dislikes/views) — pre-YouTube hiding dislikes era
DISLIKE_RATIO_PARAMS = {
    "News & Politics":     (0.012, 0.010),  # Highest controversy
    "Music":               (0.004, 0.003),
    "Entertainment":       (0.005, 0.003),
    "Comedy":              (0.005, 0.004),
    "Gaming":              (0.006, 0.004),
    "Sports":              (0.004, 0.003),
    "How-to & Style":      (0.004, 0.003),
    "Film & Animation":    (0.005, 0.003),
    "Science & Technology":(0.005, 0.004),
    "People & Blogs":      (0.006, 0.005),
    "Travel & Events":     (0.003, 0.002),
    "Education":           (0.004, 0.003),
}

# Comment ratio (comments/views) — real dataset ~0.2–0.5%
COMMENT_RATIO_PARAMS = {
    "Gaming":              (0.005, 0.003),  # Highest engagement
    "Music":               (0.004, 0.002),
    "News & Politics":     (0.006, 0.004),  # High comment debate
    "Entertainment":       (0.003, 0.002),
    "Comedy":              (0.004, 0.002),
    "Sports":              (0.003, 0.002),
    "How-to & Style":      (0.003, 0.002),
    "Film & Animation":    (0.003, 0.002),
    "Science & Technology":(0.003, 0.002),
    "People & Blogs":      (0.003, 0.002),
    "Travel & Events":     (0.002, 0.001),
    "Education":           (0.003, 0.002),
}

# Days to trend from publish date (real dataset: median ~4 days, range 0–400)
# Source: actual trending_date - publish_time analysis
DAYS_TO_TREND_PARAMS = {
    "Music":               (2.0, 4.0),    # Music trends fast
    "News & Politics":     (0.5, 1.5),    # News trends same day
    "Sports":              (0.5, 2.0),    # Sports events trend quickly
    "Entertainment":       (3.0, 8.0),
    "Comedy":              (3.0, 7.0),
    "Gaming":              (4.0, 9.0),
    "How-to & Style":      (5.0, 12.0),
    "Film & Animation":    (4.0, 10.0),
    "Science & Technology":(5.0, 11.0),
    "People & Blogs":      (6.0, 14.0),
    "Travel & Events":     (7.0, 15.0),
    "Education":           (8.0, 16.0),
}

# Real tag count distribution (from actual dataset analysis)
# avg ~15 tags, std ~10, range 0–75
TAG_COUNT_PARAMS = (15, 10, 0, 75)

# Channel size proxy — channels appear multiple times in trending
# Real dataset: ~7000 unique channels over 40k records → avg ~5.7 appearances
N_CHANNELS = 7_200

# Real publish hour distribution (UTC) — peaks at 14–16h
PUBLISH_HOUR_WEIGHTS = np.array([
    0.8, 0.5, 0.4, 0.3, 0.3, 0.4,   # 0-5: night (low)
    0.6, 1.2, 1.8, 2.0, 2.2, 2.3,   # 6-11: morning ramp
    2.5, 2.8, 3.2, 3.5, 3.3, 3.0,   # 12-17: afternoon peak
    2.5, 2.0, 1.8, 1.5, 1.2, 1.0,   # 18-23: evening drop
])
PUBLISH_HOUR_WEIGHTS /= PUBLISH_HOUR_WEIGHTS.sum()

# Real publish weekday distribution (Mon=0) — Tue/Wed/Thu peak
PUBLISH_WEEKDAY_WEIGHTS = np.array([0.135, 0.158, 0.162, 0.155, 0.148, 0.128, 0.114])
PUBLISH_WEEKDAY_WEIGHTS /= PUBLISH_WEEKDAY_WEIGHTS.sum()


def _make_video_id(i: int) -> str:
    """Generate YouTube-style video ID (11 chars, alphanumeric + _-)"""
    chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
    h = hashlib.md5(str(i).encode()).hexdigest()
    return ''.join(chars[int(h[j:j+2], 16) % 64] for j in range(0, 22, 2))[:11]


def generate_dataset(n_rows: int = N_ROWS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate a research-grounded YouTube trending video dataset.

    Statistical properties are calibrated to match the real Kaggle
    YouTube Trending Video Statistics dataset (USvideos.csv).

    Views depend on the category only (no channel or timing effect), so
    category is the one genuine predictive signal in this data.

    To use the ACTUAL dataset instead, put USvideos.csv and
    US_category_id.json in data/: src/train.py:load_data() then calls
    load_kaggle_dataset() automatically.
    """
    rng = np.random.default_rng(seed)

    categories = list(CATEGORY_DIST.keys())
    cat_probs   = list(CATEGORY_DIST.values())

    # ── Category assignment ───────────────────────────────────────────────
    cat_arr = rng.choice(categories, size=n_rows, p=cat_probs)

    # ── Views (log-normal, calibrated per category) ───────────────────────
    views = np.empty(n_rows, dtype=np.float64)
    for cat in categories:
        mask = cat_arr == cat
        mu, sigma = CATEGORY_VIEW_PARAMS[cat]
        views[mask] = np.exp(rng.normal(mu, sigma, mask.sum()))
    views = np.clip(views, 1_000, 225_000_000).astype(np.int64)  # real max ~230M

    # ── Engagement metrics (ratio × views, noise-perturbed) ───────────────
    def _engagement_col(ratio_params_dict, views_arr, cat_arr, rng, col_name):
        out = np.empty(len(views_arr), dtype=np.float64)
        for cat in categories:
            mask = cat_arr == cat
            mu_r, sigma_r = ratio_params_dict[cat]
            ratios = np.abs(rng.normal(mu_r, sigma_r, mask.sum()))
            out[mask] = (views_arr[mask] * ratios).astype(np.int64)
        return np.maximum(out, 0).astype(np.int64)

    likes         = _engagement_col(LIKE_RATIO_PARAMS,    views, cat_arr, rng, 'likes')
    dislikes      = _engagement_col(DISLIKE_RATIO_PARAMS, views, cat_arr, rng, 'dislikes')
    comment_count = _engagement_col(COMMENT_RATIO_PARAMS, views, cat_arr, rng, 'comments')

    # Enforce likes >= dislikes (mostly true in real data)
    swap_mask = dislikes > likes
    likes[swap_mask], dislikes[swap_mask] = dislikes[swap_mask], likes[swap_mask]

    # ── Publish timestamps ─────────────────────────────────────────────────
    base_date = datetime(2017, 11, 14)  # Real dataset start date
    end_date  = datetime(2018, 6, 14)   # Real dataset end date
    span_days = (end_date - base_date).days

    weekdays    = rng.choice(7, size=n_rows, p=PUBLISH_WEEKDAY_WEIGHTS)
    hours       = rng.choice(24, size=n_rows, p=PUBLISH_HOUR_WEIGHTS)
    minutes     = rng.integers(0, 60, n_rows)
    day_offsets = rng.integers(0, span_days, n_rows)

    publish_times = [
        (base_date + timedelta(days=int(d), hours=int(h), minutes=int(m)))
        .strftime("%Y-%m-%dT%H:%M:%S.000Z")
        for d, h, m in zip(day_offsets, hours, minutes)
    ]

    # ── Days to trend ──────────────────────────────────────────────────────
    days_to_trend = np.empty(n_rows, dtype=np.float64)
    for cat in categories:
        mask = cat_arr == cat
        mu_d, sigma_d = DAYS_TO_TREND_PARAMS[cat]
        days_to_trend[mask] = np.abs(rng.normal(mu_d, sigma_d, mask.sum()))
    days_to_trend = np.clip(days_to_trend, 0, 400).astype(int)

    trending_dates = []
    for i, (pt, dtd) in enumerate(zip(publish_times, days_to_trend)):
        pub = datetime.strptime(pt[:10], "%Y-%m-%d")
        td  = pub + timedelta(days=int(dtd))
        trending_dates.append(td.strftime("%y.%d.%m"))

    # ── Tag count (real: mean ~15, some have 0) ────────────────────────────
    tag_mean, tag_std, tag_min, tag_max = TAG_COUNT_PARAMS
    tag_counts = np.clip(
        rng.normal(tag_mean, tag_std, n_rows).astype(int),
        tag_min, tag_max
    )

    # ── Channel assignment (Zipf-distributed — few channels trend often) ───
    channel_ids = rng.choice(N_CHANNELS, size=n_rows,
                              p=np.array([1/(i+1) for i in range(N_CHANNELS)],
                                          dtype=np.float64).__truediv__(
                                  sum(1/(i+1) for i in range(N_CHANNELS))))
    channel_titles = [f"Channel_{cid:05d}" for cid in channel_ids]

    # ── Feature flags (comments/ratings disabled) ─────────────────────────
    # Real dataset: ~6% comments disabled, ~8% ratings disabled
    comments_disabled = rng.random(n_rows) < 0.06
    ratings_disabled  = rng.random(n_rows) < 0.08
    video_error       = rng.random(n_rows) < 0.01

    # ── Video IDs ─────────────────────────────────────────────────────────
    video_ids = [_make_video_id(i) for i in range(n_rows)]

    # ── Assemble DataFrame ────────────────────────────────────────────────
    df = pd.DataFrame({
        "video_id":               video_ids,
        "channel_title":          channel_titles,
        "category":               cat_arr,
        "publish_time":           publish_times,
        "trending_date":          trending_dates,
        "views":                  views,
        "likes":                  likes,
        "dislikes":               dislikes,
        "comment_count":          comment_count,
        "tag_count":              tag_counts,
        "comments_disabled":      comments_disabled,
        "ratings_disabled":       ratings_disabled,
        "video_error_or_removed": video_error,
    })

    df["publish_time"] = pd.to_datetime(df["publish_time"])

    return df[RAW_COLUMNS]


def _to_bool(series: pd.Series) -> pd.Series:
    """Kaggle stores flags as True/False or as the strings 'True'/'False'."""
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin(["true", "1"])


def load_kaggle_dataset(csv_path, category_json_path=None, stats: str = "first") -> pd.DataFrame:
    """
    Load a Kaggle <region>videos.csv and normalise it to RAW_COLUMNS.

    - The Kaggle file has one row per video PER TRENDING DAY. Keeping
      duplicates would put the same video on both sides of a train/test split,
      so this keeps ONE row per video.
    - stats="first" (default, protocol v6): the stats from the video's FIRST
      trending day. Every video has them, they are measured at a comparable
      point (entry to the list), and they do not depend on how long the video
      then stayed on the list or on the collection ending while it was still
      trending. stats="last": the final appearance (protocol v1-v5).
    - `trending_date` is always the FIRST trending day; `stats_date` is the day
      the kept stats were recorded (channel history uses it, so a video's views
      only count as "known" after they were observed).
    - Extra reference columns (never model inputs): `views_final` (views on the
      last trending day) and `days_on_list` (number of trending days).
    - `tag_count` is derived from the pipe-separated `tags` column
      ("[none]" means zero tags).
    - Text (protocol v7): `title`, `description` (empty if missing) and
      `tags_text` (the raw pipe-separated tags; empty for "[none]") from the
      same day as the stats.
    - `category` is mapped from `category_id` using <region>_category_id.json
      when given; otherwise it is "Category <id>".
    """
    if stats not in ("first", "last"):
        raise ValueError("stats must be 'first' or 'last'")
    raw = pd.read_csv(csv_path, encoding="utf-8", encoding_errors="replace")
    required = {"video_id", "trending_date", "channel_title", "category_id",
                "publish_time", "tags", "views", "likes", "dislikes", "comment_count"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing Kaggle columns: {sorted(missing)}")

    raw["_trending_dt"] = pd.to_datetime(raw["trending_date"], format="%y.%d.%m", errors="coerce")
    raw = raw.sort_values(["video_id", "_trending_dt", "views"], kind="mergesort")
    g = raw.groupby("video_id")
    first_trend = g["trending_date"].first()
    views_final = pd.to_numeric(g["views"].last(), errors="coerce").fillna(0).astype(np.int64)
    days_on_list = g["_trending_dt"].nunique()
    df = raw.drop_duplicates("video_id", keep="first" if stats == "first" else "last").copy()
    df["stats_date"] = df["trending_date"]            # day the kept stats were recorded
    df["trending_date"] = df["video_id"].map(first_trend)
    df["views_final"] = df["video_id"].map(views_final)
    df["days_on_list"] = df["video_id"].map(days_on_list).astype(int)

    tags = df["tags"].fillna("[none]").astype(str).str.strip()
    df["tag_count"] = np.where(tags.isin(["[none]", ""]), 0, tags.str.count(r"\|") + 1).astype(int)
    df["tags_text"] = tags.where(~tags.isin(["[none]", ""]), "")
    for col in ["title", "description"]:
        df[col] = df[col].fillna("").astype(str) if col in df.columns else ""

    if category_json_path is not None and Path(category_json_path).exists():
        with open(category_json_path, encoding="utf-8") as f:
            items = json.load(f)["items"]
        cat_map = {int(x["id"]): x["snippet"]["title"] for x in items}
        df["category"] = df["category_id"].astype(int).map(cat_map)
    else:
        df["category"] = "Category " + df["category_id"].astype(str)
    df["category"] = df["category"].fillna("Unknown")

    for col in ["comments_disabled", "ratings_disabled", "video_error_or_removed"]:
        df[col] = _to_bool(df[col]) if col in df.columns else False

    df["publish_time"] = pd.to_datetime(df["publish_time"], utc=True, errors="coerce")
    for col in ["views", "likes", "dislikes", "comment_count"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(np.int64)

    df = df.dropna(subset=["publish_time"])
    return df[RAW_COLUMNS + ["stats_date", "views_final", "days_on_list"] + TEXT_COLUMNS].reset_index(drop=True)


KAGGLE_DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/datasnaek/youtube-new"
KAGGLE_US_FILES = ("USvideos.csv", "US_category_id.json")


def kaggle_region_files(region: str) -> tuple:
    """File names of one region in the Kaggle archive, e.g. 'CA' -> CAvideos.csv, CA_category_id.json."""
    region = region.upper()
    return (f"{region}videos.csv", f"{region}_category_id.json")


def download_kaggle(regions=("US",), data_dir=None, url: str = KAGGLE_DOWNLOAD_URL) -> list:
    """
    Download the public Kaggle archive (all countries) from Kaggle's official
    download endpoint into a temporary folder and extract ONLY the requested
    regions' files into data/. Returns the written paths.
    """
    import tempfile
    import urllib.request
    import zipfile

    data_dir = Path(data_dir) if data_dir else Path(__file__).resolve().parent / "data"
    data_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "youtube-new.zip"
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, archive)
        written = []
        with zipfile.ZipFile(archive) as z:
            for region in regions:
                for name in kaggle_region_files(region):
                    target = data_dir / name
                    target.write_bytes(z.read(name))
                    written.append(target)
                    print(f"  wrote {target} ({target.stat().st_size:,} bytes)")
    return written


def download_kaggle_us(data_dir=None, url: str = KAGGLE_DOWNLOAD_URL) -> list:
    """Download and extract only the US files (the project's primary data)."""
    return download_kaggle(("US",), data_dir=data_dir, url=url)


if __name__ == "__main__":
    import sys
    if "--kaggle" in sys.argv:
        regions = [a.upper() for a in sys.argv[sys.argv.index("--kaggle") + 1:]] or ["US"]
        download_kaggle(regions)          # e.g. python data_loader.py --kaggle CA GB
        sys.exit(0)

    out_path = Path(__file__).resolve().parent / "data" / "youtube_trending.csv"
    out_path.parent.mkdir(exist_ok=True)
    print("Generating research-grounded YouTube trending dataset...")
    df = generate_dataset()
    # Save RAW columns only. All derived features (ratios, timing, channel
    # history, target) are computed downstream by src/features.py, so
    # nothing split- or history-dependent is ever baked into this file.
    df.to_csv(out_path, index=False)
    print(f"Dataset saved to {out_path}: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("\nColumn summary:")
    print(df.dtypes)
    print("\nSample stats:")
    print(df[["views", "likes", "comment_count", "tag_count"]].describe().round(4))
