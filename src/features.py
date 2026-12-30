"""
features.py — Feature Engineering Module
==========================================
All feature engineering logic in one place. Used by the training script,
the notebooks, the SQL/Tableau builders, and (indirectly) the API.

Usage:
    from src.features import (
        engineer_features, add_channel_history_features, add_cohort_target, time_split,
    )
    df, le = engineer_features(raw_df)
    df = add_channel_history_features(df)
    train, test = time_split(df, test_size=0.2)
    train, train_cutoffs = add_cohort_target(train)  # top 25% within each trending month
    test, test_cutoffs = add_cohort_target(test)     # computed from the test rows only
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    PEAK_HOURS_UTC, POWER_CREATOR_MIN_VIDEOS, CHANNEL_REL_WINDOW_DAYS, CHANNEL_COUNT_WINDOW_DAYS,
)


# ── Core per-row feature engineering ──────────────────────────────────────

def engineer_features(df: pd.DataFrame):
    """
    Compute every feature that needs only the row itself.

    Works with both the synthetic dataset and the real Kaggle data (after
    data_loader.load_kaggle_dataset has normalised it to the same schema).

    Channel-level features are deliberately NOT computed here; see
    add_channel_history_features (model use) and add_channel_period_stats
    (descriptive BI/EDA use).

    Returns (df, fitted LabelEncoder for `category`).
    """
    df = df.copy()

    required = ["views", "likes", "dislikes", "comment_count",
                "tag_count", "publish_time", "channel_title", "category"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # ── Engagement ratios (post-publish → EDA only) ───────────────────
    df["like_ratio"]         = df["likes"]         / (df["views"] + 1)
    df["dislike_ratio"]      = df["dislikes"]      / (df["views"] + 1)
    df["comment_ratio"]      = df["comment_count"] / (df["views"] + 1)
    df["like_dislike_ratio"] = df["likes"]         / (df["dislikes"] + 1)

    # Industry-standard engagement rate: (likes + comments) / views
    df["engagement_rate"] = (df["likes"] + df["comment_count"]) / (df["views"] + 1)

    # Virality index: weighted composite (EDA only — not a model input)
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
    df["publish_time"]    = pd.to_datetime(df["publish_time"], utc=True, errors="coerce")
    df["publish_hour"]    = df["publish_time"].dt.hour
    df["publish_weekday"] = df["publish_time"].dt.dayofweek
    df["publish_month"]   = df["publish_time"].dt.month
    df["is_weekend"]      = (df["publish_weekday"] >= 5).astype(int)
    df["is_peak_hour"]    = df["publish_hour"].between(*PEAK_HOURS_UTC).astype(int)

    # ── Content flags ─────────────────────────────────────────────────
    df["has_no_comments"] = df.get("comments_disabled", pd.Series(False, index=df.index)).astype(int)
    df["has_no_ratings"]  = df.get("ratings_disabled",  pd.Series(False, index=df.index)).astype(int)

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

    # ── Text features (pre-publish; protocol v7) ──────────────────────
    df = add_text_features(df)

    return df, le


_PROMO = r"\b(?:official|trailer|music video|lyric)"
_FEAT = r"\b(?:ft|feat)\b"
_VS = r"\bvs\b"


def _tags_mean_len(tags_text: str) -> float:
    parts = [t.strip().strip('"').strip() for t in str(tags_text).split("|")]
    parts = [t for t in parts if t]
    return float(np.mean([len(t) for t in parts])) if parts else 0.0


def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Hand-built text features from the title, description and tags (all known
    before publishing). The SAME function scores API requests, so training and
    serving can't disagree. Missing text columns (synthetic data) give the
    features' empty values (0).
    """
    df = df.copy()
    empty = pd.Series("", index=df.index)
    title = df.get("title", empty).fillna("").astype(str)
    desc = df.get("description", empty).fillna("").astype(str)
    tags = df.get("tags_text", empty).fillna("").astype(str)

    letters = title.str.count(r"[A-Za-z]")
    df["title_length"]       = title.str.len()
    df["title_word_count"]   = title.str.split().str.len().fillna(0).astype(int)
    df["title_caps_ratio"]   = (title.str.count(r"[A-Z]") / letters.where(letters > 0)).fillna(0.0)
    df["title_has_question"] = title.str.contains("?", regex=False).astype(int)
    df["title_has_exclaim"]  = title.str.contains("!", regex=False).astype(int)
    df["title_has_number"]   = title.str.contains(r"\d", regex=True).astype(int)
    df["title_has_brackets"] = title.str.contains(r"[\(\[]", regex=True).astype(int)
    df["title_promo"]        = title.str.contains(_PROMO, case=False, regex=True).astype(int)
    df["title_has_feat"]     = title.str.contains(_FEAT, case=False, regex=True).astype(int)
    df["title_has_vs"]       = title.str.contains(_VS, case=False, regex=True).astype(int)
    df["desc_length"]        = desc.str.len()
    df["desc_link_count"]    = desc.str.count("http")
    df["tags_mean_len"]      = tags.map(_tags_mean_len)
    return df


# ── Channel features ──────────────────────────────────────────────────────

def _stats_observed_time(df: pd.DataFrame) -> pd.Series:
    """
    When each row's views/likes/comments became KNOWN.

    The counts are a snapshot taken on a trending day, not at publish time.
    Uses `stats_date` (the day the counts were recorded, Kaggle loader) if
    present, else `trending_date`; both are "yy.dd.mm" days, so the snapshot
    is treated as available from the END of that day. Never earlier than the
    video's own publish time. Without either column, falls back to publish_time.
    """
    pub = df["publish_time"]
    col = "stats_date" if "stats_date" in df.columns else (
          "trending_date" if "trending_date" in df.columns else None)
    if col is None:
        return pub
    day = pd.to_datetime(df[col], format="%y.%d.%m", errors="coerce").dt.tz_localize("UTC")
    obs = day + pd.Timedelta(days=1)
    return obs.where(obs > pub, pub).fillna(pub)


def _asof_totals(queries: pd.DataFrame, events: pd.DataFrame, by=None) -> pd.DataFrame:
    """
    For each query time, totals of every summable event column (_n, _v, _e,
    _r and _l if present) over events observed STRICTLY before it (optionally
    within the same `by` group), aligned to `queries` row order.
    """
    keys = [by] if by else []
    cols = [c for c in ["_n", "_v", "_e", "_r", "_l"] if c in events.columns]
    ev = (events.groupby(keys + ["_obs"])[cols].sum()
                .reset_index().sort_values("_obs"))
    if by:
        ev[cols] = ev.groupby(by)[cols].cumsum()
    else:
        ev[cols] = ev[cols].cumsum()
    q = queries.sort_values("_pub")
    out = pd.merge_asof(q, ev, left_on="_pub", right_on="_obs", by=by,
                        direction="backward", allow_exact_matches=False)
    out.index = q.index
    return out.loc[queries.index, cols].fillna(0)


def _level_before(at, obs, values: np.ndarray, window_days: int) -> np.ndarray:
    """
    For every time in `at`, the mean of `values` over events observed in the
    `window_days` before it (strictly earlier). Empty window -> the mean of every
    earlier event; no earlier event at all -> NaN.
    """
    t_all = obs.to_numpy(dtype="datetime64[ns]")
    at = at.to_numpy(dtype="datetime64[ns]")
    order = np.argsort(t_all, kind="stable")
    t, v = t_all[order], np.asarray(values, dtype=float)[order]
    cs = np.concatenate([[0.0], np.cumsum(v)])
    hi = np.searchsorted(t, at, side="left")                        # strictly earlier
    lo = np.searchsorted(t, at - np.timedelta64(window_days, "D"), side="left")
    n_win = hi - lo
    win = (cs[hi] - cs[lo]) / np.maximum(n_win, 1)
    expanding = cs[hi] / np.maximum(hi, 1)
    return np.where(n_win > 0, win, np.where(hi > 0, expanding, np.nan))


def _trailing_level(obs: pd.Series, values: np.ndarray, window_days: int) -> np.ndarray:
    """
    For every event, the mean of `values` over ALL events observed in the
    `window_days` before it (strictly earlier observation times). If the
    window is empty, the mean of every earlier event; if there is none at all,
    the event's own value (so its relative value is 0). Fully causal.
    """
    level = _level_before(obs, obs, values, window_days)
    return np.where(np.isnan(level), np.asarray(values, dtype=float), level)


def platform_view_level(df: pd.DataFrame, at=None, window_days: int = CHANNEL_REL_WINDOW_DAYS) -> float:
    """
    Mean log1p(views) of videos whose stats were observed in the `window_days`
    before `at` (default: just after the last observation). The reference level
    that channel_rel_views is measured against; saved for the API.
    """
    obs = _stats_observed_time(df)
    at = obs.max() + pd.Timedelta(seconds=1) if at is None else pd.Timestamp(at)
    lv = np.log1p(df["views"].astype(float))
    win = (obs < at) & (obs >= at - pd.Timedelta(days=window_days))
    return float(lv[win].mean() if win.any() else lv[obs < at].mean())


def add_channel_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the channel-authority features using only what was KNOWN when each
    video was published:

        channel_trending_count   earlier trending videos of the channel (all
                                 known history; descriptive, and 0 = no history)
        channel_trending_60d     MODEL feature: those that became known in the
                                 last CHANNEL_COUNT_WINDOW_DAYS (a fixed window,
                                 so it doesn't grow with the data window)
        channel_rel_views        MODEL feature: mean over those videos of
                                 log1p(views) minus the platform's mean log1p(views)
                                 in the CHANNEL_REL_WINDOW_DAYS before each was
                                 observed ("how big vs its contemporaries");
                                 0 = platform level, +1 ~ 2.7x bigger
        channel_avg_views        mean raw views of those videos (descriptive /
                                 EDA; not a model input, because raw views drift
                                 with how long videos stayed on the list)
        channel_avg_engagement   mean engagement rate of those videos
        channel_ref_level        mean platform level those videos were compared with
                                 (NaN = no history; not a model input, only used to
                                 save the API's reference for undated histories)
        is_power_creator         channel_trending_60d >= POWER_CREATOR_MIN_VIDEOS

    "Earlier" means the other video's stats had already been observed
    (end of its trending/stats day, see _stats_observed_time) STRICTLY before
    this video's publish_time. So a video never sees its own outcome, any
    later video, or a slightly older video whose view count was only recorded
    after this one went live. This is leak-free however the data is split.

    Videos with no channel history get channel_rel_views = 0 (platform level)
    and, for the raw averages, the platform-wide mean of everything observed
    before their publish time (also causal; 0 if nothing was observed yet).
    `channel_trending_count == 0` marks rows with no history.

    Requires `engagement_rate` (run engineer_features first).
    """
    df = df.copy()
    df["publish_time"] = pd.to_datetime(df["publish_time"], utc=True, errors="coerce")
    for col in ["channel_trending_count", "channel_trending_60d", "channel_avg_views",
                "channel_rel_views", "channel_avg_engagement", "channel_ref_level", "is_power_creator"]:
        if col in df.columns:
            df = df.drop(columns=col)

    obs = _stats_observed_time(df)
    log_v = np.log1p(df["views"].astype(float).to_numpy())
    level = _trailing_level(obs, log_v, CHANNEL_REL_WINDOW_DAYS)
    rel_v = log_v - level

    events = pd.DataFrame({
        "channel_title": df["channel_title"].values,
        "_obs": obs.values,
        "_n": 1, "_v": df["views"].astype(float).values,
        "_e": df["engagement_rate"].astype(float).values,
        "_r": rel_v, "_l": level,
    })
    queries = pd.DataFrame({"channel_title": df["channel_title"].values,
                            "_pub": df["publish_time"].values})

    chan = _asof_totals(queries, events, by="channel_title")
    plat = _asof_totals(queries[["_pub"]], events.drop(columns="channel_title"))
    window_start = queries.assign(_pub=queries["_pub"] - pd.Timedelta(days=CHANNEL_COUNT_WINDOW_DAYS))
    chan_before_window = _asof_totals(window_start, events[["channel_title", "_obs", "_n"]],
                                      by="channel_title")

    has_hist = chan["_n"].to_numpy() > 0
    n_safe = np.where(has_hist, chan["_n"], 1)
    plat_n = np.where(plat["_n"] > 0, plat["_n"], np.nan)

    df["channel_trending_count"] = chan["_n"].astype(int).to_numpy()
    df["channel_trending_60d"] = (chan["_n"] - chan_before_window["_n"]).astype(int).to_numpy()
    df["channel_rel_views"] = np.where(has_hist, chan["_r"] / n_safe, 0.0)
    df["channel_ref_level"] = np.where(has_hist, chan["_l"] / n_safe, np.nan)
    df["channel_avg_views"] = np.where(has_hist, chan["_v"] / n_safe, plat["_v"] / plat_n)
    df["channel_avg_engagement"] = np.where(has_hist, chan["_e"] / n_safe, plat["_e"] / plat_n)
    df["channel_avg_views"] = df["channel_avg_views"].fillna(0.0)
    df["channel_avg_engagement"] = df["channel_avg_engagement"].fillna(0.0)
    df["is_power_creator"] = (df["channel_trending_60d"] >= POWER_CREATOR_MIN_VIDEOS).astype(int)
    return df


# ── Channel features at serving time (same rules as training) ─────────────

def platform_history(df: pd.DataFrame) -> dict:
    """
    What the API needs to repeat add_channel_history_features for a new video:
    for every day D of the data (plus the day after the last one), computed from
    videos whose stats were observed STRICTLY before D 00:00 UTC,

        log_views_level   mean log1p(views) of the CHANNEL_REL_WINDOW_DAYS before D
        avg_engagement    mean engagement rate of all of them

    (None where nothing was observed yet). Saved by training as JSON lists.
    """
    obs = _stats_observed_time(df)
    days = pd.Series(pd.date_range(obs.min().ceil("D"), obs.max().ceil("D") + pd.Timedelta(days=1), freq="D"))
    level = _level_before(days, obs, np.log1p(df["views"].astype(float).to_numpy()), CHANNEL_REL_WINDOW_DAYS)
    # a window of 0 days is always empty, so this is the mean of every earlier video
    engagement = _level_before(days, obs, df["engagement_rate"].astype(float).to_numpy(), 0)
    as_list = lambda a: [None if np.isnan(x) else float(x) for x in a]
    return {"first_day": days.iloc[0].strftime("%Y-%m-%d"),
            "log_views_level": as_list(level), "avg_engagement": as_list(engagement)}


def _platform_value(history: dict, key: str, day: pd.Timestamp):
    """history[key] for one day; the last saved value after the data ends, None before it starts."""
    i = (day - pd.Timestamp(history["first_day"], tz="UTC")).days
    return None if i < 0 else history[key][min(i, len(history[key]) - 1)]


def channel_features_at_publish(videos: list, publish_time, history: dict) -> dict:
    """
    Serving twin of add_channel_history_features: the channel features of ONE
    new video from its channel's earlier trending videos (dicts with
    trending_date, views, likes, comment_count - all from their first trending
    day) and the saved platform_history(). Same rules: a video counts only if
    its stats day ended strictly before `publish_time`, and its views are
    compared with the platform's level at that time.
    """
    pub = pd.Timestamp(publish_time)
    pub = pub.tz_localize("UTC") if pub.tzinfo is None else pub.tz_convert("UTC")
    window_start = pub - pd.Timedelta(days=CHANNEL_COUNT_WINDOW_DAYS)
    rel, engagement, recent = [], [], 0
    for v in videos:
        obs = pd.Timestamp(v["trending_date"]).tz_localize("UTC") + pd.Timedelta(days=1)
        if obs >= pub:
            continue                                   # not known yet when the new video goes live
        level = _platform_value(history, "log_views_level", obs)
        rel.append(0.0 if level is None else float(np.log1p(float(v["views"]))) - level)
        engagement.append((v["likes"] + v["comment_count"]) / (v["views"] + 1))
        recent += int(obs >= window_start)
    avg_engagement = (float(np.mean(engagement)) if engagement
                      else _platform_value(history, "avg_engagement", pub.ceil("D")) or 0.0)
    return {
        "channel_trending_count": len(rel),
        "channel_trending_60d":   recent,
        "channel_rel_views":      float(np.mean(rel)) if rel else 0.0,
        "channel_avg_engagement": avg_engagement,
    }


def add_channel_period_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    DESCRIPTIVE channel totals over the whole dataset, for BI/EDA only
    (Tableau creator tiers, SQL creator queries). Never use these as model
    features: they include the row's own views and later videos.

        channel_total_trending        trending videos in the whole period
        channel_period_avg_views      mean views over the whole period
        channel_period_avg_engagement mean engagement over the whole period
        is_power_channel              channel_total_trending >= POWER_CREATOR_MIN_VIDEOS
    """
    df = df.copy()
    stats = df.groupby("channel_title").agg(
        channel_total_trending=("views", "size"),
        channel_period_avg_views=("views", "mean"),
        channel_period_avg_engagement=("engagement_rate", "mean"),
    ).reset_index()
    df = df.merge(stats, on="channel_title", how="left")
    df["is_power_channel"] = (df["channel_total_trending"] >= POWER_CREATOR_MIN_VIDEOS).astype(int)
    return df


# ── Tag proxy features ────────────────────────────────────────────────────

def build_nlp_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build tag-derived proxy features standing in for real NLP signal.

    IMPORTANT: this dataset has no raw tag strings, titles, or descriptions
    (only `tag_count`), so these are NOT text-mined features — they are
    synthetic proxies deterministically derived from `tag_count` plus fixed
    random noise, meant to illustrate where real NLP features (tag text
    diversity, brand-name detection, title sentiment, etc.) would plug into
    the pipeline if raw text were available. They are used in notebook 02
    only and are not model inputs.
    """
    df = df.copy()

    df["tag_count_log"] = np.log1p(df["tag_count"])

    # Real-data version would be:
    # df["tag_avg_length"] = df["tags"].apply(lambda t: np.mean([len(x) for x in t.split("|")]) if t != "[none]" else 0)
    rng = np.random.default_rng(42)
    df["tag_avg_length"] = np.clip(
        7 + 0.3 * df["tag_count"] + rng.normal(0, 2, len(df)), 3, 30
    )

    df["tag_diversity_score"] = np.clip(
        df["tag_count"] / (df["tag_avg_length"] + 1), 0, 5
    )

    # Proxy: few but long tags ≈ corporate/brand style
    df["has_brand_tags"] = (
        (df["tag_count"] < 10) & (df["tag_avg_length"] > 10)
    ).astype(int)

    return df


# ── Trend features (notebook 03, Tableau) ─────────────────────────────────

def build_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Time-series trend features. Requires a `trending_date` column in the
    Kaggle format "yy.dd.mm" to compute days_to_trend.
    """
    df = df.copy()
    df["publish_time"] = pd.to_datetime(df["publish_time"], utc=True, errors="coerce")

    if "trending_date" in df.columns:
        df["trending_dt"] = pd.to_datetime(df["trending_date"], format="%y.%d.%m", errors="coerce")
        df["days_to_trend"] = (
            df["trending_dt"] - df["publish_time"].dt.tz_localize(None).dt.normalize()
        ).dt.days.clip(lower=0)
    else:
        df["days_to_trend"] = np.nan

    dataset_end = df["publish_time"].max()
    df["days_since_publish"] = (dataset_end - df["publish_time"]).dt.days
    df["publish_quarter"] = df["publish_time"].dt.quarter

    return df


# ── Target & split ────────────────────────────────────────────────────────

def add_target(df: pd.DataFrame, quantile: float = 0.75, threshold: float = None):
    """
    Add the binary target: viral = views >= threshold.

    If `threshold` is None it is learned from `df` as the `quantile` of views
    (do this on the TRAINING period only); pass the learned value to label
    any other split with the same cutoff.

    Returns (df, threshold).
    """
    df = df.copy()
    if threshold is None:
        threshold = float(df["views"].quantile(quantile))
    df["viral"] = (df["views"] >= threshold).astype(int)
    df["viral_threshold"] = threshold
    return df, threshold


def trending_cohort(df: pd.DataFrame) -> pd.Series:
    """
    Cohort key = the calendar month in which the video FIRST trended
    ("YYYY-MM"). Falls back to the publish month if trending_date is absent.
    """
    if "trending_date" in df.columns:
        d = pd.to_datetime(df["trending_date"], format="%y.%d.%m", errors="coerce")
        key = d.dt.strftime("%Y-%m")
        if key.notna().all():
            return key
        pub = pd.to_datetime(df["publish_time"], utc=True).dt.strftime("%Y-%m")
        return key.fillna(pub)
    return pd.to_datetime(df["publish_time"], utc=True).dt.strftime("%Y-%m")


def _merge_small_cohorts(keys: pd.Series, min_size: int) -> pd.Series:
    """Map each cohort with < min_size rows to the nearest (in months) cohort that is big enough."""
    counts = keys.value_counts()
    big = counts[counts >= min_size].index
    if len(big) == 0 or len(big) == len(counts):
        return keys
    big_p = pd.PeriodIndex(big, freq="M")
    mapping = {}
    for k in counts.index.difference(big):
        dist = np.abs((big_p - pd.Period(k, freq="M")).map(lambda o: o.n))
        mapping[k] = big[int(np.argmin(dist))]
    return keys.replace(mapping)


def add_cohort_target(df: pd.DataFrame, quantile: float = 0.75, min_cohort_size: int = 100):
    """
    viral = views >= the `quantile` of views among videos in the SAME trending
    cohort (month of first trending), computed from the rows of `df` only.

    Why cohort-relative: final view counts are snapshots taken on a video's
    last trending day, and how long videos stay on the list changes over time
    (in the real US data the median stay doubled from March 2018, inflating
    views 4-5x). A single fixed cutoff would then label most later videos
    "viral" purely because of the collection window. Comparing each video
    with its contemporaries removes that drift.

    Call it separately on the training and test frames, so test outcomes
    never influence training labels. A cohort with fewer than
    `min_cohort_size` videos in `df` (e.g. a month cut by the time split) is
    merged into the nearest larger cohort, so no cutoff rests on a handful of
    videos. Returns (df, cutoffs) where cutoffs is a Series of views
    thresholds indexed by cohort.
    """
    df = df.copy()
    df["trending_cohort"] = _merge_small_cohorts(
        pd.Series(trending_cohort(df).values, index=df.index), min_cohort_size)
    cutoffs = df.groupby("trending_cohort")["views"].quantile(quantile)
    df["viral_threshold"] = df["trending_cohort"].map(cutoffs).astype(float)
    df["viral"] = (df["views"] >= df["viral_threshold"]).astype(int)
    return df, cutoffs


def time_split(df: pd.DataFrame, test_size: float = 0.2):
    """
    Time-based split: the earliest (1 - test_size) share of videos by
    publish_time is the training set, the most recent share is the test set.
    Both are returned sorted by publish_time with a fresh index. Videos at
    the cut-off timestamp all go to the same side.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    df = df.sort_values(["publish_time", "video_id"], kind="mergesort").reset_index(drop=True)
    cut_time = df["publish_time"].iloc[int(round(len(df) * (1 - test_size)))]
    train = df[df["publish_time"] < cut_time].reset_index(drop=True)
    test  = df[df["publish_time"] >= cut_time].reset_index(drop=True)
    return train, test


def get_feature_matrix(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """Return the model feature matrix. Raises if any feature is missing or NaN."""
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise KeyError(
            f"Missing feature columns {missing}. Did you run "
            "add_channel_history_features() after engineer_features()?"
        )
    X = df[features].copy()
    if X.isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError(f"NaN values in feature columns: {bad}")
    return X
