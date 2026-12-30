"""
predict.py — Inference Module
==============================
Loads the selected model (pickled by src/train.py: any sklearn-style
classifier, e.g. the mean ensemble) plus the settings saved with it
(decision threshold, channel fallback values, training viral rate) and
scores videos from pre-publish information only.

Used by the FastAPI server and can be imported standalone.

Usage:
    from src.predict import ViralPredictor
    predictor = ViralPredictor()
    result = predictor.predict_single({"category": "Music", "publish_hour": 15, ...})

Derived inputs
    is_weekend, is_peak_hour and is_power_creator are computed here from
    publish_weekday, publish_hour and channel_trending_60d, so callers can
    never send contradictory values. channel_trending_count (all earlier
    trending videos) decides whether the channel has any history at all;
    channel_trending_60d (those in the last 60 days) defaults to it.

Channel history: two ways to send it
    channel_videos + publish_time (exact): the channel's earlier trending videos
        with their dates. All channel features are computed by the same rules as
        in training (src/features.py::channel_features_at_publish).
    channel_avg_views etc. (approximate): one typical value without dates, so it
        is compared with the average level histories were measured against.
"""

import json
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.features import channel_features_at_publish
from src.models import apply_logit_shift
from src.config import (
    MODEL_PATH, LE_PATH, SUMMARY_PATH, PRE_PUBLISH_FEATURES, DEFAULT_DECISION_THRESHOLD,
    PEAK_HOURS_UTC, POWER_CREATOR_MIN_VIDEOS, VIRAL_QUANTILE,
)


class ViralPredictor:
    """Model + label encoder + saved pipeline settings, ready for inference."""

    def __init__(self, model_path=MODEL_PATH, le_path=LE_PATH, summary_path=SUMMARY_PATH):
        self.model_path, self.le_path, self.summary_path = Path(model_path), Path(le_path), Path(summary_path)
        self.model = None
        self.le = None
        self.summary: dict = {}
        self._load()

    # ── Loading ────────────────────────────────────────────────────────────
    def _load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. Run `python src/train.py` first."
            )
        if not self.le_path.exists():
            raise FileNotFoundError(
                f"Label encoder not found at {self.le_path}. Run `python src/train.py` first."
            )
        import src.models  # noqa: F401  (classes the pickled model may need)
        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(self.le_path, "rb") as f:
            self.le = pickle.load(f)
        if self.summary_path.exists():
            with open(self.summary_path, encoding="utf-8") as f:
                self.summary = json.load(f)

        self.threshold = float(self.summary.get("decision_threshold", DEFAULT_DECISION_THRESHOLD))
        self.base_rate = float(self.summary.get("split", {}).get("train_viral_rate", 1 - VIRAL_QUANTILE))
        fb = self.summary.get("channel_fallback", {})
        self.history_level = float(fb.get("history_log_views_level", 0.0))
        self.platform_history = self.summary.get("platform_history")
        ps = self.summary.get("prior_shift", {})
        self.logit_shift = float(ps.get("api_logit_shift", 0.0)) if ps.get("applied") else 0.0
        self.fallback_engagement = float(fb.get("avg_engagement", 0.0))

    @property
    def categories(self) -> list[str]:
        return [str(c) for c in self.le.classes_]

    # ── Encoding ───────────────────────────────────────────────────────────
    def _encode_category(self, category: str) -> int:
        if category not in self.categories:
            raise ValueError(f"Unknown category '{category}'. Expected one of: {self.categories}")
        return int(self.le.transform([category])[0])

    def _channel_features(self, data: dict) -> dict:
        """The three channel inputs of the model (see the module docstring for the two ways)."""
        videos, publish_time = data.get("channel_videos"), data.get("publish_time")
        count  = int(data.get("channel_trending_count") or 0)
        recent = data.get("channel_trending_60d")
        avg_views, avg_eng = data.get("channel_avg_views"), data.get("channel_avg_engagement")

        if videos is not None:
            if publish_time is None:
                raise ValueError("channel_videos needs publish_time (it decides which videos were already known)")
            if count or any(v is not None for v in (recent, avg_views, avg_eng)):
                raise ValueError("send either channel_videos or the channel_* summary fields, not both")
            if not self.platform_history:
                raise ValueError("this model was saved without platform_history; re-run src/train.py")
            return channel_features_at_publish(videos, publish_time, self.platform_history)

        recent = count if recent is None else int(recent)
        if count < 0:
            raise ValueError("channel_trending_count must be >= 0")
        if not 0 <= recent <= count:
            raise ValueError("channel_trending_60d must be between 0 and channel_trending_count")
        if count == 0 and publish_time is not None and self.platform_history:
            return channel_features_at_publish([], publish_time, self.platform_history)   # new channel, exact
        # `channel_avg_views` should be the TYPICAL (median) first-day views of the
        # channel's earlier trending videos. No history -> 0 (= platform level) and
        # the platform mean engagement, as in training.
        if count == 0 or avg_views is None:
            rel_views = 0.0
        else:
            rel_views = float(np.log1p(max(float(avg_views), 0.0)) - self.history_level)
        if count == 0 or avg_eng is None:
            avg_eng = self.fallback_engagement
        return {"channel_trending_60d": recent, "channel_rel_views": rel_views,
                "channel_avg_engagement": float(avg_eng)}

    def _encode_input(self, data: dict) -> pd.DataFrame:
        """Turn one request dict into a single-row feature frame (model column order)."""
        hour    = int(data.get("publish_hour", 15))
        weekday = int(data.get("publish_weekday", 2))
        if data.get("publish_time") is not None:          # the exact time replaces hour and weekday
            pub = pd.Timestamp(data["publish_time"])
            pub = pub.tz_localize("UTC") if pub.tzinfo is None else pub.tz_convert("UTC")
            hour, weekday = pub.hour, pub.dayofweek
        if not 0 <= hour <= 23:
            raise ValueError("publish_hour must be 0-23")
        if not 0 <= weekday <= 6:
            raise ValueError("publish_weekday must be 0-6 (0 = Monday)")
        channel = self._channel_features(data)

        row = {
            "tag_count":              int(data.get("tag_count", 10)),
            "publish_hour":           hour,
            "publish_weekday":        weekday,
            "is_weekend":             int(weekday >= 5),
            "is_peak_hour":           int(PEAK_HOURS_UTC[0] <= hour <= PEAK_HOURS_UTC[1]),
            "has_no_comments":        int(bool(data.get("has_no_comments", 0))),
            "has_no_ratings":         int(bool(data.get("has_no_ratings", 0))),
            "channel_trending_60d":   channel["channel_trending_60d"],
            "channel_rel_views":      channel["channel_rel_views"],
            "channel_avg_engagement": channel["channel_avg_engagement"],
            "is_power_creator":       int(channel["channel_trending_60d"] >= POWER_CREATOR_MIN_VIDEOS),
            "category_encoded":       self._encode_category(data.get("category", "Entertainment")),
        }
        return pd.DataFrame([row])[PRE_PUBLISH_FEATURES]

    def _proba(self, X: pd.DataFrame) -> np.ndarray:
        """Model probability, with the saved monthly prior shift when training applied it."""
        p = self.model.predict_proba(X)[:, 1]
        return apply_logit_shift(p, self.logit_shift) if self.logit_shift else p

    def _likelihood_tier(self, proba: float) -> str:
        """Tier by lift over the training viral rate (probabilities are rarely near 1)."""
        lift = proba / self.base_rate if self.base_rate else 0.0
        return ("Very High" if lift >= 2.0 else
                "High"      if lift >= 1.5 else
                "Moderate"  if lift >= 1.0 else
                "Low"       if lift >= 0.5 else
                "Very Low")

    # ── Prediction ─────────────────────────────────────────────────────────
    def predict_single(self, data: dict) -> dict:
        X = self._encode_input(data)
        proba = float(self._proba(X)[0])
        return {
            "viral_probability": round(proba, 4),
            "viral_prediction":  int(proba >= self.threshold),
            "likelihood_tier":   self._likelihood_tier(proba),
            "lift_vs_base_rate": round(proba / self.base_rate, 2) if self.base_rate else None,
            "threshold_used":    self.threshold,
        }

    def predict_batch(self, records: list[dict]) -> list[dict]:
        if not records:
            return []
        X = pd.concat([self._encode_input(r) for r in records], ignore_index=True)
        probas = self._proba(X)
        return [{
            "viral_probability": round(float(p), 4),
            "viral_prediction":  int(p >= self.threshold),
            "likelihood_tier":   self._likelihood_tier(float(p)),
            "lift_vs_base_rate": round(float(p) / self.base_rate, 2) if self.base_rate else None,
            "threshold_used":    self.threshold,
        } for p in probas]

    @property
    def model_name(self) -> str:
        return self.summary.get("deployed_model", type(self.model).__name__)

    def get_feature_importance(self) -> dict:
        """Share of mean |SHAP| per feature, as saved by training (works for any model type)."""
        return dict(self.summary.get("feature_importance", {}))
