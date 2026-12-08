"""
predict.py — Inference Module
==============================
Loads the trained XGBoost model plus the settings saved by src/train.py
(decision threshold, channel fallback values, training viral rate) and
scores videos from pre-publish information only.

Used by the FastAPI server and can be imported standalone.

Usage:
    from src.predict import ViralPredictor
    predictor = ViralPredictor()
    result = predictor.predict_single({"category": "Music", "publish_hour": 15, ...})

Derived inputs
    is_weekend, is_peak_hour and is_power_creator are computed here from
    publish_weekday, publish_hour and channel_trending_count, so callers can
    never send contradictory values.
"""

import json
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import xgboost as xgb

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
        self.model = xgb.XGBClassifier()
        self.model.load_model(str(self.model_path))
        with open(self.le_path, "rb") as f:
            self.le = pickle.load(f)
        if self.summary_path.exists():
            with open(self.summary_path, encoding="utf-8") as f:
                self.summary = json.load(f)

        self.threshold = float(self.summary.get("decision_threshold", DEFAULT_DECISION_THRESHOLD))
        self.base_rate = float(self.summary.get("split", {}).get("train_viral_rate", 1 - VIRAL_QUANTILE))
        fb = self.summary.get("channel_fallback", {})
        self.fallback_views = float(fb.get("avg_views", 0.0))
        self.fallback_engagement = float(fb.get("avg_engagement", 0.0))

    @property
    def categories(self) -> list[str]:
        return [str(c) for c in self.le.classes_]

    # ── Encoding ───────────────────────────────────────────────────────────
    def _encode_category(self, category: str) -> int:
        if category not in self.categories:
            raise ValueError(f"Unknown category '{category}'. Expected one of: {self.categories}")
        return int(self.le.transform([category])[0])

    def _encode_input(self, data: dict) -> pd.DataFrame:
        """Turn one request dict into a single-row feature frame (model column order)."""
        hour    = int(data.get("publish_hour", 15))
        weekday = int(data.get("publish_weekday", 2))
        count   = int(data.get("channel_trending_count", 0))
        if not 0 <= hour <= 23:
            raise ValueError("publish_hour must be 0-23")
        if not 0 <= weekday <= 6:
            raise ValueError("publish_weekday must be 0-6 (0 = Monday)")
        if count < 0:
            raise ValueError("channel_trending_count must be >= 0")

        # A channel with no earlier trending videos gets the platform average,
        # exactly as in training (src/features.py::add_channel_history_features).
        avg_views = data.get("channel_avg_views")
        avg_eng   = data.get("channel_avg_engagement")
        if count == 0 or avg_views is None:
            avg_views = self.fallback_views
        if count == 0 or avg_eng is None:
            avg_eng = self.fallback_engagement

        row = {
            "tag_count":              int(data.get("tag_count", 10)),
            "publish_hour":           hour,
            "publish_weekday":        weekday,
            "is_weekend":             int(weekday >= 5),
            "is_peak_hour":           int(PEAK_HOURS_UTC[0] <= hour <= PEAK_HOURS_UTC[1]),
            "has_no_comments":        int(bool(data.get("has_no_comments", 0))),
            "has_no_ratings":         int(bool(data.get("has_no_ratings", 0))),
            "channel_trending_count": count,
            "channel_avg_views":      float(avg_views),
            "channel_avg_engagement": float(avg_eng),
            "is_power_creator":       int(count >= POWER_CREATOR_MIN_VIDEOS),
            "category_encoded":       self._encode_category(data.get("category", "Entertainment")),
        }
        return pd.DataFrame([row])[PRE_PUBLISH_FEATURES]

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
        proba = float(self.model.predict_proba(X)[0, 1])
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
        probas = self.model.predict_proba(X)[:, 1]
        return [{
            "viral_probability": round(float(p), 4),
            "viral_prediction":  int(p >= self.threshold),
            "likelihood_tier":   self._likelihood_tier(float(p)),
            "lift_vs_base_rate": round(float(p) / self.base_rate, 2) if self.base_rate else None,
            "threshold_used":    self.threshold,
        } for p in probas]

    def get_feature_importance(self) -> dict:
        """XGBoost gain importance, normalised to sum to 1."""
        importance = self.model.get_booster().get_score(importance_type="gain")
        total = sum(importance.values()) or 1.0
        return {k: round(v / total, 4) for k, v in sorted(importance.items(), key=lambda x: -x[1])}
