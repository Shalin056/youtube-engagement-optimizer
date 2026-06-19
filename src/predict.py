"""
predict.py — Inference Module
==============================
Loads the trained XGBoost model and provides a clean
prediction interface for single videos and batches.

Used by the FastAPI server and can be imported standalone.

Usage:
    from src.predict import ViralPredictor
    predictor = ViralPredictor()
    result = predictor.predict_single({...})
"""

import pickle
import warnings
from pathlib import Path
import sys

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import MODEL_PATH, LE_PATH, PRE_PUBLISH_FEATURES, VIRAL_SCORE_THRESHOLD


class ViralPredictor:
    """
    Loads trained XGBoost model and LabelEncoder for inference.
    Handles input validation, encoding, and probability output.
    """

    def __init__(self):
        self.model = None
        self.le    = None
        self._load()

    def _load(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Run `python src/train.py` first."
            )
        self.model = xgb.XGBClassifier()
        self.model.load_model(str(MODEL_PATH))

        if LE_PATH.exists():
            with open(str(LE_PATH), "rb") as f:
                self.le = pickle.load(f)

    def _encode_input(self, data: dict) -> pd.DataFrame:
        """Validate and encode a single video's pre-publish features."""
        row = {
            "tag_count":               int(data.get("tag_count", 10)),
            "publish_hour":            int(data.get("publish_hour", 15)),
            "publish_weekday":         int(data.get("publish_weekday", 2)),
            "publish_month":           int(data.get("publish_month", 3)),
            "is_weekend":              int(data.get("is_weekend", 0)),
            "is_peak_hour":            int(data.get("is_peak_hour", 0)),
            "has_no_comments":         int(data.get("has_no_comments", 0)),
            "has_no_ratings":          int(data.get("has_no_ratings", 0)),
            "channel_trending_count":  int(data.get("channel_trending_count", 1)),
            "channel_avg_views":       float(data.get("channel_avg_views", 500_000)),
            "channel_avg_engagement":  float(data.get("channel_avg_engagement", 0.04)),
            "is_power_creator":        int(data.get("is_power_creator", 0)),
            "category_encoded":        self._encode_category(data.get("category", "Entertainment")),
        }
        return pd.DataFrame([row])[PRE_PUBLISH_FEATURES]

    def _encode_category(self, category: str) -> int:
        """Encode category string to integer using fitted LabelEncoder."""
        if self.le is None:
            fallback = {
                "Comedy": 0, "Education": 1, "Entertainment": 2,
                "Film & Animation": 3, "Gaming": 4, "How-to & Style": 5,
                "Music": 6, "News & Politics": 7, "People & Blogs": 8,
                "Science & Technology": 9, "Sports": 10, "Travel & Events": 11,
            }
            return fallback.get(category, 2)
        try:
            return int(self.le.transform([category])[0])
        except ValueError:
            return int(self.le.transform(["Entertainment"])[0])

    def predict_single(self, data: dict) -> dict:
        """
        Predict viral probability for a single video.

        Args:
            data: dict with pre-publish feature values

        Returns:
            dict with viral_probability, viral_prediction, confidence_tier
        """
        X = self._encode_input(data)
        proba = float(self.model.predict_proba(X)[0, 1])
        pred  = int(proba >= VIRAL_SCORE_THRESHOLD)

        tier = (
            "Very High"  if proba >= 0.75 else
            "High"       if proba >= 0.60 else
            "Moderate"   if proba >= 0.45 else
            "Low"        if proba >= 0.30 else
            "Very Low"
        )

        return {
            "viral_probability":  round(proba, 4),
            "viral_prediction":   pred,
            "confidence_tier":    tier,
            "threshold_used":     VIRAL_SCORE_THRESHOLD,
            "features_used":      PRE_PUBLISH_FEATURES,
        }

    def predict_batch(self, records: list[dict]) -> list[dict]:
        """Predict viral probability for a batch of videos."""
        return [self.predict_single(r) for r in records]

    def get_feature_importance(self) -> dict:
        """Return XGBoost gain-based feature importance."""
        importance = self.model.get_booster().get_score(importance_type="gain")
        total = sum(importance.values())
        return {k: round(v / total, 4) for k, v in sorted(
            importance.items(), key=lambda x: -x[1]
        )}
