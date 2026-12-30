"""
api/server.py — FastAPI Model Serving
======================================
REST API for the YouTube viral prediction model.

Run:
    uvicorn api.server:app --reload --port 8000

Endpoints:
    GET  /               -> health check
    GET  /model/info     -> model metadata, test metrics, feature importance
    POST /predict        -> single video prediction
    POST /predict/batch  -> batch prediction (up to 100 videos)
    GET  /docs           -> auto-generated Swagger UI

is_weekend, is_peak_hour and is_power_creator are NOT request fields: they are
derived from publish_weekday, publish_hour and channel_trending_60d.

Channel history: send `publish_time` + `channel_videos` (dated videos) to get the
same channel features as training. The channel_* summary fields still work but are
an approximation, because one typical value has no dates.
"""

import sys
from datetime import date, datetime
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import PRE_PUBLISH_FEATURES
from src.predict import ViralPredictor

app = FastAPI(
    title="YouTube Viral Prediction API",
    description=(
        "Estimates the probability that a YouTube trending video reaches the "
        "top 25% of views among videos trending in the same month, using only "
        "information known before publishing. "
        "Metrics for the current model are served at /model/info."
    ),
    version="2.1.0",
)

_predictor: Optional[ViralPredictor] = None


def get_predictor() -> ViralPredictor:
    """Load the model on first use (so importing the app never needs artifacts)."""
    global _predictor
    if _predictor is None:
        try:
            _predictor = ViralPredictor()
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))
    return _predictor


# ── Schemas ───────────────────────────────────────────────────────────────

class ChannelVideo(BaseModel):
    """One earlier trending video of the channel, with its FIRST trending day's numbers."""

    trending_date: date = Field(..., description="First day on the trending list (YYYY-MM-DD, UTC)")
    views: int = Field(..., ge=0)
    likes: int = Field(..., ge=0)
    comment_count: int = Field(..., ge=0)


class VideoFeatures(BaseModel):
    """Pre-publish information about one video."""

    category: str = Field(default="Entertainment", examples=["Music", "Gaming"],
                          description="Video category (see /model/info for the valid list)")
    tag_count: int = Field(default=10, ge=0, le=500, description="Number of tags")
    publish_hour: int = Field(default=15, ge=0, le=23, description="Publish hour, UTC (0-23)")
    publish_weekday: int = Field(default=2, ge=0, le=6, description="0 = Monday ... 6 = Sunday")
    publish_time: Optional[datetime] = Field(
        default=None,
        description="Exact publish time (UTC if no offset). Replaces publish_hour and "
                    "publish_weekday. Required with channel_videos.")
    has_no_comments: bool = Field(default=False, description="Comments will be disabled")
    has_no_ratings: bool = Field(default=False, description="Ratings will be disabled")
    channel_videos: Optional[list[ChannelVideo]] = Field(
        default=None, max_length=1000,
        description="Recommended: the channel's earlier trending videos (empty list = new channel). "
                    "Channel features are then computed exactly as in training; videos not yet known "
                    "at publish_time are ignored. Don't combine with the channel_* fields below.")
    channel_trending_count: int = Field(
        default=0, ge=0,
        description="How many of the channel's earlier videos trended (0 = new channel)")
    channel_trending_60d: Optional[int] = Field(
        default=None, ge=0,
        description="How many of those trended in the last 60 days (defaults to "
                    "channel_trending_count). 5 or more = power creator.")
    channel_avg_views: Optional[float] = Field(
        default=None, ge=0,
        description="Typical (median) first-day views of those earlier videos. Approximation: "
                    "it has no dates, so it is compared with the average level channel "
                    "histories were measured against. Ignored when "
                    "channel_trending_count is 0 (treated as platform level, as in training).")
    channel_avg_engagement: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Mean engagement rate of those earlier videos. Same fallback rule.")


class PredictionResponse(BaseModel):
    viral_probability: float
    viral_prediction:  int
    likelihood_tier:   str
    lift_vs_base_rate: Optional[float]
    threshold_used:    float
    interpretation:    str


class BatchRequest(BaseModel):
    videos: list[VideoFeatures] = Field(..., min_length=1, max_length=100,
                                        description="1 to 100 videos to score")


class BatchResponse(BaseModel):
    count:       int
    predictions: list[PredictionResponse]


def _to_response(r: dict) -> PredictionResponse:
    p = r["viral_probability"]
    interp = (f"{p:.1%} estimated chance of reaching the top 25% of its month's trending videos "
              f"({r['lift_vs_base_rate']}x the base rate; tier: {r['likelihood_tier']}).")
    return PredictionResponse(**r, interpretation=interp)


# ── Endpoints ─────────────────────────────────────────────────────────────

@app.get("/", tags=["health"])
def health_check():
    return {"status": "healthy", "service": "YouTube Viral Prediction API", "version": app.version}


@app.get("/model/info", tags=["model"])
def model_info():
    """Model metadata and the metrics saved by the last training run."""
    predictor = get_predictor()
    s = predictor.summary
    deployed = predictor.model_name
    return {
        "model":            deployed,
        "task":             "Binary classification: will a trending video reach the top 25% of views among videos trending in the same month?",
        "target": s.get("split", {}).get("target"),
        "split":            s.get("split", {}),
        "test_metrics":     s.get("models", {}).get(deployed, {}),
        "category_baseline": s.get("category_baseline"),
        "selection":        s.get("selection", {}),
        "calibration":      s.get("calibration", {}),
        "calibration_shifted": s.get("calibration_shifted", {}),
        "prior_shift":      s.get("prior_shift", {}),
        "decision_threshold": predictor.threshold,
        "decision_threshold_method": s.get("decision_threshold_method"),
        "training_dataset": s.get("dataset", {}),
        "categories":       predictor.categories,
        "features":         list(PRE_PUBLISH_FEATURES),
        "feature_importance_shap": predictor.get_feature_importance(),
        "top_features_shap": s.get("top_features", []),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict_single(video: VideoFeatures):
    """Score one video. Unknown categories return HTTP 422."""
    predictor = get_predictor()
    try:
        return _to_response(predictor.predict_single(video.model_dump()))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(request: BatchRequest):
    """Score up to 100 videos in one call."""
    predictor = get_predictor()
    try:
        results = predictor.predict_batch([v.model_dump() for v in request.videos])
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return BatchResponse(count=len(results), predictions=[_to_response(r) for r in results])
