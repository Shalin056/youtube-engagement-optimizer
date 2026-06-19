"""
api/server.py — FastAPI Model Serving
======================================
RESTful API for the YouTube viral prediction model.
Provides endpoints for single prediction, batch prediction,
model info, and health check.

Run:
    uvicorn api.server:app --reload --port 8000

Endpoints:
    GET  /                  → health check
    GET  /model/info        → model metadata + feature importance
    POST /predict           → single video prediction
    POST /predict/batch     → batch prediction (up to 100 videos)
    GET  /docs              → auto-generated Swagger UI
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from typing import Optional
import json

from src.config import DATA_DIR, CATEGORIES, VIRAL_SCORE_THRESHOLD
from src.predict import ViralPredictor

app = FastAPI(
    title="YouTube Viral Prediction API",
    description=(
        "Predicts whether a YouTube video will go viral (top-quartile views) "
        "using only pre-publish features. Built on XGBoost with AUC = 0.771."
    ),
    version="1.0.0",
    contact={"name": "Shalin", "url": "https://github.com"},
)

# Lazy-load predictor on first request
_predictor: Optional[ViralPredictor] = None

def get_predictor() -> ViralPredictor:
    global _predictor
    if _predictor is None:
        _predictor = ViralPredictor()
    return _predictor


# ── Request / Response schemas ────────────────────────────────────────────

class VideoFeatures(BaseModel):
    """Pre-publish features for a YouTube video."""

    category: str = Field(
        default="Entertainment",
        description=f"Video category. One of: {CATEGORIES}",
        examples=["Music", "Gaming", "Entertainment"],
    )
    tag_count: int = Field(
        default=10, ge=0, le=75,
        description="Number of tags (0–75)",
    )
    publish_hour: int = Field(
        default=15, ge=0, le=23,
        description="Hour of day to publish (UTC, 0–23)",
    )
    publish_weekday: int = Field(
        default=2, ge=0, le=6,
        description="Day of week (0=Monday, 6=Sunday)",
    )
    publish_month: int = Field(
        default=3, ge=1, le=12,
        description="Month of year (1–12)",
    )
    is_weekend: int = Field(
        default=0, ge=0, le=1,
        description="1 if publishing on weekend",
    )
    is_peak_hour: int = Field(
        default=0, ge=0, le=1,
        description="1 if publishing between 14–17h UTC (peak window)",
    )
    has_no_comments: int = Field(
        default=0, ge=0, le=1,
        description="1 if comments will be disabled",
    )
    has_no_ratings: int = Field(
        default=0, ge=0, le=1,
        description="1 if ratings will be disabled",
    )
    channel_trending_count: int = Field(
        default=1, ge=1,
        description="Number of times this channel has previously trended",
    )
    channel_avg_views: float = Field(
        default=500_000.0, ge=0,
        description="Channel's historical average views per video",
    )
    channel_avg_engagement: float = Field(
        default=0.04, ge=0.0, le=1.0,
        description="Channel's historical average engagement rate",
    )
    is_power_creator: int = Field(
        default=0, ge=0, le=1,
        description="1 if channel has 5+ previous trending videos",
    )

    @field_validator("category")
    @classmethod
    def validate_category(cls, v):
        if v not in CATEGORIES:
            raise ValueError(f"category must be one of {CATEGORIES}")
        return v


class PredictionResponse(BaseModel):
    viral_probability: float
    viral_prediction:  int
    confidence_tier:   str
    threshold_used:    float
    interpretation:    str


class BatchRequest(BaseModel):
    videos: list[VideoFeatures] = Field(
        ..., max_length=100,
        description="List of up to 100 videos to score",
    )


class BatchResponse(BaseModel):
    count:       int
    predictions: list[PredictionResponse]


# ── Endpoints ─────────────────────────────────────────────────────────────

@app.get("/", tags=["health"])
def health_check():
    """Health check endpoint."""
    return {
        "status":  "healthy",
        "service": "YouTube Viral Prediction API",
        "version": "1.0.0",
    }


@app.get("/model/info", tags=["model"])
def model_info():
    """Return model metadata, performance metrics, and feature importance."""
    predictor = get_predictor()

    # Load saved metrics
    summary_path = DATA_DIR / "pipeline_summary.json"
    metrics = {}
    if summary_path.exists():
        with open(summary_path) as f:
            metrics = json.load(f)

    return {
        "model":            "XGBoost",
        "task":             "Binary classification — viral video prediction",
        "target":           "Top-quartile views (≥75th percentile)",
        "auc_test":         metrics.get("models", {}).get("XGBoost", {}).get("auc", "N/A"),
        "cv_mean":          metrics.get("models", {}).get("XGBoost", {}).get("cv_mean", "N/A"),
        "feature_count":    len(predictor.model.feature_names_in_) if hasattr(predictor.model, "feature_names_in_") else 13,
        "feature_importance": predictor.get_feature_importance(),
        "training_dataset": metrics.get("dataset", {}),
        "top_features":     metrics.get("top_features", []),
        "threshold":        VIRAL_SCORE_THRESHOLD,
    }


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict_single(video: VideoFeatures):
    """
    Predict viral probability for a single YouTube video.

    Returns a probability score (0–1), binary prediction, and confidence tier.
    Uses only pre-publish features — no likes or views required.
    """
    predictor = get_predictor()

    try:
        result = predictor.predict_single(video.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    prob = result["viral_probability"]
    interpretation = (
        f"This video has a {prob:.1%} probability of reaching the top 25% "
        f"of views on the platform. Confidence: {result['confidence_tier']}."
    )

    return PredictionResponse(
        viral_probability=prob,
        viral_prediction=result["viral_prediction"],
        confidence_tier=result["confidence_tier"],
        threshold_used=VIRAL_SCORE_THRESHOLD,
        interpretation=interpretation,
    )


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(request: BatchRequest):
    """
    Predict viral probability for a batch of up to 100 videos.
    """
    predictor = get_predictor()

    try:
        raw_results = predictor.predict_batch([v.model_dump() for v in request.videos])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    responses = []
    for r in raw_results:
        prob = r["viral_probability"]
        responses.append(PredictionResponse(
            viral_probability=prob,
            viral_prediction=r["viral_prediction"],
            confidence_tier=r["confidence_tier"],
            threshold_used=VIRAL_SCORE_THRESHOLD,
            interpretation=f"{prob:.1%} viral probability ({r['confidence_tier']} confidence).",
        ))

    return BatchResponse(count=len(responses), predictions=responses)
