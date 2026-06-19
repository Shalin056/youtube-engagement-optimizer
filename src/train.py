"""
train.py — Model Training & Persistence Script
===============================================
Trains XGBoost, Random Forest, and Logistic Regression
on the viral prediction task, then saves the best model.

Run:
    python src/train.py

Outputs:
    models/xgboost_viral.json
    models/label_encoder.pkl
    data/pipeline_summary.json
"""

import sys, json, pickle, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import shap

from src.config import (
    RAW_CSV, MODEL_PATH, LE_PATH, DATA_DIR,
    PRE_PUBLISH_FEATURES, XGBOOST_PARAMS, RF_PARAMS, LR_PARAMS,
    RANDOM_SEED, TEST_SIZE, VIRAL_QUANTILE,
)
from src.features import engineer_features, build_nlp_features, add_target, get_feature_matrix


def load_data() -> pd.DataFrame:
    """Load dataset — prefers real Kaggle CSV, falls back to calibrated."""
    kaggle = Path(str(RAW_CSV).replace("youtube_trending.csv", "USvideos.csv"))
    if kaggle.exists():
        print(f"Loading real Kaggle dataset: {kaggle}")
        from data_loader import generate_dataset
        import json as _json
        df = pd.read_csv(kaggle)
        cat_json = Path(str(kaggle).replace("USvideos.csv", "US_category_id.json"))
        if cat_json.exists():
            with open(cat_json) as f:
                cat_data = _json.load(f)
            cat_map = {int(x["id"]): x["snippet"]["title"] for x in cat_data["items"]}
            df["category"] = df["category_id"].map(cat_map)
    else:
        print(f"Using calibrated dataset: {RAW_CSV}")
        df = pd.read_csv(RAW_CSV, parse_dates=["publish_time"])
    return df


def train() -> dict:
    print("=" * 60)
    print("  YouTube Viral Prediction — Training Pipeline")
    print("=" * 60)

    # ── Data ─────────────────────────────────────────────────────────
    df = load_data()
    print(f"\nDataset: {df.shape[0]:,} rows × {df.shape[1]} columns")

    df, le = engineer_features(df)
    df = build_nlp_features(df)
    df = add_target(df, VIRAL_QUANTILE)

    print(f"Viral rate: {df['viral'].mean():.3f} (top {1-VIRAL_QUANTILE:.0%} by views)")

    FEATURES = PRE_PUBLISH_FEATURES
    X = get_feature_matrix(df, FEATURES)
    y = df["viral"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # ── Models ───────────────────────────────────────────────────────
    models = {
        "Logistic Regression": LogisticRegression(**LR_PARAMS),
        "Random Forest":       RandomForestClassifier(**RF_PARAMS),
        "XGBoost":             xgb.XGBClassifier(**XGBOOST_PARAMS),
    }

    cv    = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    results = {}

    print("\nTraining models:")
    for name, model in models.items():
        model.fit(X_train, y_train)
        proba     = model.predict_proba(X_test)[:, 1]
        pred      = model.predict(X_test)
        auc       = roc_auc_score(y_test, proba)
        ap        = average_precision_score(y_test, proba)
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)

        results[name] = {
            "auc":     round(auc, 4),
            "ap":      round(ap, 4),
            "cv_mean": round(float(cv_scores.mean()), 4),
            "cv_std":  round(float(cv_scores.std()),  4),
        }
        print(f"  {name:<25}  AUC={auc:.4f}  CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}")

        if name == "XGBoost":
            print(f"\n  Classification Report (XGBoost):")
            print(classification_report(y_test, pred, target_names=["Non-Viral", "Viral"]))

    # ── Save best model ───────────────────────────────────────────────
    best_model = models["XGBoost"]
    MODEL_PATH.parent.mkdir(exist_ok=True)
    best_model.save_model(str(MODEL_PATH))
    print(f"Model saved → {MODEL_PATH}")

    with open(str(LE_PATH), "wb") as f:
        pickle.dump(le, f)
    print(f"LabelEncoder saved → {LE_PATH}")

    # ── SHAP ─────────────────────────────────────────────────────────
    explainer   = shap.TreeExplainer(best_model)
    X_samp      = X_test.sample(min(1000, len(X_test)), random_state=RANDOM_SEED)
    shap_vals   = explainer.shap_values(X_samp)
    shap_mean   = np.abs(shap_vals).mean(axis=0)
    shap_df     = pd.DataFrame({"feature": FEATURES, "shap_importance": shap_mean})
    shap_df     = shap_df.sort_values("shap_importance", ascending=False)
    shap_df.to_csv(DATA_DIR / "shap_importance.csv", index=False)
    print(f"\nTop 5 SHAP features:")
    print(shap_df.head(5).to_string(index=False))

    # ── Summary JSON ─────────────────────────────────────────────────
    summary = {
        "dataset": {
            "n_rows":       int(len(df)),
            "n_features":   len(FEATURES),
            "viral_rate":   round(float(df["viral"].mean()), 4),
            "date_range":   f"{df['publish_time'].min().date()} to {df['publish_time'].max().date()}",
            "n_categories": int(df["category"].nunique()),
            "n_channels":   int(df["channel_title"].nunique()),
        },
        "models":      results,
        "top_features": shap_df.head(5)["feature"].tolist(),
        "model_path":  str(MODEL_PATH),
    }

    with open(DATA_DIR / "pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved → {DATA_DIR / 'pipeline_summary.json'}")
    print("\n" + "=" * 60)
    print("  Training complete.")
    print("=" * 60)

    return summary


if __name__ == "__main__":
    train()
