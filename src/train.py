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
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.base import clone
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import shap

from src.config import (
    RAW_CSV, MODEL_PATH, LE_PATH, SCALER_PATH, DATA_DIR,
    PRE_PUBLISH_FEATURES, XGBOOST_PARAMS, RF_PARAMS, LR_PARAMS,
    RANDOM_SEED, TEST_SIZE, VIRAL_QUANTILE,
)
from src.features import (
    engineer_features, build_nlp_features, add_target, get_feature_matrix,
    compute_channel_stats, apply_channel_stats,
)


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


def cross_val_leakfree(df_train_full, model, features, target_col, cv, scale=False):
    """
    Stratified CV AUC that recomputes channel stats (and, when `scale=True`,
    the feature scaler) from each fold's training rows only.

    Plain sklearn `cross_val_score` can't be used here: the feature matrix
    already has channel_avg_views/channel_avg_engagement baked in, and if
    those were computed once over the whole training set, every fold's
    validation rows would still be leaking their own channel stats (and,
    for singleton channels, their own views) into the score. Recomputing
    per fold from `clone(model)` mirrors exactly what happens at the real
    train/test boundary.
    """
    scores = []
    y_full = df_train_full[target_col]
    for tr_idx, va_idx in cv.split(df_train_full, y_full):
        fold_train = df_train_full.iloc[tr_idx]
        fold_val   = df_train_full.iloc[va_idx]

        stats      = compute_channel_stats(fold_train)
        fold_train = apply_channel_stats(fold_train, stats)
        fold_val   = apply_channel_stats(fold_val, stats)

        X_tr, y_tr = get_feature_matrix(fold_train, features), fold_train[target_col]
        X_va, y_va = get_feature_matrix(fold_val, features),   fold_val[target_col]

        if scale:
            scaler = StandardScaler().fit(X_tr)
            X_tr = pd.DataFrame(scaler.transform(X_tr), columns=features, index=X_tr.index)
            X_va = pd.DataFrame(scaler.transform(X_va), columns=features, index=X_va.index)

        fold_model = clone(model)
        fold_model.fit(X_tr, y_tr)
        proba = fold_model.predict_proba(X_va)[:, 1]
        scores.append(roc_auc_score(y_va, proba))

    return np.array(scores)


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

    # Split the raw rows FIRST, then derive channel authority stats from the
    # training rows only and apply them to both splits. Computing
    # channel_avg_views etc. before the split (on the whole dataset) would
    # let each row's own `views` leak into its own feature — see features.py.
    # `df_train_raw` (no channel columns yet) is kept separately for CV below,
    # since cross_val_leakfree needs to redo this merge per fold itself.
    df_train_raw, df_test_raw = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=df["viral"]
    )
    channel_stats = compute_channel_stats(df_train_raw)
    df_train = apply_channel_stats(df_train_raw, channel_stats)
    df_test  = apply_channel_stats(df_test_raw,  channel_stats)

    X_train, y_train = get_feature_matrix(df_train, FEATURES), df_train["viral"]
    X_test,  y_test  = get_feature_matrix(df_test,  FEATURES),  df_test["viral"]
    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # Logistic Regression is scale-sensitive (channel_avg_views ~10^5-10^6 vs.
    # 0/1 flags); Random Forest and XGBoost are tree-based and scale-invariant,
    # so only LR gets the scaled matrices — otherwise the model comparison
    # unfairly penalizes LR for a missing preprocessing step, not linearity.
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=FEATURES, index=X_train.index)
    X_test_scaled  = pd.DataFrame(scaler.transform(X_test),  columns=FEATURES, index=X_test.index)

    # ── Models ───────────────────────────────────────────────────────
    models = {
        "Logistic Regression": (LogisticRegression(**LR_PARAMS), True),
        "Random Forest":       (RandomForestClassifier(**RF_PARAMS), False),
        "XGBoost":             (xgb.XGBClassifier(**XGBOOST_PARAMS), False),
    }

    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    results = {}

    print("\nTraining models:")
    for name, (model, needs_scaling) in models.items():
        Xtr = X_train_scaled if needs_scaling else X_train
        Xte = X_test_scaled  if needs_scaling else X_test

        model.fit(Xtr, y_train)
        proba = model.predict_proba(Xte)[:, 1]
        pred  = model.predict(Xte)
        auc   = roc_auc_score(y_test, proba)
        ap    = average_precision_score(y_test, proba)

        cv_scores = cross_val_leakfree(df_train_raw, model, FEATURES, "viral", cv, scale=needs_scaling)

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
    best_model = models["XGBoost"][0]
    MODEL_PATH.parent.mkdir(exist_ok=True)
    best_model.save_model(str(MODEL_PATH))
    print(f"Model saved -> {MODEL_PATH}")

    with open(str(LE_PATH), "wb") as f:
        pickle.dump(le, f)
    print(f"LabelEncoder saved -> {LE_PATH}")

    with open(str(SCALER_PATH), "wb") as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved -> {SCALER_PATH}")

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
    print(f"\nSummary saved -> {DATA_DIR / 'pipeline_summary.json'}")
    print("\n" + "=" * 60)
    print("  Training complete.")
    print("=" * 60)

    return summary


if __name__ == "__main__":
    train()
