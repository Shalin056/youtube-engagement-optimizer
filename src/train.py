"""
train.py — Model Training & Persistence Script
===============================================
Trains Logistic Regression, Random Forest and XGBoost on the viral
prediction task with a leak-free, time-aware protocol, then saves the
deployed model (XGBoost) and a single pipeline summary.

Protocol
    1. Per-row features + channel-history features (each video only sees
       its channel's EARLIER videos — src/features.py).
    2. Time-based split: earliest 80% of videos = train, latest 20% = test.
    3. Target: viral = top 25% of views among videos that first trended in
       the same month (cohort-relative, which removes the drift in how long
       videos stay on the trending list). Cutoffs are computed separately
       inside the training and test frames, so test outcomes never shape
       training labels.
    4. Model selection diagnostics with TimeSeriesSplit inside the training
       period (always train on the past, validate on the future).
    5. Decision threshold tuned for F1 on those out-of-fold predictions —
       the test set is never used for any choice.

Run:
    python src/train.py

Outputs:
    models/xgboost_viral.json
    models/label_encoder.pkl
    data/shap_importance.csv
    data/pipeline_summary.json   (the only writer of this file)
"""

import sys, json, pickle, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score, recall_score, f1_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb
import shap

from src.config import (
    ROOT, RAW_CSV, KAGGLE_CSV, KAGGLE_JSON, MODEL_PATH, LE_PATH, SUMMARY_PATH, SHAP_PATH,
    PRE_PUBLISH_FEATURES, XGBOOST_PARAMS, RF_PARAMS, LR_PARAMS, DEPLOYED_MODEL,
    RANDOM_SEED, TEST_SIZE, VIRAL_QUANTILE, CV_SPLITS, DEFAULT_DECISION_THRESHOLD,
)
from src.features import (
    engineer_features, build_nlp_features, add_channel_history_features,
    add_cohort_target, time_split, get_feature_matrix,
)


# ── Data ──────────────────────────────────────────────────────────────────

def load_data(kaggle_csv=KAGGLE_CSV, kaggle_json=KAGGLE_JSON, raw_csv=RAW_CSV,
              verbose=True):
    """
    Load the dataset. Uses the real Kaggle file if it is present in data/,
    otherwise the synthetic CSV (generated on the fly if missing).
    Returns (df, source_label).
    """
    from data_loader import generate_dataset, load_kaggle_dataset

    if Path(kaggle_csv).exists():
        if verbose:
            print(f"Loading real Kaggle dataset: {kaggle_csv}")
        return load_kaggle_dataset(kaggle_csv, kaggle_json), "kaggle"

    if not Path(raw_csv).exists():
        if verbose:
            print(f"{raw_csv} not found - generating the synthetic dataset")
        df = generate_dataset()
        Path(raw_csv).parent.mkdir(exist_ok=True)
        df.to_csv(raw_csv, index=False)
    elif verbose:
        print(f"Using calibrated synthetic dataset: {raw_csv}")
    return pd.read_csv(raw_csv, parse_dates=["publish_time"]), "synthetic"


def build_features(df: pd.DataFrame):
    """Per-row features + tag proxies + causal channel history. Returns (df, le)."""
    df, le = engineer_features(df)
    df = build_nlp_features(df)
    df = add_channel_history_features(df)
    return df, le


def split_and_label(df: pd.DataFrame, test_size=TEST_SIZE, quantile=VIRAL_QUANTILE):
    """
    Time split, then label each side with cohort-relative cutoffs computed
    from that side's own rows. Returns (train, test, train_cutoffs, test_cutoffs).
    """
    df_train, df_test = time_split(df, test_size=test_size)
    df_train, train_cut = add_cohort_target(df_train, quantile=quantile)
    df_test, test_cut = add_cohort_target(df_test, quantile=quantile)
    return df_train, df_test, train_cut, test_cut


# ── Models & evaluation ───────────────────────────────────────────────────

def make_models(features=PRE_PUBLISH_FEATURES) -> dict:
    """
    The three candidates. LR is a Pipeline so its preprocessing is refit inside
    every CV fold: category is one-hot encoded (a linear model cannot use an
    arbitrary label-encoded integer) and the remaining columns are standardised.
    """
    numeric = [f for f in features if f != "category_encoded"]
    lr_prep = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), ["category_encoded"]),
        ("numeric",  StandardScaler(), numeric),
    ])
    return {
        "Logistic Regression": Pipeline([
            ("prep",  lr_prep),
            ("model", LogisticRegression(**LR_PARAMS)),
        ]),
        "Random Forest": RandomForestClassifier(**RF_PARAMS),
        "XGBoost":       xgb.XGBClassifier(**XGBOOST_PARAMS),
    }


def time_series_cv(model, X: pd.DataFrame, y: pd.Series, n_splits=CV_SPLITS):
    """
    Forward-chaining CV on time-ordered data: each fold trains on the past and
    validates on the next block. Returns (fold AUCs, out-of-fold y, out-of-fold proba).
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    aucs, oof_y, oof_p = [], [], []
    for tr_idx, va_idx in tscv.split(X):
        m = clone(model)
        m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        p = m.predict_proba(X.iloc[va_idx])[:, 1]
        aucs.append(roc_auc_score(y.iloc[va_idx], p))
        oof_y.append(y.iloc[va_idx].to_numpy())
        oof_p.append(p)
    return np.array(aucs), np.concatenate(oof_y), np.concatenate(oof_p)


def tune_threshold(y_true, proba) -> float:
    """Probability cutoff that maximises F1 (chosen on out-of-fold predictions only)."""
    grid = np.round(np.arange(0.05, 0.951, 0.005), 3)
    f1s = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def metrics_at(y_true, proba, threshold, views=None) -> dict:
    """Classification + business metrics for one decision threshold."""
    pred = (proba >= threshold).astype(int)
    out = {
        "threshold": round(float(threshold), 3),
        "flagged":   int(pred.sum()),
        "true_positives": int(((pred == 1) & (y_true == 1)).sum()),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_true, pred, zero_division=0)), 4),
    }
    base_rate = float(np.mean(y_true))
    out["precision_lift_vs_random"] = round(out["precision"] / base_rate, 2) if base_rate else None
    if views is not None and pred.sum() > 0:
        views = np.asarray(views)
        out["median_views_flagged"]  = float(np.median(views[pred == 1]))
        out["median_views_all_test"] = float(np.median(views))
    return out


def _relative(path: Path) -> str:
    """Repo-relative path for the summary (absolute if outside the repo)."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


# ── Pipeline ──────────────────────────────────────────────────────────────

def run_pipeline(verbose: bool = True, raw: pd.DataFrame = None, source: str = None) -> dict:
    """
    Run everything except saving. Returns a dict used by save_artifacts and
    notebook 04. Pass `raw` (RAW_COLUMNS schema) to train on a given frame
    instead of loading from disk (used by the tests).
    """
    log = print if verbose else (lambda *a, **k: None)

    if raw is None:
        df, source = load_data(verbose=verbose)
    else:
        df, source = raw.copy(), source or "provided"
    log(f"\nDataset: {len(df):,} rows x {df.shape[1]} columns ({source})")

    df, le = build_features(df)
    df_train, df_test, train_cut, test_cut = split_and_label(df)
    FEATURES = PRE_PUBLISH_FEATURES

    X_train, y_train = get_feature_matrix(df_train, FEATURES), df_train["viral"]
    X_test,  y_test  = get_feature_matrix(df_test,  FEATURES), df_test["viral"]

    log(f"Time split: train {len(df_train):,} videos "
        f"({df_train['publish_time'].min().date()} to {df_train['publish_time'].max().date()}) | "
        f"test {len(df_test):,} ({df_test['publish_time'].min().date()} to {df_test['publish_time'].max().date()})")
    log(f"Viral = top 25% of its trending-month cohort | train cutoffs "
        f"{train_cut.min():,.0f}-{train_cut.max():,.0f} views | "
        f"viral rate train {y_train.mean():.3f}, test {y_test.mean():.3f}")

    models, results, oof = make_models(FEATURES), {}, {}
    log("\nTraining models (CV = TimeSeriesSplit inside the training period):")
    for name, model in models.items():
        cv_aucs, oof_y, oof_p = time_series_cv(model, X_train, y_train)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "model":   model,
            "proba":   proba,
            "auc":     float(roc_auc_score(y_test, proba)),
            "ap":      float(average_precision_score(y_test, proba)),
            "cv_aucs": cv_aucs,
            "cv_mean": float(cv_aucs.mean()),
            "cv_std":  float(cv_aucs.std()),
        }
        oof[name] = (oof_y, oof_p)
        log(f"  {name:<22} test AUC={results[name]['auc']:.4f}  AP={results[name]['ap']:.4f}  "
            f"CV AUC={cv_aucs.mean():.4f} +/- {cv_aucs.std():.4f}")

    # Reference point: predict with the training-period viral rate of the
    # video's category alone. Shows how much the other features add.
    cat_rate = df_train.groupby("category")["viral"].mean()
    base_p = df_test["category"].map(cat_rate).fillna(y_train.mean())
    baseline_auc = float(roc_auc_score(y_test, base_p))
    log(f"  {'Category-rate baseline':<22} test AUC={baseline_auc:.4f}")

    best_by_cv = max(results, key=lambda n: results[n]["cv_mean"])
    deployed = results[DEPLOYED_MODEL]

    tuned = tune_threshold(*oof[DEPLOYED_MODEL])
    at_default = metrics_at(y_test.to_numpy(), deployed["proba"], DEFAULT_DECISION_THRESHOLD,
                            df_test["views"])
    at_tuned   = metrics_at(y_test.to_numpy(), deployed["proba"], tuned, df_test["views"])
    log(f"\nDeployed model: {DEPLOYED_MODEL} (best by CV: {best_by_cv})")
    log(f"  threshold {DEFAULT_DECISION_THRESHOLD:.2f}: precision {at_default['precision']:.3f}, "
        f"recall {at_default['recall']:.3f}, F1 {at_default['f1']:.3f}")
    log(f"  threshold {tuned:.3f} (tuned on out-of-fold train predictions): "
        f"precision {at_tuned['precision']:.3f}, recall {at_tuned['recall']:.3f}, F1 {at_tuned['f1']:.3f}")

    # SHAP on a fixed test sample
    explainer = shap.TreeExplainer(deployed["model"])
    X_samp = X_test.sample(min(1000, len(X_test)), random_state=RANDOM_SEED)
    shap_vals = explainer.shap_values(X_samp)
    shap_df = (pd.DataFrame({"feature": FEATURES,
                             "shap_importance": np.abs(shap_vals).mean(axis=0)})
                 .sort_values("shap_importance", ascending=False)
                 .reset_index(drop=True))
    log("\nTop 5 SHAP features:")
    log(shap_df.head(5).to_string(index=False))

    summary = {
        "dataset": {
            "source":       source,
            "n_rows":       int(len(df)),
            "n_features":   len(FEATURES),
            "date_range":   f"{df['publish_time'].min().date()} to {df['publish_time'].max().date()}",
            "n_categories": int(df["category"].nunique()),
            "n_channels":   int(df["channel_title"].nunique()),
        },
        "split": {
            "method":        "time-based (earliest 80% train, latest 20% test)",
            "train_rows":    int(len(df_train)),
            "test_rows":     int(len(df_test)),
            "train_period":  f"{df_train['publish_time'].min().date()} to {df_train['publish_time'].max().date()}",
            "test_period":   f"{df_test['publish_time'].min().date()} to {df_test['publish_time'].max().date()}",
            "target": "viral = views >= 75th percentile of videos first trending in the same month",
            "train_cohort_cutoffs": {k: int(round(v)) for k, v in train_cut.items()},
            "test_cohort_cutoffs":  {k: int(round(v)) for k, v in test_cut.items()},
            "train_viral_rate": round(float(y_train.mean()), 4),
            "test_viral_rate":  round(float(y_test.mean()), 4),
            "cv": f"TimeSeriesSplit({CV_SPLITS}) inside the training period",
        },
        "models": {
            n: {"auc": round(r["auc"], 4), "ap": round(r["ap"], 4),
                "cv_mean": round(r["cv_mean"], 4), "cv_std": round(r["cv_std"], 4)}
            for n, r in results.items()
        },
        "category_baseline_auc": round(baseline_auc, 4),
        "deployed_model": DEPLOYED_MODEL,
        "best_model_by_cv": best_by_cv,
        "decision_threshold": tuned,
        "decision_threshold_method": "maximises F1 on out-of-fold TimeSeriesSplit predictions (training period only)",
        "test_metrics": {"default_0.50": at_default, "tuned": at_tuned},
        "channel_fallback": {
            "avg_views":      float(df["views"].mean()),
            "avg_engagement": float(df["engagement_rate"].mean()),
        },
        "top_features": shap_df.head(5)["feature"].tolist(),
        "model_path":   _relative(MODEL_PATH),
    }

    return {
        "df": df, "df_train": df_train, "df_test": df_test, "le": le,
        "features": FEATURES, "train_cutoffs": train_cut, "test_cutoffs": test_cut,
        "X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test,
        "results": results, "oof": oof, "shap_df": shap_df,
        "shap_values": shap_vals, "X_shap_sample": X_samp,
        "summary": summary,
    }


def save_artifacts(run: dict, verbose: bool = True, model_path=MODEL_PATH, le_path=LE_PATH,
                   shap_path=SHAP_PATH, summary_path=SUMMARY_PATH) -> None:
    """Persist the deployed model, label encoder, SHAP ranking and summary."""
    log = print if verbose else (lambda *a, **k: None)
    model_path, le_path = Path(model_path), Path(le_path)
    shap_path, summary_path = Path(shap_path), Path(summary_path)
    for p in (model_path, le_path, shap_path, summary_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    run["results"][DEPLOYED_MODEL]["model"].save_model(str(model_path))
    with open(le_path, "wb") as f:
        pickle.dump(run["le"], f)
    run["shap_df"].to_csv(shap_path, index=False)
    summary = dict(run["summary"], model_path=_relative(model_path))
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log()
    log(f"Saved: {model_path.name}, {le_path.name}, {shap_path.name}, {summary_path.name}")


def train() -> dict:
    print("=" * 60)
    print("  YouTube Viral Prediction - Training Pipeline")
    print("=" * 60)
    run = run_pipeline(verbose=True)
    save_artifacts(run)
    print("=" * 60)
    print("  Training complete.")
    print("=" * 60)
    return run["summary"]


if __name__ == "__main__":
    train()
