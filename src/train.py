"""
train.py — Model Training & Persistence Script (protocol v6)
=============================================================
Trains four candidates (Logistic Regression, Random Forest, XGBoost and the
mean of the three) on the viral-prediction task with a leak-free, time-aware
protocol, selects one by a rule fixed in advance, and saves it with a single
pipeline summary.

Protocol (written down before running; handbook section 9b)
    1. Video stats from each video's FIRST trending day (data_loader).
    2. Per-row features + channel-history features: each video only sees its
       channel's earlier videos whose first-day stats were already known
       (src/features.py).
    3. Time-based split: earliest 80% of videos = train, latest 20% = test.
    4. Target: viral = top 25% of first-day views among videos that first
       trended in the same month, computed separately inside train and test.
    5. Selection: highest mean AVERAGE PRECISION over TimeSeriesSplit folds
       2-5 of the training period (fold 1 is the warm-up period).
    6. Decision threshold tuned for F1 on the selected model's out-of-fold
       predictions (folds 2-5). The test set is never used for any choice.
    7. Reporting: test metrics with paired-bootstrap CIs (AUC and AP),
       calibration, and a monthly walk-forward evaluation.

Run:
    python src/train.py

Outputs:
    models/viral_model.pkl       (the selected model, pickled)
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
    brier_score_loss,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb
import shap

from src.config import (
    ROOT, RAW_CSV, KAGGLE_CSV, KAGGLE_JSON, KAGGLE_STATS, MODEL_PATH, LE_PATH, SUMMARY_PATH,
    SHAP_PATH, PRE_PUBLISH_FEATURES, XGBOOST_PARAMS, RF_PARAMS, LR_PARAMS, SELECTION_METRIC,
    ENSEMBLE_NAME, RANDOM_SEED, TEST_SIZE, VIRAL_QUANTILE, CV_SPLITS, CV_SKIP_FOLDS,
    DEFAULT_DECISION_THRESHOLD, N_BOOTSTRAP, CHANNEL_REL_WINDOW_DAYS, CHANNEL_COUNT_WINDOW_DAYS,
    APPLY_PRIOR_SHIFT, USE_TEXT_FEATURES,
)
from src.io_utils import atomic_write
from src.models import MeanEnsemble, apply_logit_shift, prior_shift_delta
from src.features import (
    engineer_features, build_nlp_features, add_channel_history_features,
    add_cohort_target, trending_cohort, time_split, get_feature_matrix, platform_view_level,
    platform_history,
)

SHAP_SAMPLE, SHAP_BACKGROUND = 300, 50
BASELINE_NAME = "Category baseline"


# ── Data ──────────────────────────────────────────────────────────────────

def load_data(kaggle_csv=KAGGLE_CSV, kaggle_json=KAGGLE_JSON, raw_csv=RAW_CSV,
              verbose=True, stats=KAGGLE_STATS):
    """
    Load the dataset. Uses the real Kaggle file if it is present in data/,
    otherwise the synthetic CSV (generated on the fly if missing).
    Returns (df, source_label).
    """
    from data_loader import generate_dataset, load_kaggle_dataset

    if Path(kaggle_csv).exists():
        if verbose:
            print(f"Loading real Kaggle dataset: {kaggle_csv} (stats from the {stats} trending day)")
        return load_kaggle_dataset(kaggle_csv, kaggle_json, stats=stats), "kaggle"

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

def make_models(features=PRE_PUBLISH_FEATURES, xgb_params=None) -> dict:
    """
    The four candidates. LR is a Pipeline so its preprocessing is refit inside
    every CV fold: category is one-hot encoded (a linear model cannot use an
    arbitrary label-encoded integer) and the remaining columns are standardised.
    The ensemble averages the probabilities of fresh copies of the other three.
    """
    numeric = [f for f in features if f != "category_encoded"]

    def lr():
        prep = ColumnTransformer([
            ("category", OneHotEncoder(handle_unknown="ignore"), ["category_encoded"]),
            ("numeric",  StandardScaler(), numeric),
        ])
        return Pipeline([("prep", prep), ("model", LogisticRegression(**LR_PARAMS))])

    rf = lambda: RandomForestClassifier(**RF_PARAMS)
    xg = lambda: xgb.XGBClassifier(**(xgb_params or XGBOOST_PARAMS))
    return {
        "Logistic Regression": lr(),
        "Random Forest":       rf(),
        "XGBoost":             xg(),
        ENSEMBLE_NAME:         MeanEnsemble([lr(), rf(), xg()]),
    }


def time_series_cv(model, X: pd.DataFrame, y: pd.Series, n_splits=CV_SPLITS, skip=CV_SKIP_FOLDS) -> dict:
    """
    Forward-chaining CV on time-ordered data: each fold trains on the past and
    validates on the next block. Scores every fold; the first `skip` folds
    (warm-up) are reported but excluded from the summary means and from the
    out-of-fold predictions used for selection and threshold tuning.
    """
    fold_auc, fold_ap, oof_y, oof_p, oof_pos, oof_fold = [], [], [], [], [], []
    for k, (tr_idx, va_idx) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X)):
        m = clone(model).fit(X.iloc[tr_idx], y.iloc[tr_idx])
        p = m.predict_proba(X.iloc[va_idx])[:, 1]
        yv = y.iloc[va_idx].to_numpy()
        fold_auc.append(roc_auc_score(yv, p))
        fold_ap.append(average_precision_score(yv, p))
        if k >= skip:
            oof_y.append(yv)
            oof_p.append(p)
            oof_pos.append(va_idx)
            oof_fold.append(np.full(len(va_idx), k + 1))
    used_auc, used_ap = np.array(fold_auc[skip:]), np.array(fold_ap[skip:])
    return {
        "fold_auc": [round(float(a), 4) for a in fold_auc],
        "fold_ap":  [round(float(a), 4) for a in fold_ap],
        "auc": float(used_auc.mean()), "auc_std": float(used_auc.std()),
        "ap":  float(used_ap.mean()),  "ap_std":  float(used_ap.std()),
        "oof_y": np.concatenate(oof_y), "oof_p": np.concatenate(oof_p),
        "oof_pos": np.concatenate(oof_pos), "oof_fold": np.concatenate(oof_fold),
    }


TARGET_RATE = 1 - VIRAL_QUANTILE


def monthly_prior_shift(proba, groups, target: float = TARGET_RATE):
    """
    Protocol v7 calibration: within each group (a month's batch of videos),
    shift every log-odds by one constant so the group's mean probability is
    `target` (0.25 = the label's rate by construction). Uses no labels.
    Returns (shifted probabilities, {group: delta}).
    """
    p, g = np.asarray(proba, dtype=float), np.asarray(groups)
    out, deltas = np.empty_like(p), {}
    for key in pd.unique(g):
        m = g == key
        d = prior_shift_delta(p[m], target)
        deltas[str(key)] = round(d, 4)
        out[m] = apply_logit_shift(p[m], d)
    return out, deltas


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


METRICS = {"auc": roc_auc_score, "ap": average_precision_score}


def bootstrap_compare(y_true, scores: dict, reference: str, n_boot=N_BOOTSTRAP,
                      seed=RANDOM_SEED, metrics=("auc", "ap")) -> dict:
    """
    Paired bootstrap over test videos: every resample scores all scorers on the
    SAME rows, so differences are paired. Returns, per scorer, "<metric>_ci";
    for the reference also "diff_vs_<other>" -> {metric: {"mean", "ci", "p_le_0"}}
    where p_le_0 = share of resamples in which the reference was not better.
    """
    y = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    S = {k: np.asarray(v, dtype=float) for k, v in scores.items()}
    draws = {k: {m: [] for m in metrics} for k in S}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        for k in S:
            for m in metrics:
                draws[k][m].append(METRICS[m](y[idx], S[k][idx]))
    q = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    out = {k: {f"{m}_ci": q(draws[k][m]) for m in metrics} for k in S}
    for k in S:
        if k == reference:
            continue
        out[reference][f"diff_vs_{k}"] = {}
        for m in metrics:
            d = np.array(draws[reference][m]) - np.array(draws[k][m])
            out[reference][f"diff_vs_{k}"][m] = {
                "mean": round(float(d.mean()), 4), "ci": q(d), "p_le_0": round(float((d <= 0).mean()), 4),
            }
    return out


def calibration_summary(y_true, proba, groups: dict = None) -> dict:
    """Brier score vs the constant-base-rate Brier, and mean prediction vs actual rate (overall and per group)."""
    y, p = np.asarray(y_true, dtype=float), np.asarray(proba, dtype=float)
    out = {
        "brier": round(float(brier_score_loss(y, p)), 4),
        "brier_constant_base_rate": round(float(brier_score_loss(y, np.full_like(p, y.mean()))), 4),
        "mean_predicted": round(float(p.mean()), 4),
        "actual_rate": round(float(y.mean()), 4),
    }
    for name, mask in (groups or {}).items():
        mask = np.asarray(mask, dtype=bool)
        if mask.any():
            out[name] = {"n": int(mask.sum()), "mean_predicted": round(float(p[mask].mean()), 4),
                         "actual_rate": round(float(y[mask].mean()), 4)}
    return out


def walk_forward(df: pd.DataFrame, model, features=PRE_PUBLISH_FEATURES, months=None,
                 min_videos: int = 50) -> dict:
    """
    Monthly walk-forward evaluation, as a system retrained every month would run:
    for each month M, fit a fresh copy of `model` on every video that first
    trended BEFORE M (labels cohort-relative within those months), then score
    the videos that first trended in M (labelled within M). Features are the
    causal as-of features already on `df`, so nothing from M leaks into training.
    """
    df = df.copy()
    df["_month"] = trending_cohort(df)
    months = months or sorted(m for m, n in df["_month"].value_counts().items() if n >= min_videos)
    rows, pooled_y, pooled_p, pooled_ps = [], [], [], []
    for m in months:
        tr, te = df[df["_month"] < m], df[df["_month"] == m]
        if len(te) < min_videos or tr.empty:
            continue
        tr, _ = add_cohort_target(tr.drop(columns=["_month"]))
        te = te.drop(columns=["_month"]).copy()
        te["viral"] = (te["views"] >= te["views"].quantile(VIRAL_QUANTILE)).astype(int)
        if tr["viral"].nunique() < 2 or te["viral"].nunique() < 2:
            continue
        fitted = clone(model).fit(get_feature_matrix(tr, features), tr["viral"])
        p = fitted.predict_proba(get_feature_matrix(te, features))[:, 1]
        y = te["viral"].to_numpy()
        new = te["channel_trending_count"].to_numpy() == 0
        ps = apply_logit_shift(p, prior_shift_delta(p, TARGET_RATE))   # the month as one batch
        base = te["category"].map(tr.groupby("category")["viral"].mean()).fillna(tr["viral"].mean())
        rows.append({
            "month": m, "train_videos": int(len(tr)), "test_videos": int(len(te)),
            "auc": round(float(roc_auc_score(y, p)), 4),
            "ap": round(float(average_precision_score(y, p)), 4),
            "baseline_auc": round(float(roc_auc_score(y, base)), 4),
            "mean_predicted": round(float(p.mean()), 4), "actual_rate": round(float(y.mean()), 4),
            "new_channels": int(new.sum()),
            "new_mean_predicted": round(float(p[new].mean()), 4) if new.any() else None,
            "new_actual_rate": round(float(y[new].mean()), 4) if new.any() else None,
            "brier": round(float(brier_score_loss(y, p)), 4),
            "brier_shifted": round(float(brier_score_loss(y, ps)), 4),
            "new_mean_predicted_shifted": round(float(ps[new].mean()), 4) if new.any() else None,
            "est_mean_predicted": round(float(p[~new].mean()), 4),
            "est_mean_predicted_shifted": round(float(ps[~new].mean()), 4),
            "est_actual_rate": round(float(y[~new].mean()), 4),
        })
        pooled_y.append(y)
        pooled_p.append(p)
        pooled_ps.append(ps)
    out = {"months": rows}
    if rows:
        y, p = np.concatenate(pooled_y), np.concatenate(pooled_p)
        ps = np.concatenate(pooled_ps)
        out["pooled"] = {"videos": int(len(y)), "auc": round(float(roc_auc_score(y, p)), 4),
                         "ap": round(float(average_precision_score(y, p)), 4),
                         "brier": round(float(brier_score_loss(y, p)), 4),
                         "brier_shifted": round(float(brier_score_loss(y, ps)), 4)}
    return out


def explain(model, X_background: pd.DataFrame, X_explain: pd.DataFrame, seed=RANDOM_SEED,
            n_sample: int = SHAP_SAMPLE):
    """
    Model-agnostic SHAP values on the PROBABILITY scale (permutation explainer),
    so every candidate - including the ensemble - is explained the same way.
    Returns (shap_values array, explained sample).
    """
    dtypes = X_background.dtypes.to_dict()
    cols = list(X_background.columns)
    f = lambda A: model.predict_proba(pd.DataFrame(A, columns=cols).astype(dtypes))[:, 1]
    bg = X_background.sample(min(SHAP_BACKGROUND, len(X_background)), random_state=seed)
    explainer = shap.Explainer(f, shap.maskers.Independent(bg.to_numpy(dtype=float)),
                               algorithm="permutation", seed=seed)
    sample = X_explain.sample(min(n_sample, len(X_explain)), random_state=seed)
    # 4*M+1 evaluations = 2 antithetic permutations per video: enough for a stable ranking
    values = explainer(sample.to_numpy(dtype=float), max_evals=4 * len(cols) + 1, silent=True).values
    return values, sample


def library_versions() -> dict:
    """Versions that determine the exact numbers (recorded so stale-artifact checks are fair)."""
    import platform, sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "xgboost": xgb.__version__, "shap": shap.__version__}


def _relative(path: Path) -> str:
    """Repo-relative path for the summary (absolute if outside the repo)."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


# ── Pipeline ──────────────────────────────────────────────────────────────

def run_pipeline(verbose: bool = True, raw: pd.DataFrame = None, source: str = None,
                 with_walk_forward: bool = True, shap_sample: int = SHAP_SAMPLE) -> dict:
    """
    Run everything except saving. Returns a dict used by save_artifacts and
    notebook 04. Pass `raw` (RAW_COLUMNS schema) to train on a given frame
    instead of loading from disk (used by the tests and the replication).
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

    models, results = make_models(FEATURES), {}
    log(f"\nCandidates (CV = TimeSeriesSplit({CV_SPLITS}) in the training period; "
        f"fold 1 = warm-up, excluded; selection = mean {SELECTION_METRIC.upper()} on folds 2-{CV_SPLITS}):")
    for name, model in models.items():
        cv = time_series_cv(model, X_train, y_train)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        results[name] = {"model": model, "proba": proba, "cv": cv,
                         "auc": float(roc_auc_score(y_test, proba)),
                         "ap":  float(average_precision_score(y_test, proba))}
        log(f"  {name:<20} CV AP={cv['ap']:.4f} +/- {cv['ap_std']:.4f}  CV AUC={cv['auc']:.4f}  | "
            f"test AP={results[name]['ap']:.4f}  AUC={results[name]['auc']:.4f}")

    # Reference point: predict with the training-period viral rate of the
    # video's category alone. Shows how much the other features add.
    cat_rate = df_train.groupby("category")["viral"].mean()
    base_p = df_test["category"].map(cat_rate).fillna(y_train.mean()).to_numpy()
    baseline = {"auc": float(roc_auc_score(y_test, base_p)), "ap": float(average_precision_score(y_test, base_p))}
    log(f"  {BASELINE_NAME:<20} test AP={baseline['ap']:.4f}  AUC={baseline['auc']:.4f}")

    selected = max(results, key=lambda n: results[n]["cv"][SELECTION_METRIC])
    best_cv_auc = max(results, key=lambda n: results[n]["cv"]["auc"])
    dep = results[selected]
    log(f"\nSelected (rule fixed in advance: best CV {SELECTION_METRIC.upper()}): {selected}")

    # Uncertainty: paired bootstrap of test AUC and AP (selected vs others and baseline)
    scores = {n: r["proba"] for n, r in results.items()}
    scores[BASELINE_NAME] = base_p
    boot = bootstrap_compare(y_test.to_numpy(), scores, reference=selected)
    for other, d in boot[selected].items():
        if other.startswith("diff_vs_"):
            log(f"  {selected} minus {other[8:]:<20} AP {d['ap']['mean']:+.4f} {d['ap']['ci']} | "
                f"AUC {d['auc']['mean']:+.4f} {d['auc']['ci']}")

    new_channel = df_test["channel_trending_count"].to_numpy() == 0
    calib = calibration_summary(y_test, dep["proba"],
                                {"new_channels": new_channel, "established_channels": ~new_channel})
    log(f"Calibration: Brier {calib['brier']} (constant base rate {calib['brier_constant_base_rate']}) | "
        f"mean predicted {calib['mean_predicted']} vs actual {calib['actual_rate']} | new channels "
        f"{calib.get('new_channels', {}).get('mean_predicted')} vs {calib.get('new_channels', {}).get('actual_rate')}")

    # Protocol v7 calibration: shift each test month (and each OOF fold-month) to a 25% mean
    groups = {"new_channels": new_channel, "established_channels": ~new_channel}
    p_shift, test_deltas = monthly_prior_shift(dep["proba"], df_test["trending_cohort"].to_numpy())
    calib_shift = calibration_summary(y_test, p_shift, groups)
    cv = dep["cv"]
    oof_groups = [f"{f}|{c}" for f, c in
                  zip(cv["oof_fold"], df_train["trending_cohort"].to_numpy()[cv["oof_pos"]])]
    oof_shift, _ = monthly_prior_shift(cv["oof_p"], oof_groups)
    thr_raw, thr_shift = tune_threshold(cv["oof_y"], cv["oof_p"]), tune_threshold(cv["oof_y"], oof_shift)
    log(f"Monthly prior shift: Brier {calib['brier']} -> {calib_shift['brier']} | mean predicted "
        f"{calib_shift['mean_predicted']} | new channels {calib_shift['new_channels']['mean_predicted']} vs "
        f"{calib_shift['new_channels']['actual_rate']} | established "
        f"{calib_shift['established_channels']['mean_predicted']} vs {calib_shift['established_channels']['actual_rate']}"
        f" | {'APPLIED' if APPLY_PRIOR_SHIFT else 'reported only'}")
    proba_used = p_shift if APPLY_PRIOR_SHIFT else dep["proba"]
    tuned = thr_shift if APPLY_PRIOR_SHIFT else thr_raw
    at_default = metrics_at(y_test.to_numpy(), proba_used, DEFAULT_DECISION_THRESHOLD, df_test["views"])
    at_tuned   = metrics_at(y_test.to_numpy(), proba_used, tuned, df_test["views"])
    log(f"  threshold {DEFAULT_DECISION_THRESHOLD:.2f}: precision {at_default['precision']:.3f}, "
        f"recall {at_default['recall']:.3f}, F1 {at_default['f1']:.3f}")
    log(f"  threshold {tuned:.3f} (tuned on out-of-fold train predictions): "
        f"precision {at_tuned['precision']:.3f}, recall {at_tuned['recall']:.3f}, F1 {at_tuned['f1']:.3f}")

    wf = {}
    if with_walk_forward:
        # the test period's monthly cohorts (edge months < 100 videos already merged)
        wf = walk_forward(df, dep["model"], FEATURES, months=sorted(test_cut.index))
        if wf.get("months"):
            log("\nMonthly walk-forward (retrain on everything known before each month):")
            for r in wf["months"]:
                log(f"  {r['month']}: train {r['train_videos']:,} -> test {r['test_videos']:,} | "
                    f"AUC {r['auc']:.3f} (baseline {r['baseline_auc']:.3f})  AP {r['ap']:.3f} | "
                    f"new channels {r['new_mean_predicted']} pred vs {r['new_actual_rate']} actual | "
                    f"Brier {r['brier']} -> {r['brier_shifted']} shifted")
            log(f"  pooled: AUC {wf['pooled']['auc']:.3f}  AP {wf['pooled']['ap']:.3f}  "
                f"Brier {wf['pooled']['brier']} -> {wf['pooled']['brier_shifted']} shifted")

    # SHAP (probability scale, model-agnostic) on a fixed test sample
    shap_vals, X_samp = explain(dep["model"], X_train, X_test, n_sample=shap_sample)
    shap_df = (pd.DataFrame({"feature": FEATURES, "shap_importance": np.abs(shap_vals).mean(axis=0)})
                 .sort_values("shap_importance", ascending=False).reset_index(drop=True))
    log("\nTop 5 SHAP features (mean |change in probability|):")
    log(shap_df.head(5).to_string(index=False))
    total = float(shap_df["shap_importance"].sum()) or 1.0

    # What undated channel histories are compared with in the API: the mean level the
    # most recent month's videos had their channel history measured against.
    last_month = df_test.loc[df_test["trending_cohort"] == test_cut.index.max(), "channel_ref_level"]
    platform_level = platform_view_level(df)
    history_level = float(last_month.mean()) if last_month.notna().any() else platform_level

    summary = {
        "protocol": "v7 (pre-registered; handbook sections 9b and 9c)",
        "dataset": {
            "source":       source,
            "stats_day":    KAGGLE_STATS if source == "kaggle" else "n/a",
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
            "target": "viral = first-trending-day views >= 75th percentile of videos first trending in the same month",
            "train_cohort_cutoffs": {k: int(round(v)) for k, v in train_cut.items()},
            "test_cohort_cutoffs":  {k: int(round(v)) for k, v in test_cut.items()},
            "train_viral_rate": round(float(y_train.mean()), 4),
            "test_viral_rate":  round(float(y_test.mean()), 4),
            "test_set_note": "the US test set has been inspected many times during development; "
                             "treat its numbers as optimistic. The verdict is the replication.",
        },
        "selection": {
            "metric": SELECTION_METRIC,
            "cv": f"TimeSeriesSplit({CV_SPLITS}) inside the training period, folds {CV_SKIP_FOLDS + 1}-{CV_SPLITS} "
                  f"(fold 1 = warm-up, reported only)",
            "selected_model": selected,
            "best_by_cv_auc": best_cv_auc,
        },
        "models": {
            n: {"test_auc": round(r["auc"], 4), "test_ap": round(r["ap"], 4),
                "cv_ap": round(r["cv"]["ap"], 4), "cv_ap_std": round(r["cv"]["ap_std"], 4),
                "cv_auc": round(r["cv"]["auc"], 4), "cv_auc_std": round(r["cv"]["auc_std"], 4),
                "cv_fold_ap": r["cv"]["fold_ap"], "cv_fold_auc": r["cv"]["fold_auc"]}
            for n, r in results.items()
        },
        "category_baseline": {"test_auc": round(baseline["auc"], 4), "test_ap": round(baseline["ap"], 4)},
        "bootstrap": {"n_resamples": N_BOOTSTRAP, "method": "paired bootstrap over test videos",
                      "results": boot},
        "calibration": calib,
        "calibration_shifted": calib_shift,
        "prior_shift": {
            "method": "per test month: one log-odds shift so the month's mean probability is 0.25 "
                      "(labels never used); OOF shifted per fold-month before threshold tuning",
            "applied": bool(APPLY_PRIOR_SHIFT),
            "test_month_deltas": test_deltas,
            # the API scores one video at a time: it uses the most recent month's shift
            "api_logit_shift": test_deltas[str(max(test_cut.index))] if APPLY_PRIOR_SHIFT else 0.0,
            "threshold_raw": thr_raw, "threshold_shifted": thr_shift,
        },
        "text_features_used": bool(USE_TEXT_FEATURES),
        "walk_forward": wf,
        "deployed_model": selected,
        "decision_threshold": tuned,
        "decision_threshold_method": "maximises F1 on out-of-fold TimeSeriesSplit predictions (folds 2-5, training period only)",
        "test_metrics": {"default_0.50": at_default, "tuned": at_tuned},
        "channel_fallback": {
            # API, only when the channel's videos are sent without dates (channel_avg_views):
            # channel_rel_views = log1p(typical first-day views) - history_log_views_level.
            # With dated channel_videos the API uses platform_history, exactly as in training.
            "history_log_views_level":  round(history_level, 6),
            "platform_log_views_level": round(platform_level, 6),   # latest level (reference only)
            "level_window_days":        CHANNEL_REL_WINDOW_DAYS,
            "count_window_days":        CHANNEL_COUNT_WINDOW_DAYS,
            "avg_views":      float(df["views"].mean()),
            "avg_engagement": float(df["engagement_rate"].mean()),
        },
        "platform_history": platform_history(df),
        "feature_importance": {r.feature: round(float(r.shap_importance) / total, 4)
                               for r in shap_df.itertuples()},
        "feature_importance_method": "share of mean |SHAP| (probability scale, permutation explainer, "
                                     f"{len(X_samp)} test videos)",
        "top_features": shap_df.head(5)["feature"].tolist(),
        "environment": library_versions(),
        "model_path":   _relative(MODEL_PATH),
    }

    return {
        "df": df, "df_train": df_train, "df_test": df_test, "le": le,
        "features": FEATURES, "train_cutoffs": train_cut, "test_cutoffs": test_cut,
        "X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test,
        "results": results, "baseline_proba": base_p, "selected": selected,
        # what the deployed system outputs on the test set (shifted if APPLY_PRIOR_SHIFT);
        # the decision threshold and test_metrics refer to these
        "proba_deployed": proba_used,
        "shap_df": shap_df, "shap_values": shap_vals, "X_shap_sample": X_samp,
        "summary": summary,
    }


def save_artifacts(run: dict, verbose: bool = True, model_path=MODEL_PATH, le_path=LE_PATH,
                   shap_path=SHAP_PATH, summary_path=SUMMARY_PATH) -> None:
    """Persist the selected model, label encoder, SHAP ranking and summary (atomic writes)."""
    log = print if verbose else (lambda *a, **k: None)
    model_path, le_path = Path(model_path), Path(le_path)
    shap_path, summary_path = Path(shap_path), Path(summary_path)
    for p in (model_path, le_path, shap_path, summary_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    summary = dict(run["summary"], model_path=_relative(model_path))

    def _pickle(obj):
        def write(p):
            with open(p, "wb") as f:
                pickle.dump(obj, f)
        return write

    def _json(p):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    atomic_write(model_path, _pickle(run["results"][run["selected"]]["model"]))
    atomic_write(le_path, _pickle(run["le"]))
    atomic_write(shap_path, lambda p: run["shap_df"].to_csv(p, index=False))
    atomic_write(summary_path, _json)
    log()
    log(f"Saved: {model_path.name} ({run['selected']}), {le_path.name}, {shap_path.name}, {summary_path.name}")


def train() -> dict:
    print("=" * 60)
    print("  YouTube Viral Prediction - Training Pipeline (protocol v6)")
    print("=" * 60)
    run = run_pipeline(verbose=True)
    save_artifacts(run)
    print("=" * 60)
    print("  Training complete.")
    print("=" * 60)
    return run["summary"]


if __name__ == "__main__":
    train()
