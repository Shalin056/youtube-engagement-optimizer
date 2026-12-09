"""
models.py — Model classes that must be importable when a saved model is loaded
================================================================================
MeanEnsemble averages the predicted probabilities of several classifiers. It
is one of the four protocol-v6 candidates (with Logistic Regression, Random
Forest and XGBoost). It lives in its own module so a pickled model can be
loaded by src/predict.py and the API without importing the training script.
"""

import numpy as np
from scipy.optimize import brentq
from sklearn.base import BaseEstimator, ClassifierMixin, clone


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def apply_logit_shift(p, delta: float):
    """Add `delta` to the log-odds of every probability."""
    return 1.0 / (1.0 + np.exp(-(logit(p) + delta)))


def prior_shift_delta(p, target: float) -> float:
    """The constant log-odds shift that makes the mean probability equal `target`."""
    z = logit(p)
    gap = lambda d: float(np.mean(1.0 / (1.0 + np.exp(-(z + d))))) - target
    return float(brentq(gap, -20.0, 20.0))


class MeanEnsemble(ClassifierMixin, BaseEstimator):
    """Unweighted mean of the members' predict_proba. Members are cloned and refit in fit()."""

    def __init__(self, estimators=None):
        self.estimators = estimators

    def fit(self, X, y):
        self.estimators_ = [clone(e).fit(X, y) for e in self.estimators]
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        return np.mean([e.predict_proba(X) for e in self.estimators_], axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
