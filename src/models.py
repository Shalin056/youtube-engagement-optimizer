"""
models.py — Model classes that must be importable when a saved model is loaded
================================================================================
MeanEnsemble averages the predicted probabilities of several classifiers. It
is one of the four protocol-v6 candidates (with Logistic Regression, Random
Forest and XGBoost). It lives in its own module so a pickled model can be
loaded by src/predict.py and the API without importing the training script.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone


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
