"""Step 3 — Supervised classifier: SVM with RBF kernel.

Trains on FCM-derived labels + μ membership matrix appended as extra features.
Live cycle uses predict_proba to compute gap_svm = P(pred) - P(2nd best),
per the reference spec formula: Score = S × Gap(SVM) × μ(predicted) × ARIMA × SHAP.
"""
from __future__ import annotations

import joblib
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

from src.common.config import Paths

SVM_C = 2.0
SVM_GAMMA = "scale"


def train(features_scaled: np.ndarray, mu_matrix: np.ndarray, labels: np.ndarray) -> dict:
    """Train SVM on [features ⊕ μ_membership] as per reference spec (μ values are extra features)."""
    X = np.hstack([features_scaled, mu_matrix])
    clf = SVC(
        kernel="rbf",
        C=SVM_C,
        gamma=SVM_GAMMA,
        probability=True,
        decision_function_shape="ovr",
        random_state=42,
    )
    clf.fit(X, labels)

    cv = cross_val_score(clf, X, labels, cv=3).mean() if len(set(labels)) > 1 else 1.0

    joblib.dump(clf, Paths.svm)
    np.save(Paths.svm_classes, clf.classes_)
    return {"cv_accuracy": float(cv), "n_train": int(len(labels)), "n_classes": int(len(clf.classes_))}


def gap_from_proba(proba: np.ndarray) -> float:
    """Gap = P(predicted) - P(second best) from Platt-scaled probabilities.

    Always comparable regardless of number of classes (unlike raw margin).
    Returns value in [0, 1].
    """
    arr = np.atleast_1d(proba).flatten()
    if len(arr) == 1:
        return float(arr[0])
    sorted_desc = np.sort(arr)[::-1]
    return float(sorted_desc[0] - sorted_desc[1])


def gap_from_decision(decision: np.ndarray) -> float:
    """Legacy: normalized margin in [0, 1]. Kept for backward compatibility."""
    if decision.ndim == 1:
        return float(min(1.0, abs(decision[0]) / 2.0))
    sorted_desc = np.sort(decision, axis=-1)[..., ::-1]
    raw = sorted_desc[..., 0] - sorted_desc[..., 1]
    return float(min(1.0, raw / 2.0))


def load_classifier() -> SVC:
    return joblib.load(Paths.svm)
