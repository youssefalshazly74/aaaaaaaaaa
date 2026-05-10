"""Step 4a — SHAP setup for the offline cycle.

Produces:
  - shap_background.npy        (sampled background for KernelExplainer at live time)
  - shap_cluster_means.npy     (mean SHAP vector per cluster — IMPLICIT RAG document store)

Live cycle (score.py) loads these and computes cosine_similarity(case_shap, cluster_mean[predicted])
as the SHAP reliability signal.
"""
from __future__ import annotations

import numpy as np
import shap
from sklearn.svm import SVC

from src.common.config import Paths

BACKGROUND_SIZE = 50
EXPLAIN_SAMPLE_SIZE = 200


def build(svm: SVC, features_scaled: np.ndarray, labels: np.ndarray) -> dict:
    rng = np.random.default_rng(42)

    bg_idx = rng.choice(len(features_scaled), size=min(BACKGROUND_SIZE, len(features_scaled)), replace=False)
    background = features_scaled[bg_idx]
    np.save(Paths.shap_background, background)

    explainer = shap.KernelExplainer(svm.predict_proba, background)

    sample_idx = rng.choice(len(features_scaled), size=min(EXPLAIN_SAMPLE_SIZE, len(features_scaled)), replace=False)
    sample_X = features_scaled[sample_idx]
    sample_y = labels[sample_idx]

    shap_values = explainer.shap_values(sample_X, nsamples=50)
    # shap_values: list per class OR ndarray (n, d, n_classes)
    if isinstance(shap_values, list):
        shap_arr = np.stack(shap_values, axis=-1)
    else:
        shap_arr = shap_values

    n_classes = len(svm.classes_)
    n_features = features_scaled.shape[1]  # includes μ columns appended by run_all
    cluster_means = np.zeros((n_classes, n_features), dtype=np.float64)
    for k_idx, k in enumerate(svm.classes_):
        mask = sample_y == k
        if not mask.any():
            continue
        # take the SHAP slice for the predicted class index k_idx
        per_case = shap_arr[mask, :, k_idx] if shap_arr.ndim == 3 else shap_arr[mask]
        cluster_means[k_idx] = per_case.mean(axis=0)
    np.save(Paths.shap_cluster_means, cluster_means)

    return {"background_size": len(background), "sample_size": len(sample_X), "n_classes": n_classes}


def load_explainer(svm: SVC) -> shap.KernelExplainer:
    background = np.load(Paths.shap_background)
    return shap.KernelExplainer(svm.predict_proba, background)


def load_cluster_means() -> np.ndarray:
    return np.load(Paths.shap_cluster_means)
