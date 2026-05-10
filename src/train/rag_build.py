"""Step 4b — Build the EXPLICIT RAG index.

A FAISS L2 index over concat(feature_vector, shap_vector) for a sample of
historical cases. Each indexed case carries an "outcome" label used at live
time for majority voting on borderline scores.

Outcome derivation (offline proxy): a case is an "anomaly outcome" (1) if its
FCM cluster has high severity AND the SVM gave a confident prediction; else 0.
This gives the RAG a meaningful signal to vote on without needing labelled
fraud cases. Live feedback in `logs/feedback.jsonl` overrides these later.
"""
from __future__ import annotations

import faiss
import joblib
import numpy as np
import shap
from sklearn.svm import SVC

from src.common.config import Paths

INDEX_SAMPLE_SIZE = 400


def build(
    svm: SVC,
    explainer: shap.KernelExplainer,
    features_scaled: np.ndarray,
    labels: np.ndarray,
    severity: dict[int, float],
) -> dict:
    rng = np.random.default_rng(7)
    n = len(features_scaled)
    sample_idx = rng.choice(n, size=min(INDEX_SAMPLE_SIZE, n), replace=False)
    X = features_scaled[sample_idx]
    y = labels[sample_idx]

    shap_values = explainer.shap_values(X, nsamples=40)
    if isinstance(shap_values, list):
        shap_arr = np.stack(shap_values, axis=-1)
    else:
        shap_arr = shap_values

    classes = list(svm.classes_)
    per_case_shap = np.zeros_like(X, dtype=np.float64)
    for i, lbl in enumerate(y):
        k_idx = classes.index(int(lbl))
        per_case_shap[i] = shap_arr[i, :, k_idx] if shap_arr.ndim == 3 else shap_arr[i]

    proba_all = svm.predict_proba(X)
    sorted_proba = np.sort(proba_all, axis=1)[:, ::-1]
    gap = sorted_proba[:, 0] - sorted_proba[:, 1]

    outcomes = np.array(
        [1 if (severity.get(int(lbl), 1.0) >= 1.0 and gap[i] >= 0.3) else 0 for i, lbl in enumerate(y)],
        dtype=np.int64,
    )

    vectors = np.hstack([X, per_case_shap]).astype(np.float32)
    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)

    faiss.write_index(index, str(Paths.rag_index))
    joblib.dump(
        {"labels": y.astype(int), "outcomes": outcomes, "dim": dim, "feature_dim": X.shape[1]},
        Paths.rag_meta,
    )
    return {"size": len(vectors), "anomaly_rate": float(outcomes.mean())}


def load_rag() -> tuple[faiss.Index, dict]:
    index = faiss.read_index(str(Paths.rag_index))
    meta = joblib.load(Paths.rag_meta)
    return index, meta
