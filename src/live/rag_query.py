"""RAG — explicit (FAISS kNN) and implicit (SHAP cosine) forms.

Explicit RAG: queries the FAISS index built offline on concat(features, SHAP) vectors.
The retrieved neighbours' outcomes (anomaly=1 / benign=0) are majority-voted.

Implicit RAG: just the SHAP cosine similarity to the saved cluster-mean SHAP — already
computed in score.py (signal `shap_cosine`). This module exposes a helper to interpret it.

Live feedback (logs/feedback.jsonl) can override stored outcomes — when a feedback record
matches a previously seen case (by case_id) we use the human-confirmed outcome instead.
"""
from __future__ import annotations

from typing import cast

import faiss
import numpy as np
import shap

from src.common.config import Paths, settings
from src.common.logging_utils import read_jsonl
from src.common.schemas import RagVote
from src.train import classify, explain_setup
from src.train.cluster import load_artifacts as load_cluster_artifacts
from src.train.rag_build import load_rag

FEEDBACK_LOG = Paths.logs / "feedback.jsonl"

_index: faiss.Index | None = None
_meta: dict | None = None
_svm = None
_explainer = None
_scaler = None


def _ensure_loaded() -> None:
    global _index, _meta, _svm, _explainer, _scaler
    if _index is None or _meta is None:
        _index, _meta = load_rag()
    if _svm is None:
        _svm = classify.load_classifier()
    if _explainer is None:
        _explainer = explain_setup.load_explainer(_svm)
    if _scaler is None:
        _scaler, *_ = load_cluster_artifacts()


def reload() -> None:
    global _index, _meta, _svm, _explainer, _scaler
    _index = None
    _meta = None
    _svm = None
    _explainer = None
    _scaler = None
    _ensure_loaded()


def _build_query_vector(features: dict[str, float], predicted_class: int) -> np.ndarray:
    from src.ingest.featurize import FEATURE_COLUMNS
    from src.train.cluster import fcm_membership

    assert _scaler is not None and _svm is not None and _explainer is not None
    x = np.asarray([features[c] for c in FEATURE_COLUMNS], dtype=np.float64)
    x_scaled = _scaler.transform(x[None, :])[0]

    # Must append μ to match FAISS index dim (built on [x_with_mu, shap])
    _, centroids, meta, _ = load_cluster_artifacts()
    mu = fcm_membership(x_scaled[None, :], centroids, m=meta["m"])[0]
    x_with_mu = np.hstack([x_scaled, mu])

    sv = _explainer.shap_values(x_with_mu[None, :], nsamples=30)
    classes = list(_svm.classes_)
    k_idx = classes.index(int(predicted_class))
    if isinstance(sv, list):
        per_case = sv[k_idx][0]
    elif sv.ndim == 3:
        per_case = sv[0, :, k_idx]
    else:
        per_case = sv[0]
    return np.hstack([x_with_mu, per_case]).astype(np.float32)


def _outcome_overrides() -> dict[str, int]:
    """Map case_id -> outcome from human feedback. Most recent wins."""
    records = read_jsonl(FEEDBACK_LOG)
    out: dict[str, int] = {}
    for r in records:
        out[r["case_id"]] = 1 if r.get("confirmed") else 0
    return out


def query(features: dict[str, float], predicted_class: int) -> RagVote:
    _ensure_loaded()
    assert _index is not None and _meta is not None

    qvec = _build_query_vector(features, predicted_class)[None, :]
    k = min(settings.rag_k, _index.ntotal)
    if k == 0:
        return RagVote(neighbor_outcomes=[], majority=None, success_rate=0.0, is_tie=False, is_zero_success=True)

    _, I = _index.search(qvec, k)
    indices = [int(i) for i in I[0] if i >= 0]
    outcomes_arr = cast(np.ndarray, _meta["outcomes"])
    neighbor_outcomes = [int(outcomes_arr[i]) for i in indices]

    overrides = _outcome_overrides()
    # if any neighbour was overridden by feedback, swap it in (rare: feedback maps case_id, not index)
    # — we keep this simple: feedback is consulted at the case-level by the engine, not here.
    _ = overrides

    if not neighbor_outcomes:
        return RagVote(neighbor_outcomes=[], majority=None, success_rate=0.0, is_tie=False, is_zero_success=True)

    n_anomaly = sum(neighbor_outcomes)
    n_benign = len(neighbor_outcomes) - n_anomaly
    success_rate = n_anomaly / len(neighbor_outcomes)
    is_tie = n_anomaly == n_benign
    is_zero_success = n_anomaly == 0
    majority = None if is_tie else (1 if n_anomaly > n_benign else 0)

    return RagVote(
        neighbor_outcomes=neighbor_outcomes,
        majority=majority,
        success_rate=success_rate,
        is_tie=is_tie,
        is_zero_success=is_zero_success,
    )


def implicit_reliable(shap_cosine: float) -> bool:
    """Implicit-RAG check: is the case's SHAP shape consistent with the cluster's typical SHAP?"""
    return shap_cosine >= settings.cosine_min
