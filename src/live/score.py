"""Live scoring: produces all five INDEPENDENT signals and the Intelligent Score.

Per reference spec (Dr. Sara Abdelghafar, INF3221):
  Score = S × Gap(SVM) × μ(predicted) × ARIMA × SHAP  (multiplicative)

The 5 signals:
  S            — fixed class severity weight: 1.5 (High) / 1.0 (Medium) / 0.6 (Low)
  Gap(SVM)     — P(predicted) − P(2nd best) from Platt-scaled predict_proba
  μ(predicted) — FCM geometric membership to SVM's predicted class centroid
  ARIMA        — per-cluster forecast multiplier (×1.2 rising / ×1.0 stable / ×0.7 declining)
  SHAP         — cosine similarity of case SHAP vector to cluster-mean SHAP
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import shap

from src.common.config import settings
from src.common.schemas import ArimaTrend, CaseScore, Signals
from src.ingest.featurize import FEATURE_COLUMNS
from src.live import arima_live
from src.train import classify, cluster as cluster_mod, explain_setup

_scaler = None
_centroids = None
_meta = None
_severity: dict[int, float] = {}
_svm = None
_explainer = None
_shap_cluster_means = None


def _ensure_loaded() -> None:
    global _scaler, _centroids, _meta, _severity, _svm, _explainer, _shap_cluster_means
    if _scaler is None:
        _scaler, _centroids, _meta, _severity = cluster_mod.load_artifacts()
    if _svm is None:
        _svm = classify.load_classifier()
    if _explainer is None:
        _explainer = explain_setup.load_explainer(_svm)
    if _shap_cluster_means is None:
        _shap_cluster_means = explain_setup.load_cluster_means()


def reload_all() -> None:
    """Force-reload of every artifact (called by drift outer loop after retrain)."""
    global _scaler, _centroids, _meta, _severity, _svm, _explainer, _shap_cluster_means
    _scaler = None
    _centroids = None
    _meta = None
    _severity = {}
    _svm = None
    _explainer = None
    _shap_cluster_means = None
    _ensure_loaded()


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _per_case_shap(x_with_mu: np.ndarray, predicted_class: int) -> np.ndarray:
    assert _explainer is not None and _svm is not None
    sv = _explainer.shap_values(x_with_mu[None, :], nsamples=30)
    classes = list(_svm.classes_)
    k_idx = classes.index(int(predicted_class))
    if isinstance(sv, list):
        return sv[k_idx][0]
    if sv.ndim == 3:
        return sv[0, :, k_idx]
    return sv[0]


def score_case(case_id: str, features: dict[str, float]) -> CaseScore:
    _ensure_loaded()
    assert _scaler is not None and _svm is not None and _shap_cluster_means is not None and _centroids is not None

    x = np.asarray([features[c] for c in FEATURE_COLUMNS], dtype=np.float64)
    x_scaled = _scaler.transform(x[None, :])[0]

    # Compute FCM membership first — appended to x_scaled as extra features for SVM
    mu = cluster_mod.fcm_membership(x_scaled[None, :], _centroids, m=_meta["m"])[0]
    x_with_mu = np.hstack([x_scaled, mu])

    proba = _svm.predict_proba(x_with_mu[None, :])[0]
    predicted_class = int(_svm.classes_[np.argmax(proba)])
    classes = list(_svm.classes_)
    k_idx = classes.index(predicted_class)

    gap_svm = classify.gap_from_proba(proba)

    mu_predicted = float(mu[k_idx])

    arima_multiplier, arima_trend = arima_live.forecast_multiplier(predicted_class)

    case_shap = _per_case_shap(x_with_mu, predicted_class)
    shap_cosine = _cosine(case_shap, _shap_cluster_means[k_idx])

    # S override rule: Low Risk class but geometrically close to High Risk → raise S to 1.0
    severity = float(_severity.get(predicted_class, 1.0))
    if severity == 0.6:
        # Find the High Risk cluster (highest S)
        high_risk_cluster = max(_severity, key=lambda c: _severity[c])
        high_idx = classes.index(high_risk_cluster) if high_risk_cluster in classes else -1
        mu_high = float(mu[high_idx]) if high_idx >= 0 else 0.0
        p_high = float(proba[high_idx]) if high_idx >= 0 else 0.0
        if mu_high > 0.35 or p_high > 0.25:
            severity = 1.0

    signals = Signals(
        severity=severity,
        gap_svm=gap_svm,
        mu_predicted=mu_predicted,
        arima_multiplier=arima_multiplier,
        shap_cosine=max(0.0, shap_cosine),  # cosine for [0,1] aggregation; sign kept in signals raw
    )

    intelligent = intelligent_score(signals)

    arima_live.record_gap(gap_svm)

    abs_shap = np.abs(case_shap)
    order = np.argsort(-abs_shap)
    n_feature_cols = len(FEATURE_COLUMNS)
    feature_labels = FEATURE_COLUMNS + [f"mu_{k}" for k in range(len(mu))]
    top = [(feature_labels[int(i)], float(case_shap[int(i)])) for i in order[:5] if int(i) < len(feature_labels)]
    dominant = top[0][0]

    return CaseScore(
        case_id=case_id,
        timestamp=datetime.now(timezone.utc),
        predicted_class=predicted_class,
        signals=signals,
        intelligent_score=intelligent,
        arima_trend=arima_trend,
        dominant_shap_feature=dominant,
        shap_top_features=top,
    )


def intelligent_score(s: Signals) -> float:
    """Multiplicative composite of the 5 independent signals.

    Per reference spec (Dr. Sara Abdelghafar, INF3221):
      Score = S × Gap(SVM) × μ(predicted) × ARIMA × SHAP

    Each term measures something the others cannot — no redundancy.
    """
    score = s.severity * s.gap_svm * s.mu_predicted * s.arima_multiplier * s.shap_cosine
    return float(np.clip(score, 0.0, 1.0))
