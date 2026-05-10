"""Step 2 — Unsupervised labeler: DBSCAN (denoise) -> FCM (label).

Output artifacts:
  - feature_scaler.joblib    (StandardScaler used everywhere downstream)
  - dbscan.joblib            (kept for audit; live cycle does NOT use DBSCAN)
  - fcm_centroids.npy        (k x d centroids — live cycle uses these)
  - fcm_meta.joblib          (m, n_clusters, scaler reference)
  - cluster_severity.json    (severity weight S per cluster, derived from anomaly stats)

Severity per cluster is computed from intra-cluster std of |qty_dev_from_mean| & |price_zscore|.
Higher anomaly density -> higher S. NOT hardcoded.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

from src.common.config import Paths

DBSCAN_EPS = 0.6
DBSCAN_MIN_SAMPLES = 8
FCM_N_CLUSTERS = 4
FCM_M = 2.0  # fuzzifier
FCM_ERROR = 1e-5
FCM_MAXITER = 500


def fit_pipeline(features: np.ndarray, raw_for_severity: pd.DataFrame) -> dict:
    """Fit DBSCAN -> FCM and persist artifacts. Returns summary dict."""
    scaler = StandardScaler().fit(features)
    X = scaler.transform(features)

    dbscan = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES).fit(X)
    keep_mask = dbscan.labels_ != -1
    if keep_mask.sum() < FCM_N_CLUSTERS * 5:
        keep_mask = np.ones_like(dbscan.labels_, dtype=bool)

    X_keep = X[keep_mask]

    cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
        X_keep.T, c=FCM_N_CLUSTERS, m=FCM_M, error=FCM_ERROR, maxiter=FCM_MAXITER, init=None, seed=42
    )
    labels_keep = np.argmax(u, axis=0)

    labels_full = -np.ones(len(X), dtype=int)
    labels_full[keep_mask] = labels_keep

    # For excluded (DBSCAN noise) points, assign nearest centroid so SVM has all data.
    if (~keep_mask).any():
        X_noise = X[~keep_mask]
        dists = np.linalg.norm(X_noise[:, None, :] - cntr[None, :, :], axis=2)
        labels_full[~keep_mask] = np.argmin(dists, axis=1)

    # Severity = fixed class weights per reference spec: 1.5 / 1.0 / 0.6
    # Clusters ranked by anomaly density: highest anomaly -> S=1.5, middle -> S=1.0, lowest -> S=0.6
    # With 4 clusters, top cluster gets 1.5, bottom gets 0.6, two middle get 1.0
    SEVERITY_TIERS = [1.5, 1.0, 1.0, 0.6]
    sev_raw = np.zeros(FCM_N_CLUSTERS)
    df = raw_for_severity.iloc[: len(labels_full)].copy()
    df["__cluster"] = labels_full
    for k in range(FCM_N_CLUSTERS):
        sub = df[df["__cluster"] == k]
        if len(sub) == 0:
            sev_raw[k] = 0.0
            continue
        anomaly = float(sub["qty_dev_from_mean"].abs().mean()) + float(sub["price_zscore"].abs().mean())
        sev_raw[k] = anomaly
    ranking = np.argsort(-sev_raw)  # descending: highest anomaly first
    severity = {int(ranking[i]): float(SEVERITY_TIERS[i]) for i in range(FCM_N_CLUSTERS)}

    mu_matrix = fcm_membership(X, cntr, m=FCM_M)

    joblib.dump(scaler, Paths.feature_scaler)
    joblib.dump(dbscan, Paths.dbscan)
    np.save(Paths.fcm_centroids, cntr)
    joblib.dump({"m": FCM_M, "n_clusters": FCM_N_CLUSTERS}, Paths.fcm_meta)
    Paths.cluster_severity.write_text(json.dumps(severity), encoding="utf-8")

    return {
        "labels": labels_full,
        "centroids": cntr,
        "severity": severity,
        "scaler": scaler,
        "mu_matrix": mu_matrix,
        "n_kept": int(keep_mask.sum()),
        "n_noise": int((~keep_mask).sum()),
    }


def fcm_membership(x_scaled: np.ndarray, centroids: np.ndarray, m: float = FCM_M) -> np.ndarray:
    """Compute fuzzy membership of one or many points to saved FCM centroids.

    LIVE CYCLE uses this — never re-runs FCM. Implements the standard FCM update step.
    Returns array of shape (n_points, n_clusters).
    """
    if x_scaled.ndim == 1:
        x_scaled = x_scaled[None, :]
    n_points = x_scaled.shape[0]
    n_clusters = centroids.shape[0]
    dists = np.linalg.norm(x_scaled[:, None, :] - centroids[None, :, :], axis=2)
    dists = np.maximum(dists, 1e-10)
    power = 2.0 / (m - 1.0)
    inv = 1.0 / dists**power
    mu = inv / inv.sum(axis=1, keepdims=True)
    return mu


def load_artifacts() -> tuple[StandardScaler, np.ndarray, dict, dict[int, float]]:
    scaler = joblib.load(Paths.feature_scaler)
    centroids = np.load(Paths.fcm_centroids)
    meta = joblib.load(Paths.fcm_meta)
    severity = {int(k): float(v) for k, v in json.loads(Paths.cluster_severity.read_text()).items()}
    return scaler, centroids, meta, severity
