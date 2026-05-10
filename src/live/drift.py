"""Outer loop — dual-signal drift detection + autonomous retrain with rollback.

Signal 1 (degradation):  rolling slope of gap_svm < DRIFT_GAP_SLOPE_THRESHOLD
Signal 2 (distribution): mean Euclidean shift of recent feature vectors from saved centroids
                         > DRIFT_CENTROID_SHIFT_THRESHOLD

EITHER ALONE = noise. BOTH must fire in the same window.

When both fire:
  1. snapshot current artifacts to artifacts/_backup/
  2. re-run full offline pipeline (DBSCAN -> FCM -> SVM -> SHAP -> RAG -> ARIMA)
  3. evaluate new SVM cv accuracy vs old baseline
  4. if delta < RETRAIN_MIN_ACCURACY_DELTA -> roll back from backup
  5. force-reload all live modules' cached models
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import Paths, settings
from src.common.logging_utils import append_jsonl
from src.common.schemas import DriftReport
from src.ingest.featurize import FEATURE_COLUMNS, featurize_frame
from src.live import arima_live, rag_query
from src.live import score as live_score
from src.train import arima_baseline, classify, cluster, explain_setup, rag_build
from src.train.cluster import load_artifacts as load_cluster_artifacts


DRIFT_LOG = Paths.logs / "drift.jsonl"
ACCURACY_BASELINE_FILE = Paths.artifacts / "svm_cv_baseline.json"


def _read_baseline_accuracy() -> float:
    if not ACCURACY_BASELINE_FILE.exists():
        return 0.0
    return float(json.loads(ACCURACY_BASELINE_FILE.read_text())["cv_accuracy"])


def _write_baseline_accuracy(acc: float) -> None:
    ACCURACY_BASELINE_FILE.write_text(json.dumps({"cv_accuracy": acc}))


def centroid_shift_from_buffer() -> float:
    """Signal 2: mean Euclidean distance from each recent live point to its nearest centroid,
    relative to saved baseline.
    """
    if not Paths.live_buffer.exists():
        return 0.0
    df = pd.read_parquet(Paths.live_buffer)
    if len(df) < 50:
        return 0.0
    feat = featurize_frame(df)
    if feat.empty:
        return 0.0
    X = feat[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    scaler, centroids, _meta, _sev = load_cluster_artifacts()
    Xs = scaler.transform(X)
    # nearest centroid distance per point
    d = np.linalg.norm(Xs[:, None, :] - centroids[None, :, :], axis=2).min(axis=1)
    return float(d.mean())


def check_and_maybe_retrain() -> DriftReport:
    slope = arima_live.gap_slope()
    shift = centroid_shift_from_buffer()
    sig1 = slope <= settings.drift_gap_slope_threshold
    sig2 = shift >= settings.drift_centroid_shift_threshold
    triggered = sig1 and sig2

    report = DriftReport(
        timestamp=datetime.now(timezone.utc),
        gap_slope=slope,
        centroid_shift=shift,
        signal_1_fired=sig1,
        signal_2_fired=sig2,
        triggered_retrain=triggered,
    )

    if not triggered:
        append_jsonl(DRIFT_LOG, report)
        return report

    acc_before = _read_baseline_accuracy()
    _snapshot_artifacts(Paths.artifacts_backup)
    try:
        acc_after = _retrain_pipeline()
    except Exception:  # noqa: BLE001
        _restore_artifacts(Paths.artifacts_backup)
        report.rolled_back = True
        report.accuracy_before = acc_before
        report.accuracy_after = None
        append_jsonl(DRIFT_LOG, report)
        return report

    rollback = (acc_after - acc_before) < settings.retrain_min_accuracy_delta
    if rollback:
        _restore_artifacts(Paths.artifacts_backup)
    else:
        _write_baseline_accuracy(acc_after)

    # Reload all caches in live modules
    arima_live.reload_models()
    live_score.reload_all()
    rag_query.reload()
    arima_live.reset_gap_window()

    report.rolled_back = rollback
    report.accuracy_before = acc_before
    report.accuracy_after = acc_after
    append_jsonl(DRIFT_LOG, report)
    return report


def _snapshot_artifacts(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for f in Paths.artifacts.iterdir():
        if f.is_file():
            shutil.copy2(f, dest / f.name)


def _restore_artifacts(src: Path) -> None:
    if not src.exists():
        return
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, Paths.artifacts / f.name)


def _retrain_pipeline() -> float:
    """Run full offline pipeline on the union of raw + live_buffer. Returns new SVM cv acc."""
    raw_files = sorted(Paths.data_raw.glob("*.parquet"))
    frames = [pd.read_parquet(f) for f in raw_files]
    if Paths.live_buffer.exists():
        frames.append(pd.read_parquet(Paths.live_buffer))
    if not frames:
        raise RuntimeError("no data available for retraining")
    raw = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["case_id"])

    feat_df = featurize_frame(raw)
    X = feat_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)

    cl_out = cluster.fit_pipeline(X, feat_df[FEATURE_COLUMNS + ["qty_dev_from_mean", "price_zscore"]])
    Xs = cl_out["scaler"].transform(X)
    labels = cl_out["labels"]

    cls_out = classify.train(Xs, labels)
    svm = classify.load_classifier()
    explain_setup.build(svm, Xs, labels)
    explainer = explain_setup.load_explainer(svm)
    rag_build.build(svm, explainer, Xs, labels, cl_out["severity"])
    arima_baseline.fit(feat_df["timestamp"], labels, n_clusters=cluster.FCM_N_CLUSTERS)

    return float(cls_out["cv_accuracy"])
