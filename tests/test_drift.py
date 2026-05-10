"""Single-signal drift must NOT trigger; dual-signal MUST."""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

from src.common.config import settings
from src.live import arima_live, drift


def _seed_window(slope_below_threshold: bool) -> None:
    arima_live.reset_gap_window()
    if slope_below_threshold:
        # decreasing series → strongly negative slope
        for i in range(50):
            arima_live.record_gap(1.0 - i * 0.05)
    else:
        # flat
        for _ in range(50):
            arima_live.record_gap(0.5)


def test_signal_1_alone_no_retrain():
    _seed_window(slope_below_threshold=True)
    with patch.object(drift, "centroid_shift_from_buffer", return_value=0.0):
        report = drift.check_and_maybe_retrain()
    assert report.signal_1_fired is True
    assert report.signal_2_fired is False
    assert report.triggered_retrain is False


def test_signal_2_alone_no_retrain():
    _seed_window(slope_below_threshold=False)
    big_shift = settings.drift_centroid_shift_threshold + 0.2
    with patch.object(drift, "centroid_shift_from_buffer", return_value=big_shift):
        report = drift.check_and_maybe_retrain()
    assert report.signal_1_fired is False
    assert report.signal_2_fired is True
    assert report.triggered_retrain is False


def test_dual_signal_triggers_retrain_attempt():
    _seed_window(slope_below_threshold=True)
    big_shift = settings.drift_centroid_shift_threshold + 0.2
    with patch.object(drift, "centroid_shift_from_buffer", return_value=big_shift), patch.object(
        drift, "_retrain_pipeline", return_value=0.85
    ), patch.object(drift, "_snapshot_artifacts"), patch.object(drift, "_restore_artifacts"), patch.object(
        drift.arima_live, "reload_models"
    ), patch.object(drift.live_score, "reload_all"), patch.object(drift.rag_query, "reload"):
        report = drift.check_and_maybe_retrain()
    assert report.triggered_retrain is True
