"""Live S-ARIMA forecasting + drift signal 1 (gap_svm trend slope).

Two responsibilities:
  1. forecast_multiplier(cluster_id) — uses saved S-ARIMA model + baseline to compute
     a multiplier in (0.5, 1.5] capturing whether that cluster is rising or declining.
  2. record_gap(gap) / gap_slope() — keeps a rolling window of gap_svm values; the
     slope of a linear regression on those is drift signal 1.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from src.common.config import settings
from src.common.schemas import ArimaTrend
from src.train.arima_baseline import load as load_arima

_models: dict[int, object] | None = None
_baselines: dict[int, float] | None = None
_gap_window: deque[float] = deque(maxlen=settings.drift_window_size)


def _ensure_loaded() -> None:
    global _models, _baselines
    if _models is None or _baselines is None:
        _models, _baselines = load_arima()


def reload_models() -> None:
    global _models, _baselines
    _models, _baselines = load_arima()


def forecast_multiplier(cluster_id: int, steps: int = 1) -> tuple[float, ArimaTrend]:
    _ensure_loaded()
    assert _models is not None and _baselines is not None
    model = _models.get(cluster_id)
    baseline = _baselines.get(cluster_id, 1.0)
    if model is None:
        return 1.0, ArimaTrend.FLAT
    try:
        forecast = float(np.asarray(model.forecast(steps=steps)).mean())
    except Exception:  # noqa: BLE001
        return 1.0, ArimaTrend.FLAT
    multiplier = float(np.clip(forecast / max(baseline, 1e-6), 0.5, 1.5))
    if multiplier > 1.05:
        trend = ArimaTrend.RISING
    elif multiplier < 0.95:
        trend = ArimaTrend.DECLINING
    else:
        trend = ArimaTrend.FLAT
    return multiplier, trend


def record_gap(gap: float) -> None:
    _gap_window.append(float(gap))


def gap_slope() -> float:
    """Slope of the linear regression of recent gap_svm values vs index. Negative = degrading."""
    if len(_gap_window) < 10:
        return 0.0
    y = np.asarray(_gap_window, dtype=np.float64)
    x = np.arange(len(y), dtype=np.float64)
    x_mean = x.mean()
    y_mean = y.mean()
    denom = ((x - x_mean) ** 2).sum()
    if denom == 0:
        return 0.0
    return float(((x - x_mean) * (y - y_mean)).sum() / denom)


def gap_window_snapshot() -> list[float]:
    return list(_gap_window)


def reset_gap_window() -> None:
    _gap_window.clear()
