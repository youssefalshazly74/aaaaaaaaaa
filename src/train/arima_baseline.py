"""Step 4c — Fit one S-ARIMA per cluster on the cluster's frequency time-series.

We bin the training data into fixed time windows (default 1 minute) and count how
many cases per cluster fall in each bin. The resulting per-cluster series is what
S-ARIMA models. At live time, arima_live forecasts the next bin's count — the
multiplier is forecast / recent_mean; >1 = rising, <1 = declining.

Also persists `arima_baseline` = recent mean per cluster so the live module
can normalize forecasts into a multiplier without re-loading raw history.
"""
from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.common.config import Paths, settings

BIN_SECONDS = 60
RECENT_BINS_FOR_BASELINE = 30


def _series_per_cluster(timestamps: pd.Series, labels: np.ndarray, n_clusters: int) -> dict[int, pd.Series]:
    df = pd.DataFrame({"ts": pd.to_datetime(timestamps).dt.tz_convert(None) if hasattr(pd.to_datetime(timestamps).dt, "tz_convert") else pd.to_datetime(timestamps), "k": labels})
    df["bin"] = df["ts"].dt.floor(f"{BIN_SECONDS}s")
    out: dict[int, pd.Series] = {}
    full_index = pd.date_range(df["bin"].min(), df["bin"].max(), freq=f"{BIN_SECONDS}s")
    for k in range(n_clusters):
        s = df[df["k"] == k].groupby("bin").size().reindex(full_index, fill_value=0)
        out[k] = s
    return out


def fit(timestamps: pd.Series, labels: np.ndarray, n_clusters: int) -> dict:
    series_map = _series_per_cluster(timestamps, labels, n_clusters)
    models: dict[int, object] = {}
    baselines: dict[int, float] = {}
    for k, s in series_map.items():
        if len(s) < 10 or s.sum() == 0:
            models[k] = None
            baselines[k] = float(max(s.mean(), 1.0))
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = SARIMAX(
                    s.astype(float),
                    order=settings.arima_order,
                    seasonal_order=settings.arima_seasonal,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False)
            models[k] = m
        except Exception:  # noqa: BLE001
            models[k] = None
        baselines[k] = float(max(s.tail(RECENT_BINS_FOR_BASELINE).mean(), 1.0))

    with Paths.arima_models.open("wb") as f:
        pickle.dump(models, f)
    with Paths.arima_baseline.open("wb") as f:
        pickle.dump(baselines, f)
    return {"clusters_modeled": sum(1 for m in models.values() if m is not None), "baselines": baselines}


def load() -> tuple[dict[int, object], dict[int, float]]:
    with Paths.arima_models.open("rb") as f:
        models = pickle.load(f)
    with Paths.arima_baseline.open("rb") as f:
        baselines = pickle.load(f)
    return models, baselines
