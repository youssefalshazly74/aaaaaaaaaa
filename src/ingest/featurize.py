"""Featurize raw trade ticks into the numeric vector used by every downstream module.

Used in BOTH cycles:
  - offline: featurize a whole DataFrame of historical ticks
  - live: featurize the latest tick using a rolling window of recent ticks

Feature engineering choices reflect a fraud-risk lens:
  - amount magnitudes (log scale)
  - deviation from rolling mean
  - frequency in last N seconds (burst detection)
  - price z-score over rolling window
  - imbalance: buyer-vs-maker ratio
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.common.config import Paths

FEATURE_COLUMNS = [
    "log_qty",
    "log_quote_qty",
    "qty_dev_from_mean",
    "price_zscore",
    "freq_30s",
    "buyer_maker_ratio_30s",
    "price_change_pct",
    "qty_to_median_ratio",
    "hour_sin",
    "hour_cos",
]

ROLLING_WINDOW = 60  # ticks for rolling stats


def _ensure_sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values("timestamp").reset_index(drop=True)


def _hour_cyclic(ts: pd.Series) -> tuple[pd.Series, pd.Series]:
    hour = ts.dt.hour + ts.dt.minute / 60.0
    angle = 2 * np.pi * hour / 24.0
    return np.sin(angle), np.cos(angle)


def featurize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Featurize a whole frame (offline). Returns numeric matrix + case_id + timestamp."""
    df = _ensure_sorted(df).copy()
    df["log_qty"] = np.log1p(df["qty"])
    df["log_quote_qty"] = np.log1p(df["quote_qty"])

    qty_roll_mean = df["qty"].rolling(ROLLING_WINDOW, min_periods=5).mean()
    qty_roll_median = df["qty"].rolling(ROLLING_WINDOW, min_periods=5).median()
    price_roll_mean = df["price"].rolling(ROLLING_WINDOW, min_periods=5).mean()
    price_roll_std = df["price"].rolling(ROLLING_WINDOW, min_periods=5).std().replace(0, np.nan)

    df["qty_dev_from_mean"] = (df["qty"] - qty_roll_mean) / qty_roll_mean.replace(0, np.nan)
    df["price_zscore"] = (df["price"] - price_roll_mean) / price_roll_std
    df["qty_to_median_ratio"] = df["qty"] / qty_roll_median.replace(0, np.nan)

    df["price_change_pct"] = df["price"].pct_change()

    ts_seconds = df["timestamp"].astype("int64") // 10**9
    freq = ts_seconds.rolling(ROLLING_WINDOW, min_periods=5).apply(
        lambda s: (s.iloc[-1] - s.iloc[0] + 1) and len(s) / max(s.iloc[-1] - s.iloc[0] + 1, 1),
        raw=False,
    )
    df["freq_30s"] = freq

    bm_roll = df["is_buyer_maker"].astype(int).rolling(ROLLING_WINDOW, min_periods=5).mean()
    df["buyer_maker_ratio_30s"] = bm_roll

    s, c = _hour_cyclic(df["timestamp"])
    df["hour_sin"] = s
    df["hour_cos"] = c

    df = df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    return df


def feature_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)


def save_feature_columns() -> None:
    Paths.feature_columns.write_text(json.dumps(FEATURE_COLUMNS), encoding="utf-8")


def load_feature_columns() -> list[str]:
    if Paths.feature_columns.exists():
        return json.loads(Paths.feature_columns.read_text(encoding="utf-8"))
    return FEATURE_COLUMNS


def featurize_one(history: pd.DataFrame, new_row: dict) -> dict[str, float] | None:
    """Featurize a single new tick using a recent history window.

    Returns None if there isn't enough history for a stable feature vector.
    """
    appended = pd.concat([history, pd.DataFrame([new_row])], ignore_index=True)
    out = featurize_frame(appended)
    if out.empty:
        return None
    last = out.iloc[-1]
    return {col: float(last[col]) for col in FEATURE_COLUMNS}
