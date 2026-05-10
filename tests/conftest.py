"""Shared fixtures for the fraud-detection pipeline test suite."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.common.schemas import (
    ArimaTrend,
    CaseScore,
    Decision,
    RagVote,
    ReActPath,
    Signals,
)


# ── Feature fixtures ─────────────────────────────────────────────────────────

@pytest.fixture()
def sample_features() -> dict[str, float]:
    """Realistic feature vector for a borderline-anomalous trade."""
    return {
        "log_qty": 6.5,
        "log_quote_qty": 13.0,
        "qty_dev_from_mean": 45.0,
        "price_zscore": 2.5,
        "freq_30s": 12.0,
        "buyer_maker_ratio_30s": 0.3,
        "price_change_pct": 0.03,
        "qty_to_median_ratio": 5.0,
        "hour_sin": 0.5,
        "hour_cos": -0.5,
    }


@pytest.fixture()
def anomalous_features() -> dict[str, float]:
    """Feature vector designed to look fraud-like."""
    return {
        "log_qty": 9.0,
        "log_quote_qty": 16.0,
        "qty_dev_from_mean": 120.0,
        "price_zscore": 4.5,
        "freq_30s": 25.0,
        "buyer_maker_ratio_30s": 0.05,
        "price_change_pct": 0.08,
        "qty_to_median_ratio": 12.0,
        "hour_sin": 0.7,
        "hour_cos": -0.3,
    }


# ── Signal / Score fixtures ──────────────────────────────────────────────────

@pytest.fixture()
def base_signals() -> Signals:
    return Signals(
        severity=1.0, gap_svm=0.6, mu_predicted=0.5,
        arima_multiplier=1.0, shap_cosine=0.7,
    )


@pytest.fixture()
def make_case_score():
    """Factory fixture to build CaseScore with overridable fields."""
    def _make(
        score: float = 0.5,
        cos: float = 0.7,
        trend: ArimaTrend = ArimaTrend.FLAT,
        case_id: str | None = None,
        **signal_kw,
    ) -> CaseScore:
        signals = Signals(
            severity=signal_kw.get("severity", 1.0),
            gap_svm=signal_kw.get("gap_svm", 0.6),
            mu_predicted=signal_kw.get("mu_predicted", 0.5),
            arima_multiplier=signal_kw.get("arima_multiplier", 1.0),
            shap_cosine=cos,
        )
        return CaseScore(
            case_id=case_id or f"test-{score:.3f}",
            timestamp=datetime.now(timezone.utc),
            predicted_class=0,
            signals=signals,
            intelligent_score=score,
            arima_trend=trend,
            dominant_shap_feature="log_qty",
            shap_top_features=[("log_qty", 0.5), ("price_zscore", 0.3)],
        )
    return _make


# ── RAG vote helpers ─────────────────────────────────────────────────────────

@pytest.fixture()
def rag_majority_anomaly() -> RagVote:
    return RagVote(
        neighbor_outcomes=[1, 1, 1, 0, 0],
        majority=1, success_rate=0.6, is_tie=False, is_zero_success=False,
    )


@pytest.fixture()
def rag_tie() -> RagVote:
    return RagVote(
        neighbor_outcomes=[1, 0, 1, 0],
        majority=None, success_rate=0.5, is_tie=True, is_zero_success=False,
    )


@pytest.fixture()
def rag_zero_success() -> RagVote:
    return RagVote(
        neighbor_outcomes=[0, 0, 0, 0],
        majority=0, success_rate=0.0, is_tie=False, is_zero_success=True,
    )


# ── Temp log redirection ─────────────────────────────────────────────────────

@pytest.fixture()
def tmp_logs(tmp_path: Path, monkeypatch):
    """Redirect all log file paths to a temp directory so tests never pollute real logs."""
    monkeypatch.setattr("src.common.config.Paths.decisions_log", tmp_path / "decisions.jsonl")
    monkeypatch.setattr("src.common.config.Paths.actions_log", tmp_path / "actions.jsonl")
    monkeypatch.setattr("src.common.config.Paths.logs", tmp_path)
    return tmp_path
