"""Sanity tests for the Intelligent Score composition."""
from __future__ import annotations

from src.common.schemas import Signals
from src.live.score import intelligent_score


def test_score_in_unit_interval():
    s = Signals(severity=0.5, gap_svm=0.5, mu_predicted=0.5, arima_multiplier=1.0, shap_cosine=0.5)
    assert 0.0 <= intelligent_score(s) <= 1.0


def test_arima_rising_amplifies():
    s_flat = Signals(severity=0.6, gap_svm=0.6, mu_predicted=0.6, arima_multiplier=1.0, shap_cosine=0.6)
    s_up = s_flat.model_copy(update={"arima_multiplier": 1.4})
    assert intelligent_score(s_up) > intelligent_score(s_flat)


def test_arima_declining_dampens():
    s_flat = Signals(severity=0.6, gap_svm=0.6, mu_predicted=0.6, arima_multiplier=1.0, shap_cosine=0.6)
    s_down = s_flat.model_copy(update={"arima_multiplier": 0.6})
    assert intelligent_score(s_down) < intelligent_score(s_flat)


def test_each_signal_moves_score_independently():
    base = Signals(severity=0.3, gap_svm=0.3, mu_predicted=0.3, arima_multiplier=1.0, shap_cosine=0.3)
    base_score = intelligent_score(base)
    for field in ("severity", "gap_svm", "mu_predicted", "shap_cosine"):
        bumped = base.model_copy(update={field: 0.9})
        assert intelligent_score(bumped) > base_score, f"{field} did not move the score"
