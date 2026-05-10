"""Section 1 — Intelligent Score: formula integrity, signal independence, and logging."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.common.schemas import Signals
from src.live.score import intelligent_score


# ── Formula integrity ─────────────────────────────────────────────────────────

class TestFormulaIntegrity:

    def test_score_is_product_of_five_signals(self, base_signals):
        """Score equals S × Gap × μ × ARIMA × SHAP exactly."""
        s = base_signals
        expected = s.severity * s.gap_svm * s.mu_predicted * s.arima_multiplier * s.shap_cosine
        assert intelligent_score(s) == pytest.approx(expected, abs=1e-9)

    def test_score_clipped_to_unit_interval(self):
        """Score is clipped to [0, 1] even if product exceeds 1."""
        s = Signals(severity=1.5, gap_svm=0.9, mu_predicted=0.9,
                    arima_multiplier=1.5, shap_cosine=0.95)
        assert 0.0 <= intelligent_score(s) <= 1.0

    @pytest.mark.parametrize("field", [
        "severity", "gap_svm", "mu_predicted", "arima_multiplier", "shap_cosine",
    ])
    def test_zeroing_any_signal_collapses_score(self, base_signals, field):
        """Setting any single signal to 0 makes the entire score 0."""
        zeroed = base_signals.model_copy(update={field: 0.0})
        assert intelligent_score(zeroed) == pytest.approx(0.0)

    @pytest.mark.parametrize("field", [
        "severity", "gap_svm", "mu_predicted", "shap_cosine",
    ])
    def test_each_signal_moves_score_independently(self, field):
        """Bumping any single signal (with others held constant) raises the score."""
        base = Signals(severity=0.3, gap_svm=0.3, mu_predicted=0.3,
                       arima_multiplier=1.0, shap_cosine=0.3)
        bumped = base.model_copy(update={field: 0.9})
        assert intelligent_score(bumped) > intelligent_score(base), \
            f"Increasing {field} did not raise the score"


# ── Signal independence ───────────────────────────────────────────────────────

class TestSignalIndependence:

    def test_signals_are_five_separate_fields(self):
        """Signals model has exactly five numeric fields."""
        fields = {f for f in Signals.model_fields}
        expected = {"severity", "gap_svm", "mu_predicted", "arima_multiplier", "shap_cosine"}
        assert fields == expected

    def test_no_signal_derives_from_another(self):
        """Changing one signal doesn't affect the value of any other signal."""
        s1 = Signals(severity=1.0, gap_svm=0.5, mu_predicted=0.5,
                     arima_multiplier=1.0, shap_cosine=0.5)
        s2 = Signals(severity=0.6, gap_svm=0.5, mu_predicted=0.5,
                     arima_multiplier=1.0, shap_cosine=0.5)
        assert s1.gap_svm == s2.gap_svm
        assert s1.mu_predicted == s2.mu_predicted
        assert s1.arima_multiplier == s2.arima_multiplier
        assert s1.shap_cosine == s2.shap_cosine


# ── ARIMA multiplier ─────────────────────────────────────────────────────────

class TestARIMAMultiplier:

    def test_arima_rising_amplifies(self):
        """ARIMA > 1.0 increases the score vs ARIMA = 1.0."""
        base = Signals(severity=0.6, gap_svm=0.6, mu_predicted=0.6,
                       arima_multiplier=1.0, shap_cosine=0.6)
        rising = base.model_copy(update={"arima_multiplier": 1.4})
        assert intelligent_score(rising) > intelligent_score(base)

    def test_arima_declining_dampens(self):
        """ARIMA < 1.0 decreases the score."""
        base = Signals(severity=0.6, gap_svm=0.6, mu_predicted=0.6,
                       arima_multiplier=1.0, shap_cosine=0.6)
        declining = base.model_copy(update={"arima_multiplier": 0.6})
        assert intelligent_score(declining) < intelligent_score(base)


# ── FCM membership ────────────────────────────────────────────────────────────

class TestFCMMembership:

    def test_membership_sums_to_one(self):
        """FCM membership across clusters sums to 1.0 for each point."""
        from src.train.cluster import fcm_membership
        centroids = np.array([[0.0, 0.0], [1.0, 1.0], [-1.0, -1.0]])
        pts = np.array([[0.5, 0.5], [-0.5, -0.5], [0.0, 0.0]])
        mu = fcm_membership(pts, centroids, m=2.0)
        np.testing.assert_allclose(mu.sum(axis=1), 1.0)

    def test_mu_varies_across_inputs(self):
        """Different input vectors get different μ — variance > 0.01."""
        from src.train.cluster import fcm_membership
        centroids = np.array([[0.0, 0.0], [5.0, 5.0], [-5.0, -5.0]])
        pts = np.array([
            [0.1, 0.1], [4.9, 4.9], [-4.9, -4.9],
            [2.5, 2.5], [-2.5, -2.5],
        ])
        mu = fcm_membership(pts, centroids, m=2.0)
        predicted_mu = mu[np.arange(len(pts)), np.argmax(mu, axis=1)]
        assert np.var(predicted_mu) > 0.01

    def test_mu_from_saved_centroids_not_refitted(self):
        """Live scoring uses fcm_membership() with saved centroids — never calls cmeans."""
        import src.live.score as score_mod
        # Verify that score_case calls cluster_mod.fcm_membership, not fuzz.cluster.cmeans
        import inspect
        source = inspect.getsource(score_mod.score_case)
        assert "fcm_membership" in source
        assert "cmeans(" not in source


# ── SHAP cosine ───────────────────────────────────────────────────────────────

class TestSHAPCosine:

    def test_cosine_function_correctness(self):
        """Cosine implementation returns correct values."""
        from src.live.score import _cosine
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert _cosine(a, b) == pytest.approx(0.0)
        assert _cosine(a, a) == pytest.approx(1.0)

    def test_cosine_zero_vector_returns_zero(self):
        """Zero-norm vector produces cosine = 0 (not NaN)."""
        from src.live.score import _cosine
        assert _cosine(np.zeros(3), np.array([1.0, 2.0, 3.0])) == 0.0

    def test_shap_cosine_computed_against_cluster_mean(self):
        """score_case uses cluster_means[k_idx] for cosine, not a fixed scalar."""
        import inspect
        from src.live import score as score_mod
        source = inspect.getsource(score_mod.score_case)
        assert "_shap_cluster_means[k_idx]" in source


# ── Logging ───────────────────────────────────────────────────────────────────

class TestScoreLogging:

    def test_decision_log_contains_all_five_signals(self, tmp_logs, make_case_score):
        """Every logged decision includes all five signal values."""
        from src.common.logging_utils import append_jsonl, read_jsonl
        from src.common.config import Paths

        case = make_case_score(score=0.5, cos=0.7)
        from src.live.react_engine import _emit
        from src.common.schemas import ReActPath
        _emit(case, ReActPath.DIRECT_DISPATCH, dispatch=True, human=False,
              rationale="test")

        records = read_jsonl(tmp_logs / "decisions.jsonl")
        assert len(records) == 1
        signals = records[0]["signals"]
        for key in ("severity", "gap_svm", "mu_predicted", "arima_multiplier", "shap_cosine"):
            assert key in signals, f"Signal '{key}' missing from logged decision"
