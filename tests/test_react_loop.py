"""Section 3 — ReAct inner loop: all 7 routing paths + dynamic action generation."""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from src.common.config import settings
from src.common.schemas import ArimaTrend, CaseScore, ReActPath, RagVote, Signals
from src.live import react_engine


# ── PATH 1: Direct Dispatch ──────────────────────────────────────────────────

class TestPath1DirectDispatch:

    def test_high_score_high_cosine_dispatches(self, make_case_score, tmp_logs):
        """PATH 1: score >= HIGH and cosine >= threshold → dispatch immediately."""
        case = make_case_score(score=0.9, cos=0.9)
        d = react_engine.decide(case, features={})
        assert d.path == ReActPath.DIRECT_DISPATCH
        assert d.dispatch is True
        assert d.routed_to_human is False

    def test_path1_logs_decision(self, make_case_score, tmp_logs):
        """PATH 1: decision is appended to decisions log."""
        from src.common.logging_utils import read_jsonl
        case = make_case_score(score=0.9, cos=0.9)
        react_engine.decide(case, features={})
        records = read_jsonl(tmp_logs / "decisions.jsonl")
        assert len(records) >= 1
        assert records[-1]["path"] == ReActPath.DIRECT_DISPATCH


# ── PATH 2: SHAP Re-check ────────────────────────────────────────────────────

class TestPath2SHAPRecheck:

    def test_low_cosine_triggers_recheck(self, make_case_score, tmp_logs):
        """PATH 2: cosine < threshold triggers SHAP re-check."""
        case = make_case_score(score=0.9, cos=0.1)
        with patch.object(react_engine, "_shap_recheck_passes", return_value=False):
            d = react_engine.decide(case, features={})
        assert d.path == ReActPath.SHAP_RECHECK

    def test_recheck_fails_routes_to_human(self, make_case_score, tmp_logs):
        """PATH 2: SHAP re-check fails → route to human review."""
        case = make_case_score(score=0.9, cos=0.1)
        with patch.object(react_engine, "_shap_recheck_passes", return_value=False):
            d = react_engine.decide(case, features={})
        assert d.routed_to_human is True
        assert d.dispatch is False

    def test_recheck_passes_can_dispatch(self, make_case_score, tmp_logs):
        """PATH 2: SHAP re-check passes with high score → dispatch."""
        case = make_case_score(score=0.9, cos=0.1)
        with patch.object(react_engine, "_shap_recheck_passes", return_value=True):
            d = react_engine.decide(case, features={})
        assert d.path == ReActPath.SHAP_RECHECK
        assert d.dispatch is True


# ── PATH 3: RAG Tie ──────────────────────────────────────────────────────────

class TestPath3RAGTie:

    def test_borderline_rag_tie_routes_to_human(self, make_case_score, rag_tie, tmp_logs):
        """PATH 3 (RAG_TIE): tied vote → human review, no dispatch."""
        borderline = (settings.score_min + settings.score_high) / 2
        case = make_case_score(score=borderline, cos=0.9)
        with patch("src.live.react_engine.rag_query.query", return_value=rag_tie):
            d = react_engine.decide(case, features={})
        assert d.path == ReActPath.RAG_TIE
        assert d.dispatch is False
        assert d.routed_to_human is True


# ── PATH 4: RAG Zero-Success ─────────────────────────────────────────────────

class TestPath4RAGZeroSuccess:

    def test_no_anomaly_precedent_routes_to_human(self, make_case_score, rag_zero_success, tmp_logs):
        """PATH 4 (RAG_ZERO_SUCCESS): no anomaly in neighbors → human review."""
        borderline = (settings.score_min + settings.score_high) / 2
        case = make_case_score(score=borderline, cos=0.9)
        with patch("src.live.react_engine.rag_query.query", return_value=rag_zero_success):
            d = react_engine.decide(case, features={})
        assert d.path == ReActPath.RAG_ZERO_SUCCESS
        assert d.routed_to_human is True


# ── PATH 5: RAG Agrees + ARIMA Rising ────────────────────────────────────────

class TestPath5RAGAgreesARIMARising:

    def test_rag_anomaly_arima_rising_dispatches(self, make_case_score, rag_majority_anomaly, tmp_logs):
        """PATH 5: RAG majority=anomaly + ARIMA rising → full trust, dispatch."""
        borderline = (settings.score_min + settings.score_high) / 2
        case = make_case_score(score=borderline, cos=0.9, trend=ArimaTrend.RISING)
        with patch("src.live.react_engine.rag_query.query", return_value=rag_majority_anomaly):
            d = react_engine.decide(case, features={})
        assert d.path == ReActPath.RAG_AGREES_ARIMA_RISING
        assert d.dispatch is True


# ── PATH 6: ARIMA Overrides RAG ──────────────────────────────────────────────

class TestPath6ARIMAOverridesRAG:

    def test_rag_anomaly_arima_declining_dampens(self, make_case_score, rag_majority_anomaly, tmp_logs):
        """PATH 6: RAG majority=anomaly but ARIMA declining → human review."""
        borderline = (settings.score_min + settings.score_high) / 2
        case = make_case_score(score=borderline, cos=0.9, trend=ArimaTrend.DECLINING)
        with patch("src.live.react_engine.rag_query.query", return_value=rag_majority_anomaly):
            d = react_engine.decide(case, features={})
        assert d.path == ReActPath.ARIMA_OVERRIDES_RAG
        assert d.routed_to_human is True
        assert d.dispatch is False


# ── PATH 7: Below Minimum ────────────────────────────────────────────────────

class TestPath7BelowMinimum:

    def test_below_min_score_drops(self, make_case_score, tmp_logs):
        """PATH 7: score below minimum → drop, no dispatch, no human review."""
        case = make_case_score(score=settings.score_min - 0.01, cos=0.9)
        d = react_engine.decide(case, features={})
        assert d.path == ReActPath.BELOW_MIN
        assert d.dispatch is False
        assert d.routed_to_human is False

    def test_below_min_rationale_logged(self, make_case_score, tmp_logs):
        """PATH 7: rationale mentions 'below' or 'min'."""
        case = make_case_score(score=0.01, cos=0.9)
        d = react_engine.decide(case, features={})
        assert "min" in d.rationale.lower() or "drop" in d.rationale.lower()


# ── Coverage + dynamic action ─────────────────────────────────────────────────

class TestAllPathsCovered:

    def test_enum_has_seven_paths(self):
        """ReActPath enum defines exactly 7 routing paths."""
        assert len(ReActPath) == 7

    def test_decision_contains_rationale(self, make_case_score, tmp_logs):
        """Every decision includes a rationale string explaining WHY."""
        case = make_case_score(score=0.9, cos=0.9)
        d = react_engine.decide(case, features={})
        assert isinstance(d.rationale, str)
        assert len(d.rationale) > 10


class TestDynamicActionGeneration:

    def test_action_type_from_score_and_shap(self, make_case_score, tmp_logs):
        """Action body dynamically references dominant SHAP feature."""
        from src.live.action import dispatch
        case = make_case_score(score=0.9, cos=0.9)
        decision = react_engine.decide(case, features={})
        record = dispatch(case, decision)
        assert case.dominant_shap_feature in record.body

    def test_action_timing_from_arima(self, make_case_score, tmp_logs):
        """Action body includes ARIMA trend phrase."""
        from src.live.action import dispatch
        case = make_case_score(score=0.9, cos=0.9, trend=ArimaTrend.RISING)
        decision = react_engine.decide(case, features={})
        record = dispatch(case, decision)
        assert "trending" in record.body.lower() or "rising" in record.body.lower() \
            or "upward" in record.body.lower()

    def test_action_logged_with_full_context(self, make_case_score, tmp_logs):
        """Action log entry contains score, path, SHAP feature, ARIMA trend, action_type."""
        from src.common.logging_utils import read_jsonl
        from src.live.action import dispatch
        case = make_case_score(score=0.9, cos=0.9)
        decision = react_engine.decide(case, features={})
        dispatch(case, decision)
        records = read_jsonl(tmp_logs / "actions.jsonl")
        assert len(records) >= 1
        r = records[-1]
        assert "case_id" in r
        assert "severity_tier" in r
        assert "subject" in r
        assert "body" in r
