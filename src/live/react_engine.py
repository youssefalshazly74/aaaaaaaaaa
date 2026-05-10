"""ReAct inner loop — 7 routing paths. Heart of the agentic system.

Path mapping (rubric requires all 7 reachable & demoed):
  1 DIRECT_DISPATCH         — score >= HIGH AND shap_cosine >= COS_MIN -> dispatch immediately
  2 SHAP_RECHECK            — shap_cosine < COS_MIN (any score) -> re-explain with extra samples,
                              if still unreliable -> human review
  3 RAG_TIE                 — borderline score, RAG vote tied -> human review
  4 RAG_ZERO_SUCCESS        — borderline score, no anomaly precedent -> human review
  5 RAG_AGREES_ARIMA_RISING — borderline + RAG votes anomaly + ARIMA rising -> dispatch
  6 ARIMA_OVERRIDES_RAG     — borderline + RAG votes anomaly BUT ARIMA declining -> human review
                              (also covers RAG votes benign + ARIMA rising — uncertain, human)
  7 BELOW_MIN               — score < SCORE_MIN -> drop / log only
"""
from __future__ import annotations

from datetime import datetime, timezone

from src.common.config import Paths, settings
from src.common.logging_utils import append_jsonl
from src.common.schemas import ArimaTrend, CaseScore, Decision, ReActPath, RagVote
from src.live import rag_query, score as live_score
from src.live.score import _per_case_shap  # noqa: PLC2701  (intentional internal reuse for re-check)


SHAP_RECHECK_NSAMPLES = 80


def _shap_recheck_passes(features: dict[str, float], predicted_class: int) -> bool:
    """Re-run SHAP with more samples; treat as 'reliable' if the new cosine clears threshold."""
    import numpy as np
    from src.ingest.featurize import FEATURE_COLUMNS

    live_score._ensure_loaded()  # noqa: SLF001
    scaler = live_score._scaler  # noqa: SLF001
    svm = live_score._svm  # noqa: SLF001
    explainer = live_score._explainer  # noqa: SLF001
    cluster_means = live_score._shap_cluster_means  # noqa: SLF001
    assert scaler is not None and svm is not None and explainer is not None and cluster_means is not None

    from src.train.cluster import fcm_membership

    x = np.asarray([features[c] for c in FEATURE_COLUMNS], dtype=np.float64)
    x_scaled = scaler.transform(x[None, :])[0]
    centroids = live_score._centroids  # noqa: SLF001
    meta = live_score._meta  # noqa: SLF001
    assert centroids is not None and meta is not None
    mu = fcm_membership(x_scaled[None, :], centroids, m=meta["m"])[0]
    x_with_mu = np.hstack([x_scaled, mu])
    sv = explainer.shap_values(x_with_mu[None, :], nsamples=SHAP_RECHECK_NSAMPLES)
    classes = list(svm.classes_)
    k_idx = classes.index(int(predicted_class))
    if isinstance(sv, list):
        per = sv[k_idx][0]
    elif sv.ndim == 3:
        per = sv[0, :, k_idx]
    else:
        per = sv[0]
    a = per
    b = cluster_means[k_idx]
    na = float((a @ a) ** 0.5)
    nb = float((b @ b) ** 0.5)
    if na == 0 or nb == 0:
        return False
    cos = float(a @ b / (na * nb))
    return cos >= settings.cosine_min


def decide(case_score: CaseScore, features: dict[str, float]) -> Decision:
    score = case_score.intelligent_score
    cos = case_score.signals.shap_cosine
    arima_trend = case_score.arima_trend

    if score < settings.score_min:
        return _emit(
            case_score,
            ReActPath.BELOW_MIN,
            dispatch=False,
            human=False,
            rationale=f"score {score:.3f} < min {settings.score_min}; drop/log only",
        )

    if cos < settings.cosine_min:
        passes = _shap_recheck_passes(features, case_score.predicted_class)
        return _emit(
            case_score,
            ReActPath.SHAP_RECHECK,
            dispatch=passes and score >= settings.score_high,
            human=not passes,
            rationale=(
                f"shap_cos {cos:.3f} < min {settings.cosine_min}; re-checked -> "
                f"{'reliable' if passes else 'still unreliable, route to human'}"
            ),
        )

    if score >= settings.score_high:
        return _emit(
            case_score,
            ReActPath.DIRECT_DISPATCH,
            dispatch=True,
            human=False,
            rationale=f"score {score:.3f} >= high {settings.score_high} AND shap_cos OK; direct dispatch",
        )

    # borderline -> RAG
    vote = rag_query.query(features, case_score.predicted_class)

    if vote.is_tie:
        return _emit(
            case_score,
            ReActPath.RAG_TIE,
            dispatch=False,
            human=True,
            rationale=f"borderline score {score:.3f}; RAG tied {vote.neighbor_outcomes}; human review",
            vote=vote,
        )

    if vote.is_zero_success:
        return _emit(
            case_score,
            ReActPath.RAG_ZERO_SUCCESS,
            dispatch=False,
            human=True,
            rationale=f"borderline score {score:.3f}; no anomaly precedent in RAG; human review",
            vote=vote,
        )

    # vote has a clear majority — now ARIMA either confirms or overrides
    if vote.majority == 1 and arima_trend == ArimaTrend.RISING:
        return _emit(
            case_score,
            ReActPath.RAG_AGREES_ARIMA_RISING,
            dispatch=True,
            human=False,
            rationale=(
                f"borderline score {score:.3f}; RAG majority=anomaly "
                f"(rate {vote.success_rate:.2f}); ARIMA rising — full trust, dispatch"
            ),
            vote=vote,
        )

    # otherwise ARIMA dampens or contradicts -> human
    return _emit(
        case_score,
        ReActPath.ARIMA_OVERRIDES_RAG,
        dispatch=False,
        human=True,
        rationale=(
            f"borderline score {score:.3f}; RAG majority={vote.majority} "
            f"but ARIMA trend={arima_trend.name}; dampened to human review"
        ),
        vote=vote,
    )


def _emit(
    case: CaseScore,
    path: ReActPath,
    *,
    dispatch: bool,
    human: bool,
    rationale: str,
    vote: RagVote | None = None,
) -> Decision:
    decision = Decision(
        case_id=case.case_id,
        timestamp=datetime.now(timezone.utc),
        path=path,
        intelligent_score=case.intelligent_score,
        signals=case.signals,
        arima_trend=case.arima_trend,
        rag_vote=vote,
        dispatch=dispatch,
        routed_to_human=human,
        rationale=rationale,
    )
    append_jsonl(Paths.decisions_log, decision)
    return decision
