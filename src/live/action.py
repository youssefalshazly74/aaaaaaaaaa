"""Adaptive email action.

Action is dynamically computed at inference time from:
  - intelligent_score (severity tier)
  - dominant SHAP feature (what drove the decision)
  - ARIMA trend (what's happening to the cluster)
  - RAG vote (what historical evidence says)

NOT a lookup table. Recipient(s), subject prefix, body content all assembled here.

Sends via SendGrid. If SENDGRID_API_KEY is empty (e.g. in tests/dev), the email
is logged with delivered=False but no exception is raised — the audit trail is
still complete.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable

from src.common.config import Paths, settings
from src.common.logging_utils import append_jsonl
from src.common.schemas import ActionRecord, ArimaTrend, CaseScore, Decision

import requests


def _severity_tier(score: float, decision: Decision) -> tuple[str, list[str], str]:
    if decision.routed_to_human or score >= 0.85:
        return "compliance", [settings.email_to_compliance, settings.email_to_supervisor], "[CRITICAL]"
    if score >= settings.score_high:
        return "supervisor", [settings.email_to_supervisor], "[REVIEW]"
    return "analyst", [settings.email_to_analyst], "[INFO]"


def _arima_phrase(trend: ArimaTrend) -> str:
    return {
        ArimaTrend.RISING: "the cluster is trending upward (forecast multiplier > 1)",
        ArimaTrend.DECLINING: "the cluster is trending downward (forecast multiplier < 1)",
        ArimaTrend.FLAT: "the cluster is stable",
    }[trend]


def _rag_phrase(decision: Decision) -> str:
    if decision.rag_vote is None:
        return "RAG was not consulted (path resolved before retrieval)"
    v = decision.rag_vote
    if v.is_tie:
        return f"RAG retrieved {len(v.neighbor_outcomes)} neighbours but vote was tied"
    if v.is_zero_success:
        return "RAG found no anomaly precedent among nearest neighbours"
    return f"RAG majority = {'anomaly' if v.majority == 1 else 'benign'} (success rate {v.success_rate:.0%})"


def _build_body(case: CaseScore, decision: Decision) -> str:
    s = case.signals
    return (
        f"Case {case.case_id}\n"
        f"Detected: {case.timestamp.isoformat()}\n"
        f"Predicted cluster: {case.predicted_class}\n"
        f"\n"
        f"--- Intelligent Score ---\n"
        f"  composite           : {case.intelligent_score:.3f}\n"
        f"  severity (S)        : {s.severity:.3f}\n"
        f"  SVM gap             : {s.gap_svm:.3f}\n"
        f"  FCM membership (μ)  : {s.mu_predicted:.3f}\n"
        f"  ARIMA multiplier    : {s.arima_multiplier:.3f}\n"
        f"  SHAP cosine         : {s.shap_cosine:.3f}\n"
        f"\n"
        f"--- Reasoning ---\n"
        f"  ReAct path     : {decision.path.name} ({int(decision.path)})\n"
        f"  rationale      : {decision.rationale}\n"
        f"  dominant cause : {case.dominant_shap_feature}\n"
        f"  trend          : {_arima_phrase(case.arima_trend)}\n"
        f"  RAG            : {_rag_phrase(decision)}\n"
        f"\n"
        f"--- Top SHAP features ---\n"
        + "\n".join(f"  {n:24s} {v:+.4f}" for n, v in case.shap_top_features)
    )


def dispatch(case: CaseScore, decision: Decision) -> ActionRecord:
    tier, recipients, prefix = _severity_tier(case.intelligent_score, decision)
    subject = f"{prefix} fraud-risk alert · cluster {case.predicted_class} · score {case.intelligent_score:.2f}"
    body = _build_body(case, decision)

    delivered = False
    err: str | None = None
    if decision.dispatch:
        delivered, err = _send_via_sendgrid(recipients, subject, body)

    record = ActionRecord(
        case_id=case.case_id,
        timestamp=datetime.now(timezone.utc),
        decision=decision,
        severity_tier=tier,
        recipients=recipients,
        subject=subject,
        body=body,
        delivered=delivered,
        delivery_error=err,
    )
    append_jsonl(Paths.actions_log, record)
    return record



def _send_via_sendgrid(recipients: Iterable[str], subject: str, body: str) -> tuple[bool, str | None]:
    if not settings.sendgrid_api_key:
        return False, "SENDGRID_API_KEY missing"
    try:
        resp = requests.post(
            "https://api.sendgrid.com/v3/mail/send",
            headers={"Authorization": f"Bearer {settings.sendgrid_api_key}"},
            json={
                "personalizations": [{"to": [{"email": r} for r in recipients]}],
                "from": {"email": settings.email_from},
                "subject": subject,
                "content": [{"type": "text/plain", "value": body}],
            },
            timeout=15,
        )
        resp.raise_for_status()
        return True, None
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 403:
            return False, f"403 Forbidden: The sender address '{settings.email_from}' has not been verified in SendGrid. Please complete Single Sender Verification."
        err_text = e.response.text if e.response is not None else str(e)
        return False, f"SendGrid HTTP Error {e.response.status_code if e.response is not None else 'Unknown'}: {err_text}"
    except Exception as e:
        return False, str(e)
