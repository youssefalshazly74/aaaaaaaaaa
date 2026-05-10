"""FastAPI service — one endpoint per loop layer.

  POST /sense     -> Sense layer:  raw event in -> featurized vector out
  POST /reason    -> Reason layer: features in  -> CaseScore (5 signals + intelligent score)
  POST /act       -> Act layer:    runs the FULL inner ReAct loop end-to-end + dispatch
  POST /retrain   -> Outer loop:   manually trigger drift check + retrain
  GET  /audit     -> retrieve full-context action records
  GET  /decisions -> retrieve recent decisions (path id + signals)
  GET  /drift     -> retrieve drift reports
  POST /feedback  -> submit human feedback on a past case (closes the adapt loop)
  GET  /health    -> liveness
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.common.config import Paths
from src.common.logging_utils import append_jsonl, read_jsonl
from src.common.schemas import (
    ActionRecord,
    CaseScore,
    Decision,
    DriftReport,
    FeatureVector,
    FeedbackRecord,
    RawEvent,
)
from src.ingest.featurize import featurize_one
from src.live import action, arima_live, drift, react_engine, score


app = FastAPI(title="SRA Fraud-Risk Agent")


def _history_df() -> pd.DataFrame:
    if Paths.live_buffer.exists():
        return pd.read_parquet(Paths.live_buffer).tail(200)
    files = sorted(Paths.data_raw.glob("*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.read_parquet(files[-1]).tail(200)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "now": datetime.now(timezone.utc).isoformat()}


@app.post("/sense", response_model=FeatureVector)
def sense(event: RawEvent) -> FeatureVector:
    history = _history_df()
    feats = featurize_one(history, event.model_dump())
    if feats is None:
        raise HTTPException(422, "insufficient history to featurize this event")
    return FeatureVector(case_id=event.case_id, timestamp=event.timestamp, features=feats)


class FeaturesIn(BaseModel):
    case_id: str
    features: dict[str, float]


@app.post("/reason", response_model=CaseScore)
def reason(payload: FeaturesIn) -> CaseScore:
    return score.score_case(payload.case_id, payload.features)


class ActIn(BaseModel):
    event: RawEvent | None = None
    features: FeaturesIn | None = None


@app.post("/act", response_model=ActionRecord)
def act(payload: ActIn) -> ActionRecord:
    """Full inner ReAct loop: sense (if raw event given) -> reason -> decide -> act -> log."""
    if payload.features is not None:
        case_id = payload.features.case_id
        feats = payload.features.features
    elif payload.event is not None:
        history = _history_df()
        feats = featurize_one(history, payload.event.model_dump())
        if feats is None:
            raise HTTPException(422, "insufficient history to featurize")
        case_id = payload.event.case_id
    else:
        raise HTTPException(422, "must provide either `event` or `features`")

    case = score.score_case(case_id, feats)
    decision = react_engine.decide(case, feats)
    return action.dispatch(case, decision)


@app.post("/retrain", response_model=DriftReport)
def retrain() -> DriftReport:
    return drift.check_and_maybe_retrain()


@app.get("/audit")
def audit(case_id: str | None = None, limit: int = 50) -> list[dict]:
    records = read_jsonl(Paths.actions_log, limit=limit)
    if case_id:
        records = [r for r in records if r.get("case_id") == case_id]
    return records


@app.get("/decisions")
def decisions(limit: int = 100) -> list[dict]:
    return read_jsonl(Paths.decisions_log, limit=limit)


@app.get("/drift")
def drift_log(limit: int = 50) -> list[dict]:
    return read_jsonl(Paths.logs / "drift.jsonl", limit=limit)


@app.post("/feedback")
def feedback(record: FeedbackRecord) -> dict:
    append_jsonl(Paths.logs / "feedback.jsonl", record)
    return {"stored": True, "case_id": record.case_id}


# ── Reference-spec aligned endpoints ──────────────────────────────────────────

@app.get("/api/v1/patient/{case_id}/score")
def patient_score(case_id: str) -> dict:
    """Score + all 5 components for a previously processed case."""
    records = read_jsonl(Paths.decisions_log, limit=500)
    matches = [r for r in records if r.get("case_id") == case_id]
    if not matches:
        raise HTTPException(404, f"No decision found for case_id={case_id}")
    return matches[-1]


@app.get("/api/v1/patient/{case_id}/shap")
def patient_shap(case_id: str) -> dict:
    """SHAP explanation for a previously processed case (from decision signals)."""
    records = read_jsonl(Paths.decisions_log, limit=500)
    matches = [r for r in records if r.get("case_id") == case_id]
    if not matches:
        raise HTTPException(404, f"No decision found for case_id={case_id}")
    last = matches[-1]
    signals = last.get("signals", {})
    # SHAP top features are embedded in the action body — parse from actions_log if available
    action_records = read_jsonl(Paths.actions_log, limit=500)
    action_matches = [r for r in action_records if r.get("case_id") == case_id]
    body_lines = action_matches[-1].get("body", "") if action_matches else ""
    return {
        "case_id": case_id,
        "shap_cosine": signals.get("shap_cosine"),
        "predicted_class": last.get("predicted_class"),
        "intelligent_score": last.get("intelligent_score"),
        "path": last.get("path"),
        "shap_in_body": body_lines,
    }


@app.get("/api/v1/cluster/{k}/arima")
def cluster_arima(k: int) -> dict:
    """Cluster trend + ARIMA multiplier for cluster k."""
    multiplier, trend = arima_live.forecast_multiplier(k)
    return {
        "cluster": k,
        "arima_multiplier": multiplier,
        "trend": trend.name if hasattr(trend, "name") else str(trend),
        "action": "amplify" if multiplier > 1.05 else ("dampen" if multiplier < 0.95 else "stable"),
    }


class ThresholdUpdate(BaseModel):
    score_high: float | None = None
    score_low: float | None = None
    score_min: float | None = None
    cosine_min: float | None = None


@app.put("/api/v1/thresholds")
def update_thresholds(update: ThresholdUpdate) -> dict:
    """Adjust T₁ and T₂ thresholds at runtime."""
    from src.common.config import settings as _settings
    updated: dict = {}
    if update.score_high is not None:
        _settings.score_high = update.score_high
        updated["score_high"] = update.score_high
    if update.score_low is not None:
        _settings.score_low = update.score_low
        updated["score_low"] = update.score_low
    if update.score_min is not None:
        _settings.score_min = update.score_min
        updated["score_min"] = update.score_min
    if update.cosine_min is not None:
        _settings.cosine_min = update.cosine_min
        updated["cosine_min"] = update.cosine_min
    return {"updated": updated, "current": {
        "score_high": _settings.score_high,
        "score_low": _settings.score_low,
        "score_min": _settings.score_min,
        "cosine_min": _settings.cosine_min,
    }}
