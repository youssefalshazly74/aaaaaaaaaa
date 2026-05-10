from __future__ import annotations

from datetime import datetime
from enum import IntEnum
from typing import Any

from pydantic import BaseModel, Field


class ReActPath(IntEnum):
    DIRECT_DISPATCH = 1
    SHAP_RECHECK = 2
    RAG_TIE = 3
    RAG_ZERO_SUCCESS = 4
    RAG_AGREES_ARIMA_RISING = 5
    ARIMA_OVERRIDES_RAG = 6
    BELOW_MIN = 7


class ArimaTrend(IntEnum):
    DECLINING = -1
    FLAT = 0
    RISING = 1


class RawEvent(BaseModel):
    """A single live event scraped from the data source."""

    case_id: str
    timestamp: datetime
    symbol: str
    price: float
    qty: float
    quote_qty: float
    is_buyer_maker: bool


class FeatureVector(BaseModel):
    case_id: str
    timestamp: datetime
    features: dict[str, float]


class Signals(BaseModel):
    """Five INDEPENDENT signals — each measures something the others cannot."""

    severity: float = Field(..., description="S — class severity weight")
    gap_svm: float = Field(..., description="SVM top1 - top2 margin")
    mu_predicted: float = Field(..., description="FCM geometric membership for predicted cluster")
    arima_multiplier: float = Field(..., description="Per-cluster ARIMA forecast multiplier")
    shap_cosine: float = Field(..., description="Cosine to cluster-mean SHAP (implicit RAG)")


class CaseScore(BaseModel):
    case_id: str
    timestamp: datetime
    predicted_class: int
    signals: Signals
    intelligent_score: float
    arima_trend: ArimaTrend
    dominant_shap_feature: str
    shap_top_features: list[tuple[str, float]]


class RagVote(BaseModel):
    neighbor_outcomes: list[int]
    majority: int | None
    success_rate: float
    is_tie: bool
    is_zero_success: bool


class Decision(BaseModel):
    case_id: str
    timestamp: datetime
    path: ReActPath
    intelligent_score: float
    signals: Signals
    arima_trend: ArimaTrend
    rag_vote: RagVote | None = None
    dispatch: bool
    routed_to_human: bool
    rationale: str


class ActionRecord(BaseModel):
    case_id: str
    timestamp: datetime
    decision: Decision
    severity_tier: str  # "analyst" | "supervisor" | "compliance"
    recipients: list[str]
    subject: str
    body: str
    delivered: bool
    delivery_error: str | None = None


class DriftReport(BaseModel):
    timestamp: datetime
    gap_slope: float
    centroid_shift: float
    signal_1_fired: bool
    signal_2_fired: bool
    triggered_retrain: bool
    rolled_back: bool = False
    accuracy_before: float | None = None
    accuracy_after: float | None = None


class FeedbackRecord(BaseModel):
    case_id: str
    timestamp: datetime
    confirmed: bool  # True = true positive, False = false positive
    notes: str | None = None
