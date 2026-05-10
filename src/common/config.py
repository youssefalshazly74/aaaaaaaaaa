from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Paths:
    root = ROOT
    data_raw = ROOT / "data" / "raw"
    data_processed = ROOT / "data" / "processed"
    live_buffer = ROOT / "data" / "live_buffer.parquet"
    artifacts = ROOT / "artifacts"
    artifacts_backup = ROOT / "artifacts" / "_backup"
    logs = ROOT / "logs"
    decisions_log = ROOT / "logs" / "decisions.jsonl"
    actions_log = ROOT / "logs" / "actions.jsonl"

    dbscan = artifacts / "dbscan.joblib"
    fcm_centroids = artifacts / "fcm_centroids.npy"
    fcm_meta = artifacts / "fcm_meta.joblib"
    feature_scaler = artifacts / "feature_scaler.joblib"
    svm = artifacts / "svm_rbf.joblib"
    svm_classes = artifacts / "svm_classes.npy"
    shap_background = artifacts / "shap_background.npy"
    shap_cluster_means = artifacts / "shap_cluster_means.npy"
    rag_index = artifacts / "rag.faiss"
    rag_meta = artifacts / "rag_meta.joblib"
    arima_models = artifacts / "arima_models.pkl"
    arima_baseline = artifacts / "arima_baseline.pkl"
    feature_columns = artifacts / "feature_columns.json"
    cluster_severity = artifacts / "cluster_severity.json"

    @classmethod
    def ensure(cls) -> None:
        for p in [cls.data_raw, cls.data_processed, cls.artifacts, cls.artifacts_backup, cls.logs]:
            p.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ROOT / ".env"), extra="ignore")

    binance_symbol: str = "BTCUSDT"
    scrape_interval_sec: float = 2.0
    scrape_bootstrap_minutes: int = 15

    sendgrid_api_key: str = ""
    email_from: str = "alerts@example.com"
    email_to_analyst: str = "analyst@example.com"
    email_to_supervisor: str = "supervisor@example.com"
    email_to_compliance: str = "compliance@example.com"

    score_high: float = 0.75
    score_low: float = 0.40
    score_min: float = 0.15
    cosine_min: float = 0.55

    drift_gap_slope_threshold: float = -0.02
    drift_centroid_shift_threshold: float = 0.25
    drift_window_size: int = 200

    retrain_min_accuracy_delta: float = -0.03

    rag_k: int = 7
    arima_order: tuple[int, int, int] = (1, 1, 1)
    arima_seasonal: tuple[int, int, int, int] = (0, 0, 0, 0)


settings = Settings()
Paths.ensure()
