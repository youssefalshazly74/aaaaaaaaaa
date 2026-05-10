"""Offline training orchestrator.

Reads all parquet files in data/raw/, featurizes them, then runs:
  Step 2 (DBSCAN -> FCM) -> Step 3 (SVM RBF) -> 4a (SHAP) -> 4b (RAG) -> 4c (S-ARIMA)

Writes every artifact to artifacts/. Idempotent — safe to re-run.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from src.common.config import Paths
from src.ingest.featurize import FEATURE_COLUMNS, feature_matrix, featurize_frame, save_feature_columns
from src.train import arima_baseline, classify, cluster, explain_setup, rag_build


def _load_raw() -> pd.DataFrame:
    files = [f for f in sorted(Paths.data_raw.glob("*.parquet")) if not f.name.startswith("._")]
    if not files:
        raise SystemExit(
            f"No raw parquet found in {Paths.data_raw}. Run `python -m src.ingest.scraper --bootstrap` first."
        )
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-processed", action="store_true", help="also write featurized frame to data/processed/")
    args = parser.parse_args()

    print("[run_all] Loading raw data ...")
    raw = _load_raw()
    print(f"[run_all] {len(raw):,} raw rows from {raw['symbol'].nunique()} symbols")

    print("[run_all] Featurizing ...")
    feat_df = featurize_frame(raw)
    if feat_df.empty:
        sys.exit("Featurization produced no rows. Need a longer bootstrap window.")
    save_feature_columns()
    if args.save_processed:
        feat_df.to_parquet(Paths.data_processed / "features.parquet", index=False)
    X = feature_matrix(feat_df)
    print(f"[run_all] feature matrix: {X.shape}")

    print("[run_all] Step 2: DBSCAN -> FCM ...")
    cl_out = cluster.fit_pipeline(X, feat_df)
    print(
        f"[run_all]   kept={cl_out['n_kept']} noise={cl_out['n_noise']} "
        f"severity={cl_out['severity']}"
    )

    X_scaled = cl_out["scaler"].transform(X)
    labels = cl_out["labels"]
    mu_matrix = cl_out["mu_matrix"]

    print("[run_all] Step 3: SVM(RBF) with mu features appended ...")
    cls_out = classify.train(X_scaled, mu_matrix, labels)
    print(f"[run_all]   cv_acc={cls_out['cv_accuracy']:.3f} n_classes={cls_out['n_classes']}")

    svm = classify.load_classifier()
    X_with_mu = np.hstack([X_scaled, mu_matrix])

    print("[run_all] Step 4a: SHAP background + cluster means ...")
    shap_out = explain_setup.build(svm, X_with_mu, labels)
    print(f"[run_all]   bg={shap_out['background_size']} sample={shap_out['sample_size']}")

    print("[run_all] Step 4b: RAG (FAISS) index ...")
    explainer = explain_setup.load_explainer(svm)
    rag_out = rag_build.build(svm, explainer, X_with_mu, labels, cl_out["severity"])
    print(f"[run_all]   indexed={rag_out['size']} anomaly_rate={rag_out['anomaly_rate']:.2%}")

    print("[run_all] Step 4c: S-ARIMA per cluster ...")
    a_out = arima_baseline.fit(feat_df["timestamp"], labels, n_clusters=cluster.FCM_N_CLUSTERS)
    print(f"[run_all]   modeled={a_out['clusters_modeled']} baselines={a_out['baselines']}")

    print("[run_all] Running post-training sanity checks ...")
    # Sanity check 1: mu_predicted variance across clusters for recent data
    sample_mu = mu_matrix[:500] if len(mu_matrix) > 500 else mu_matrix
    mu_var = np.var(sample_mu, axis=1).mean()
    if mu_var < 0.01:
        print(f"[!] WARNING: FCM membership variance is critically low ({mu_var:.4f} < 0.01). Scaler may be stale.")
    else:
        print(f"[run_all]   mu variance check passed ({mu_var:.4f} >= 0.01)")

    # Sanity check 2: ARIMA multiplier > 0.5
    from src.live import arima_live
    arima_live.reload_models()
    mult, _ = arima_live.forecast_multiplier(0)
    if mult <= 0.5:
        print(f"[!] WARNING: ARIMA multiplier for cluster 0 is {mult:.2f} (clipped). Baseline vs forecast is collapsing.")
    else:
        print(f"[run_all]   ARIMA multiplier check passed ({mult:.2f} > 0.5)")

    print("[run_all] DONE.")


if __name__ == "__main__":
    main()
