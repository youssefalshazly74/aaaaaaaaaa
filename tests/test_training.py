"""Section 2 — Training vs Live cycle separation."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from src.common.config import Paths


class TestTrainingCycleModule:

    def test_run_all_is_importable(self):
        """Training orchestrator module imports without error."""
        from src.train import run_all
        assert hasattr(run_all, "main")

    def test_training_modules_exist(self):
        """All five training sub-modules are present."""
        from src.train import cluster, classify, explain_setup, rag_build, arima_baseline
        assert callable(cluster.fit_pipeline)
        assert callable(classify.train)
        assert callable(explain_setup.build)
        assert callable(rag_build.build)
        assert callable(arima_baseline.fit)


class TestArtifactPresence:

    @pytest.mark.integration
    def test_all_five_artifact_types_exist(self):
        """After training, all required artifacts exist on disk."""
        required = [
            Paths.fcm_centroids,       # FCM centroids
            Paths.svm,                 # SVM model
            Paths.shap_cluster_means,  # SHAP cluster means
            Paths.rag_index,           # RAG FAISS index
            Paths.arima_models,        # ARIMA models
        ]
        for p in required:
            assert p.exists(), f"Missing artifact: {p.name}"

    @pytest.mark.integration
    def test_supporting_artifacts_exist(self):
        """Supporting artifacts (scaler, meta, etc.) also present."""
        extras = [
            Paths.feature_scaler, Paths.fcm_meta,
            Paths.shap_background, Paths.rag_meta,
            Paths.arima_baseline, Paths.cluster_severity,
            Paths.svm_classes, Paths.feature_columns,
        ]
        for p in extras:
            assert p.exists(), f"Missing artifact: {p.name}"


class TestLiveCycleSeparation:

    def test_live_modules_load_artifacts_not_train(self):
        """Live modules call load functions, never fit/train functions at import."""
        import inspect
        from src.live import score as score_mod

        source = inspect.getsource(score_mod.score_case)
        # Must NOT call fit_pipeline or train
        assert "fit_pipeline" not in source
        assert "classify.train" not in source

    def test_no_circular_imports(self):
        """train and live packages import cleanly with no circular dependency."""
        # If this raises ImportError, there's a circular import
        importlib.reload(importlib.import_module("src.train.cluster"))
        importlib.reload(importlib.import_module("src.live.score"))

    def test_live_score_uses_load_artifacts(self):
        """score._ensure_loaded calls load_artifacts, not fit_pipeline."""
        import inspect
        from src.live import score
        source = inspect.getsource(score._ensure_loaded)
        assert "load_artifacts" in source
        assert "fit_pipeline" not in source

    def test_reload_all_clears_caches(self):
        """reload_all sets all cached modules to None then re-loads."""
        from src.live import score
        # After reload_all, caches should be populated (not None)
        # We just verify the function exists and resets globals
        import inspect
        source = inspect.getsource(score.reload_all)
        assert "_scaler = None" in source
        assert "_svm = None" in source
        assert "_ensure_loaded()" in source
