import sys
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1] / "src" / "base_app"
sys.path.insert(0, str(APP_DIR))

import contract
import student_pipeline


def test_metadata_features_match_duration_cleaning_rules():
    converted_minutes = student_pipeline.metadata_features(
        {"Relevance": "0.7", "Duration": "3.5"}
    )
    converted_milliseconds = student_pipeline.metadata_features(
        {"Relevance": "", "Duration": "6000"}
    )
    missing_duration = student_pipeline.metadata_features(
        {"Relevance": "bad", "Duration": "-1"}
    )

    assert converted_minutes == {
        "Relevance": 0.7,
        "Duration_Clean": 210.0,
        "Duration_is_missing": 0.0,
    }
    assert np.isnan(converted_milliseconds["Relevance"])
    assert converted_milliseconds["Duration_Clean"] == 360.0
    assert converted_milliseconds["Duration_is_missing"] == 0.0
    assert np.isnan(missing_duration["Relevance"])
    assert np.isnan(missing_duration["Duration_Clean"])
    assert missing_duration["Duration_is_missing"] == 1.0


def test_missing_media_preserves_the_full_fixed_feature_schema():
    row = student_pipeline.feature_row({"Relevance": "0.5", "Duration": ""})

    assert tuple(row) == student_pipeline.MODEL_COLUMNS
    assert len(row) == 2435
    assert all(np.isnan(row[name]) for name in student_pipeline.AUDIO_COLUMNS)
    assert all(np.isnan(row[name]) for name in student_pipeline.LYRICS_COLUMNS)
    assert row["Duration_is_missing"] == 1.0


def test_app_predict_returns_quadrant_confidence_and_all_probabilities(monkeypatch):
    class FrozenEstimator:
        classes_ = np.arange(4)

        def predict(self, X):
            assert X.shape == (1, 2435)
            return np.array([2])

        def predict_proba(self, X):
            return np.array([[0.1, 0.2, 0.6, 0.1]])

    monkeypatch.setattr(student_pipeline, "_model", lambda: FrozenEstimator())
    result = student_pipeline.predict({"Relevance": "0.2"}, model_path=None)

    assert result == {
        "quadrant": "Q3",
        "confidence": 0.6,
        "probabilities": {"Q1": 0.1, "Q2": 0.2, "Q3": 0.6, "Q4": 0.1},
    }


def test_contract_exposes_relevance_as_an_editable_input():
    assert "Relevance" in contract.METADATA_FIELDS
