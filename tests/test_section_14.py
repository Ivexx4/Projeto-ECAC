import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

import section_14
from section_14 import build_final_matrix, encode_labels, stratified_bootstrap_intervals


def test_final_matrix_preserves_rows_and_imputation_candidates():
    frame = pd.DataFrame(
        {
            "Audio_Song": ["A1", "A2"],
            "Lyric_Song": ["L1", "L2"],
            "Relevance": [1.0, 2.0],
            "Duration_Clean": [120.0, np.nan],
        }
    )
    audio = pd.DataFrame([[1.0, 2.0]], index=["A1"])
    lyrics = pd.DataFrame([[3.0]], index=["L1"])

    matrix = build_final_matrix(frame, audio, lyrics)

    assert matrix.shape == (2, 6)
    np.testing.assert_allclose(matrix[0], [1.0, 120.0, 0.0, 1.0, 2.0, 3.0])
    assert np.isnan(matrix[1, 3:]).all()
    assert matrix[1, 2] == 1.0


def test_encode_labels_rejects_unknown_quadrants():
    np.testing.assert_array_equal(encode_labels(["Q1", "Q4"]), [0, 3])

    try:
        encode_labels(["Q5"])
    except ValueError as error:
        assert "Unsupported quadrant labels" in str(error)
    else:
        raise AssertionError("Unknown quadrant labels must be rejected")


def test_stratified_bootstrap_intervals_are_reproducible_and_classwise():
    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    y_pred = np.array([0, 1, 1, 2, 2, 3, 3, 0])

    first = stratified_bootstrap_intervals(
        y_true, y_pred, n_replicates=200, random_state=7
    )
    second = stratified_bootstrap_intervals(
        y_true, y_pred, n_replicates=200, random_state=7
    )

    assert first == second
    assert set(first["per_class"]) == {"Q1", "Q2", "Q3", "Q4"}
    for class_intervals in first["per_class"].values():
        for bounds in class_intervals.values():
            assert 0.0 <= bounds[0] <= bounds[1] <= 1.0


def test_completed_test_evaluation_is_not_repeated(tmp_path, monkeypatch, capsys):
    results = tmp_path / "results"
    results.mkdir()
    metrics_path = results / "section14_test_metrics.json"
    marker_path = results / "section14_test_evaluation.json"
    metrics_path.write_text(
        '{"test_rows": 409, "final_model": {"macro_f1": 0.75, "accuracy": 0.83}}',
        encoding="utf-8",
    )

    def fail_if_test_data_is_loaded():
        raise AssertionError("test data must not be loaded")

    monkeypatch.setattr(section_14, "RESULTS_DIR", results)
    monkeypatch.setattr(section_14, "TEST_METRICS_PATH", metrics_path)
    monkeypatch.setattr(section_14, "TEST_EVALUATION_MARKER", marker_path)
    monkeypatch.setattr(
        section_14,
        "load_modeling_data",
        fail_if_test_data_is_loaded,
    )

    section_14.main()

    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    assert marker["status"] == "completed"
    assert marker["test_rows"] == 409
    assert marker["macro_f1"] == 0.75
    assert "no test data will be accessed again" in capsys.readouterr().out


def test_incomplete_test_evaluation_is_not_retried(tmp_path, monkeypatch):
    results = tmp_path / "results"
    results.mkdir()
    marker_path = results / "section14_test_evaluation.json"
    marker_path.write_text('{"status": "started"}', encoding="utf-8")

    monkeypatch.setattr(section_14, "RESULTS_DIR", results)
    monkeypatch.setattr(
        section_14, "TEST_METRICS_PATH", results / "section14_test_metrics.json"
    )
    monkeypatch.setattr(section_14, "TEST_EVALUATION_MARKER", marker_path)

    with pytest.raises(RuntimeError, match="Refusing to access the official test"):
        section_14.main()
