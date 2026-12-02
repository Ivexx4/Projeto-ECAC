import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from section_03 import (
    check_semantic_mismatches,
    compute_mutual_information,
    emit_column_summary_tex,
    generate_correlation_plots,
    normalize_eda_values,
    prepare_duration_for_eda,
    quadrant_continuous_stats,
    split_train_test,
)


def test_prepare_duration_for_eda_coerces_duration_values():
    durations = pd.DataFrame({"Duration": ["250", "505000", "-1", "not recorded"]})

    result = prepare_duration_for_eda(durations)

    assert result.iloc[0] == 250
    assert result.iloc[1] == 505
    assert np.isnan(result.iloc[2])
    assert np.isnan(result.iloc[3])


def test_normalize_eda_values_counts_blank_numeric_cells_as_missing():
    data = pd.DataFrame(
        {
            "Duration": ["250", " "],
            "Arousal": ["0.2", ""],
            "Artist": ["", "Artist A"],
        }
    )

    result = normalize_eda_values(data)

    assert pd.api.types.is_numeric_dtype(result["Duration"])
    assert pd.api.types.is_numeric_dtype(result["Arousal"])
    assert result["Duration"].isna().sum() == 1
    assert result["Arousal"].isna().sum() == 1
    assert result["Artist"].isna().sum() == 1


def test_column_summary_contains_all_columns_and_training_mi(tmp_path):
    train = pd.DataFrame(
        {
            "Audio_Song": ["A1", "A2"],
            "Duration": [120, 180],
            "Quadrant": ["Q1", "Q2"],
        }
    )
    mi_results = pd.DataFrame(
        {
            "column": ["Audio_Song", "Duration"],
            "mi_nats": [0.2, 0.1],
            "mi_pct_H": [20.0, 10.0],
        }
    )
    output = tmp_path / "column_summary.tex"

    emit_column_summary_tex(train, mi_results, output)

    summary = output.read_text(encoding="utf-8")
    assert "Audio\\_Song" in summary
    assert "Duration" in summary
    assert "Quadrant" in summary
    assert "0.200" in summary
    assert "20.0\\%" in summary


def test_split_train_test_does_not_expose_test_targets(tmp_path, monkeypatch, capsys):
    test_songs = tmp_path / "test_songs.csv"
    pd.DataFrame({"Audio_Song": ["A2"]}).to_csv(test_songs, index=False)
    monkeypatch.setattr("section_03.TEST_SONGS_CSV", test_songs)
    merged = pd.DataFrame(
        {
            "Audio_Song": ["A1", "A2"],
            "Artist": ["Artist A", "Artist B"],
            "Quadrant": ["Q1", "Q2"],
            "Arousal": [0.8, 0.3],
            "Valence": [0.7, 0.2],
        }
    )

    train, test = split_train_test(merged)

    assert len(train) == len(test) == 1
    assert not {"Quadrant", "Arousal", "Valence"} & set(test.columns)
    assert "Test Quadrant distribution" not in capsys.readouterr().out


def test_mutual_information_applies_permutation_correction_to_numeric_and_categorical(
    monkeypatch,
):
    discrete_flags = []

    def fixed_mi_score(X, y, **kwargs):
        discrete_flags.append(kwargs["discrete_features"])
        return np.array([0.25])

    monkeypatch.setattr("section_03.mutual_info_classif", fixed_mi_score)
    data = pd.DataFrame(
        {
            "Quadrant": ["Q1", "Q2", "Q1", "Q2"],
            "numeric": [0.1, 0.8, 0.2, 0.7],
            "category": ["A", "B", "A", "B"],
        }
    )

    scores, _ = compute_mutual_information(data)

    assert len(discrete_flags) == 202
    assert discrete_flags.count(False) == 101
    assert discrete_flags.count(True) == 101
    assert (scores["mi_nats"] == 0).all()


def test_semantic_mismatch_checks_coerce_string_numbers(capsys):
    data = pd.DataFrame(
        {
            "Duration": ["-1", "505000", "200"],
            "ActualYear": ["9999", "2000", "not recorded"],
        }
    )

    check_semantic_mismatches(data)

    output = capsys.readouterr().out
    assert "Duration: 1 negative values, 1 values >1000s" in output
    assert "ActualYear: 1 rows have value 9999" in output


def test_quadrant_continuous_stats_coerces_numeric_strings(capsys):
    data = pd.DataFrame(
        {
            "Quadrant": ["Q1", "Q1", "Q2"],
            "Arousal": ["0.5", "0.7", "0.8"],
            "Valence": ["0.4", "0.6", "0.2"],
            "Relevance": ["1.0", "", "0.5"],
        }
    )

    quadrant_continuous_stats(data)

    output = capsys.readouterr().out
    assert "Q1" in output
    assert "0.600" in output


def test_correlation_plots_coerce_numeric_strings(tmp_path):
    data = pd.DataFrame(
        {
            "Quadrant": ["Q1", "Q1", "Q1", "Q2", "Q2", "Q2"],
            "Arousal": ["0.2", "0.3", "0.4", "0.7", "0.8", "0.9"],
            "Valence": ["0.8", "0.7", "0.6", "0.2", "0.3", "0.4"],
            "Relevance": ["1.0", "", "1.0", "0.5", "0.6", "0.7"],
            "Duration": ["200", "-1", "250", "300", "350", "400"],
        }
    )

    generate_correlation_plots(data, tmp_path)

    assert (tmp_path / "correlation_matrix.png").is_file()
