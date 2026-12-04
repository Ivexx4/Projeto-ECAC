import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

import section_10


def test_run_tag_experiment_passes_2d_input_and_encodes_rows(monkeypatch):
    df = pd.DataFrame(
        {
            "Genres": [
                "rock, pop",
                "rock, jazz",
                "jazz, pop",
                "rock, pop",
            ],
            section_10.TARGET_COL: ["Q1", "Q2", "Q3", "Q4"],
            section_10.ARTIST_COL: [
                "Artist A",
                "Artist B",
                "Artist C",
                "Artist D",
            ],
        }
    )

    def fake_nested_cv_evaluation(pipeline_factory, X, y, groups):
        assert X.shape == (4, 1)
        encoded = pipeline_factory()[:-1].fit_transform(X)
        assert encoded.shape == (4, 3)
        return {
            "macro_f1": (0.5, 0.1),
            "accuracy": (0.5, 0.1),
            "best_params_per_fold": pd.DataFrame(),
        }

    monkeypatch.setattr(section_10, "nested_cv_evaluation", fake_nested_cv_evaluation)

    result = section_10.run_tag_experiment(df, "Genres")

    assert result["macro_f1_mean"] == 0.5
