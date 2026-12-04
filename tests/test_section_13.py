import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier

from section_13 import (
    ClassWeightedKNNClassifier,
    _pipeline_factory,
    select_restored_rows,
)


def test_class_weighted_knn_changes_neighbor_vote_and_is_cloneable():
    X = np.array([[0.0], [0.2], [0.3], [1.0], [0.1]])
    y = np.array([0, 0, 0, 0, 1])
    query = np.array([[0.15]])

    ordinary = KNeighborsClassifier(n_neighbors=3).fit(X, y)
    weighted = clone(ClassWeightedKNNClassifier(n_neighbors=3)).fit(X, y)

    assert ordinary.predict(query)[0] == 0
    assert weighted.predict(query)[0] == 1
    np.testing.assert_allclose(weighted.predict_proba(query).sum(axis=1), [1.0])


def test_restoration_selects_only_removed_f_rows_not_in_current_data():
    original = pd.DataFrame(
        {
            "Audio_Song": ["A1", "A2", "A3"],
            "Quadrant": ["Q2", "Q4", "Q1"],
        }
    )
    truth = pd.DataFrame(
        {
            "song_id": ["A1", "A2", "A3"],
            "action": ["removed", "removed", "removed"],
            "defect_code": ["F", "F", "X"],
        }
    )

    restored, audit = select_restored_rows(original, truth, {"A1"})

    assert restored["Audio_Song"].tolist() == ["A2"]
    assert audit == {
        "removed_f_ids": 2,
        "excluded_ids_already_in_current_dataset": 1,
        "restored_rows": 1,
    }


def test_smote_pipeline_places_resampling_after_fold_local_imputation():
    pipeline = _pipeline_factory("smote")()

    assert list(pipeline.named_steps) == ["imputer", "smote", "knn"]
