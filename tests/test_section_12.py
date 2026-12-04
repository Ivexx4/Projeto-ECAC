import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
from sklearn.datasets import make_classification

from section_12 import (
    _preprocessing_transformer,
    make_l1_selector,
    make_representation_blocks,
)


def test_l1_selector_returns_requested_number_of_columns():
    X, y = make_classification(
        n_samples=120,
        n_features=16,
        n_informative=8,
        n_redundant=0,
        n_classes=4,
        n_clusters_per_class=1,
        random_state=42,
    )
    selector = make_l1_selector(5).fit(X, y)
    assert selector.transform(X).shape == (120, 5)
    scores = np.max(np.abs(selector.estimator_.coef_), axis=0)
    expected = np.sort(np.argsort(-scores, kind="stable")[:5])
    np.testing.assert_array_equal(selector.get_support(indices=True), expected)


def test_representation_join_assigns_equal_group_weights():
    rng = np.random.default_rng(42)
    blocks = {
        "engineered": rng.normal(size=(8, 4)),
        "audio": rng.normal(size=(8, 16)),
        "lyrics": rng.normal(size=(8, 4)),
        "covers": rng.normal(size=(8, 16)),
    }
    matrices, specs = make_representation_blocks(blocks)

    assert matrices["engineered"].shape == (8, 4)
    assert matrices["learned"].shape == (8, 36)
    assert matrices["both"].shape == (8, 40)
    assert [block["weight"] for block in specs["both"]["blocks"]] == pytest.approx(
        [1.0, 1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3)]
    )


def test_block_normalization_balances_engineered_and_learned_norms():
    rng = np.random.default_rng(42)
    blocks = {
        "engineered": rng.normal(size=(8, 4)),
        "audio": rng.normal(size=(8, 16)),
        "lyrics": rng.normal(size=(8, 4)),
        "covers": rng.normal(size=(8, 16)),
    }
    matrices, specs = make_representation_blocks(blocks)
    transformed = _preprocessing_transformer(specs["both"]).fit_transform(
        matrices["both"]
    )

    engineered_norm = np.linalg.norm(transformed[:, :4], axis=1)
    learned_norm = np.linalg.norm(transformed[:, 4:], axis=1)
    np.testing.assert_allclose(engineered_norm, 1.0)
    np.testing.assert_allclose(learned_norm, 1.0)
