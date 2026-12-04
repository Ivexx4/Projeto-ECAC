import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.pipeline import Pipeline

from evaluation import build_treatment_pipeline, nested_cv_evaluation


def test_build_treatment_pipeline():
    # Test creating pipelines for all supported treatments
    for treatment in ["raw", "scaled", "pca", "lda"]:
        pipe_factory = lambda: build_treatment_pipeline(
            treatment, random_state=42, n_samples=100
        )
        pipe = pipe_factory()
        assert isinstance(pipe, Pipeline)
        assert "knn" in pipe.named_steps

        if treatment == "scaled":
            assert "scaler" in pipe.named_steps
        elif treatment == "pca":
            assert "pca" in pipe.named_steps
        elif treatment == "lda":
            assert "lda" in pipe.named_steps


def test_nested_cv_evaluation_basic():
    # Create dummy dataset with 4 classes (Q1, Q2, Q3, Q4 mapped to 0, 1, 2, 3)
    X, y = make_classification(
        n_samples=200, n_features=10, n_informative=8, n_classes=4, random_state=42
    )
    # 10 artist groups (so each outer fold's training set gets 8 groups, enough for 5 inner splits)
    groups = np.repeat(np.arange(10), 20)

    pipe_factory = lambda: build_treatment_pipeline("scaled", random_state=42)
    results = nested_cv_evaluation(pipe_factory, X, y, groups)

    assert "macro_f1" in results
    assert "accuracy" in results
    assert "recall_per_class" in results
    assert "best_params_per_fold" in results

    # Ensure metrics are valid numbers
    macro_f1_mean, macro_f1_std = results["macro_f1"]
    assert 0.0 <= macro_f1_mean <= 1.0
    assert macro_f1_std >= 0.0

    acc_mean, acc_std = results["accuracy"]
    assert 0.0 <= acc_mean <= 1.0
    assert acc_std >= 0.0

    recall_mean, recall_std = results["recall_per_class"]
    assert len(recall_mean) == 4
    assert len(recall_std) == 4


def test_no_group_leakage():
    # Test that GroupKFold properly isolates groups in outer folds
    from sklearn.model_selection import GroupKFold

    X = np.random.randn(100, 5)
    y = np.random.randint(0, 4, 100)
    groups = np.array([f"artist_{i // 20}" for i in range(100)])

    gkf = GroupKFold(n_splits=5)
    for train_idx, val_idx in gkf.split(X, y, groups):
        train_groups = set(groups[train_idx])
        val_groups = set(groups[val_idx])
        # Assert zero overlap between train and validation artists
        assert len(train_groups.intersection(val_groups)) == 0


def test_nested_cv_rejects_unknown_quadrant_labels():
    with pytest.raises(ValueError, match="Unsupported quadrant labels"):
        nested_cv_evaluation(
            lambda: build_treatment_pipeline("raw"),
            np.ones((2, 1)),
            np.array(["Q1", "unknown"]),
            np.array(["artist-a", "artist-b"]),
        )


def test_nested_cv_rejects_mismatched_input_lengths():
    with pytest.raises(ValueError, match="same number of rows"):
        nested_cv_evaluation(
            lambda: build_treatment_pipeline("raw"),
            np.ones((3, 1)),
            np.array([0, 1]),
            np.array(["artist-a", "artist-b"]),
        )


def test_nested_cv_returns_recall_for_all_target_classes():
    X = np.arange(100, dtype=float).reshape(-1, 1)
    groups = np.repeat(np.arange(10), 10)
    y = np.concatenate((np.full(10, 2), np.arange(90) % 2))
    pipeline_factory = lambda: build_treatment_pipeline("raw")

    results = nested_cv_evaluation(
        pipeline_factory,
        X,
        y,
        groups,
        k_grid=[1],
        metric_grid=["euclidean"],
        weight_grid=["uniform"],
    )

    recall_mean, recall_std = results["recall_per_class"]
    assert recall_mean.shape == (3,)
    assert recall_std.shape == (3,)
    assert results["fold_f1"].shape == (5,)
    assert results["fold_confusion"].shape == (5, 3, 3)
    np.testing.assert_array_equal(
        results["fold_confusion"].sum(axis=(1, 2)), np.full(5, 20)
    )


if __name__ == "__main__":
    test_build_treatment_pipeline()
    test_nested_cv_evaluation_basic()
    test_no_group_leakage()
    print("All evaluation tests passed!")
