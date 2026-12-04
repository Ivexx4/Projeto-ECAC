import atexit
import multiprocessing
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Memory
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import CV_JOBS, K_GRID, METRIC_GRID, WEIGHT_GRID

# Set BLAS thread environment variables to prevent contention on Windows
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# Joblib cache directory (created lazily)
_CACHE_DIR = Path(__file__).resolve().parents[1] / ".joblib_cache"
_memory = None


def _get_memory():
    """Get or create the joblib Memory object with the cache directory."""
    global _memory
    if _memory is None:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _memory = Memory(location=_CACHE_DIR, verbose=0)
    return _memory


def _cleanup_cache():
    """Remove the joblib cache directory on exit (main process only)."""
    if _CACHE_DIR.exists():
        shutil.rmtree(_CACHE_DIR, ignore_errors=True)


# Register cleanup only in the main process: joblib/loky workers import this
# module too, and a worker exiting must not delete the cache still in use.
if multiprocessing.current_process().name == "MainProcess":
    atexit.register(_cleanup_cache)


class AdaptivePCAPre(TransformerMixin, BaseEstimator):
    """PCA pre-reduction that adapts n_components to actual n_features.

    This class must be at module level for joblib to pickle it correctly
    when used inside a cached Pipeline.
    """

    def __init__(self, max_dims=30, random_state=42):
        self.max_dims = max_dims
        self.random_state = random_state
        self.pca_ = None

    def fit(self, X, y=None):
        n_features = X.shape[1]
        n_components = min(self.max_dims, n_features - 1)
        if n_components > 0:
            self.pca_ = PCA(n_components=n_components, random_state=self.random_state)
            self.pca_.fit(X)
        return self

    def transform(self, X):
        if self.pca_ is not None:
            return self.pca_.transform(X)
        return X


def build_treatment_pipeline(
    treatment,
    n_components=None,
    random_state=42,
    n_samples=None,
    high_dim_pretrained=False,
):
    """
    Build a sklearn Pipeline with imputer, optional scaler/PCA/LDA, and kNN.

    treatment: one of "raw", "scaled", "pca", "lda"
    n_components: for PCA (float 0-1 or int), for LDA it's C-1 (auto)
    n_samples: number of training samples (used to auto-limit LDA dimensions via PCA first)
    high_dim_pretrained: if True, use StandardScaler(with_mean=False) for pre-trained
                         embeddings (PANNs, ResNet, SBERT) that are already L2-normalized.
                         This avoids the expensive centering pass while keeping the protocol.
    """
    steps = []
    steps.append(
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
    )

    # Use with_mean=False for high-dim pre-trained embeddings (already ~L2 normalized)
    scaler_kwargs = {"with_mean": False} if high_dim_pretrained else {}

    if treatment == "raw":
        pass  # only imputer
    elif treatment == "scaled":
        steps.append(("scaler", StandardScaler(**scaler_kwargs)))
    elif treatment == "pca":
        steps.append(("scaler", StandardScaler(**scaler_kwargs)))
        steps.append(
            (
                "pca",
                PCA(
                    n_components=n_components if n_components else 0.95,
                    random_state=random_state,
                ),
            )
        )
    elif treatment == "lda":
        steps.append(("scaler", StandardScaler(**scaler_kwargs)))
        # When n_samples is provided and features >> n_samples, add PCA first to avoid
        # singular/near-singular within-class scatter matrix and O(d^3) cost
        if n_samples is not None:
            max_lda_dims = min(
                n_samples - 1, 30
            )  # Reduced to 30 for faster convergence
            steps.append(
                (
                    "pca_pre",
                    AdaptivePCAPre(max_dims=max_lda_dims, random_state=random_state),
                )
            )
        steps.append(("lda", LinearDiscriminantAnalysis()))
    else:
        raise ValueError(f"Unknown treatment: {treatment}")

    steps.append(("knn", KNeighborsClassifier()))
    return Pipeline(steps, memory=_get_memory())


def _encode_quadrant_labels(y):
    """Encode Q1-Q4 labels and reject values outside the target schema."""
    if y.dtype.kind not in ("S", "U", "O"):
        return y

    mapping = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}
    unknown = {label for label in y if label not in mapping}
    if unknown:
        labels = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"Unsupported quadrant labels: {labels}")

    return np.array([mapping[label] for label in y], dtype=int)


def nested_cv_evaluation(
    pipeline_factory,
    X,
    y,
    groups,
    k_grid=None,
    metric_grid=None,
    weight_grid=None,
):
    """
    Nested cross-validation with all data-dependent steps fitted inside each fold.

    pipeline_factory: callable that returns a fresh sklearn Pipeline (e.g., lambda: build_treatment_pipeline("pca"))
    X, y: arrays or pandas objects
    groups: array-like of group labels (artist)
    Any estimator random state belongs in pipeline_factory; GroupKFold is deterministic.

    Returns:
        - mean_f1_macro, std_f1_macro
        - mean_acc, std_acc
        - mean_recall_per_class, std_recall_per_class (shape: n_classes)
        - DataFrame with per-fold best hyperparameters
        - fold_f1, fold_acc: per-outer-fold macro-F1 / accuracy arrays
          (5 values, aligned across conditions because GroupKFold with
          identical row order + groups is deterministic) — used for paired
          fold-by-fold differences
    """
    # Convert to numpy arrays and validate the common row axis.
    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups)

    if X.ndim != 2:
        raise ValueError(f"X must be a 2D feature matrix; got {X.ndim} dimensions")
    if y.ndim != 1 or groups.ndim != 1:
        raise ValueError("y and groups must be one-dimensional")
    if len(X) != len(y) or len(y) != len(groups):
        raise ValueError("X, y, and groups must contain the same number of rows")
    if not len(y):
        raise ValueError("X, y, and groups must not be empty")

    y = _encode_quadrant_labels(y)

    # Build param grid with optional overrides
    param_grid = {
        "knn__n_neighbors": K_GRID if k_grid is None else k_grid,
        "knn__metric": METRIC_GRID if metric_grid is None else metric_grid,
        "knn__weights": WEIGHT_GRID if weight_grid is None else weight_grid,
    }

    outer_cv = GroupKFold(n_splits=5)
    inner_cv = GroupKFold(n_splits=5)

    fold_f1 = []
    fold_acc = []
    fold_recall = []  # list of arrays (n_classes,)
    fold_confusion = []
    fold_best_params = []

    for i, (train_idx, val_idx) in enumerate(outer_cv.split(X, y, groups), 1):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]
        groups_tr = groups[train_idx]

        print(f"    - Outer fold {i}/5: tuning hyperparameters...", end=" ", flush=True)
        t_fold = time.time()

        # Fresh pipeline for this outer fold (prevents any state leakage)
        pipe = clone(pipeline_factory())

        # GridSearchCV with inner CV - fits everything inside each inner split
        clf = GridSearchCV(
            pipe,
            param_grid,
            cv=inner_cv,
            scoring="f1_macro",
            n_jobs=CV_JOBS,
            return_train_score=False,
        )
        clf.fit(X_tr, y_tr, groups=groups_tr)

        fold_best_params.append(clf.best_params_)

        # Predict on validation set
        pred = clf.predict(X_va)

        f1 = f1_score(y_va, pred, average="macro", zero_division=0)
        fold_f1.append(f1)
        fold_acc.append(accuracy_score(y_va, pred))

        # Recall per class
        recall = recall_score(
            y_va, pred, labels=np.unique(y), average=None, zero_division=0
        )
        fold_recall.append(recall)
        fold_confusion.append(confusion_matrix(y_va, pred, labels=np.unique(y)))

        print(f"done in {time.time() - t_fold:.1f}s (macro-F1={f1:.4f})")

    fold_recall = np.array(fold_recall)  # shape: (n_folds, n_classes)

    return {
        "macro_f1": (np.mean(fold_f1), np.std(fold_f1)),
        "accuracy": (np.mean(fold_acc), np.std(fold_acc)),
        "recall_per_class": (np.mean(fold_recall, axis=0), np.std(fold_recall, axis=0)),
        "best_params_per_fold": pd.DataFrame(fold_best_params),
        "fold_f1": np.array(fold_f1),
        "fold_acc": np.array(fold_acc),
        "fold_recall": np.array(fold_recall),
        "fold_confusion": np.array(fold_confusion),
    }


def test_no_leakage(random_state=42):
    """
    Sanity test: with random labels, outer macro-F1 should be ~0.25 (chance for 4 classes).
    """
    np.random.seed(random_state)
    n_samples = 914
    n_features = 200
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, 4, n_samples)
    # Create groups: ~200 artists, balanced
    groups = np.repeat(np.arange(200), 5)[:n_samples]
    np.random.shuffle(groups)

    pipe_factory = lambda: build_treatment_pipeline("scaled")
    results = nested_cv_evaluation(pipe_factory, X, y, groups)

    print(
        f"Leakage test (random labels): macro-F1 = {results['macro_f1'][0]:.4f} ± {results['macro_f1'][1]:.4f}"
    )
    print(f"  Expected ~0.25 for 4 balanced classes")
    assert abs(results["macro_f1"][0] - 0.25) < 0.05, "Possible leakage detected!"
    print("  PASSED: No leakage detected")


if __name__ == "__main__":
    test_no_leakage()
