import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score

def nested_cv_evaluation(pipeline, X, y, groups, k_grid=None, metric_grid=None, weight_grid=None):
    """
    Performs nested cross-validation for hyperparameter tuning and evaluation.

    pipeline: A scikit-learn pipeline (or transformer-only component to be appended to kNN).
    X, y: Training data.
    groups: Artist groups for GroupKFold.

    Returns: Mean F1, Mean Acc, and selected hyperparameters per fold.
    """
    if k_grid is None: k_grid = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]
    if metric_grid is None: metric_grid = ["euclidean", "manhattan"]
    if weight_grid is None: weight_grid = ["uniform", "distance"]

    # Define the base kNN with parameter grid
    knn = KNeighborsClassifier()
    param_grid = {
        'n_neighbors': k_grid,
        'metric': metric_grid,
        'weights': weight_grid
    }

    # Nested CV
    outer_cv = GroupKFold(n_splits=5)
    inner_cv = GroupKFold(n_splits=5)

    fold_f1 = []
    fold_acc = []
    fold_best_params = []

    for train_idx, val_idx in outer_cv.split(X, y, groups):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]
        groups_tr = groups[train_idx]

        # Pipeline setup: fit transforms on inner training data
        # Pipeline must handle scaling/imputation/selection
        if pipeline:
            X_tr_t = pipeline.fit_transform(X_tr, y_tr)
            X_va_t = pipeline.transform(X_va)
        else:
            X_tr_t, X_va_t = X_tr, X_va

        # GridSearch inner
        clf = GridSearchCV(knn, param_grid, cv=inner_cv, scoring='f1_macro', n_jobs=-1)
        clf.fit(X_tr_t, y_tr, groups=groups_tr)

        fold_best_params.append(clf.best_params_)

        # Evaluate
        pred = clf.predict(X_va_t)
        fold_f1.append(f1_score(y_va, pred, average="macro"))
        fold_acc.append(accuracy_score(y_va, pred))

    return (np.mean(fold_f1), np.std(fold_f1)), (np.mean(fold_acc), np.std(fold_acc)), fold_best_params
