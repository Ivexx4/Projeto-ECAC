#!/usr/bin/env python3
"""
The Classifier & Baseline Evaluation — Section 7 of the Report
==============================================================

Computes and persists every figure and result quoted in Section 7
(report/sections/07_the_classifier.tex).

Protocol:
- 914 training tracks (outside test partition)
- Features: raw numerical columns from metadata.csv as read (Duration, ActualYear, LowestYear, Relevance)
- Imputation: median fitted strictly within each training fold
- Scaling: None
- Algorithm: kNN with 5-fold StratifiedKFold
- Hyperparameter grid: k in {1,3,...,31} (odd), metric in {euclidean, manhattan}, weights in {uniform, distance} = 64 combos
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, make_scorer
from sklearn.base import clone

from config import CV_JOBS

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Full hyperparameter grid as required by the brief
K_GRID = list(range(1, 32, 2))  # odd k from 1 to 31 (16 values)
METRIC_GRID = ["euclidean", "manhattan"]
WEIGHT_GRID = ["uniform", "distance"]
PARAM_GRID = {
    "knn__n_neighbors": K_GRID,
    "knn__metric": METRIC_GRID,
    "knn__weights": WEIGHT_GRID,
}


def macro_f1_score(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def load_training_data():
    """Load the 914 training tracks reading numeric columns from metadata.csv as-is.

    Numerical columns from metadata.csv as specified:
      - Duration, ActualYear, LowestYear, Relevance (classic physical/temporal)
      - Sample (numeric 1.0/0.0 with NaNs)
      - num_Genres, num_MoodsAll (numeric count features with NaNs)
    """
    from config import METADATA_CSV, CLEAN_DIR

    train_path = CLEAN_DIR / "train_cleaned.parquet"
    train_df = pd.read_parquet(train_path)

    # Load raw metadata, keep first duplicate to mirror pipeline 1323 unique rows
    raw_meta = pd.read_csv(METADATA_CSV, dtype=str, keep_default_na=True)
    raw_meta = raw_meta.drop_duplicates("Audio_Song", keep="first").reset_index(
        drop=True
    )

    # All numeric columns from metadata.csv as specified
    feature_cols = [
        "Duration",
        "ActualYear",
        "LowestYear",
        "Relevance",
        "Sample",
        "num_Genres",
        "num_MoodsAll",
    ]

    raw_features = raw_meta[["Audio_Song"] + feature_cols]
    raw_subset = raw_features.copy()
    # Handle mixed string dates in LowestYear (e.g. '1994-??-??' or '11/01/2000') to extract 4-digit year
    raw_subset["LowestYear"] = (
        raw_subset["LowestYear"].astype(str).str.extract(r"(\d{4})")[0]
    )

    merged = pd.merge(
        train_df[["Audio_Song", "Quadrant"]], raw_subset, on="Audio_Song", how="left"
    )

    X = merged[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y_raw = merged["Quadrant"].to_numpy()

    # Map quadrant labels to integers to avoid metric coercion errors
    quadrant_map = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}
    y = np.array([quadrant_map.get(q, -1) for q in y_raw])

    # Filter out any unmapped quadrants
    if np.any(y == -1):
        raise ValueError(f"Found unmapped labels in Quadrant: {np.unique(y_raw)}")

    return X, y, feature_cols


def main():
    X, y, feature_cols = load_training_data()

    print(f"Training data: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Features: {feature_cols}")
    print(f"Missing values per feature: {np.isnan(X).sum(axis=0)}")
    print(f"Target distribution: {pd.Series(y).value_counts().to_dict()}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ============================================================
    # 7.1 Baseline: fixed k=5, euclidean, uniform
    # ============================================================
    print("\n--- 7.1 Baseline: k=5 (Euclidean, Uniform) ---")
    accs_k5, f1s_k5 = [], []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        imputer = SimpleImputer(strategy="median")
        X_train_imp = imputer.fit_transform(X_train)
        X_val_imp = imputer.transform(X_val)

        clf = KNeighborsClassifier(n_neighbors=5, metric="euclidean", weights="uniform")
        clf.fit(X_train_imp, y_train)
        y_pred = clf.predict(X_val_imp)

        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
        accs_k5.append(acc)
        f1s_k5.append(f1)
        print(f"  Fold {fold_idx + 1}: Acc={acc:.4f}, Macro-F1={f1:.4f}")

    mean_acc_k5, std_acc_k5 = np.mean(accs_k5) * 100, np.std(accs_k5) * 100
    mean_f1_k5, std_f1_k5 = np.mean(f1s_k5), np.std(f1s_k5)
    print(
        f"  Mean: Acc={mean_acc_k5:.2f}% ± {std_acc_k5:.2f}%, Macro-F1={mean_f1_k5:.4f} ± {std_f1_k5:.4f}"
    )

    # ============================================================
    # 7.2 Nested CV: hyperparameters chosen inside each fold
    # ============================================================
    print("\n--- 7.2 Nested CV: Hyperparameters chosen per fold ---")

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_accs = []
    fold_f1s = []
    fold_best_params = []

    for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X, y)):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]

        # Fresh pipeline for this outer fold
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("knn", KNeighborsClassifier()),
            ]
        )

        # GridSearchCV with inner CV - fits everything inside each inner split
        clf = GridSearchCV(
            pipe,
            PARAM_GRID,
            cv=inner_cv,
            scoring=make_scorer(macro_f1_score),
            n_jobs=CV_JOBS,
            return_train_score=False,
        )
        clf.fit(X_tr, y_tr)

        best_params = clf.best_params_
        fold_best_params.append(best_params)

        # Predict on validation set
        y_pred = clf.predict(X_va)

        acc = accuracy_score(y_va, y_pred)
        f1 = f1_score(y_va, y_pred, average="macro", zero_division=0)
        fold_accs.append(acc)
        fold_f1s.append(f1)

        print(
            f"  Fold {fold_idx + 1}: best_k={best_params['knn__n_neighbors']}, "
            f"metric={best_params['knn__metric']}, weights={best_params['knn__weights']}, "
            f"Acc={acc:.4f}, Macro-F1={f1:.4f}"
        )

    mean_acc_nested = np.mean(fold_accs) * 100
    std_acc_nested = np.std(fold_accs) * 100
    mean_f1_nested = np.mean(fold_f1s)
    std_f1_nested = np.std(fold_f1s)
    print(
        f"  Mean: Acc={mean_acc_nested:.2f}% ± {std_acc_nested:.2f}%, Macro-F1={mean_f1_nested:.4f} ± {std_f1_nested:.4f}"
    )

    # ============================================================
    # 7.3 WRONG version: choose k on the SAME folds reported (selection bias)
    # ============================================================
    print("\n--- 7.3 WRONG: GridSearch on all data, then evaluate on same folds ---")

    # This is the BIASED approach: GridSearchCV on all 914 samples, then re-evaluate on same CV
    pipe_wrong = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("knn", KNeighborsClassifier())]
    )

    grid_wrong = GridSearchCV(
        pipe_wrong,
        PARAM_GRID,
        cv=skf,  # Same splits as outer evaluation
        scoring=make_scorer(macro_f1_score),
        n_jobs=CV_JOBS,
    )
    grid_wrong.fit(X, y)

    best_params_wrong = grid_wrong.best_params_
    print(f"  Best params (on all data): {best_params_wrong}")

    # Now re-evaluate on the SAME folds (this is the biased evaluation)
    accs_wrong, f1s_wrong = [], []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Use the globally best estimator (fit on full data during GridSearchCV)
        # But we need to fit it on each training fold
        clf = clone(grid_wrong.best_estimator_)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_val)

        accs_wrong.append(accuracy_score(y_val, y_pred))
        f1s_wrong.append(f1_score(y_val, y_pred, average="macro", zero_division=0))

    mean_acc_wrong = np.mean(accs_wrong) * 100
    std_acc_wrong = np.std(accs_wrong) * 100
    mean_f1_wrong = np.mean(f1s_wrong)
    std_f1_wrong = np.std(f1s_wrong)
    print(
        f"  Biased eval: Acc={mean_acc_wrong:.2f}% ± {std_acc_wrong:.2f}%, Macro-F1={mean_f1_wrong:.4f} ± {std_f1_wrong:.4f}"
    )

    # Also compute the "optimistic" score that GridSearchCV reports (best_score_)
    # This is the inner CV score during grid search - even more optimistic
    optimistic_f1 = grid_wrong.best_score_
    print(f"  GridSearchCV best_score_ (optimistic): Macro-F1={optimistic_f1:.4f}")

    # Compute the bias
    bias_f1 = mean_f1_wrong - mean_f1_nested
    bias_acc = mean_acc_wrong - mean_acc_nested
    print(
        f"  Selection bias (wrong - nested): Acc={bias_acc:.2f}%, Macro-F1={bias_f1:.4f}"
    )

    # ============================================================
    # Save all results
    # ============================================================
    stats = {
        "k5_accuracy_mean": round(mean_acc_k5, 2),
        "k5_accuracy_std": round(std_acc_k5, 2),
        "k5_macro_f1_mean": round(mean_f1_k5, 4),
        "k5_macro_f1_std": round(std_f1_k5, 4),
        "nested_accuracy_mean": round(mean_acc_nested, 2),
        "nested_accuracy_std": round(std_acc_nested, 2),
        "nested_macro_f1_mean": round(mean_f1_nested, 4),
        "nested_macro_f1_std": round(std_f1_nested, 4),
        "nested_best_params_per_fold": fold_best_params,
        "wrong_accuracy_mean": round(mean_acc_wrong, 2),
        "wrong_accuracy_std": round(std_acc_wrong, 2),
        "wrong_macro_f1_mean": round(mean_f1_wrong, 4),
        "wrong_macro_f1_std": round(std_f1_wrong, 4),
        "wrong_best_params_global": best_params_wrong,
        "wrong_optimistic_macro_f1": round(optimistic_f1, 4),
        "bias_accuracy_pct": round(bias_acc, 2),
        "bias_macro_f1": round(bias_f1, 4),
        "features_used": feature_cols,
        "grid_size": len(K_GRID) * len(METRIC_GRID) * len(WEIGHT_GRID),
    }

    (RESULTS_DIR / "classifier_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(f"\nResults saved to {RESULTS_DIR / 'classifier_stats.json'}")


if __name__ == "__main__":
    main()
