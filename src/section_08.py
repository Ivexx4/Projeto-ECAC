#!/usr/bin/env python3
"""
Validation Protocol Experiment (Experiment 1) — Section 8 of the Report
======================================================================

Compares StratifiedKFold vs GroupKFold (by normalized artist) on the 914
training tracks using the baseline pipeline WITH nested CV for hyperparameter
selection inside each fold.

Persists results strictly to results/experiment1_cv_comparison.csv (no LaTeX generation).
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GroupKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, make_scorer
from sklearn.base import clone

# Import centralized config and utilities
from common import (
    RESULTS_DIR,
    TRAIN_CLEANED_PARQUET,
    METADATA_CSV,
    AUDIO_FEATURES_CSV,
    K_GRID,
    METRIC_GRID,
    WEIGHT_GRID,
    PARAM_GRID,
    TARGET_COL,
    ARTIST_COL,
    EXPECTED_TRAIN_SIZE,
    CV_JOBS,
)
from common import normalize_artist, macro_f1_score

RAW_NUMERIC_COLS = [
    "Duration",
    "ActualYear",
    "LowestYear",
    "Relevance",
    "Sample",
    "num_Genres",
    "num_MoodsAll",
]


def load_training_data():
    """Load the 914 training tracks reading numeric columns from metadata.csv as-is,
    plus PANNs audio features for Task 6 measurement."""
    train_path = TRAIN_CLEANED_PARQUET
    train_df = pd.read_parquet(train_path)

    assert len(train_df) == EXPECTED_TRAIN_SIZE, (
        f"Expected {EXPECTED_TRAIN_SIZE} train tracks, got {len(train_df)}"
    )

    raw_meta = pd.read_csv(METADATA_CSV, dtype=str, keep_default_na=True)
    raw_meta = raw_meta.drop_duplicates("Audio_Song", keep="first").reset_index(
        drop=True
    )

    # Extract 4-digit year from LowestYear (mixed string formats) before numeric conversion
    raw_meta["LowestYear"] = (
        raw_meta["LowestYear"].astype(str).str.extract(r"(\d{4})")[0]
    )

    merged = pd.merge(
        train_df[["Audio_Song", TARGET_COL, ARTIST_COL]],
        raw_meta[["Audio_Song"] + RAW_NUMERIC_COLS],
        on="Audio_Song",
        how="left",
    )

    X_meta = (
        merged[RAW_NUMERIC_COLS]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float)
    )
    y_raw = merged[TARGET_COL].to_numpy()

    # Map quadrant labels to integers to avoid metric coercion errors
    quadrant_map = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}
    y = np.array([quadrant_map.get(q, -1) for q in y_raw])

    if np.any(y == -1):
        raise ValueError(f"Found unmapped labels in Quadrant: {np.unique(y_raw)}")

    groups = merged[ARTIST_COL].apply(normalize_artist).to_numpy()

    # Audio features (PANNs CNN14, 2048 dims) for Task 6
    audio_df = pd.read_csv(AUDIO_FEATURES_CSV)
    merged_audio = pd.merge(
        train_df[["Audio_Song"]], audio_df, on="Audio_Song", how="left"
    )
    audio_cols = [c for c in merged_audio.columns if c != "Audio_Song"]
    X_audio_only = merged_audio[audio_cols].to_numpy(dtype=float)
    X_audio = np.hstack([X_meta, X_audio_only])

    return X_meta, X_audio, y, groups, RAW_NUMERIC_COLS


def nested_cv_evaluation(X, y, groups, cv_strategy, cv_name):
    """
    Nested cross-validation with hyperparameter selection inside each fold.

    cv_strategy: 'stratified' or 'group'
    cv_name: name for logging
    """
    outer_cv = (
        StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        if cv_strategy == "stratified"
        else GroupKFold(n_splits=5)
    )
    inner_cv = (
        StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        if cv_strategy == "stratified"
        else GroupKFold(n_splits=5)
    )

    pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("knn", KNeighborsClassifier())]
    )

    fold_accs = []
    fold_f1s = []
    fold_best_params = []

    split_kwargs = {"groups": groups} if cv_strategy == "group" else {}

    print(f"\n--- {cv_name} (Nested CV) ---")
    for fold_idx, (train_idx, val_idx) in enumerate(
        outer_cv.split(X, y, **split_kwargs)
    ):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]

        inner_split_kwargs = (
            {"groups": groups[train_idx]} if cv_strategy == "group" else {}
        )

        # Fresh pipeline for this outer fold
        clf = GridSearchCV(
            clone(pipe),
            PARAM_GRID,
            cv=inner_cv,
            scoring=make_scorer(macro_f1_score),
            n_jobs=CV_JOBS,
            return_train_score=False,
        )
        clf.fit(X_tr, y_tr, **inner_split_kwargs)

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

    mean_acc = np.mean(fold_accs) * 100
    std_acc = np.std(fold_accs) * 100
    mean_f1 = np.mean(fold_f1s)
    std_f1 = np.std(fold_f1s)
    print(
        f"  Mean: Acc={mean_acc:.2f}% ± {std_acc:.2f}%, Macro-F1={mean_f1:.4f} ± {std_f1:.4f}"
    )

    return {
        "accuracy_mean": round(mean_acc, 2),
        "accuracy_std": round(std_acc, 2),
        "macro_f1_mean": round(mean_f1, 4),
        "macro_f1_std": round(std_f1, 4),
        "best_params_per_fold": fold_best_params,
    }


def main():
    X_meta, X_audio, y, groups, feature_cols = load_training_data()

    print(f"Training data: {X_meta.shape[0]} samples")
    print(f"Metadata features: {X_meta.shape[1]} ({feature_cols})")
    print(f"Audio-augmented features: {X_audio.shape[1]}")
    print(
        f"Missing values per metadata feature: {pd.DataFrame(X_meta).isnull().sum().to_dict()}"
    )
    print(f"Target distribution: {pd.Series(y).value_counts().to_dict()}")
    print(f"Unique artists (normalized): {len(np.unique(groups))}")

    print("\n========================================================")
    print("EVALUATION 1: METADATA FEATURES ONLY")
    print("========================================================")
    results_a_meta = nested_cv_evaluation(
        X_meta, y, groups, "stratified", "StratifiedKFold (Metadata)"
    )
    results_b_meta = nested_cv_evaluation(
        X_meta, y, groups, "group", "GroupKFold (Metadata)"
    )

    gap_f1_meta = abs(results_a_meta["macro_f1_mean"] - results_b_meta["macro_f1_mean"])
    gap_acc_meta = abs(
        results_a_meta["accuracy_mean"] - results_b_meta["accuracy_mean"]
    )
    print(f"\n--- Metadata Gap between protocols ---")
    print(f"  Macro-F1 gap: {gap_f1_meta:.4f} ({gap_f1_meta * 100:.2f}%)")
    print(f"  Accuracy gap: {gap_acc_meta:.2f}%")

    print("\n========================================================")
    print("EVALUATION 2: METADATA + AUDIO FEATURES (PANNs CNN14)")
    print("========================================================")
    results_a_audio = nested_cv_evaluation(
        X_audio, y, groups, "stratified", "StratifiedKFold (Metadata+Audio)"
    )
    results_b_audio = nested_cv_evaluation(
        X_audio, y, groups, "group", "GroupKFold (Metadata+Audio)"
    )

    gap_f1_audio = abs(
        results_a_audio["macro_f1_mean"] - results_b_audio["macro_f1_mean"]
    )
    gap_acc_audio = abs(
        results_a_audio["accuracy_mean"] - results_b_audio["accuracy_mean"]
    )
    print(f"\n--- Audio Gap between protocols ---")
    print(f"  Macro-F1 gap: {gap_f1_audio:.4f} ({gap_f1_audio * 100:.2f}%)")
    print(f"  Accuracy gap: {gap_acc_audio:.2f}%")

    # Primary comparison table (metadata features baseline, as expected by table schema)
    comp_df = pd.DataFrame(
        [
            {
                "Protocol": "StratifiedKFold (Class-Stratified)",
                "Accuracy_Mean_Pct": results_a_meta["accuracy_mean"],
                "Accuracy_Std_Pct": results_a_meta["accuracy_std"],
                "MacroF1_Mean": results_a_meta["macro_f1_mean"],
                "MacroF1_Std": results_a_meta["macro_f1_std"],
            },
            {
                "Protocol": "GroupKFold (Artist-Grouped)",
                "Accuracy_Mean_Pct": results_b_meta["accuracy_mean"],
                "Accuracy_Std_Pct": results_b_meta["accuracy_std"],
                "MacroF1_Mean": results_b_meta["macro_f1_mean"],
                "MacroF1_Std": results_b_meta["macro_f1_std"],
            },
        ]
    )

    csv_path = RESULTS_DIR / "experiment1_cv_comparison.csv"
    comp_df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    detailed_results = {
        "metadata_only": {
            "stratified": results_a_meta,
            "groupkfold": results_b_meta,
            "gap_macro_f1": round(gap_f1_meta, 4),
            "gap_accuracy_pct": round(gap_acc_meta, 2),
        },
        "metadata_plus_audio": {
            "stratified": results_a_audio,
            "groupkfold": results_b_audio,
            "gap_macro_f1": round(gap_f1_audio, 4),
            "gap_accuracy_pct": round(gap_acc_audio, 2),
        },
        "stratified": results_a_meta,
        "groupkfold": results_b_meta,
        "gap_macro_f1": round(gap_f1_meta, 4),
        "gap_accuracy_pct": round(gap_acc_meta, 2),
        "features_used": feature_cols,
        "grid_size": len(K_GRID) * len(METRIC_GRID) * len(WEIGHT_GRID),
    }
    import json

    (RESULTS_DIR / "experiment1_detailed.json").write_text(
        json.dumps(detailed_results, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
