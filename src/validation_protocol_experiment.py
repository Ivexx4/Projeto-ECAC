#!/usr/bin/env python3
"""
Validation Protocol Experiment (Experiment 1) — Section 8 of the Report
======================================================================

Compares StratifiedKFold vs GroupKFold (by normalized artist) on the 914
training tracks using the baseline pipeline WITH nested CV for hyperparameter
selection inside each fold.

Persists results strictly to results/experiment1_cv_comparison.csv (no LaTeX generation).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GroupKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, make_scorer
from sklearn.base import clone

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
    return f1_score(y_true, y_pred, average='macro', zero_division=0)

def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    import unicodedata, re
    s_norm = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode('utf-8')
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', s_norm)).strip().lower()

def load_training_data():
    """Load the 914 training tracks with raw numerical features from metadata.csv."""
    train_path = CLEAN_DIR / "train_cleaned.parquet"
    train_df = pd.read_parquet(train_path)

    # Raw numerical columns from metadata.csv as read
    feature_cols = ['Duration', 'ActualYear', 'LowestYear', 'Relevance']
    X = train_df[feature_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)

    target_col = 'Quadrant'
    y = train_df[target_col].to_numpy()

    # Artist column for GroupKFold
    artist_col = 'Artist'
    groups = train_df[artist_col].apply(normalize_text).to_numpy()

    return X, y, groups, feature_cols

def nested_cv_evaluation(X, y, groups, cv_strategy, cv_name):
    """
    Nested cross-validation with hyperparameter selection inside each fold.

    cv_strategy: 'stratified' or 'group'
    cv_name: name for logging
    """
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) if cv_strategy == 'stratified' else GroupKFold(n_splits=5)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) if cv_strategy == 'stratified' else GroupKFold(n_splits=5)

    pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('knn', KNeighborsClassifier())
    ])

    fold_accs = []
    fold_f1s = []
    fold_best_params = []

    split_kwargs = {'groups': groups} if cv_strategy == 'group' else {}

    print(f"\n--- {cv_name} (Nested CV) ---")
    for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X, y, **split_kwargs)):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]

        inner_split_kwargs = {'groups': groups[train_idx]} if cv_strategy == 'group' else {}

        # Fresh pipeline for this outer fold
        clf = GridSearchCV(
            clone(pipe), PARAM_GRID,
            cv=inner_cv,
            scoring=make_scorer(macro_f1_score),
            n_jobs=-1,
            return_train_score=False
        )
        clf.fit(X_tr, y_tr, **inner_split_kwargs)

        best_params = clf.best_params_
        fold_best_params.append(best_params)

        # Predict on validation set
        y_pred = clf.predict(X_va)

        acc = accuracy_score(y_va, y_pred)
        f1 = f1_score(y_va, y_pred, average='macro', zero_division=0)
        fold_accs.append(acc)
        fold_f1s.append(f1)

        print(f"  Fold {fold_idx+1}: best_k={best_params['knn__n_neighbors']}, "
              f"metric={best_params['knn__metric']}, weights={best_params['knn__weights']}, "
              f"Acc={acc:.4f}, Macro-F1={f1:.4f}")

    mean_acc = np.mean(fold_accs) * 100
    std_acc = np.std(fold_accs) * 100
    mean_f1 = np.mean(fold_f1s)
    std_f1 = np.std(fold_f1s)
    print(f"  Mean: Acc={mean_acc:.2f}% ± {std_acc:.2f}%, Macro-F1={mean_f1:.4f} ± {std_f1:.4f}")

    return {
        "accuracy_mean": round(mean_acc, 2),
        "accuracy_std": round(std_acc, 2),
        "macro_f1_mean": round(mean_f1, 4),
        "macro_f1_std": round(std_f1, 4),
        "best_params_per_fold": fold_best_params
    }

def main():
    X, y, groups, feature_cols = load_training_data()

    print(f"Training data: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Features: {feature_cols}")
    print(f"Missing values per feature: {pd.DataFrame(X).isnull().sum().to_dict()}")
    print(f"Target distribution: {pd.Series(y).value_counts().to_dict()}")
    print(f"Unique artists (normalized): {len(np.unique(groups))}")

    # Protocol A: StratifiedKFold (Class-Stratified) with nested CV
    results_a = nested_cv_evaluation(X, y, groups, 'stratified', 'StratifiedKFold (Class-Stratified)')

    # Protocol B: GroupKFold (Artist-Grouped) with nested CV
    results_b = nested_cv_evaluation(X, y, groups, 'group', 'GroupKFold (Artist-Grouped)')

    # Compute the gap
    gap_f1 = abs(results_a['macro_f1_mean'] - results_b['macro_f1_mean'])
    gap_acc = abs(results_a['accuracy_mean'] - results_b['accuracy_mean'])
    print(f"\n--- Gap between protocols ---")
    print(f"  Macro-F1 gap: {gap_f1:.4f} ({gap_f1*100:.2f}%)")
    print(f"  Accuracy gap: {gap_acc:.2f}%")

    comp_df = pd.DataFrame([
        {
            "Protocol": "StratifiedKFold (Class-Stratified)",
            "Accuracy_Mean_Pct": results_a['accuracy_mean'],
            "Accuracy_Std_Pct": results_a['accuracy_std'],
            "MacroF1_Mean": results_a['macro_f1_mean'],
            "MacroF1_Std": results_a['macro_f1_std']
        },
        {
            "Protocol": "GroupKFold (Artist-Grouped)",
            "Accuracy_Mean_Pct": results_b['accuracy_mean'],
            "Accuracy_Std_Pct": results_b['accuracy_std'],
            "MacroF1_Mean": results_b['macro_f1_mean'],
            "MacroF1_Std": results_b['macro_f1_std']
        }
    ])

    csv_path = RESULTS_DIR / "experiment1_cv_comparison.csv"
    comp_df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    # Also save detailed results for reference
    detailed_results = {
        "stratified": results_a,
        "groupkfold": results_b,
        "gap_macro_f1": round(gap_f1, 4),
        "gap_accuracy_pct": round(gap_acc, 2),
        "features_used": feature_cols,
        "grid_size": len(K_GRID) * len(METRIC_GRID) * len(WEIGHT_GRID)
    }
    import json
    (RESULTS_DIR / "experiment1_detailed.json").write_text(json.dumps(detailed_results, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()