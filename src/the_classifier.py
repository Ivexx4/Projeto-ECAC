#!/usr/bin/env python3
"""
The Classifier & Baseline Evaluation — Section 7 of the Report
==============================================================

Computes and persists every figure and result quoted in Section 7
(report/sections/07_the_classifier.tex).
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

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def macro_f1_score(y_true, y_pred):
    return f1_score(y_true, y_pred, average='macro', zero_division=0)

def main():
    train_path = CLEAN_DIR / "train_modeling.parquet"
    if not train_path.exists():
        train_path = CLEAN_DIR / "clean_dataset.csv"

    train_df = pd.read_parquet(train_path) if train_path.suffix == '.parquet' else pd.read_csv(train_path)

    possible_features = ['Duration_Clean', 'Duration', 'ActualYear_Clean', 'ActualYear', 'LowestYear', 'Relevance']
    feature_cols = [c for c in possible_features if c in train_df.columns]

    target_col = next((col for col in train_df.columns if col.lower() in ['quadrant', 'target', 'q']), train_df.columns[-1])

    X = train_df[feature_cols].to_numpy(dtype=float)
    y = train_df[target_col].to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    accs_k5, f1s_k5 = [], []
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        imputer = SimpleImputer(strategy='median')
        X_train_imp = imputer.fit_transform(X_train)
        X_val_imp = imputer.transform(X_val)

        clf = KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='uniform')
        clf.fit(X_train_imp, y_train)
        y_pred = clf.predict(X_val_imp)

        accs_k5.append(accuracy_score(y_val, y_pred))
        f1s_k5.append(f1_score(y_val, y_pred, average='macro', zero_division=0))

    mean_acc_k5, std_acc_k5 = np.mean(accs_k5) * 100, np.std(accs_k5) * 100
    mean_f1_k5, std_f1_k5 = np.mean(f1s_k5), np.std(f1s_k5)

    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('knn', KNeighborsClassifier())
    ])

    param_grid = {
        'knn__n_neighbors': [1, 3, 5, 7, 9, 11, 15, 21, 25, 31],
        'knn__metric': ['euclidean', 'manhattan'],
        'knn__weights': ['uniform', 'distance']
    }

    grid_search = GridSearchCV(pipeline, param_grid, cv=skf, scoring=make_scorer(macro_f1_score), n_jobs=-1)
    grid_search.fit(X, y)

    best_pipeline = grid_search.best_estimator_
    accs_best, f1s_best = [], []
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        best_pipeline.fit(X_train, y_train)
        y_pred = best_pipeline.predict(X_val)

        accs_best.append(accuracy_score(y_val, y_pred))
        f1s_best.append(f1_score(y_val, y_pred, average='macro', zero_division=0))

    stats = {
        "k5_accuracy_mean": mean_acc_k5,
        "k5_accuracy_std": std_acc_k5,
        "k5_macro_f1_mean": mean_f1_k5,
        "k5_macro_f1_std": std_f1_k5,
        "best_params": grid_search.best_params_,
        "grid_accuracy_mean": np.mean(accs_best) * 100,
        "grid_accuracy_std": np.std(accs_best) * 100,
        "grid_macro_f1_mean": np.mean(f1s_best),
        "grid_macro_f1_std": np.std(f1s_best)
    }

    (RESULTS_DIR / "classifier_stats.json").write_text(json.dumps(stats, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
