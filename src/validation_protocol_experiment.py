#!/usr/init/env python3
"""
Validation Protocol Experiment (Experiment 1) — Section 8 of the Report
======================================================================

Compares StratifiedKFold vs GroupKFold (by normalized artist) on the 914
training tracks using the baseline pipeline.
Persists results strictly to results/experiment1_cv_comparison.csv (no LaTeX generation).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    import unicodedata, re
    s_norm = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode('utf-8')
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', s_norm)).strip().lower()

def main():
    train_path = CLEAN_DIR / "train_modeling.parquet"
    if not train_path.exists():
        train_path = CLEAN_DIR / "clean_dataset.csv"

    train_df = pd.read_parquet(train_path) if train_path.suffix == '.parquet' else pd.read_csv(train_path)

    possible_features = ['Duration_Clean', 'Duration', 'ActualYear_Clean', 'ActualYear', 'LowestYear', 'Relevance']
    feature_cols = [c for c in possible_features if c in train_df.columns]
    target_col = next((col for col in train_df.columns if col.lower() in ['quadrant', 'target', 'q']), train_df.columns[-1])
    artist_col = next((col for col in train_df.columns if col.lower() in ['artist', 'author']), None)

    X = train_df[feature_cols].to_numpy(dtype=float)
    y = train_df[target_col].to_numpy()

    groups = train_df[artist_col].apply(normalize_text).to_numpy() if artist_col and artist_col in train_df.columns else np.arange(len(train_df))

    # Protocol A: StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs_a, f1s_a = [], []
    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]

        imputer = SimpleImputer(strategy='median')
        X_tr_imp = imputer.fit_transform(X_tr)
        X_va_imp = imputer.transform(X_va)

        clf = KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='uniform')
        clf.fit(X_tr_imp, y_tr)
        y_pred = clf.predict(X_va_imp)

        accs_a.append(accuracy_score(y_va, y_pred))
        f1s_a.append(f1_score(y_va, y_pred, average='macro', zero_division=0))

    mean_acc_a, std_acc_a = np.mean(accs_a) * 100, np.std(accs_a) * 100
    mean_f1_a, std_f1_a = np.mean(f1s_a), np.std(f1s_a)

    # Protocol B: GroupKFold by Artist
    gkf = GroupKFold(n_splits=5)
    accs_b, f1s_b = [], []
    for train_idx, val_idx in gkf.split(X, y, groups=groups):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]

        imputer = SimpleImputer(strategy='median')
        X_tr_imp = imputer.fit_transform(X_tr)
        X_va_imp = imputer.transform(X_va)

        clf = KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='uniform')
        clf.fit(X_tr_imp, y_tr)
        y_pred = clf.predict(X_va_imp)

        accs_b.append(accuracy_score(y_va, y_pred))
        f1s_b.append(f1_score(y_va, y_pred, average='macro', zero_division=0))

    mean_acc_b, std_acc_b = np.mean(accs_b) * 100, np.std(accs_b) * 100
    mean_f1_b, std_f1_b = np.mean(f1s_b), np.std(f1s_b)

    comp_df = pd.DataFrame([
        {
            "Protocol": "StratifiedKFold (Class-Stratified)",
            "Accuracy_Mean_Pct": round(mean_acc_a, 2),
            "Accuracy_Std_Pct": round(std_acc_a, 2),
            "MacroF1_Mean": round(mean_f1_a, 4),
            "MacroF1_Std": round(std_f1_a, 4)
        },
        {
            "Protocol": "GroupKFold (Artist-Grouped)",
            "Accuracy_Mean_Pct": round(mean_acc_b, 2),
            "Accuracy_Std_Pct": round(std_acc_b, 2),
            "MacroF1_Mean": round(mean_f1_b, 4),
            "MacroF1_Std": round(std_f1_b, 4)
        }
    ])

    csv_path = RESULTS_DIR / "experiment1_cv_comparison.csv"
    comp_df.to_csv(csv_path, index=False)

if __name__ == '__main__':
    main()
