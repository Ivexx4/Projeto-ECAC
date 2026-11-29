#!/usr/bin/env python3
"""
Experiment: Metadata Tag Encoding (Section 10.5)
==============================================

Evaluates the predictive power of comma-separated metadata tag columns:
Genres, Themes, Styles, MoodsAll, Moods.

Requirements:
- Multi-label encoding (binary).
- Per-fold vocabulary (fitted only on the training partition).
- Nested CV using GroupKFold by artist.
- Justification of inclusion/exclusion based on leakage and availability (16.4).
"""

import pandas as pd
import numpy as np
import json
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GroupKFold

# Import centralized config and utilities
from config import (
    RESULTS_DIR, CLEAN_DIR, TARGET_COL, ARTIST_COL, RANDOM_STATE,
    K_GRID, METRIC_GRID, WEIGHT_GRID
)
from utils import normalize_artist, save_json, print_section
from evaluation import nested_cv_evaluation

def comma_tokenizer(s):
    """Split comma-separated strings and strip whitespace."""
    if not isinstance(s, str):
        return []
    return [t.strip() for t in s.split(",") if t.strip()]

def build_tag_pipeline():
    """
    Build a pipeline that encodes tags and then applies kNN.
    The CountVectorizer(binary=True) acts as a MultiLabelBinarizer.
    """
    return Pipeline([
        ("vectorizer", CountVectorizer(tokenizer=comma_tokenizer,
                                       token_pattern=None,
                                       binary=True,
                                       min_df=2)), # Ignore tags that appear only once to reduce noise/dimensionality
        ("scaler", StandardScaler(with_mean=False)), # StandardScaler with sparse=True needs with_mean=False
        ("knn", KNeighborsClassifier())
    ])

def run_tag_experiment(df, column_name):
    """Run nested CV for a specific tag column."""
    print(f"\nEvaluating column: {column_name}")

    X = df[column_name].fillna("").astype(str).to_numpy()

    # Encode target labels to integers. KNeighborsClassifier.predict_proba
    # (used when weights='distance') internally casts labels to np.intp,
    # which fails on string labels like 'Q1', 'Q2', ....
    # All classification metrics (macro-F1, accuracy, recall) are
    # invariant to the label encoding, so the numbers are unchanged.
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET_COL].astype(str))
    groups = df[ARTIST_COL].apply(normalize_artist).to_numpy()

    # We need a custom nested CV because the pipeline is different
    # and the vectorizer produces sparse matrices.

    def pipeline_factory():
        return build_tag_pipeline()

    results = nested_cv_evaluation(
        pipeline_factory, X, y, groups,
        random_state=RANDOM_STATE
    )

    return {
        "column": column_name,
        "macro_f1_mean": results["macro_f1"][0],
        "macro_f1_std": results["macro_f1"][1],
        "accuracy_mean": results["accuracy"][0],
        "accuracy_std": results["accuracy"][1],
        "best_params_per_fold": results["best_params_per_fold"].to_dict(orient="records"),
    }

def main():
    print_section("Experiment 10.5: Metadata Tag Encoding")

    # Load clean dataset
    # We only use the training partition (914 songs) as per project rules.
    # The test set (409) is held out.
    from preprocessing_impact_experiment import load_raw_metadata
    train, _, _ = load_raw_metadata()

    tag_columns = ["Genres", "Themes", "Styles", "Moods", "MoodsAll"]
    results = []

    for col in tag_columns:
        res = run_tag_experiment(train, col)
        results.append(res)
        print(f"  Macro-F1: {res['macro_f1_mean']:.4f} ± {res['macro_f1_std']:.4f}")

    # Save results
    output_path = RESULTS_DIR / "tag_encoding_results.json"
    save_json(results, output_path)

    # Print summary table
    print("\nSummary of Results:")
    print(f"{'Column':<12} | {'Macro-F1':<15} | {'Accuracy':<15}")
    print("-" * 46)
    for res in results:
        print(f"{res['column']:<12} | {res['macro_f1_mean']:.4f} ± {res['macro_f1_std']:.3f} | {res['accuracy_mean']:.4f} ± {res['accuracy_std']:.3f}")

if __name__ == "__main__":
    main()
