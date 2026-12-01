"""
Experiment utilities for the ECAC Music Emotion Recognition project.
"""
import pandas as pd
import numpy as np
from typing import Dict, Any

def get_best_hyperparams(best_params_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Extract the most frequent best hyperparameters from a CV results DataFrame.
    """
    best_k = best_params_df["knn__n_neighbors"].mode()[0]
    best_metric = best_params_df["knn__metric"].mode()[0]
    best_weights = best_params_df["knn__weights"].mode()[0]
    return {
        "k": int(best_k),
        "metric": best_metric,
        "weights": best_weights
    }

def format_metrics_row(results: Dict[str, Any], extra_info: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Format nested CV results into a flat dictionary for CSV output.

    Args:
        results: Dictionary from nested_cv_evaluation
        extra_info: Additional columns to add (e.g., feature_set, treatment)
    """
    macro_f1_mean, macro_f1_std = results["macro_f1"]
    acc_mean, acc_std = results["accuracy"]
    recall_mean, _ = results["recall_per_class"]
    best_params_df = results["best_params_per_fold"]

    best_hp = get_best_hyperparams(best_params_df)

    row = {
        "best_k": best_hp["k"],
        "best_metric": best_hp["metric"],
        "best_weights": best_hp["weights"],
        "macro_f1_mean": round(float(macro_f1_mean), 4),
        "macro_f1_std": round(float(macro_f1_std), 4),
        "accuracy_mean": round(float(acc_mean), 4),
        "accuracy_std": round(float(acc_std), 4),
        "recall_Q1": round(float(recall_mean[0]), 4),
        "recall_Q2": round(float(recall_mean[1]), 4),
        "recall_Q3": round(float(recall_mean[2]), 4),
        "recall_Q4": round(float(recall_mean[3]), 4),
    }

    if extra_info:
        # Put extra_info at the beginning
        full_row = extra_info.copy()
        full_row.update(row)
        return full_row

    return row
