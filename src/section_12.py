#!/usr/bin/env python3
"""Section 12: compare feature selection and transformation at matched dimensions."""

import json
import math
import os
import tempfile
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Memory
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from common import (
    K_GRID,
    METRIC_GRID,
    RANDOM_STATE,
    REPORT_DIR,
    RESULTS_DIR,
    WEIGHT_GRID,
    get_target_and_groups,
    load_modeling_data,
)
from evaluation import AdaptivePCAPre, nested_cv_evaluation
from section_11 import build_representations

DIMENSIONS = (5, 10, 20, 30)
REPRESENTATIONS = ("engineered", "learned", "both")
LEARNED_DOMAINS = ("audio", "lyrics", "covers")
FIG_DIR = REPORT_DIR / "figures"
SELECTION_C = 0.5


def make_l1_selector(dimension):
    """Create the Section 11 L1 selector with a requested output size."""
    estimator = LogisticRegression(
        penalty="l1",
        C=SELECTION_C,
        solver="liblinear",
        random_state=RANDOM_STATE,
        max_iter=5000,
    )
    return SelectFromModel(
        estimator=estimator,
        threshold=-np.inf,
        max_features=dimension,
        norm_order=np.inf,
    )


def _assemble_blocks(blocks):
    """Join named blocks and describe their fold-fitted preprocessing."""
    if not blocks:
        raise ValueError("At least one feature block is required")
    row_count = blocks[0][1].shape[0]
    matrices = []
    specifications = []
    start = 0
    weights = {}
    for name, matrix, weight in blocks:
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != row_count or matrix.shape[1] == 0:
            raise ValueError("Feature blocks must be non-empty 2D matrices with equal rows")
        stop = start + matrix.shape[1]
        specifications.append(
            {
                "name": name,
                "columns": slice(start, stop),
                "weight": weight,
                "pretrained": name != "engineered",
            }
        )
        weights[name] = weight
        matrices.append(matrix)
        start = stop
    return np.hstack(matrices), specifications, weights


def make_representation_blocks(block_matrices):
    """Create dimension-balanced engineered, learned, and joined matrices."""
    engineered = block_matrices["engineered"]
    learned_names = LEARNED_DOMAINS
    learned_count = len(learned_names)

    engineered_blocks = [("engineered", engineered, 1.0)]
    learned_blocks = [
        (name, block_matrices[name], 1.0 / math.sqrt(learned_count))
        for name in learned_names
    ]
    both_blocks = engineered_blocks + learned_blocks

    matrices = {}
    specifications = {}
    for name, blocks in (
        ("engineered", engineered_blocks),
        ("learned", learned_blocks),
        ("both", both_blocks),
    ):
        matrices[name], specifications[name], weights = _assemble_blocks(blocks)
        specifications[name] = {
            "blocks": specifications[name],
            "weights": weights,
        }
    return matrices, specifications


def _preprocessing_transformer(specifications):
    transformers = []
    for spec in specifications["blocks"]:
        block_pipeline = Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="median", keep_empty_features=True),
                ),
                (
                    "scaler",
                    StandardScaler(with_mean=not spec["pretrained"]),
                ),
                ("normalizer", Normalizer(norm="l2")),
            ]
        )
        transformers.append((spec["name"], block_pipeline, spec["columns"]))
    return ColumnTransformer(
        transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
        transformer_weights={
            spec["name"]: spec["weight"] for spec in specifications["blocks"]
        },
    )


def build_cell_pipeline(
    specifications,
    treatment,
    dimension,
    cache=None,
):
    """Build a fold-safe preprocessing, reduction, and kNN pipeline."""
    steps = [("blocks", _preprocessing_transformer(specifications))]
    if treatment == "selected":
        steps.append(("reduce", make_l1_selector(dimension)))
    elif treatment == "pca":
        steps.append(
            ("reduce", PCA(n_components=dimension, random_state=RANDOM_STATE))
        )
    elif treatment == "lda":
        steps.extend(
            [
                ("pca_pre", AdaptivePCAPre(max_dims=30, random_state=RANDOM_STATE)),
                ("reduce", LinearDiscriminantAnalysis(n_components=3)),
            ]
        )
    else:
        raise ValueError(f"Unknown treatment: {treatment}")

    steps.append(("knn", KNeighborsClassifier()))
    return Pipeline(steps, memory=cache)


def evaluate_condition(
    representation,
    treatment,
    dimension,
    X,
    y,
    groups,
    specifications,
    cache,
):
    started = time.perf_counter()
    result = nested_cv_evaluation(
        lambda: build_cell_pipeline(
            specifications, treatment, dimension, cache=cache
        ),
        X,
        y,
        groups,
    )
    best = result["best_params_per_fold"]
    row = {
        "representation": representation,
        "treatment": treatment,
        "dimension": dimension,
        "input_dimensions": X.shape[1],
        "n_tracks": len(y),
        "k": int(best["knn__n_neighbors"].mode()[0]),
        "metric": str(best["knn__metric"].mode()[0]),
        "weights": str(best["knn__weights"].mode()[0]),
        "macro_f1_mean": float(result["macro_f1"][0]),
        "macro_f1_std": float(result["macro_f1"][1]),
        "accuracy_mean": float(result["accuracy"][0]),
        "accuracy_std": float(result["accuracy"][1]),
        "recall_Q1": float(result["recall_per_class"][0][0]),
        "recall_Q2": float(result["recall_per_class"][0][1]),
        "recall_Q3": float(result["recall_per_class"][0][2]),
        "recall_Q4": float(result["recall_per_class"][0][3]),
        "elapsed_seconds": time.perf_counter() - started,
        "fold_macro_f1": json.dumps(result["fold_f1"].round(6).tolist()),
    }
    return row


def _plot_grid(grid):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(REPRESENTATIONS), figsize=(12, 3.8), sharey=True)
    colors = {"selected": "#1f77b4", "pca": "#ff7f0e", "lda": "#2ca02c"}
    for ax, representation in zip(axes, REPRESENTATIONS):
        subset = grid[grid["representation"] == representation]
        for treatment in ("selected", "pca", "lda"):
            method_rows = subset[subset["treatment"] == treatment].sort_values(
                "dimension"
            )
            ax.errorbar(
                method_rows["dimension"],
                method_rows["macro_f1_mean"],
                yerr=method_rows["macro_f1_std"],
                marker="o",
                capsize=2,
                color=colors[treatment],
                label=treatment.upper(),
            )
        ax.set_title(representation.capitalize())
        ax.set_xlabel("Output dimensions")
        ax.set_xticks(sorted(grid["dimension"].unique()))
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Outer-fold Macro-F1 (mean ± SD)")
    axes[-1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section12_representation_grid.png", dpi=200)
    plt.close(fig)


def _plot_domains(domains):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.bar(
        domains["domain"],
        domains["macro_f1_mean"],
        yerr=domains["macro_f1_std"],
        capsize=3,
        color=["#1f77b4", "#ff7f0e", "#2ca02c"],
    )
    ax.set_ylabel("Outer-fold Macro-F1 (mean ± SD)")
    ax.set_title("Best grid cell repeated by learned domain")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section12_domain_comparison.png", dpi=200)
    plt.close(fig)


def main():
    started = time.perf_counter()
    print("Loading training data and frozen feature blocks...")
    train_df, _, audio, lyrics, covers = load_modeling_data()
    y_full, groups_full = get_target_and_groups(train_df)
    matrices, keepers, _, _ = build_representations(
        train_df, audio, lyrics, covers
    )

    common_rows = np.logical_and.reduce(
        [keepers[name] for name in ("engineered", "audio", "lyrics", "covers")]
    )
    y = y_full[common_rows]
    groups = groups_full[common_rows]
    blocks = {
        name: matrices[name][common_rows]
        for name in ("engineered", "audio", "lyrics", "covers")
    }
    representations, specifications = make_representation_blocks(blocks)
    for name, matrix in representations.items():
        print(
            f"  {name}: {len(matrix)} shared training tracks, "
            f"{matrix.shape[1]} input dimensions"
        )

    grid_rows = []
    with tempfile.TemporaryDirectory(prefix="ecac_section12_cache_") as cache_dir:
        cache = Memory(location=cache_dir, verbose=0)
        for representation in REPRESENTATIONS:
            X = representations[representation]
            specs = specifications[representation]
            conditions = [
                (treatment, dimension)
                for treatment in ("selected", "pca")
                for dimension in DIMENSIONS
            ] + [("lda", 3)]
            for treatment, dimension in conditions:
                print(
                    f"\n== {representation}, {treatment}, {dimension} dimensions =="
                )
                row = evaluate_condition(
                    representation,
                    treatment,
                    dimension,
                    X,
                    y,
                    groups,
                    specs,
                    cache,
                )
                grid_rows.append(row)
                cache.clear(warn=False)
                print(
                    f"  Macro-F1={row['macro_f1_mean']:.4f} "
                    f"+/- {row['macro_f1_std']:.4f}; "
                    f"{row['elapsed_seconds']:.1f}s"
                )

        grid = pd.DataFrame(grid_rows)
        best_index = grid["macro_f1_mean"].idxmax()
        best_cell = grid.loc[best_index]
        best_treatment = str(best_cell["treatment"])
        best_dimension = int(best_cell["dimension"])
        print(
            f"\nBest grid cell: {best_cell['representation']} / {best_treatment} "
            f"/ {best_dimension}D, Macro-F1={best_cell['macro_f1_mean']:.4f}"
        )

        domain_rows = []
        for domain in LEARNED_DOMAINS:
            X = blocks[domain]
            domain_spec = [
                {
                    "name": domain,
                    "columns": slice(0, X.shape[1]),
                    "weight": 1.0,
                    "pretrained": True,
                }
            ]
            domain_spec = {
                "blocks": domain_spec,
                "weights": {domain: 1.0},
            }
            row = evaluate_condition(
                domain,
                best_treatment,
                best_dimension,
                X,
                y,
                groups,
                domain_spec,
                cache,
            )
            row["domain"] = domain
            row["grid_best_representation"] = str(best_cell["representation"])
            domain_rows.append(row)
            cache.clear(warn=False)
            print(
                f"  {domain}: Macro-F1={row['macro_f1_mean']:.4f} "
                f"+/- {row['macro_f1_std']:.4f}; "
                f"{row['elapsed_seconds']:.1f}s"
            )

    domains = pd.DataFrame(domain_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    grid.to_csv(RESULTS_DIR / "section12_representation_grid.csv", index=False)
    domains.to_csv(RESULTS_DIR / "section12_domain_comparison.csv", index=False)
    _plot_grid(grid)
    _plot_domains(domains)

    summary = {
        "protocol": (
            "Nested 5-fold GroupKFold by normalized artist; shared training rows "
            "only; test partition unused"
        ),
        "dimensions": list(DIMENSIONS),
        "lda_dimensions": [3],
        "grid_cells": len(grid),
        "n_tracks": int(len(y)),
        "representation_dimensions": {
            name: int(matrix.shape[1]) for name, matrix in representations.items()
        },
        "block_normalization": (
            "Each block is median-imputed, standardized, and L2-normalized "
            "inside each fold. In learned/both, each of the three pretrained "
            "domains is weighted by 1/sqrt(3), so the aggregate learned block "
            "and engineered block have comparable per-track norm in both."
        ),
        "best_cell": {
            key: (
                value.item()
                if isinstance(value, np.generic)
                else value
            )
            for key, value in best_cell.to_dict().items()
            if key != "fold_macro_f1"
        },
        "domain_repeats": domains.drop(columns="fold_macro_f1").to_dict(
            orient="records"
        ),
        "grid_total_seconds": float(grid["elapsed_seconds"].sum()),
        "domain_repeats_total_seconds": float(domains["elapsed_seconds"].sum()),
        "elapsed_seconds": time.perf_counter() - started,
        "k_grid": K_GRID,
        "metric_grid": METRIC_GRID,
        "weight_grid": WEIGHT_GRID,
    }
    (RESULTS_DIR / "section12_summary.json").write_text(
        json.dumps(summary, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"\nWrote Section 12 results to {RESULTS_DIR}")
    print(f"Figures written to {FIG_DIR}")
    print(f"Finished in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
