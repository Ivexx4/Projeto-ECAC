#!/usr/bin/env python3
"""Section 13: training-only class-balancing experiments."""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from common import (
    CLEAN_DIR,
    METADATA_CSV,
    ORIGINAL_METADATA_CSV,
    QUADRANTS,
    RANDOM_STATE,
    REPORT_DIR,
    RESULTS_DIR,
    TRUTH_DIR,
    normalize_artist,
    sanitize_features,
)
from evaluation import nested_cv_evaluation


ROOT = Path(__file__).resolve().parents[1]
FEATURE_COLUMNS = (
    "Duration",
    "ActualYear",
    "LowestYear",
    "Relevance",
    "Sample",
    "num_Genres",
    "num_MoodsAll",
)
K_GRID = list(range(1, 32, 2))
METRIC_GRID = ["euclidean", "manhattan"]
WEIGHT_GRID = ["uniform", "distance"]
CONDITION_NAMES = {
    "untreated": "Untreated",
    "smote": "SMOTE",
    "weighted": "Class-weighted kNN",
    "ceiling": "Restored-data ceiling",
}


class ClassWeightedKNNClassifier(ClassifierMixin, BaseEstimator):
    """kNN whose neighbor votes are multiplied by fold-local inverse class frequency."""

    def __init__(self, n_neighbors=5, metric="minkowski", weights="uniform"):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights

    def fit(self, X, y):
        y = np.asarray(y)
        self.knn_ = KNeighborsClassifier(
            n_neighbors=self.n_neighbors,
            metric=self.metric,
            weights=self.weights,
        )
        self.knn_.fit(X, y)
        classes, counts = np.unique(y, return_counts=True)
        balanced_weights = len(y) / (len(classes) * counts)
        self.class_weights_ = dict(zip(classes.tolist(), balanced_weights.tolist()))
        self.classes_ = self.knn_.classes_
        self.n_features_in_ = self.knn_.n_features_in_
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "knn_")
        probabilities = self.knn_.predict_proba(X)
        weights = np.array([self.class_weights_[label] for label in self.classes_])
        weighted = probabilities * weights
        totals = weighted.sum(axis=1, keepdims=True)
        return np.divide(weighted, totals, out=np.zeros_like(weighted), where=totals != 0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def select_restored_rows(original, truth, current_ids):
    """Select only removed-F metadata rows absent from the current dataset."""
    required_truth = {"song_id", "action", "defect_code"}
    if not required_truth.issubset(truth.columns):
        raise ValueError(f"truth_rows.csv must contain {sorted(required_truth)}")
    if "Audio_Song" not in original.columns:
        raise ValueError("Original metadata is missing Audio_Song")

    removed_ids = set(
        truth.loc[
            truth["action"].eq("removed") & truth["defect_code"].eq("F"), "song_id"
        ]
        .dropna()
        .astype(str)
    )
    current_ids = {str(value) for value in current_ids if pd.notna(value)}
    eligible_ids = removed_ids - current_ids
    restored = original.loc[
        original["Audio_Song"].astype(str).isin(eligible_ids)
    ].drop_duplicates("Audio_Song", keep="first")
    found_ids = set(restored["Audio_Song"].astype(str))
    missing_ids = eligible_ids - found_ids
    if missing_ids:
        raise ValueError(
            f"Could not restore {len(missing_ids)} removed-F IDs from original metadata"
        )
    audit = {
        "removed_f_ids": len(removed_ids),
        "excluded_ids_already_in_current_dataset": len(removed_ids & current_ids),
        "restored_rows": len(restored),
    }
    return restored, audit


def _feature_dataset(rows, metadata):
    missing = set(("Audio_Song", "Quadrant", "Artist")).difference(rows.columns)
    if missing:
        raise ValueError(f"Training rows are missing columns: {sorted(missing)}")
    missing_features = set(("Audio_Song", *FEATURE_COLUMNS)).difference(
        metadata.columns
    )
    if missing_features:
        raise ValueError(f"Metadata is missing feature columns: {sorted(missing_features)}")

    features = metadata[["Audio_Song", *FEATURE_COLUMNS]].copy()
    features = features.drop_duplicates("Audio_Song", keep="first")
    features["LowestYear"] = (
        features["LowestYear"].astype(str).str.extract(r"(\d{4})", expand=False)
    )
    merged = rows[["Audio_Song", "Quadrant", "Artist"]].merge(
        features, on="Audio_Song", how="left", validate="one_to_one"
    )
    if merged["Quadrant"].isna().any() or not merged["Quadrant"].isin(QUADRANTS).all():
        raise ValueError("Training data contains missing or unsupported quadrants")

    X = merged[list(FEATURE_COLUMNS)].apply(pd.to_numeric, errors="coerce").to_numpy(
        dtype=float
    )
    X = sanitize_features(X)
    y = merged["Quadrant"].to_numpy()
    groups = merged["Artist"].map(normalize_artist).to_numpy()
    if pd.isna(groups).any() or any(not str(group).strip() for group in groups):
        raise ValueError("Every training row must have a normalized artist group")
    return X, y, groups


def load_experiment_data():
    """Load current training rows and safely append removed-F rows to training only."""
    train = pd.read_parquet(CLEAN_DIR / "train_cleaned.parquet")
    current_metadata = pd.read_csv(
        METADATA_CSV,
        usecols=["Audio_Song", *FEATURE_COLUMNS],
        dtype=str,
        keep_default_na=True,
        low_memory=False,
    ).drop_duplicates("Audio_Song", keep="first")
    original = pd.read_csv(
        ORIGINAL_METADATA_CSV, dtype=str, keep_default_na=True, low_memory=False
    )
    truth = pd.read_csv(
        TRUTH_DIR / "truth_rows.csv", dtype=str, keep_default_na=True
    )
    restored, audit = select_restored_rows(
        original, truth, current_metadata["Audio_Song"]
    )

    current_ids = set(train["Audio_Song"].astype(str))
    if current_ids.intersection(restored["Audio_Song"].astype(str)):
        raise ValueError("Restored rows overlap the current training partition")

    current_x, current_y, current_groups = _feature_dataset(train, current_metadata)
    restored_x, restored_y, restored_groups = _feature_dataset(restored, original)
    ceiling = {
        "X": np.concatenate((current_x, restored_x)),
        "y": np.concatenate((current_y, restored_y)),
        "groups": np.concatenate((current_groups, restored_groups)),
    }
    baseline = {"X": current_x, "y": current_y, "groups": current_groups}
    if len(ceiling["y"]) != len(current_y) + audit["restored_rows"]:
        raise ValueError("The restored-data ceiling has an unexpected row count")
    return baseline, ceiling, audit


def _pipeline_factory(condition):
    if condition == "smote":
        return lambda: ImbalancedPipeline(
            [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("knn", KNeighborsClassifier()),
            ]
        )
    if condition == "weighted":
        estimator = ClassWeightedKNNClassifier
    elif condition in ("untreated", "ceiling"):
        estimator = KNeighborsClassifier
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return lambda: Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("knn", estimator()),
        ]
    )


def _evaluate(data, condition):
    return nested_cv_evaluation(
        _pipeline_factory(condition),
        data["X"],
        data["y"],
        data["groups"],
        k_grid=K_GRID,
        metric_grid=METRIC_GRID,
        weight_grid=WEIGHT_GRID,
    )


def _leaky_smote_diagnostic(data, proper_results):
    """Intentionally leak validation labels into SMOTE, retaining group-held-out rows."""
    X, y, groups = data["X"], data["y"], data["groups"]
    outer = GroupKFold(n_splits=5)
    leaky_f1, leaky_accuracy, leaky_recall, leaky_confusion = [], [], [], []
    for fold, (train_idx, validation_idx) in enumerate(
        outer.split(X, y, groups), start=1
    ):
        X_train, X_validation = X[train_idx], X[validation_idx]
        y_train, y_validation = y[train_idx], y[validation_idx]

        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        X_train_imputed = imputer.fit_transform(X_train)
        X_validation_imputed = imputer.transform(X_validation)
        X_all = np.concatenate((X_train_imputed, X_validation_imputed))
        y_all = np.concatenate((y_train, y_validation))

        X_resampled, y_resampled = SMOTE(random_state=RANDOM_STATE).fit_resample(
            X_all, y_all
        )
        n_original = len(X_all)
        X_leaky_train = np.concatenate((X_train_imputed, X_resampled[n_original:]))
        y_leaky_train = np.concatenate((y_train, y_resampled[n_original:]))

        params = proper_results["best_params_per_fold"].iloc[fold - 1]
        classifier = KNeighborsClassifier(
            n_neighbors=int(params["knn__n_neighbors"]),
            metric=params["knn__metric"],
            weights=params["knn__weights"],
        )
        classifier.fit(X_leaky_train, y_leaky_train)
        predictions = classifier.predict(X_validation_imputed)
        leaky_f1.append(f1_score(y_validation, predictions, average="macro", zero_division=0))
        leaky_accuracy.append(accuracy_score(y_validation, predictions))
        leaky_recall.append(
            recall_score(
                y_validation,
                predictions,
                labels=list(QUADRANTS),
                average=None,
                zero_division=0,
            )
        )
        leaky_confusion.append(
            confusion_matrix(y_validation, predictions, labels=list(QUADRANTS))
        )

    return {
        "macro_f1": (float(np.mean(leaky_f1)), float(np.std(leaky_f1))),
        "accuracy": (float(np.mean(leaky_accuracy)), float(np.std(leaky_accuracy))),
        "recall_per_class": (
            np.mean(leaky_recall, axis=0),
            np.std(leaky_recall, axis=0),
        ),
        "fold_f1": np.asarray(leaky_f1),
        "fold_confusion": np.asarray(leaky_confusion),
    }


def _plot_smote(data):
    X, y, groups = data["X"], data["y"], data["groups"]
    train_idx, _ = next(GroupKFold(n_splits=5).split(X, y, groups))
    X_train, y_train = X[train_idx], y[train_idx]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train = imputer.fit_transform(X_train)
    X_resampled, y_resampled = SMOTE(random_state=RANDOM_STATE).fit_resample(
        X_train, y_train
    )

    scaler = StandardScaler()
    X_real_scaled = scaler.fit_transform(X_train)
    X_synthetic_scaled = scaler.transform(X_resampled[len(X_train) :])
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    real_2d = pca.fit_transform(X_real_scaled)
    synthetic_2d = pca.transform(X_synthetic_scaled)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"Q1": "#4c78a8", "Q2": "#e45756", "Q3": "#72b7b2", "Q4": "#f2cf5b"}
    for quadrant in QUADRANTS:
        mask = y_train == quadrant
        ax.scatter(
            real_2d[mask, 0],
            real_2d[mask, 1],
            s=18,
            alpha=0.48,
            color=colors[quadrant],
            label=f"{quadrant} real",
            edgecolors="none",
        )
        synthetic_mask = y_resampled[len(X_train) :] == quadrant
        if synthetic_mask.any():
            ax.scatter(
                synthetic_2d[synthetic_mask, 0],
                synthetic_2d[synthetic_mask, 1],
                s=24,
                alpha=0.85,
                marker="x",
                color=colors[quadrant],
                label=f"{quadrant} synthetic",
            )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.set_title("SMOTE samples in a training-fold PCA projection")
    ax.legend(ncol=2, fontsize=8, frameon=False)
    ax.grid(alpha=0.18)
    fig.tight_layout()
    output = REPORT_DIR / "figures" / "section13_smote_samples.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def _mean_std(results, key, index=None):
    mean, std = results[key]
    if index is not None:
        mean, std = mean[index], std[index]
    return float(mean), float(std)


def _percent_recovery(value, untreated, ceiling):
    gap = ceiling - untreated
    if np.isclose(gap, 0):
        return None
    return 100 * (value - untreated) / gap


def _write_tables(results, leakage):
    tables = REPORT_DIR / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    untreated = results["untreated"]
    ceiling = results["ceiling"]

    gap_rows = [
        ("Untreated", untreated),
        ("SMOTE", results["smote"]),
        ("Class-weighted kNN", results["weighted"]),
        ("Restored-data ceiling", ceiling),
    ]
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Condition & Macro-$F_1$ & Gap recovered & Q2 / Q4 gap recovered \\",
        r"\midrule",
    ]
    base_f1 = _mean_std(untreated, "macro_f1")[0]
    ceiling_f1 = _mean_std(ceiling, "macro_f1")[0]
    for label, result in gap_rows:
        f1_mean, _ = _mean_std(result, "macro_f1")
        overall = _percent_recovery(f1_mean, base_f1, ceiling_f1)
        recall_mean = result["recall_per_class"][0]
        base_recall = untreated["recall_per_class"][0]
        ceiling_recall = ceiling["recall_per_class"][0]
        class_gap = [
            _percent_recovery(recall_mean[i], base_recall[i], ceiling_recall[i])
            for i in (1, 3)
        ]
        overall_text = "--" if overall is None else f"{overall:.1f}\\%"
        class_text = "/".join("--" if x is None else f"{x:.1f}\\%" for x in class_gap)
        lines.append(
            f"{label} & {f1_mean:.3f} & {overall_text} & {class_text} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (tables / "tab_section13_gap.tex").write_text("\n".join(lines), encoding="utf-8")

    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Condition & Q1 recall & Q2 recall & Q3 recall & Q4 recall \\",
        r"\midrule",
    ]
    for condition in ("untreated", "smote", "weighted", "ceiling"):
        result = results[condition]
        recalls, deviations = result["recall_per_class"]
        cells = [
            f"{recalls[i]:.3f} $\\pm$ {deviations[i]:.3f}" for i in range(4)
        ]
        lines.append(f"{CONDITION_NAMES[condition]} & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (tables / "tab_section13_recall.tex").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    confusion = ceiling["fold_confusion"].sum(axis=0).astype(float)
    row_totals = confusion.sum(axis=1, keepdims=True)
    row_percent = np.divide(
        confusion * 100,
        row_totals,
        out=np.zeros_like(confusion),
        where=row_totals != 0,
    )
    confusion_lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"True class & Predicted Q1 & Predicted Q2 & Predicted Q3 & Predicted Q4 \\",
        r"\midrule",
    ]
    for row_index, quadrant in enumerate(QUADRANTS):
        cells = [f"{value:.1f}\\%" for value in row_percent[row_index]]
        confusion_lines.append(f"{quadrant} & " + " & ".join(cells) + r" \\")
    confusion_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (tables / "tab_section13_ceiling_confusion.tex").write_text(
        "\n".join(confusion_lines), encoding="utf-8"
    )

    proper_mean, proper_std = _mean_std(results["smote"], "macro_f1")
    leaky_mean, leaky_std = _mean_std(leakage, "macro_f1")
    delta = leaky_mean - proper_mean
    leakage_lines = [
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Protocol & Macro-$F_1$ & Difference vs.\ fold-local \\",
        r"\midrule",
        f"Fold-local SMOTE & {proper_mean:.3f} $\\pm$ {proper_std:.3f} & -- \\\\",
        (
            f"SMOTE before validation split & {leaky_mean:.3f} $\\pm$ {leaky_std:.3f} "
            f"& {delta:+.3f} \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (tables / "tab_section13_leakage.tex").write_text(
        "\n".join(leakage_lines), encoding="utf-8"
    )


def _write_results(data, ceiling, data_audit, results, leakage):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    fold_rows = []
    for condition, result in results.items():
        macro_mean, macro_std = _mean_std(result, "macro_f1")
        acc_mean, acc_std = _mean_std(result, "accuracy")
        row = {
            "condition": condition,
            "n": int(len(ceiling["y"]) if condition == "ceiling" else len(data["y"])),
            "macro_f1_mean": macro_mean,
            "macro_f1_std": macro_std,
            "accuracy_mean": acc_mean,
            "accuracy_std": acc_std,
        }
        recall_mean, recall_std = result["recall_per_class"]
        for i, quadrant in enumerate(QUADRANTS):
            row[f"recall_{quadrant}_mean"] = float(recall_mean[i])
            row[f"recall_{quadrant}_std"] = float(recall_std[i])
        summary.append(row)
        for fold_index, fold_f1 in enumerate(result["fold_f1"]):
            fold_rows.append(
                {
                    "condition": condition,
                    "fold": fold_index + 1,
                    "macro_f1": float(fold_f1),
                    **{
                            f"recall_{quadrant}": float(result["fold_recall"][fold_index][i])
                        for i, quadrant in enumerate(QUADRANTS)
                    },
                }
            )

    pd.DataFrame(summary).to_csv(RESULTS_DIR / "section13_summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(RESULTS_DIR / "section13_folds.csv", index=False)
    np.savez_compressed(
        RESULTS_DIR / "section13_confusion_matrices.npz",
        **{
            f"{condition}_confusion": result["fold_confusion"]
            for condition, result in results.items()
        },
        leakage_confusion=leakage["fold_confusion"],
    )
    audit = {
        **data_audit,
        "training_rows_before_restoration": int(len(data["y"])),
        "training_rows_after_restoration": int(len(ceiling["y"])),
        "train_class_counts_before": pd.Series(data["y"]).value_counts().reindex(
            QUADRANTS, fill_value=0
        ).astype(int).to_dict(),
        "train_class_counts_after": pd.Series(ceiling["y"]).value_counts().reindex(
            QUADRANTS, fill_value=0
        ).astype(int).to_dict(),
        "features": list(FEATURE_COLUMNS),
        "grouped_by": "normalized artist",
        "official_test_used": False,
    }
    (RESULTS_DIR / "section13_data_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    leakage_record = pd.DataFrame(
        {
            "fold": np.arange(1, 6),
            "proper_fold_local_smote_f1": results["smote"]["fold_f1"],
            "leaky_pre_split_smote_f1": leakage["fold_f1"],
            "difference": leakage["fold_f1"] - results["smote"]["fold_f1"],
        }
    )
    leakage_record.to_csv(RESULTS_DIR / "section13_leakage.csv", index=False)


def main():
    started = time.perf_counter()
    print("Loading training partition and removed-F records...")
    baseline, ceiling, data_audit = load_experiment_data()
    print(
        f"Train rows: {len(baseline['y'])}; restored rows: "
        f"{data_audit['restored_rows']}; ceiling rows: {len(ceiling['y'])}"
    )
    print(
        "Class counts before:",
        pd.Series(baseline["y"]).value_counts().reindex(QUADRANTS, fill_value=0).to_dict(),
    )
    print(
        "Class counts at ceiling:",
        pd.Series(ceiling["y"]).value_counts().reindex(QUADRANTS, fill_value=0).to_dict(),
    )

    results = {}
    for condition, data in (
        ("untreated", baseline),
        ("smote", baseline),
        ("weighted", baseline),
        ("ceiling", ceiling),
    ):
        print(f"\n== {CONDITION_NAMES[condition]} ==")
        results[condition] = _evaluate(data, condition)
        mean, std = _mean_std(results[condition], "macro_f1")
        print(f"  Macro-F1={mean:.4f} +/- {std:.4f}")
        recalls, deviations = results[condition]["recall_per_class"]
        print(
            "  Recall:",
            ", ".join(
                f"{q}={recalls[i]:.3f}+/-{deviations[i]:.3f}"
                for i, q in enumerate(QUADRANTS)
            ),
        )

    print("\n== Deliberately leaky pre-split SMOTE diagnostic ==")
    leakage = _leaky_smote_diagnostic(baseline, results["smote"])
    print(
        f"  Macro-F1={leakage['macro_f1'][0]:.4f} +/- "
        f"{leakage['macro_f1'][1]:.4f}"
    )

    _plot_smote(baseline)
    _write_results(baseline, ceiling, data_audit, results, leakage)
    _write_tables(results, leakage)
    print(f"\nSection 13 completed in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
