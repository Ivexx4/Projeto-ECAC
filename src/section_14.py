#!/usr/bin/env python3
"""Section 14: freeze, fit, and evaluate the final model once on the test set."""

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from common import (
    AUDIO_FEATURES_CSV,
    CV_JOBS,
    EXPECTED_TEST_SIZE,
    EXPECTED_TRAIN_SIZE,
    K_GRID,
    LYRICS_FEATURES_CSV,
    PARAM_GRID,
    RANDOM_STATE,
    REPORT_DIR,
    RESULTS_DIR,
    TRAIN_CLEANED_PARQUET,
    get_target_and_groups,
    load_modeling_data,
    sanitize_features,
)
from evaluation import build_treatment_pipeline
from section_07 import load_training_data as load_section7_training_data

LABELS = ("Q1", "Q2", "Q3", "Q4")
LABEL_TO_INT = {label: index for index, label in enumerate(LABELS)}
BOOTSTRAP_REPLICATES = 10_000
FIGURE_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"
MODEL_PATH = RESULTS_DIR / "section14_final_model.joblib"
TEST_METRICS_PATH = RESULTS_DIR / "section14_test_metrics.json"
TEST_EVALUATION_MARKER = RESULTS_DIR / "section14_test_evaluation.json"


def build_final_matrix(frame, audio, lyrics):
    """Build the complete FS2 matrix in frame order, retaining missing values."""
    required = ("Audio_Song", "Lyric_Song", "Relevance", "Duration_Clean")
    missing_columns = [column for column in required if column not in frame]
    if missing_columns:
        raise ValueError(f"Missing final-model input columns: {missing_columns}")

    metadata = frame[["Relevance", "Duration_Clean"]].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float64)
    duration_missing = frame["Duration_Clean"].isna().to_numpy(dtype=np.float64)[:, None]
    audio_block = sanitize_features(
        audio.reindex(frame["Audio_Song"]).to_numpy(dtype=np.float64)
    )
    lyrics_block = sanitize_features(
        lyrics.reindex(frame["Lyric_Song"]).to_numpy(dtype=np.float64)
    )
    matrix = np.hstack((metadata, duration_missing, audio_block, lyrics_block))
    if matrix.ndim != 2 or matrix.shape[0] != len(frame):
        raise ValueError("Final feature matrix does not preserve the input rows")
    return matrix


def encode_labels(labels):
    unknown = sorted(set(labels) - set(LABEL_TO_INT))
    if unknown:
        raise ValueError(f"Unsupported quadrant labels: {unknown}")
    return np.asarray([LABEL_TO_INT[label] for label in labels], dtype=int)


def _confusion_metrics(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    true_positive = np.diag(matrix)
    support = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros_like(true_positive),
        where=predicted_count > 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive),
        where=support > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    total = matrix.sum()
    return {
        "accuracy": float(true_positive.sum() / total) if total else 0.0,
        "macro_f1": float(f1.mean()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support.astype(int),
    }


def stratified_bootstrap_intervals(
    y_true, y_pred, n_replicates=BOOTSTRAP_REPLICATES, random_state=RANDOM_STATE
):
    """Percentile CIs from class-stratified bootstrap resamples of predictions."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.ndim != 1 or y_pred.ndim != 1 or len(y_true) != len(y_pred):
        raise ValueError("Bootstrap labels must be aligned one-dimensional arrays")
    if np.any((y_true < 0) | (y_true >= len(LABELS))) or np.any(
        (y_pred < 0) | (y_pred >= len(LABELS))
    ):
        raise ValueError("Bootstrap labels must use the Q1-Q4 encoding")

    class_indices = [np.flatnonzero(y_true == label) for label in range(len(LABELS))]
    if any(len(indices) == 0 for indices in class_indices):
        raise ValueError("Every quadrant must be represented for stratified bootstrap")

    rng = np.random.default_rng(random_state)
    samples = np.zeros((n_replicates, 2 + 3 * len(LABELS)), dtype=np.float64)
    for replicate in range(n_replicates):
        sampled_indices = np.concatenate(
            [
                rng.choice(indices, size=len(indices), replace=True)
                for indices in class_indices
            ]
        )
        matrix = confusion_matrix(
            y_true[sampled_indices],
            y_pred[sampled_indices],
            labels=np.arange(len(LABELS)),
        )
        metrics = _confusion_metrics(matrix)
        samples[replicate, 0] = metrics["accuracy"]
        samples[replicate, 1] = metrics["macro_f1"]
        for class_index in range(len(LABELS)):
            offset = 2 + 3 * class_index
            samples[replicate, offset : offset + 3] = (
                metrics["precision"][class_index],
                metrics["recall"][class_index],
                metrics["f1"][class_index],
            )

    bounds = np.percentile(samples, [2.5, 97.5], axis=0)
    intervals = {
        "accuracy": [float(bounds[0, 0]), float(bounds[1, 0])],
        "macro_f1": [float(bounds[0, 1]), float(bounds[1, 1])],
        "per_class": {},
        "method": "10,000 class-stratified percentile bootstrap replicates, 95% CI",
    }
    for class_index, label in enumerate(LABELS):
        offset = 2 + 3 * class_index
        intervals["per_class"][label] = {
            metric: [
                float(bounds[0, offset + metric_index]),
                float(bounds[1, offset + metric_index]),
            ]
            for metric_index, metric in enumerate(("precision", "recall", "f1"))
        }
    return intervals


def _grouped_search(pipeline, X, y, groups):
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=PARAM_GRID,
        scoring="f1_macro",
        cv=GroupKFold(n_splits=5),
        n_jobs=CV_JOBS,
        refit=True,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(X, y, groups=groups)
    return search


def _best_curve_by_k(search):
    rows = []
    for k in K_GRID:
        candidates = [
            index
            for index, params in enumerate(search.cv_results_["params"])
            if params["knn__n_neighbors"] == k
        ]
        best_index = max(
            candidates,
            key=lambda index: search.cv_results_["mean_test_score"][index],
        )
        params = search.cv_results_["params"][best_index]
        rows.append(
            {
                "k": k,
                "macro_f1_mean": float(
                    search.cv_results_["mean_test_score"][best_index]
                ),
                "macro_f1_std": float(
                    search.cv_results_["std_test_score"][best_index]
                ),
                "metric": params["knn__metric"],
                "weights": params["knn__weights"],
            }
        )
    return pd.DataFrame(rows)


def _plot_k_curve(baseline_curve, final_curve):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    for curve, label, color in (
        (baseline_curve, "Section 7 metadata baseline", "#d97706"),
        (final_curve, "Final FS2 + LDA pipeline", "#2563eb"),
    ):
        axis.errorbar(
            curve["k"],
            curve["macro_f1_mean"],
            yerr=curve["macro_f1_std"],
            marker="o",
            capsize=2,
            linewidth=1.5,
            label=label,
            color=color,
        )
    axis.set(
        xlabel="Number of neighbours, k",
        ylabel="GroupKFold Macro-F1 (mean ± SD)",
        title="Training-only tuning curves",
    )
    axis.set_xticks(K_GRID)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "section14_k_curve.png", dpi=200)
    plt.close(fig)


def _fmt_score(mean, std):
    return f"{mean:.4f} $\\pm$ {std:.4f}"


def _write_experiment_table():
    experiment1 = pd.read_csv(RESULTS_DIR / "experiment1_cv_comparison.csv")
    stratified = experiment1[
        experiment1["Protocol"].str.contains("Stratified", case=False)
    ].iloc[0]
    grouped = experiment1[
        experiment1["Protocol"].str.contains("GroupKFold", case=False)
    ].iloc[0]

    preprocessing = pd.read_csv(RESULTS_DIR / "preprocessing_impact_main.csv")
    raw = preprocessing[preprocessing["label"].eq("(a) Raw")].iloc[0]
    cleaned_scaled = preprocessing[
        preprocessing["label"].str.contains("Cleaned \\+ Imputed \\+ Scaled")
    ].iloc[0]

    grid = pd.read_csv(RESULTS_DIR / "section12_representation_grid.csv")
    best_cells = (
        grid.loc[grid.groupby(["representation", "treatment"])["macro_f1_mean"].idxmax()]
        .set_index(["representation", "treatment"])
    )
    representation_names = {
        "engineered": "Engineered",
        "learned": "Learned",
        "both": "Joined",
    }
    treatment_names = {"selected": "Selection", "pca": "PCA", "lda": "LDA"}

    section13 = pd.read_csv(RESULTS_DIR / "section13_summary.csv").set_index(
        "condition"
    )
    untreated = section13.loc["untreated"]
    smote = section13.loc["smote"]
    weighted = section13.loc["weighted"]

    table_path = TABLE_DIR / "tab_section14_experiments.tex"
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Training-only validation evidence retained from Experiments 1--5.}",
        r"\label{tab:section14_experiment_summary}",
        r"\begin{tabular}{p{0.12\linewidth}p{0.34\linewidth}p{0.31\linewidth}p{0.16\linewidth}}",
        r"\toprule",
        r"Experiment & Comparison & Macro-$F_1$ (mean $\pm$ SD) & Decision \\",
        r"\midrule",
        (
            "1 & Stratified vs artist-grouped CV & "
            f"{_fmt_score(stratified['MacroF1_Mean'], stratified['MacroF1_Std'])} vs "
            f"{_fmt_score(grouped['MacroF1_Mean'], grouped['MacroF1_Std'])} & "
            "Use GroupKFold \\\\"
        ),
        (
            "2 & Raw vs cleaned, imputed, scaled & "
            f"{_fmt_score(raw['macro_f1_mean'], raw['macro_f1_std'])} vs "
            f"{_fmt_score(cleaned_scaled['macro_f1_mean'], cleaned_scaled['macro_f1_std'])} & "
            "Keep corrected preprocessing \\\\"
        ),
    ]

    row_best = {}
    for treatment in ("selected", "pca", "lda"):
        candidates = [
            (representation, best_cells.loc[(representation, treatment)])
            for representation in representation_names
        ]
        row_best[treatment] = max(candidates, key=lambda item: item[1]["macro_f1_mean"])
    column_best = {}
    for representation in representation_names:
        candidates = [
            (treatment, best_cells.loc[(representation, treatment)])
            for treatment in treatment_names
        ]
        column_best[representation] = max(
            candidates, key=lambda item: item[1]["macro_f1_mean"]
        )

    row_description = "; ".join(
        f"{treatment_names[treatment]}: {representation_names[representation]} "
        f"{result['macro_f1_mean']:.4f}"
        for treatment, (representation, result) in row_best.items()
    )
    column_description = "; ".join(
        f"{representation_names[representation]}: {treatment_names[treatment]} "
        f"{result['macro_f1_mean']:.4f}"
        for representation, (treatment, result) in column_best.items()
    )
    lines.extend(
        [
            (
                "3 & Representation comparison (row-wise, 825 shared tracks) & "
                f"{row_description} & Learned wins each treatment \\\\"
            ),
            (
                "4 & Treatment comparison (column-wise, 825 shared tracks) & "
                f"{column_description} & LDA wins each representation \\\\"
            ),
            (
                "5 & No balancing vs SMOTE vs class-weighted & "
                f"{_fmt_score(untreated['macro_f1_mean'], untreated['macro_f1_std'])}; "
                f"{_fmt_score(smote['macro_f1_mean'], smote['macro_f1_std'])}; "
                f"{_fmt_score(weighted['macro_f1_mean'], weighted['macro_f1_std'])} & "
                "Do not balance \\\\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
            r"\begin{table}[htbp]",
            r"\centering",
            r"\scriptsize",
            r"\caption{Best Section 12 cell for each representation and treatment (825 shared training tracks).}",
            r"\label{tab:section14_representation_treatment}",
            r"\begin{tabular}{llrrl}",
            r"\toprule",
            r"Representation & Treatment & Dimension & Macro-$F_1$ & Best $k$, metric, weights \\",
            r"\midrule",
        ]
    )
    for representation in representation_names:
        for treatment in ("selected", "pca", "lda"):
            result = best_cells.loc[(representation, treatment)]
            lines.append(
                f"{representation_names[representation]} & "
                f"{treatment_names[treatment]} & {int(result['dimension'])} & "
                f"{_fmt_score(result['macro_f1_mean'], result['macro_f1_std'])} & "
                f"{int(result['k'])}, {result['metric']}, {result['weights']} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    table_path.write_text("\n".join(lines), encoding="utf-8")
    return best_cells


def _load_validation_stats():
    """Load the best nested validation stats from experiment 2/4 results."""
    experiment = pd.read_csv(RESULTS_DIR / "experiment2_4_cv.csv")
    row = experiment[
        (experiment["feature_set"] == "FS2 +lyrics") & (experiment["treatment"] == "lda")
    ].iloc[0]
    return {
        "n_tracks": int(row["n_tracks_used"]),
        "macro_f1_mean": float(row["macro_f1_mean"]),
        "macro_f1_std": float(row["macro_f1_std"]),
    }


def _write_model_table(best_params, validation):
    rows = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Frozen final pipeline and its training-only selection evidence.}",
        r"\label{tab:section14_final_pipeline}",
        r"\begin{tabular}{ll}",
        r"\toprule",
        r"Component & Selected configuration \\",
        r"\midrule",
        r"Feature set & FS2: metadata baseline + PANNs audio + MiniLM lyrics \\",
        f"Training rows & {validation['n_tracks']}; refit the selected model on all rows \\\\",
        r"Preprocessing & Median imputation; non-centering standardization \\",
        r"Reduction & Adaptive PCA pre-reduction (30 dimensions), then LDA-3 \\",
        (
            r"kNN & "
            f"$k={best_params['knn__n_neighbors']}$, "
            f"{best_params['knn__metric']}, {best_params['knn__weights']} weights \\\\"
        ),
        r"Selection & 5-fold GroupKFold by normalized artist; Macro-$F_1$ grid search \\",
        (
            rf"Nested validation & FS2 + LDA-3: "
            f"${validation['macro_f1_mean']:.4f} \\pm {validation['macro_f1_std']:.4f}$ "
            f"({validation['n_tracks']} tracks) \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (TABLE_DIR / "tab_section14_final_pipeline.tex").write_text(
        "\n".join(rows), encoding="utf-8"
    )


def _write_test_tables(y_true, y_pred, baseline_pred, intervals, baseline_intervals, validation):
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(LABELS)))
    baseline_matrix = confusion_matrix(
        y_true, baseline_pred, labels=np.arange(len(LABELS))
    )
    final_metrics = _confusion_metrics(matrix)
    baseline_metrics = _confusion_metrics(baseline_matrix)
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    max_position = np.unravel_index(np.argmax(off_diagonal), off_diagonal.shape)

    metrics_table = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{One-time evaluation on the official test partition. Intervals are 95\% stratified-bootstrap CIs.}",
        r"\label{tab:section14_test_metrics}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Model & Accuracy [95\% CI] & Macro-$F_1$ [95\% CI] \\",
        r"\midrule",
    ]
    for label, metrics, ci in (
        ("Final model", final_metrics, intervals),
        ("Training-majority baseline", baseline_metrics, baseline_intervals),
    ):
        metrics_table.append(
            f"{label} & {metrics['accuracy']:.4f} "
            f"[{ci['accuracy'][0]:.4f}, {ci['accuracy'][1]:.4f}] & "
            f"{metrics['macro_f1']:.4f} "
            f"[{ci['macro_f1'][0]:.4f}, {ci['macro_f1'][1]:.4f}] \\\\"
        )
    metrics_table.extend(
        [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    )
    (TABLE_DIR / "tab_section14_test_metrics.tex").write_text(
        "\n".join(metrics_table), encoding="utf-8"
    )

    class_table = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Per-quadrant test metrics and stratified-bootstrap 95\% confidence intervals.}",
        r"\label{tab:section14_class_metrics}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Quadrant & Support & Precision & Recall & $F_1$ \\",
        r"\midrule",
    ]
    intervals_table = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Per-quadrant 95\% confidence intervals from 10,000 stratified bootstrap resamples.}",
        r"\label{tab:section14_class_intervals}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Quadrant & Precision CI & Recall CI & $F_1$ CI \\",
        r"\midrule",
    ]
    for index, label in enumerate(LABELS):
        class_ci = intervals["per_class"][label]
        class_table.append(
            f"{label} & {int(final_metrics['support'][index])} & "
            f"{final_metrics['precision'][index]:.4f} & "
            f"{final_metrics['recall'][index]:.4f} & "
            f"{final_metrics['f1'][index]:.4f} \\\\"
        )
        intervals_table.append(
            f"{label} & "
            f"[{class_ci['precision'][0]:.3f}, {class_ci['precision'][1]:.3f}] & "
            f"[{class_ci['recall'][0]:.3f}, {class_ci['recall'][1]:.3f}] & "
            f"[{class_ci['f1'][0]:.3f}, {class_ci['f1'][1]:.3f}] \\\\"
        )
    class_table.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    intervals_table.extend(
        [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    )
    (TABLE_DIR / "tab_section14_class_metrics.tex").write_text(
        "\n".join(class_table), encoding="utf-8"
    )
    (TABLE_DIR / "tab_section14_class_intervals.tex").write_text(
        "\n".join(intervals_table), encoding="utf-8"
    )

    confusion_table = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Official test confusion matrix (rows: true quadrant; columns: predicted quadrant).}",
        r"\label{tab:section14_confusion}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"True $\backslash$ Predicted & Q1 & Q2 & Q3 & Q4 \\",
        r"\midrule",
    ]
    for index, label in enumerate(LABELS):
        confusion_table.append(
            f"{label} & " + " & ".join(str(int(value)) for value in matrix[index]) + r" \\"
        )
    confusion_table.extend(
        [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    )
    (TABLE_DIR / "tab_section14_confusion.tex").write_text(
        "\n".join(confusion_table), encoding="utf-8"
    )

    validation_macro_f1 = validation["macro_f1_mean"]
    validation_macro_f1_std = validation["macro_f1_std"]
    test_macro_f1 = final_metrics["macro_f1"]
    comparison_table = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Best nested training validation compared with the one-time test result.}",
        r"\label{tab:section14_validation_test}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Estimate & Macro-$F_1$ & Difference from validation mean \\",
        r"\midrule",
        (
            f"Nested GroupKFold validation & "
            f"{validation_macro_f1:.4f} $\\pm$ {validation_macro_f1_std:.4f} & -- \\\\"
        ),
        (
            f"Official test & {test_macro_f1:.4f} "
            f"[{intervals['macro_f1'][0]:.4f}, {intervals['macro_f1'][1]:.4f}] & "
            f"{test_macro_f1 - validation_macro_f1:+.4f} \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (TABLE_DIR / "tab_section14_validation_test.tex").write_text(
        "\n".join(comparison_table), encoding="utf-8"
    )

    (TABLE_DIR / "tab_section14_error_pair.tex").write_text(
        "The most frequent off-diagonal error is "
        f"true {LABELS[max_position[0]]} predicted as "
        f"{LABELS[max_position[1]]} ({int(off_diagonal[max_position])} tracks).",
        encoding="utf-8",
    )

    error_pair = {
        "true_class": LABELS[max_position[0]],
        "predicted_class": LABELS[max_position[1]],
        "count": int(off_diagonal[max_position]),
    }
    return final_metrics, baseline_metrics, matrix, error_pair


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def _result_path(path):
    root = Path(__file__).resolve().parents[1]
    try:
        return str(path.relative_to(root))
    except ValueError:
        return path.name


def main():
    started = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    if TEST_EVALUATION_MARKER.is_file():
        marker = json.loads(TEST_EVALUATION_MARKER.read_text(encoding="utf-8"))
        if marker.get("status") == "completed" and TEST_METRICS_PATH.is_file():
            stored_result = json.loads(TEST_METRICS_PATH.read_text(encoding="utf-8"))
            completed_marker = {
                "status": "completed",
                "test_rows": stored_result["test_rows"],
                "metrics_path": _result_path(TEST_METRICS_PATH),
                "macro_f1": stored_result["final_model"]["macro_f1"],
                "accuracy": stored_result["final_model"]["accuracy"],
            }
            if marker != completed_marker:
                _write_json(TEST_EVALUATION_MARKER, completed_marker)
            print(
                "The official test has already been evaluated. "
                "Keeping the stored result; no test data will be accessed again."
            )
            return
        raise RuntimeError(
            "A previous Section 14 test evaluation started but did not complete. "
            "Refusing to access the official test partition again."
        )

    if TEST_METRICS_PATH.is_file():
        stored_result = json.loads(TEST_METRICS_PATH.read_text(encoding="utf-8"))
        _write_json(
            TEST_EVALUATION_MARKER,
            {
                "status": "completed",
                "test_rows": stored_result["test_rows"],
                "metrics_path": _result_path(TEST_METRICS_PATH),
                "source": "Existing completed Section 14 evaluation",
                "macro_f1": stored_result["final_model"]["macro_f1"],
                "accuracy": stored_result["final_model"]["accuracy"],
            },
        )
        print(
            "The official test has already been evaluated. "
            "Recorded the completed state; no test data will be accessed again."
        )
        return

    print("Loading the training partition and frozen audio/lyrics features...")
    train_df = pd.read_parquet(TRAIN_CLEANED_PARQUET)
    if len(train_df) != EXPECTED_TRAIN_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_SIZE} training rows, got {len(train_df)}"
        )
    audio = pd.read_csv(AUDIO_FEATURES_CSV).set_index("Audio_Song")
    lyrics = pd.read_csv(LYRICS_FEATURES_CSV).set_index("Lyric_Song")
    X_train = build_final_matrix(train_df, audio, lyrics)
    y_raw, groups = get_target_and_groups(train_df)
    y_train = encode_labels(y_raw)
    if len(y_train) != len(groups) or len(y_train) != len(X_train):
        raise ValueError("Training features, targets, and groups are misaligned")

    print(
        f"Selecting final FS2 + LDA pipeline on {len(y_train)} training rows "
        f"({X_train.shape[1]} features)..."
    )
    final_pipeline = build_treatment_pipeline(
        "lda",
        random_state=RANDOM_STATE,
        n_samples=len(y_train),
        high_dim_pretrained=True,
    )
    final_search = _grouped_search(final_pipeline, X_train, y_train, groups)
    final_model = final_search.best_estimator_
    validation = _load_validation_stats()
    final_params = {
        key: (
            int(value)
            if key == "knn__n_neighbors"
            else str(value)
        )
        for key, value in final_search.best_params_.items()
    }

    print("Preparing the Section 7 baseline tuning curve on training data...")
    X_baseline, y_baseline, _ = load_section7_training_data()
    if len(y_baseline) != len(y_train) or not np.array_equal(y_baseline, y_train):
        raise ValueError("Section 7 baseline rows/targets do not align with final training rows")
    baseline_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("knn", KNeighborsClassifier()),
        ]
    )
    baseline_search = _grouped_search(baseline_pipeline, X_baseline, y_train, groups)
    final_curve = _best_curve_by_k(final_search)
    baseline_curve = _best_curve_by_k(baseline_search)
    final_curve.to_csv(RESULTS_DIR / "section14_final_k_curve.csv", index=False)
    baseline_curve.to_csv(RESULTS_DIR / "section14_baseline_k_curve.csv", index=False)
    _plot_k_curve(baseline_curve, final_curve)
    _write_experiment_table()
    _write_model_table(final_params, validation=validation)

    # Persist the selected, full-training refit before making the test labels available.
    joblib.dump(final_model, MODEL_PATH)
    frozen_metadata = {
        "feature_set": "FS2: metadata baseline + PANNs audio + MiniLM lyrics",
        "training_rows": len(y_train),
        "input_features": int(X_train.shape[1]),
        "selection_protocol": "5-fold GroupKFold by normalized artist",
        "selection_metric": "macro_f1",
        "selected_params": final_params,
        "pipeline": [
            "median imputation",
            "StandardScaler(with_mean=False)",
            "AdaptivePCAPre(max_dims=30)",
            "LinearDiscriminantAnalysis(n_components=3)",
            "KNeighborsClassifier",
        ],
        "model_path": str(MODEL_PATH.relative_to(Path(__file__).resolve().parents[1])),
    }
    _write_json(RESULTS_DIR / "section14_frozen_model.json", frozen_metadata)

    _write_json(
        TEST_EVALUATION_MARKER,
        {
            "status": "started",
            "training_rows": len(y_train),
            "selected_params": final_params,
            "test_rows_expected": EXPECTED_TEST_SIZE,
        },
    )
    print("Final model frozen. Loading the official test partition for one prediction pass...")
    _, test_df, audio, lyrics, _ = load_modeling_data()
    if len(test_df) != EXPECTED_TEST_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_TEST_SIZE} test rows, got {len(test_df)}"
        )
    X_test = build_final_matrix(test_df, audio, lyrics)
    y_test_raw, _ = get_target_and_groups(test_df)
    y_test = encode_labels(y_test_raw)
    if len(X_test) != len(y_test):
        raise ValueError("Test features and labels are misaligned")

    y_pred = final_model.predict(X_test)
    majority_class = int(np.bincount(y_train, minlength=len(LABELS)).argmax())
    majority_pred = np.full(len(y_test), majority_class, dtype=int)
    intervals = stratified_bootstrap_intervals(y_test, y_pred)
    baseline_intervals = stratified_bootstrap_intervals(y_test, majority_pred)
    final_metrics, baseline_metrics, matrix, error_pair = _write_test_tables(
        y_test, y_pred, majority_pred, intervals, baseline_intervals, validation
    )

    pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
        RESULTS_DIR / "section14_test_confusion_matrix.csv"
    )
    report = {
        "test_rows": len(y_test),
        "test_class_support": {
            label: int(np.sum(y_test == index)) for index, label in enumerate(LABELS)
        },
        "final_model": {
            "accuracy": final_metrics["accuracy"],
            "macro_f1": final_metrics["macro_f1"],
            "confidence_intervals": intervals,
            "per_class": {
                label: {
                    "precision": float(final_metrics["precision"][index]),
                    "recall": float(final_metrics["recall"][index]),
                    "f1": float(final_metrics["f1"][index]),
                    "support": int(final_metrics["support"][index]),
                }
                for index, label in enumerate(LABELS)
            },
            "confusion_matrix": matrix.astype(int).tolist(),
            "largest_off_diagonal_error": error_pair,
        },
        "training_majority_baseline": {
            "predicted_class": LABELS[majority_class],
            "accuracy": baseline_metrics["accuracy"],
            "macro_f1": baseline_metrics["macro_f1"],
            "confidence_intervals": baseline_intervals,
        },
        "previous_best_nested_validation": {
            "feature_set": "FS2 + lyrics",
            "treatment": "LDA-3",
            "training_rows": validation["n_tracks"],
            "macro_f1_mean": validation["macro_f1_mean"],
            "macro_f1_std": validation["macro_f1_std"],
            "best_params": {
                "k": 3,
                "metric": "manhattan",
                "weights": "distance",
            },
        },
        "validation_test_macro_f1_difference": (
            final_metrics["macro_f1"] - validation["macro_f1_mean"]
        ),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    _write_json(TEST_METRICS_PATH, report)
    _write_json(
        TEST_EVALUATION_MARKER,
        {
            "status": "completed",
            "test_rows": len(y_test),
            "metrics_path": _result_path(TEST_METRICS_PATH),
            "macro_f1": final_metrics["macro_f1"],
            "accuracy": final_metrics["accuracy"],
        },
    )
    print(
        f"Official test: Macro-F1={final_metrics['macro_f1']:.4f}, "
        f"accuracy={final_metrics['accuracy']:.4f}; "
        f"largest error {error_pair['true_class']}->{error_pair['predicted_class']} "
        f"({error_pair['count']})"
    )
    print("Test metrics and report tables written to results/ and report/tables/.")


if __name__ == "__main__":
    main()
