#!/usr/bin/env python3
"""Section 15: training-only, model-agnostic interpretation of the final model."""

import json
import os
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
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from common import (
    AUDIO_FEATURES_CSV,
    EXPECTED_TRAIN_SIZE,
    LYRICS_FEATURES_CSV,
    RANDOM_STATE,
    REPORT_DIR,
    RESULTS_DIR,
    TRAIN_CLEANED_PARQUET,
    get_target_and_groups,
)
from section_14 import (
    LABELS,
    MODEL_PATH,
    build_final_matrix,
    encode_labels,
)

PERMUTATION_REPEATS = 5
N_SPLITS = 5
EXPLANATION_NEIGHBORS = 5
DIRECTION_MIN_ABS_RHO = 0.1
FIGURE_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"


def build_feature_groups(audio_dimensions, lyrics_dimensions):
    """Partition FS2 inputs into interpretable scalar fields and modality blocks."""
    metadata_names = ("Relevance", "Duration_Clean", "Duration_is_missing")
    audio_start = len(metadata_names)
    lyrics_start = audio_start + audio_dimensions
    groups = [
        {"name": name, "start": index, "stop": index + 1}
        for index, name in enumerate(metadata_names)
    ]
    groups.extend(
        [
            {
                "name": "PANNs audio embedding",
                "start": audio_start,
                "stop": lyrics_start,
            },
            {
                "name": "MiniLM lyrics embedding",
                "start": lyrics_start,
                "stop": lyrics_start + lyrics_dimensions,
            },
        ]
    )
    return groups


def _choose_examples(explanations):
    """Choose high-confidence correct and incorrect OOF predictions."""
    correct = [row for row in explanations if row["correct"]]
    incorrect = [row for row in explanations if not row["correct"]]
    correct.sort(key=lambda row: (-row["confidence"], row["song_id"]))
    incorrect.sort(key=lambda row: (-row["confidence"], row["song_id"]))

    chosen_correct = []
    seen_classes = set()
    for row in correct:
        if row["true_label"] not in seen_classes:
            chosen_correct.append(row)
            seen_classes.add(row["true_label"])
        if len(chosen_correct) == 2:
            break
    if len(chosen_correct) < 2:
        chosen_correct.extend(
            row
            for row in correct
            if row not in chosen_correct
        )
        chosen_correct = chosen_correct[:2]

    chosen_incorrect = []
    seen_pairs = set()
    for row in incorrect:
        pair = (row["true_label"], row["predicted_label"])
        if pair not in seen_pairs:
            chosen_incorrect.append(row)
            seen_pairs.add(pair)
        if len(chosen_incorrect) == 2:
            break
    if len(chosen_incorrect) < 2:
        chosen_incorrect.extend(
            row
            for row in incorrect
            if row not in chosen_incorrect
        )
        chosen_incorrect = chosen_incorrect[:2]

    if len(chosen_correct) != 2 or len(chosen_incorrect) != 2:
        raise ValueError("Five-fold OOF predictions did not yield two cases of each type")
    return chosen_correct + chosen_incorrect


def _format_neighbor_rows(examples):
    rows = []
    for case_number, example in enumerate(examples, start=1):
        for rank, neighbor in enumerate(example["nearest_neighbors"], start=1):
            rows.append(
                {
                    "case": case_number,
                    "song_id": example["song_id"],
                    "true": example["true_label"],
                    "predicted": example["predicted_label"],
                    "neighbor_rank": rank,
                    "neighbor_song_id": neighbor["song_id"],
                    "neighbor_artist": neighbor["artist"],
                    "neighbor_title": neighbor["title"],
                    "neighbor_quadrant": neighbor["quadrant"],
                    "distance": neighbor["distance"],
                }
            )
    return rows


def _latex_escape(value):
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return str(value).translate(str.maketrans(replacements))


def _write_importance_figure(importance, directions):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, (importance_axis, direction_axis) = plt.subplots(
        1, 2, figsize=(11, 5.3), gridspec_kw={"width_ratios": [1.2, 1]}
    )
    ordered = importance.sort_values("macro_f1_drop_mean")
    importance_axis.barh(
        ordered["feature_group"],
        ordered["macro_f1_drop_mean"],
        xerr=ordered["macro_f1_drop_std"],
        color="#386cb0",
        capsize=3,
    )
    importance_axis.axvline(0, color="black", linewidth=0.8)
    importance_axis.set_xlabel("Held-out Macro-F1 decrease after permutation")
    importance_axis.set_title("Grouped permutation importance")
    importance_axis.grid(axis="x", alpha=0.2)

    metadata_features = ["Relevance", "Duration_Clean", "Duration_is_missing"]
    values = (
        directions.pivot(index="feature", columns="quadrant", values="spearman_rho")
        .reindex(index=metadata_features, columns=LABELS)
        .to_numpy(dtype=float)
    )
    image = direction_axis.imshow(values, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    direction_axis.set_xticks(np.arange(len(LABELS)), labels=LABELS)
    direction_axis.set_yticks(np.arange(len(metadata_features)), labels=metadata_features)
    direction_axis.set_title("Direction for numeric metadata")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            direction_axis.text(
                column,
                row,
                f"{values[row, column]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=8,
            )
    fig.colorbar(image, ax=direction_axis, shrink=0.82, label="Spearman $\\rho$")
    fig.suptitle("Training-only, out-of-fold model interpretation")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "section15_feature_interpretation.png", dpi=200)
    plt.close(fig)


def _write_latex_tables(importance, examples):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    importance_rows = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Grouped permutation importance on training-only GroupKFold validation rows.}",
        r"\label{tab:section15_importance}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Input group & Dimensions & Macro-$F_1$ decrease & Fold/repeat SD \\",
        r"\midrule",
    ]
    for row in importance.sort_values("macro_f1_drop_mean", ascending=False).itertuples():
        importance_rows.append(
            f"{_latex_escape(row.feature_group)} & {row.dimensions} & "
            f"{row.macro_f1_drop_mean:.4f} & {row.macro_f1_drop_std:.4f} \\\\"
        )
    importance_rows.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (TABLE_DIR / "tab_section15_importance.tex").write_text(
        "\n".join(importance_rows), encoding="utf-8"
    )

    neighbor_rows = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Four training songs explained by their nearest neighbours in an out-of-fold model.}",
        r"\label{tab:section15_neighbors}",
        r"\begin{tabular}{rlllrr}",
        r"\toprule",
        r"Case & Song & True $\to$ predicted & Neighbor & Class & Distance \\",
        r"\midrule",
    ]
    for case_number, example in enumerate(examples, start=1):
        title = _latex_escape(example["title"])
        artist = _latex_escape(example["artist"])
        song = f"{title} ({artist})"
        correctness = "correct" if example["correct"] else "error"
        for neighbor in example["nearest_neighbors"]:
            neighbor_name = (
                f"{_latex_escape(neighbor['title'])} "
                f"({_latex_escape(neighbor['artist'])})"
            )
            neighbor_rows.append(
                f"{case_number} & {song} & "
                f"{example['true_label']} $\\to$ {example['predicted_label']} ({correctness}) & "
                f"{neighbor_name} & {neighbor['quadrant']} & {neighbor['distance']:.3f} \\\\"
            )
    neighbor_rows.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (TABLE_DIR / "tab_section15_neighbors.tex").write_text(
        "\n".join(neighbor_rows), encoding="utf-8"
    )

    leakage_rows = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Section 3 leakage audit against the final model input schema.}",
        r"\label{tab:section15_leakage}",
        r"\begin{tabular}{lll}",
        r"\toprule",
        r"Section 3 field & Why excluded & Present in final inputs? \\",
        r"\midrule",
        r"Arousal, Valence, Quadrant & Target/target axes & No \\",
        r"Moods, MoodsAll & Mood-tag target provenance & No \\",
        r"MoodsAllWeights & Paired weighting field, provenance unresolved & No \\",
        r"Relevance & Permitted metadata predictor & Yes \\",
        r"Audio and lyrics embeddings & Frozen content representations & Yes \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (TABLE_DIR / "tab_section15_leakage_audit.tex").write_text(
        "\n".join(leakage_rows), encoding="utf-8"
    )


def run_interpretation():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Frozen Section 14 model not found: {MODEL_PATH}")

    train_df = pd.read_parquet(TRAIN_CLEANED_PARQUET)
    if len(train_df) != EXPECTED_TRAIN_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_SIZE} training rows, got {len(train_df)}"
        )
    audio = pd.read_csv(AUDIO_FEATURES_CSV).set_index("Audio_Song")
    lyrics = pd.read_csv(LYRICS_FEATURES_CSV).set_index("Lyric_Song")
    X = build_final_matrix(train_df, audio, lyrics)
    model_input_names = (
        ["Relevance", "Duration_Clean", "Duration_is_missing"]
        + audio.columns.tolist()
        + lyrics.columns.tolist()
    )
    if len(model_input_names) != X.shape[1]:
        raise ValueError("Final input names do not match the model feature matrix")
    y_raw, groups = get_target_and_groups(train_df)
    y = encode_labels(y_raw)
    if len(X) != len(y) or len(y) != len(groups):
        raise ValueError("Training features, targets, and artist groups are misaligned")

    final_model = joblib.load(MODEL_PATH)
    expected_dimensions = 3 + audio.shape[1] + lyrics.shape[1]
    if X.shape[1] != expected_dimensions:
        raise ValueError(
            f"Expected {expected_dimensions} FS2 features, got {X.shape[1]}"
        )
    feature_groups = build_feature_groups(audio.shape[1], lyrics.shape[1])
    all_columns = set(range(X.shape[1]))
    grouped_columns = {
        group["name"]: np.arange(group["start"], group["stop"])
        for group in feature_groups
    }
    if set(np.concatenate(list(grouped_columns.values()))) != all_columns:
        raise ValueError("Interpretation feature groups do not cover the FS2 matrix")

    cv = GroupKFold(n_splits=N_SPLITS)
    importance_values = {group["name"]: [] for group in feature_groups}
    out_of_fold_predictions = np.full(len(y), -1, dtype=int)
    out_of_fold_probabilities = np.full((len(y), len(LABELS)), np.nan, dtype=float)
    explanations = []
    rng = np.random.default_rng(RANDOM_STATE)

    for fold_number, (train_indices, validation_indices) in enumerate(
        cv.split(X, y, groups), start=1
    ):
        model = clone(final_model)
        model.fit(X[train_indices], y[train_indices])
        X_validation = X[validation_indices]
        y_validation = y[validation_indices]
        predictions = model.predict(X_validation)
        raw_probabilities = model.predict_proba(X_validation)
        probabilities = np.zeros((len(validation_indices), len(LABELS)), dtype=float)
        for column, class_label in enumerate(model.classes_):
            probabilities[:, int(class_label)] = raw_probabilities[:, column]
        out_of_fold_predictions[validation_indices] = predictions
        out_of_fold_probabilities[validation_indices] = probabilities
        baseline_score = f1_score(
            y_validation,
            predictions,
            labels=np.arange(len(LABELS)),
            average="macro",
            zero_division=0,
        )
        print(
            f"  fold {fold_number}/{N_SPLITS}: "
            f"OOF Macro-F1={baseline_score:.4f}, "
            f"validation rows={len(validation_indices)}"
        )

        for group in feature_groups:
            columns = grouped_columns[group["name"]]
            for _ in range(PERMUTATION_REPEATS):
                permutation = rng.permutation(len(validation_indices))
                permuted = X_validation.copy()
                permuted[:, columns] = X_validation[permutation][:, columns]
                permuted_score = f1_score(
                    y_validation,
                    model.predict(permuted),
                    labels=np.arange(len(LABELS)),
                    average="macro",
                    zero_division=0,
                )
                importance_values[group["name"]].append(
                    baseline_score - permuted_score
                )

        transformed = model[:-1].transform(X_validation)
        knn = model.named_steps["knn"]
        distances, local_neighbors = knn.kneighbors(transformed)
        for row_index, original_index in enumerate(validation_indices):
            neighbor_indices = train_indices[local_neighbors[row_index]]
            nearest_neighbors = []
            for rank in range(min(EXPLANATION_NEIGHBORS, len(neighbor_indices))):
                neighbor_index = int(neighbor_indices[rank])
                nearest_neighbors.append(
                    {
                        "song_id": str(train_df.iloc[neighbor_index]["Audio_Song"]),
                        "artist": str(train_df.iloc[neighbor_index]["Artist"]),
                        "title": str(train_df.iloc[neighbor_index]["Title"]),
                        "quadrant": LABELS[y[neighbor_index]],
                        "distance": float(distances[row_index, rank]),
                    }
                )
            predicted_class = int(predictions[row_index])
            explanations.append(
                {
                    "song_id": str(train_df.iloc[original_index]["Audio_Song"]),
                    "artist": str(train_df.iloc[original_index]["Artist"]),
                    "title": str(train_df.iloc[original_index]["Title"]),
                    "true_label": LABELS[y[original_index]],
                    "predicted_label": LABELS[predicted_class],
                    "correct": bool(predicted_class == y[original_index]),
                    "confidence": float(np.max(probabilities[row_index])),
                    "nearest_neighbors": nearest_neighbors,
                    "neighbor_class_counts": {
                        label: int(
                            sum(
                                neighbor["quadrant"] == label
                                for neighbor in nearest_neighbors
                            )
                        )
                        for label in LABELS
                    },
                }
            )

    if np.any(out_of_fold_predictions < 0) or np.isnan(out_of_fold_probabilities).any():
        raise RuntimeError("GroupKFold did not produce a complete OOF prediction set")

    importance_rows = []
    for group in feature_groups:
        values = np.asarray(importance_values[group["name"]], dtype=float)
        importance_rows.append(
            {
                "feature_group": group["name"],
                "dimensions": int(group["stop"] - group["start"]),
                "macro_f1_drop_mean": float(values.mean()),
                "macro_f1_drop_std": float(values.std()),
                "n_fold_permutations": int(len(values)),
            }
        )
    importance = pd.DataFrame(importance_rows).sort_values(
        "macro_f1_drop_mean", ascending=False
    )
    importance.to_csv(RESULTS_DIR / "section15_permutation_importance.csv", index=False)

    direction_rows = []
    numeric_features = {
        "Relevance": 0,
        "Duration_Clean": 1,
        "Duration_is_missing": 2,
    }
    for feature, column_index in numeric_features.items():
        values = pd.Series(X[:, column_index])
        for class_index, label in enumerate(LABELS):
            rho = values.corr(
                pd.Series(out_of_fold_probabilities[:, class_index]),
                method="spearman",
            )
            if not np.isfinite(rho) or abs(rho) < DIRECTION_MIN_ABS_RHO:
                direction = "weak/no clear direction"
            elif rho > 0:
                direction = "increasing"
            else:
                direction = "decreasing"
            direction_rows.append(
                {
                    "feature": feature,
                    "quadrant": label,
                    "spearman_rho": float(rho),
                    "direction": direction,
                }
            )
    directions = pd.DataFrame(direction_rows)
    directions.to_csv(RESULTS_DIR / "section15_metadata_directions.csv", index=False)

    examples = _choose_examples(explanations)
    explanation_payload = {
        "protocol": (
            "Five-fold GroupKFold OOF explanations on the 914 training rows; "
            "no official test partition was loaded."
        ),
        "nearest_neighbors_shown": EXPLANATION_NEIGHBORS,
        "examples": examples,
    }
    (RESULTS_DIR / "section15_nearest_neighbors.json").write_text(
        json.dumps(explanation_payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    pd.DataFrame(_format_neighbor_rows(examples)).to_csv(
        RESULTS_DIR / "section15_nearest_neighbors.csv", index=False
    )

    section3_leakage_fields = {
        "Arousal",
        "Valence",
        "Quadrant",
        "Moods",
        "MoodsAll",
        "MoodsAllWeights",
    }
    leakage_fields_present = sorted(section3_leakage_fields.intersection(model_input_names))
    if leakage_fields_present:
        raise ValueError(
            "Section 3 leakage fields reached the final model inputs: "
            + ", ".join(leakage_fields_present)
        )
    leakage_audit = {
        "final_feature_set": [
            "Relevance",
            "Duration_Clean",
            "Duration_is_missing",
            "PANNs audio embedding",
            "MiniLM lyrics embedding",
        ],
        "section3_identified_fields": [
            "Arousal",
            "Valence",
            "Quadrant",
            "Moods",
            "MoodsAll",
            "MoodsAllWeights",
        ],
        "identified_leakage_fields_present": leakage_fields_present,
        "input_feature_count": len(model_input_names),
        "input_schema": [
            "Relevance",
            "Duration_Clean",
            "Duration_is_missing",
            "PANNs audio embedding",
            "MiniLM lyrics embedding",
        ],
        "conclusion": (
            "The model excludes all target axes and Section 3 mood-provenance "
            "fields; no identified leakage field is present in FS2."
        ),
    }
    (RESULTS_DIR / "section15_leakage_audit.json").write_text(
        json.dumps(leakage_audit, indent=2), encoding="utf-8"
    )
    _write_importance_figure(importance, directions)
    _write_latex_tables(importance, examples)
    print(
        "Section 15 completed from training-only OOF predictions. "
        "The official test partition was not accessed."
    )


def main():
    run_interpretation()


if __name__ == "__main__":
    main()
