#!/usr/bin/env python3
"""Verify the frozen model's inference contract in the Section 16 app."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
APP_DIR = SRC_DIR / "base_app"
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(SRC_DIR))

from common import (
    AUDIO_FEATURES_CSV,
    LYRICS_FEATURES_CSV,
    REPORT_DIR,
    RESULTS_DIR,
    TEST_CLEANED_PARQUET,
    TEST_SONGS_CSV,
    METADATA_CSV,
)
from section_14 import LABELS, MODEL_PATH, build_final_matrix
import contract
import student_pipeline

SAMPLE_SIZE = 10
FEATURE_TOLERANCE = 2e-6
AUDIO_ID = "Audio_Song"
LYRIC_ID = "Lyric_Song"
AUDIO_FEATURE_COLUMNS = list(student_pipeline.AUDIO_COLUMNS)
LYRICS_FEATURE_COLUMNS = list(student_pipeline.LYRICS_COLUMNS)
METADATA_COLUMNS = [
    AUDIO_ID,
    LYRIC_ID,
    "Artist",
    "Title",
    "Relevance",
    "Duration",
    "Year",
]
REFERENCE_COLUMNS = [AUDIO_ID, LYRIC_ID, "Relevance", "Duration_Clean"]


def _media_index(folder: Path, extensions: set[str]) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Media directory not found: {folder}")
    found = {}
    for path in folder.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        if path.stem in found:
            raise ValueError(f"Multiple media files have the same ID: {path.stem}")
        found[path.stem] = path
    return found


def _read_feature_subset(
    path: Path, id_column: str, feature_columns: list[str], ids: list[str]
) -> pd.DataFrame:
    remaining = set(ids)
    selected = []
    for chunk in pd.read_csv(
        path,
        usecols=[id_column, *feature_columns],
        chunksize=128,
    ):
        matched = chunk.loc[chunk[id_column].isin(remaining)]
        if not matched.empty:
            selected.append(matched)
            remaining.difference_update(matched[id_column].astype(str))
        if not remaining:
            break
    if remaining:
        raise ValueError(
            f"{path.name} is missing {len(remaining)} selected feature rows"
        )
    frame = pd.concat(selected, ignore_index=True).set_index(id_column)
    if frame.index.has_duplicates:
        raise ValueError(f"{path.name} contains duplicate feature IDs")
    return frame.loc[ids, feature_columns]


def _latex_escape(value) -> str:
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


def _write_outputs(rows: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.joinpath("tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        RESULTS_DIR / "section16_test_agreement.csv", index=False
    )
    (RESULTS_DIR / "section16_test_agreement.json").write_text(
        json.dumps(
            {
                "sample_size": len(rows),
                "selection": (
                    "First ten test IDs, sorted by ID, with audio and lyrics files. "
                    "No quadrant labels were loaded."
                ),
                "test_labels_read": False,
                "test_metrics_computed": False,
                "all_predictions_match": all(row["match"] for row in rows),
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    table = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Direct frozen-model and application predictions for ten held-out songs; no test labels or metrics were used.}",
        r"\label{tab:section16_test_agreement}",
        r"\begin{tabular}{rllcc}",
        r"\toprule",
        r"Case & Song ID & Song & Frozen model & App \\",
        r"\midrule",
    ]
    for index, row in enumerate(rows, start=1):
        song = f"{_latex_escape(row['title'])} ({_latex_escape(row['artist'])})"
        table.append(
            f"{index} & {_latex_escape(row['song_id'])} & {song} & "
            f"{row['frozen_prediction']} & {row['application_prediction']} \\\\"
        )
    table.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (REPORT_DIR / "tables" / "tab_section16_test_agreement.tex").write_text(
        "\n".join(table), encoding="utf-8"
    )


def run_deployment_check() -> list[dict]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Frozen Section 14 model not found: {MODEL_PATH}")
    if not student_pipeline.MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Application model not found: {student_pipeline.MODEL_PATH}"
        )

    test_ids = set(
        pd.read_csv(TEST_SONGS_CSV, usecols=[AUDIO_ID], dtype=str)[AUDIO_ID]
    )
    metadata = pd.read_csv(
        METADATA_CSV,
        usecols=METADATA_COLUMNS,
        dtype=str,
        keep_default_na=False,
    ).drop_duplicates([AUDIO_ID, LYRIC_ID])
    cleaned = pd.read_parquet(TEST_CLEANED_PARQUET, columns=REFERENCE_COLUMNS)
    cleaned = cleaned.loc[cleaned[AUDIO_ID].isin(test_ids)].drop_duplicates(AUDIO_ID)
    metadata = metadata.set_index([AUDIO_ID, LYRIC_ID])

    audio_files = _media_index(student_pipeline.AUDIO_DIR, {".mp3"})
    lyrics_files = _media_index(student_pipeline.LYRICS_DIR, {".txt"})
    cover_files = _media_index(student_pipeline.COVERS_DIR, {".jpg", ".jpeg", ".png"})
    candidates = []
    for row in cleaned.sort_values(AUDIO_ID).to_dict(orient="records"):
        song_id = str(row[AUDIO_ID])
        lyric_id = str(row[LYRIC_ID])
        if song_id not in audio_files or lyric_id not in lyrics_files:
            continue
        if (song_id, lyric_id) not in metadata.index:
            raise ValueError(f"Raw metadata row missing for {song_id} / {lyric_id}")
        candidates.append(row)
        if len(candidates) == SAMPLE_SIZE:
            break
    if len(candidates) != SAMPLE_SIZE:
        raise ValueError(
            f"Only {len(candidates)} held-out songs have audio and lyrics; "
            f"{SAMPLE_SIZE} are required"
        )

    ordered_ids = [str(row[AUDIO_ID]) for row in candidates]
    audio_features = _read_feature_subset(
        AUDIO_FEATURES_CSV, AUDIO_ID, AUDIO_FEATURE_COLUMNS, ordered_ids
    )
    lyric_ids = [str(row[LYRIC_ID]) for row in candidates]
    lyrics_features = _read_feature_subset(
        LYRICS_FEATURES_CSV, LYRIC_ID, LYRICS_FEATURE_COLUMNS, lyric_ids
    )
    reference_frame = pd.DataFrame(candidates, columns=REFERENCE_COLUMNS)
    X_reference = build_final_matrix(reference_frame, audio_features, lyrics_features)
    frozen_model = joblib.load(MODEL_PATH)
    frozen_predictions = frozen_model.predict(X_reference)

    rows = []
    for index, (candidate, frozen_prediction) in enumerate(
        zip(candidates, frozen_predictions)
    ):
        song_id = str(candidate[AUDIO_ID])
        lyric_id = str(candidate[LYRIC_ID])
        raw_metadata = metadata.loc[(song_id, lyric_id)].to_dict()
        audio_path = audio_files[song_id]
        lyrics_path = lyrics_files[lyric_id]
        cover_path = cover_files.get(song_id)

        application_result = contract.predict(
            raw_metadata,
            audio_path=audio_path,
            lyrics_path=lyrics_path,
            cover_path=cover_path,
        )
        app_features = student_pipeline.feature_row(
            raw_metadata,
            audio_path=audio_path,
            lyrics_path=lyrics_path,
            cover_path=cover_path,
        )
        X_application = np.asarray(
            [[app_features[column] for column in student_pipeline.MODEL_COLUMNS]],
            dtype=np.float64,
        )
        reference = X_reference[index : index + 1]
        finite = np.isfinite(reference) & np.isfinite(X_application)
        differences = np.where(
            finite, np.abs(reference - X_application), -np.inf
        )
        max_position = np.unravel_index(np.argmax(differences), differences.shape)
        max_abs_diff = (
            float(differences[max_position]) if finite.any() else 0.0
        )
        if not np.allclose(
            X_application,
            reference,
            rtol=0,
            atol=FEATURE_TOLERANCE,
            equal_nan=True,
        ):
            raise AssertionError(
                f"Application features differ from the frozen notebook input for {song_id}: "
                f"{student_pipeline.MODEL_COLUMNS[max_position[1]]} differs by "
                f"{max_abs_diff} (app={X_application[max_position]}, "
                f"frozen={reference[max_position]})"
            )

        frozen_label = LABELS[int(frozen_prediction)]
        application_label = application_result["quadrant"]
        row = {
            "song_id": song_id,
            "artist": str(raw_metadata.get("Artist", "")),
            "title": str(raw_metadata.get("Title", "")),
            "frozen_prediction": frozen_label,
            "application_prediction": application_label,
            "match": frozen_label == application_label,
            "confidence": float(application_result["confidence"]),
            "feature_max_abs_diff": max_abs_diff,
        }
        if not row["match"]:
            raise AssertionError(
                f"Frozen model predicted {frozen_label}, application predicted "
                f"{application_label} for {song_id}"
            )
        rows.append(row)

    _write_outputs(rows)
    print(
        f"Section 16 deployment check passed: {len(rows)}/{len(rows)} "
        "application predictions matched frozen-model inference. "
        "No test labels or metrics were read."
    )
    return rows


if __name__ == "__main__":
    run_deployment_check()
