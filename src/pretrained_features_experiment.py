#!/usr/bin/env python3
"""
Experiments 2-4 — Pre-trained Feature Representations (Section 10 of the Report)
===============================================================================

Joins the frozen deep representations of Section 10.2 (PANNs CNN14 audio,
all-MiniLM-L6-v2 lyrics, ResNet-50 covers) with the cleaned metadata, and
evaluates four feature compositions under four dimensional treatments,
strictly inside the 5-fold GroupKFold (by normalized artist) protocol of
Section 8:

    FS0  metadata baseline            (Relevance, Duration_Clean, missing flag)
    FS1  FS0 + audio                 (PANNs CNN14, 2048 dims)
    FS2  FS1 + lyrics                (all-MiniLM-L6-v2, 384 dims)
    FS3  FS2 + covers                (ResNet-50, 2048 dims)

Treatments (all fitted inside the training fold only):
    T0  raw     - median imputation, no scaling
    T1  scaled  - median imputation + StandardScaler
    T2  pca     - T1 + PCA keeping 95% of the variance
    T3  lda     - T1 + LDA (4 classes -> 3 components)

Hyperparameter search (nested CV inside each outer fold):
    k in {1, 3, 5, ..., 31} (odd)
    metric in {euclidean, manhattan}
    weights in {uniform, distance}

Join chain: the extractors key rows by media id (Audio_Song = "A001",
Lyric_Song = "L051"), which live in data/raw/merge_original/metadata.csv.
The cleaned ECAC subset (data/clean/clean_dataset.csv) carries the MT-format
"AllMusic Id", so the two meet through that column.

Outputs:
    results/experiment2_4_cv.csv      one row per (feature set, treatment)
    results/experiment2_4_summary.json
"""

import os
# Set BLAS thread environment variables to prevent contention on Windows
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

# Import centralized config and utilities
from config import (
    ROOT, CLEAN_DIR, RESULTS_DIR, FEATURES_DIR,
    CLEAN_DATASET_CSV, ORIGINAL_METADATA_CSV, TEST_SONGS_CSV,
    AUDIO_FEATURES_CSV, LYRICS_FEATURES_CSV, COVERS_FEATURES_CSV,
    RANDOM_STATE, TARGET_COL, ARTIST_COL, ALLMUSIC_ID_COL,
    EXPECTED_TRAIN_SIZE, EXPECTED_TEST_SIZE,
)
from utils import normalize_artist


def load_blocks():
    """Load the cleaned data and the frozen representation blocks, joined.

    Returns:
        train_df: 914 training tracks with modeling features
        test_df: 409 test tracks (frozen until Section 14)
        audio: DataFrame indexed by Audio_Song with PANNs features
        lyrics: DataFrame indexed by Lyric_Song with MiniLM features
        covers: DataFrame indexed by Audio_Song with ResNet features

    The train/test split uses test_songs.csv (official 409 held-out tracks).
    """
    clean = pd.read_csv(CLEAN_DATASET_CSV)
    orig = pd.read_csv(ORIGINAL_METADATA_CSV)

    # Build A-format -> MT mapping from original metadata (bridge table)
    a_to_mt = (orig[["Audio_Song", ALLMUSIC_ID_COL]]
               .dropna(subset=[ALLMUSIC_ID_COL])
               .drop_duplicates("Audio_Song")
               .set_index("Audio_Song")[ALLMUSIC_ID_COL])

    # Load official test set (mixes A-format and MT-format IDs)
    raw_test = pd.read_csv(TEST_SONGS_CSV)["Audio_Song"]
    test_ids = {str(v) for v in raw_test.map(
        lambda v: v if str(v).startswith("MT") else a_to_mt.get(v, v))}
    unresolved = [v for v in test_ids if str(v).startswith("A")]
    if unresolved:
        print(f"WARNING: {len(unresolved)} test ids unresolved to MT: {unresolved}")

    # Split using MT_id (AllMusic Id from cleaned data)
    clean["MT_id"] = clean[ALLMUSIC_ID_COL]
    train = clean[~clean["MT_id"].isin(test_ids)].copy()
    test = clean[clean["MT_id"].isin(test_ids)].copy()

    # Verify train/test split
    assert len(train) == EXPECTED_TRAIN_SIZE, \
        f"Expected {EXPECTED_TRAIN_SIZE} train tracks, got {len(train)}"
    assert len(test) == EXPECTED_TEST_SIZE, \
        f"Expected {EXPECTED_TEST_SIZE} test tracks, got {len(test)}"
    # Verify no overlap
    train_ids = set(train["MT_id"])
    test_ids_set = set(test["MT_id"])
    intersection = train_ids & test_ids_set
    assert len(intersection) == 0, f"Train/test overlap: {intersection}"

    audio = pd.read_csv(AUDIO_FEATURES_CSV).set_index("Audio_Song")
    lyrics = pd.read_csv(LYRICS_FEATURES_CSV).set_index("Lyric_Song")
    covers = pd.read_csv(COVERS_FEATURES_CSV).set_index("Audio_Song")
    return train, test, audio, lyrics, covers


def compose_features(df, audio, lyrics, covers, feature_set):
    """Concatenate the metadata baseline with the requested deep blocks.

    Rows lacking any requested block are dropped so every column of the
    composed matrix is present; the dropped rows differ per feature set,
    which is why coverage is reported per feature set.
    """
    base = df[["Relevance", "Duration_Clean"]].to_numpy(dtype=np.float64)
    dur_missing = df["Duration_Clean"].isna().to_numpy(dtype=np.float64).reshape(-1, 1)
    base = np.hstack([base, dur_missing])
    keep = pd.Series(True, index=df.index)
    blocks = [base]
    names = ["metadata"]

    if feature_set >= 1:
        a = audio.reindex(df["Audio_Song"]).to_numpy(dtype=np.float64)
        keep &= df["Audio_Song"].isin(audio.index)
        blocks.append(a)
        names.append("audio")
    if feature_set >= 2:
        l = lyrics.reindex(df["Lyric_Song"]).to_numpy(dtype=np.float64)
        keep &= df["Lyric_Song"].isin(lyrics.index)
        blocks.append(l)
        names.append("lyrics")
    if feature_set >= 3:
        c = covers.reindex(df["Audio_Song"]).to_numpy(dtype=np.float64)
        keep &= df["Audio_Song"].isin(covers.index)
        blocks.append(c)
        names.append("covers")

    X = np.concatenate(blocks, axis=1)[keep.to_numpy()]
    n_base = base.shape[1]
    return X, names, n_base, keep


def main():
    t0 = time.time()
    print("loading cleaned data and frozen representation blocks...")
    train_df, test_df, audio, lyrics, covers = load_blocks()
    print(f"  train rows: {len(train_df)}, test rows: {len(test_df)}")
    print(f"  extractor blocks: audio={len(audio)}, lyrics={len(lyrics)}, covers={len(covers)}")

    fs_names = {0: "FS0 metadata", 1: "FS1 +audio", 2: "FS2 +lyrics", 3: "FS3 +covers"}
    groups = train_df["Artist"].apply(normalize_artist).to_numpy()
    # Centralized target encoding
    y_raw = train_df["Quadrant"].to_numpy()
    quadrant_map = {'Q1': 0, 'Q2': 1, 'Q3': 2, 'Q4': 3}
    y = np.array([quadrant_map.get(q, -1) for q in y_raw])

    # Ensure all labels were mapped
    if np.any(y == -1):
        raise ValueError(f"Found unmapped labels in Quadrant: {np.unique(y_raw)}")

    # Import evaluation module
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from evaluation import build_treatment_pipeline, nested_cv_evaluation

    cv_rows = []
    for fs in (0, 1, 2, 3):
        X_tr, names, base_dim, keep = compose_features(train_df, audio, lyrics, covers, fs)
        cov = int(keep.sum())
        print(f"\n== {fs_names[fs]}: blocks={names}, raw dims={X_tr.shape[1]} "
              f"(metadata {base_dim}), tracks with full block={cov}/{len(train_df)}")

        y_tr = y[keep.to_numpy()]
        groups_tr = groups[keep.to_numpy()]

        for treatment in ("raw", "scaled", "pca", "lda"):
            # Pass n_samples so LDA can auto-add PCA pre-reduction for high-dim cases
            # Use with_mean=False for FS1/FS2/FS3 (pre-trained embeddings already L2-normalized)
            high_dim = fs >= 1  # FS0=metadata only, FS1+=pre-trained embeddings
            pipe_factory = lambda: build_treatment_pipeline(
                treatment, random_state=RANDOM_STATE, n_samples=len(y_tr), high_dim_pretrained=high_dim
            )
            results = nested_cv_evaluation(pipe_factory, X_tr, y_tr, groups_tr)

            macro_f1_mean, macro_f1_std = results["macro_f1"]
            acc_mean, acc_std = results["accuracy"]
            recall_mean, recall_std = results["recall_per_class"]
            best_params_df = results["best_params_per_fold"]

            # Get best params from first fold as representative (or majority vote)
            best_k = best_params_df["knn__n_neighbors"].mode()[0]
            best_metric = best_params_df["knn__metric"].mode()[0]
            best_weights = best_params_df["knn__weights"].mode()[0]

            cv_rows.append({
                "feature_set": fs_names[fs],
                "treatment": treatment,
                "best_k": int(best_k),
                "best_metric": best_metric,
                "best_weights": best_weights,
                "macro_f1_mean": round(float(macro_f1_mean), 4),
                "macro_f1_std": round(float(macro_f1_std), 4),
                "accuracy_mean": round(float(acc_mean), 4),
                "accuracy_std": round(float(acc_std), 4),
                "recall_Q1": round(float(recall_mean[0]), 4),
                "recall_Q2": round(float(recall_mean[1]), 4),
                "recall_Q3": round(float(recall_mean[2]), 4),
                "recall_Q4": round(float(recall_mean[3]), 4),
                "n_tracks_used": int(len(y_tr)),
            })
            print(f"  {treatment:8s} -> macro-F1={macro_f1_mean:.4f}±{macro_f1_std:.4f} "
                  f"(best k={best_k}, metric={best_metric}, weights={best_weights}, n={len(y_tr)})")

    cv_df = pd.DataFrame(cv_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cv_df.to_csv(RESULTS_DIR / "experiment2_4_cv.csv", index=False)

    # Per-feature-set best configuration
    best_rows = (cv_df.sort_values(["feature_set", "macro_f1_mean"], ascending=[True, False])
                 .groupby("feature_set", as_index=False).first())
    summary = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "protocol": "5-fold GroupKFold by normalized artist on the training partition; "
                    "nested CV for hyperparameter selection (k, metric, weights)",
        "k_grid": list(range(1, 32, 2)),
        "metric_grid": ["euclidean", "manhattan"],
        "weight_grid": ["uniform", "distance"],
        "best_per_feature_set": best_rows.to_dict(orient="records"),
        "n_blocks": {"audio": int(len(audio)), "lyrics": int(len(lyrics)),
                     "covers": int(len(covers))},
        "train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
    }
    (RESULTS_DIR / "experiment2_4_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\n== best configuration per feature set (CV macro-F1)==")
    print(best_rows.to_string(index=False))
    print(f"\ndone in {time.time() - t0:.0f} s; results in {RESULTS_DIR}")


if __name__ == "__main__":
    main()