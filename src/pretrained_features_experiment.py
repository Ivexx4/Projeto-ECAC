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

from pathlib import Path
import json
import time
import unicodedata
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
RESULTS_DIR = ROOT / "results"
FEATURES_DIR = RESULTS_DIR / "features"

RANDOM_STATE = 42


def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s_norm = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("utf-8")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s_norm)).strip().lower()


def load_blocks():
    """Load the cleaned data and the frozen representation blocks, joined.

    Returns dicts keyed by the media ids that index the extractor CSVs:
      train/test frames carry the original clean columns plus Audio_Song
      and Lyric_Song in media-id form (A.../L...), and the three
      representation blocks are indexed by those media ids.

    IMPORTANT: The clean dataset (data/clean/clean_dataset.csv) already contains
    the correct Audio_Song and Lyric_Song values (A-format for 87 tracks,
    MT-format for the rest). We must NOT overwrite them via the bridge table,
    because the bridge has duplicate 'not_found' AllMusic Id entries that would
    mis-map 3 tracks (A170->A109-138, A179->A109-138, A165->A109-138).
    """
    clean = pd.read_csv(CLEAN_DIR / "clean_dataset.csv")
    orig = pd.read_csv(ROOT / "data" / "raw" / "merge_original" / "metadata.csv")

    # The clean dataset already has correct Audio_Song/Lyric_Song.
    # We only need the bridge for the train/test split (MT_id column).
    # test_songs.csv mixes MT- and A-format media ids; the 16 A-format entries
    # resolve to MT through the raw-metadata bridge, so the split covers all 409
    # test tracks (before this, they silently leaked into the training side).
    a_to_mt = (orig[["Audio_Song", "AllMusic Id"]]
               .dropna(subset=["AllMusic Id"])
               .drop_duplicates("Audio_Song")
               .set_index("Audio_Song")["AllMusic Id"])
    raw_test = pd.read_csv(
        ROOT / "data" / "raw" / "merge_ecac" / "test_songs.csv")["Audio_Song"]
    test_ids = {str(v) for v in raw_test.map(
        lambda v: v if str(v).startswith("MT") else a_to_mt.get(v, v))}
    unresolved = [v for v in test_ids if str(v).startswith("A")]
    if unresolved:
        print(f"WARNING: {len(unresolved)} test ids unresolved to MT: {unresolved}")
    clean["MT_id"] = clean["AllMusic Id"]
    train = clean[~clean["MT_id"].isin(test_ids)].copy()
    test = clean[clean["MT_id"].isin(test_ids)].copy()

    audio = pd.read_csv(FEATURES_DIR / "audio_panns.csv").set_index("Audio_Song")
    lyrics = pd.read_csv(FEATURES_DIR / "lyrics_sbert.csv").set_index("Lyric_Song")
    covers = pd.read_csv(FEATURES_DIR / "covers_resnet50.csv").set_index("Audio_Song")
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
    groups = train_df["Artist"].apply(normalize_text).to_numpy()
    y = train_df["Quadrant"].to_numpy()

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
            pipe_factory = lambda: build_treatment_pipeline(treatment, random_state=RANDOM_STATE)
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