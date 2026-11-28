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

kNN with k in {3, 5, 7, 15}. The best configuration of each feature set is
then fit on the whole training partition and scored once on the published
test partition (external check; the test tracks never enter any fit).

Join chain: the extractors key rows by media id (Audio_Song = "A001",
Lyric_Song = "L051"), which live in data/raw/merge_original/metadata.csv.
The cleaned ECAC subset (data/clean/clean_dataset.csv) carries the MT-format
"AllMusic Id", so the two meet through that column.

Outputs:
    results/experiment2_4_cv.csv      one row per (feature set, treatment, k)
    results/experiment2_4_test.csv    external test partition of every row
    results/experiment2_4_summary.json
"""

from pathlib import Path
import json
import time
import unicodedata
import re

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
RESULTS_DIR = ROOT / "results"
FEATURES_DIR = RESULTS_DIR / "features"

K_VALUES = [3, 5, 7, 15]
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
    """
    clean = pd.read_csv(CLEAN_DIR / "clean_dataset.csv")
    orig = pd.read_csv(ROOT / "data" / "raw" / "merge_original" / "metadata.csv")

    bridge = (orig[["Audio_Song", "Lyric_Song", "AllMusic Id"]]
              .dropna(subset=["AllMusic Id"])
              .drop_duplicates("AllMusic Id")
              .set_index("AllMusic Id"))
    clean["Audio_Song"] = clean["AllMusic Id"].map(bridge["Audio_Song"])
    clean["Lyric_Song"] = clean["AllMusic Id"].map(bridge["Lyric_Song"])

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


def fit_transform_treatment(X_train, y_train, X_val, treatment):
    """Fit the treatment inside the fold and transform train and validation.

    Returns ``(X_tr, X_va, base_desc, out_dim)``; ``out_dim`` is the number
    of output features and is fold-dependent for PCA, so the caller
    aggregates it across folds instead of reporting a single value.
    """
    imputer = SimpleImputer(strategy="median")
    X_tr = imputer.fit_transform(X_train)
    X_va = imputer.transform(X_val)

    if treatment == "raw":
        return X_tr, X_va, "raw (median-imputed)", X_tr.shape[1]

    scaler = StandardScaler().fit(X_tr)
    X_tr = scaler.transform(X_tr)
    X_va = scaler.transform(X_va)

    if treatment == "scaled":
        return X_tr, X_va, "imputed + StandardScaler", X_tr.shape[1]

    if treatment == "pca":
        pca = PCA(n_components=0.95, random_state=RANDOM_STATE).fit(X_tr)
        dim = pca.n_components_
        return pca.transform(X_tr), pca.transform(X_va), "PCA(95%)", dim

    if treatment == "lda":
        lda = LinearDiscriminantAnalysis().fit(X_tr, y_train)
        dim = lda.scalings_.shape[1]
        return lda.transform(X_tr), lda.transform(X_va), "LDA", dim

    raise ValueError(treatment)


def run_cv(X, y, groups, n_kept, fs_name, treatment):
    """5-fold GroupKFold (by normalized artist) with the kNN grid, where the
    treatment is re-fit inside each training fold (no information leaks).

    ``X``, ``y`` and ``groups`` are already aligned in the kept-row space
    (rows owning every requested block), so the fold indices address them
    directly; ``n_kept`` is just the count, reported per feature set.
    """
    y_arr = y.to_numpy()
    grp = groups.to_numpy()
    gkf = GroupKFold(n_splits=5)
    accs = {k: [] for k in K_VALUES}
    f1s = {k: [] for k in K_VALUES}
    dims = []
    for train_idx, val_idx in gkf.split(X, y_arr, grp):
        X_tr = X[train_idx]
        y_tr = y_arr[train_idx]
        X_va = X[val_idx]
        y_va = y_arr[val_idx]
        X_tr_t, X_va_t, base_desc, out_dim = fit_transform_treatment(X_tr, y_tr, X_va, treatment)
        dims.append(out_dim)
        for k in K_VALUES:
            clf = KNeighborsClassifier(n_neighbors=k, metric="euclidean",
                                       algorithm="brute", n_jobs=-1)
            clf.fit(X_tr_t, y_tr)
            pred = clf.predict(X_va_t)
            accs[k].append(accuracy_score(y_va, pred))
            f1s[k].append(f1_score(y_va, pred, average="macro", zero_division=0))
    dims_desc = f"{base_desc} -> {min(dims)}-{max(dims)} dims" if len(set(dims)) > 1 \
        else f"{base_desc} -> {dims[0]} dims"
    rows = []
    for k in K_VALUES:
        rows.append({
            "feature_set": fs_name,
            "treatment": treatment,
            "k": k,
            "dims_out": dims_desc,
            "n_tracks_used": int(n_kept),
            "macro_f1_mean": round(float(np.mean(f1s[k])), 4),
            "macro_f1_std": round(float(np.std(f1s[k])), 4),
            "accuracy_mean": round(float(np.mean(accs[k])), 4),
            "accuracy_std": round(float(np.std(accs[k])), 4),
        })
    return rows


def main():
    t0 = time.time()
    print("loading cleaned data and frozen representation blocks...")
    train_df, test_df, audio, lyrics, covers = load_blocks()
    print(f"  train rows: {len(train_df)}, test rows: {len(test_df)}")
    print(f"  extractor blocks: audio={len(audio)}, lyrics={len(lyrics)}, covers={len(covers)}")

    fs_names = {0: "FS0 metadata", 1: "FS1 +audio", 2: "FS2 +lyrics", 3: "FS3 +covers"}
    groups = train_df["Artist"].apply(normalize_text)

    cv_rows, test_rows = [], []
    for fs in (0, 1, 2, 3):
        X_tr, names, base_dim, keep = compose_features(train_df, audio, lyrics, covers, fs)
        cov = int(keep.sum())
        print(f"\n== {fs_names[fs]}: blocks={names}, raw dims={X_tr.shape[1]} "
              f"(metadata {base_dim}), tracks with full block={cov}/{len(train_df)}")

        for treatment in ("raw", "scaled", "pca", "lda"):
            rows = run_cv(X_tr, train_df.loc[keep, "Quadrant"], groups.loc[keep],
                          int(keep.sum()), fs_names[fs], treatment)
            cv_rows.extend(rows)
            row = max(rows, key=lambda r: r["macro_f1_mean"])
            print(f"  {treatment:8s} -> {row['dims_out']:20s} "
                  f"macro-F1={row['macro_f1_mean']:.4f} "
                  f"(best k={row['k']}, n={row['n_tracks_used']})")

        # external check: fit the whole training partition per treatment on the
        # 409-track published test partition (external to every fit above)
        X_te, _, _, keep_te = compose_features(test_df, audio, lyrics, covers, fs)
        y_te = test_df.loc[keep_te, "Quadrant"]
        X_tr_all = X_tr
        y_tr_all = train_df.loc[keep, "Quadrant"]
        for treatment in ("raw", "scaled", "pca", "lda"):
            Xt, Xte_t, base_desc, out_dim = fit_transform_treatment(
                X_tr_all, y_tr_all, X_te, treatment)
            for k in K_VALUES:
                clf = KNeighborsClassifier(n_neighbors=k, metric="euclidean",
                                           algorithm="brute", n_jobs=-1)
                clf.fit(Xt, y_tr_all)
                pred = clf.predict(Xte_t)
                test_rows.append({
                    "feature_set": fs_names[fs],
                    "treatment": treatment,
                    "k": k,
                    "dims_out": f"{base_desc} -> {out_dim} dims",
                    "n_test_used": int(keep_te.sum()),
                    "test_macro_f1": round(f1_score(y_te, pred, average="macro",
                                                    zero_division=0), 4),
                    "test_accuracy": round(accuracy_score(y_te, pred), 4),
                })

    cv_df = pd.DataFrame(cv_rows)
    test_df_out = pd.DataFrame(test_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cv_df.to_csv(RESULTS_DIR / "experiment2_4_cv.csv", index=False)
    test_df_out.to_csv(RESULTS_DIR / "experiment2_4_test.csv", index=False)

    # per-feature-set best configuration
    best_rows = (cv_df.sort_values(["feature_set", "macro_f1_mean"], ascending=[True, False])
                 .groupby("feature_set", as_index=False).first())
    summary = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "protocol": "5-fold GroupKFold by normalized artist on the training partition",
        "k_values": K_VALUES,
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
