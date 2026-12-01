#!/usr/bin/env python3
"""
Experiment 5 -- Feature Selection and Transformation (Section 11 of the Report)
=============================================================================

Part A (11.1--11.3): feature *selection* on the 31 engineered features
(``data/processed/engineered_features.csv``), four methods, each fitted
strictly inside the training side of every fold of the 5-fold GroupKFold
(by normalized artist) protocol of Section 8:

    all       all 31 features (median-imputed + StandardScaler, in-fold);
    mi        mutual information with the quadrant target
              (``mutual_info_classif``, n_neighbors=3 -- the same estimator
              as the Section 3 ranking), top 10 kept;
    rfe       recursive feature elimination around a 200-tree random forest
              (its feature importances are the wrapper score), step 5, down
              to 10 features; the 10 that survive.
    l1        L1-regularised logistic regression (multinomial, OVR),
              the 10 largest |coefficients| kept.

Every kept set is scored with the kNN grid k in {1, 3, 5, ..., 31} (odd)
of the inviolable protocol, metric in {euclidean, manhattan}, weights in
{uniform, distance}. The per-fold kept sets are aggregated into an
overlap table (11.1); the wall clocks and the number of estimator fits of
the three selections are recorded (11.3, wrapper cost).

Part B (11.4--11.6): feature *transformation* of every Section 10
representation (engineered, PANNs audio, MiniLM lyrics, ResNet covers, and
the joined "both" set) at the target-dimension grid 5 / 10 / 50 / 100 via
PCA, plus the LDA discriminant space (4 classes -> 3 components), always
fitted inside the fold and scored with the same kNN grid. Explained-
variance curves and 2-D PCA/LDA class-coloured projections are written to
``report/figures/`` (fitted on the whole training partition -- never on
the test one).

The train/test partition and the A->MT id normalisation are imported from
``pretrained_features_experiment.load_blocks`` so the 914/409 split is
identical to Section 10. No line of this script reads the 409-track test
partition: per the brief, the test partition stays frozen until Section 14.

Outputs:
    results/experiment5_selection_cv.csv         per (selection method, k)
    results/experiment5_selection_overlap.csv    per feature: kept in how many folds
    results/experiment5_transform_cv.csv         per (representation, treatment, k)
    results/experiment5_transform_summary.csv     best-k row per (rep, treatment)
    results/experiment5_summary.json              best configs, costs, protocol
    report/figures/ev_curves.png                  explained variance, 5 reps
    report/figures/selection_overlap_bar.png      kept-fold counts per feature
    report/figures/proj_2d_{engineered,audio,lyrics,covers,both}.png
"""

from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Import centralized config and utilities
from config import (
    ROOT,
    RESULTS_DIR,
    REPORT_DIR,
    REPORT_TABLES_DIR,
    REPORT_SECTIONS_DIR,
    ENGINEERED_FEATURES_CSV,
    RANDOM_STATE,
    TARGET_COL,
    ARTIST_COL,
    K_GRID,
    METRIC_GRID,
    WEIGHT_GRID,
    PARAM_GRID,
)
from utils import normalize_artist
from evaluation import build_treatment_pipeline, nested_cv_evaluation
from pretrained_features_experiment import load_blocks

FIG_DIR = REPORT_DIR / "figures"

TOP_N = 10  # kept-set size of every selection method
PCA_DIMS = [5, 10, 50, 100]
QUADRANT_COLORS = {"Q1": "#1f77b4", "Q2": "#ff7f0e", "Q3": "#2ca02c", "Q4": "#d62728"}
METHOD_LABELS = {
    "all": "all features (31)",
    "mi": "MI filter, top 10",
    "rfe": "RFE(RandomForest), top 10",
    "l1": "L1-LogReg, top 10",
}


def sanitize(X: np.ndarray) -> np.ndarray:
    """Float matrix with +-inf folded into NaN (the engineered
    audio_spectral_contrast carries -inf entries, which would poison the
    StandardScaler; the in-fold imputer then fills them)."""
    X = np.asarray(X, dtype=np.float64)
    return np.where(np.isfinite(X), X, np.nan)


def preprocess_pipe(high_dim_pretrained=False) -> Pipeline:
    """Preprocessing pipeline for visualization (full training partition).

    For pre-trained embeddings, use with_mean=False since they are already
    L2-normalized and centering is expensive/unnecessary.
    """
    scaler_kwargs = {"with_mean": False} if high_dim_pretrained else {}
    return Pipeline(
        [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler(**scaler_kwargs))]
    )


def build_engineered_matrix(train_df):
    """Engineered feature matrix for the train frame, one row per train
    track, in the train frame's row order.

    ``engineered_features.csv`` is keyed by Audio_Song (A-format for 87 tracks,
    MT-format for the rest). The train_df from load_blocks() has the correct
    Audio_Song values already. We join on Audio_Song directly (not via MT_id)
    to preserve the 87 A-format tracks that the bridge would mis-map due to
    duplicate 'not_found' AllMusic Id entries.
    """
    eng = pd.read_csv(ROOT / "data" / "processed" / "engineered_features.csv")
    feat_cols = [
        c for c in eng.columns if c not in ("Audio_Song", "Lyric_Song", "Quadrant")
    ]
    eng_idx = eng.set_index("Audio_Song")[feat_cols]
    raw = eng_idx.reindex(train_df["Audio_Song"]).to_numpy()
    # rows with no engineered values at all (the ~87 ids the bridge does
    # not cover); the in-fold median imputer fills their columns
    missing = int(np.isnan(raw).any(axis=1).sum())
    X_tr = sanitize(raw)
    return X_tr, raw, feat_cols, missing


def build_representations(train_df, audio, lyrics, covers):
    """The five Part-B matrices in the train frame's row order (914 rows).

    engineered / audio / lyrics keep every row (missing values stay NaN:
    the in-fold imputer fills them); covers and the joined "both" set
    drop the rows without a cover, exactly as Section 10 reported
    (823 of 914).
    """
    X_eng, raw_eng, feat_cols, n_missing = build_engineered_matrix(train_df)
    # keep rows where Audio_Song was found in engineered_features.csv
    eng_keep = ~np.isnan(raw_eng).any(axis=1)

    X_audio = sanitize(audio.reindex(train_df["Audio_Song"]).to_numpy())
    audio_keep = train_df["Audio_Song"].isin(audio.index).to_numpy()
    X_lyrics = sanitize(lyrics.reindex(train_df["Lyric_Song"]).to_numpy())
    lyrics_keep = train_df["Lyric_Song"].isin(lyrics.index).to_numpy()

    cover_mask = train_df["Audio_Song"].isin(covers.index).to_numpy()
    X_covers_full = np.full((len(train_df), covers.shape[1]), np.nan)
    X_covers_full[cover_mask] = sanitize(
        covers.reindex(train_df.loc[cover_mask, "Audio_Song"]).to_numpy()
    )

    mats = {
        "engineered": X_eng,
        "audio": X_audio,
        "lyrics": X_lyrics,
        "covers": X_covers_full,
        "both": np.hstack([X_eng, X_audio, X_lyrics, X_covers_full]),
    }
    keepers = {
        "engineered": eng_keep,
        "audio": audio_keep,
        "lyrics": lyrics_keep,
        "covers": cover_mask,
        "both": eng_keep & cover_mask,
    }
    return mats, keepers, feat_cols, n_missing


# ---------------------------------------------------------------------------
# Part A -- selection (refactored to use nested_cv_evaluation)
# ---------------------------------------------------------------------------
def selection_round(X_tr, y_tr):
    """One fold's selections. Returns kept index arrays per method, plus
    per-method wall clocks and RFE's internal fit count (for 11.3)."""
    Xs = preprocess_pipe().fit(X_tr).transform(X_tr)

    t0 = time.perf_counter()
    mi = mutual_info_classif(Xs, y_tr, n_neighbors=3, random_state=RANDOM_STATE)
    mi_kept = np.argsort(mi)[::-1][:TOP_N]
    t_mi = time.perf_counter() - t0

    t0 = time.perf_counter()
    rfe = RFE(
        estimator=RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=1
        ),
        n_features_to_select=TOP_N,
        step=5,
    )
    rfe.fit(Xs, y_tr)
    rfe_kept = np.argsort(rfe.ranking_)[:TOP_N]
    t_rfe = time.perf_counter() - t0
    rfe_fits = int(len(np.unique(rfe.ranking_)))  # internal estimator fits

    t0 = time.perf_counter()
    lr = OneVsRestClassifier(
        LogisticRegression(
            penalty="l1",
            C=0.5,
            solver="liblinear",
            random_state=RANDOM_STATE,
            max_iter=5000,
        )
    ).fit(Xs, y_tr)
    l1_kept = np.argsort(
        -np.abs(np.stack([est.coef_ for est in lr.estimators_])).max(axis=(0, 1))
    )[:TOP_N]
    t_l1 = time.perf_counter() - t0

    kept = {
        "all": np.arange(X_tr.shape[1]),
        "mi": np.sort(mi_kept),
        "rfe": np.sort(rfe_kept),
        "l1": np.sort(l1_kept),
    }
    return kept, {"mi": t_mi, "rfe": t_rfe, "l1": t_l1}, rfe_fits


def build_selection_pipeline_factory(selected_indices):
    """Return a pipeline factory for the given selected feature indices."""

    def factory():
        pipe = Pipeline(
            [
                ("selector", _ColumnSelector(selected_indices)),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier()),
            ]
        )
        return pipe

    return factory


class _ColumnSelector:
    """Simple transformer to select specific columns."""

    def __init__(self, indices):
        self.indices = np.asarray(indices)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[:, self.indices]

    def fit_transform(self, X, y=None):
        return X[:, self.indices]


def run_selection_cv(X_all, y, groups, feature_names):
    gkf = GroupKFold(n_splits=5)
    fold_kept = {m: [] for m in ("mi", "rfe", "l1")}
    clocks = {"mi": 0.0, "rfe": 0.0, "l1": 0.0}
    rfe_fits_total = 0

    # Store per-fold best params for later nested CV evaluation
    fold_selection_results = {m: [] for m in METHOD_LABELS}

    for tr_idx, va_idx in gkf.split(X_all, y, groups):
        X_tr, X_va = X_all[tr_idx], X_all[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        groups_tr = groups[tr_idx]
        kept, t, rfe_fits = selection_round(X_tr, y_tr)
        for m in ("mi", "rfe", "l1"):
            fold_kept[m].append(kept[m])
            clocks[m] += t[m]
        rfe_fits_total += rfe_fits

        # For each method, run nested CV on the validation fold to get best params
        # (this is just for recording; the real nested CV is below)
        for m in METHOD_LABELS:
            sel = kept[m]
            pipe_factory = build_selection_pipeline_factory(sel)
            results = nested_cv_evaluation(pipe_factory, X_tr, y_tr, groups_tr)
            fold_selection_results[m].append(
                {
                    "fold": len(fold_selection_results[m]),
                    "kept_indices": sel.tolist(),
                    "best_k": results["best_params_per_fold"][
                        "knn__n_neighbors"
                    ].mode()[0],
                    "best_metric": results["best_params_per_fold"][
                        "knn__metric"
                    ].mode()[0],
                    "best_weights": results["best_params_per_fold"][
                        "knn__weights"
                    ].mode()[0],
                    "macro_f1": results["macro_f1"][0],
                }
            )

    # Now run full nested CV for each method using the per-fold selections
    # For the final CV scores, we need to re-run with the per-fold selections
    # But the protocol says: "the per-fold kept sets are aggregated into an overlap table"
    # and "every kept set is scored with the kNN grid"
    # This means: for each fold, the features selected on the training part of that fold
    # are used to train and validate on that fold's validation part.
    # This is exactly what nested_cv_evaluation does when given a pipeline that includes
    # the column selection step.

    # Run final evaluation for each method with proper nested CV
    rows = []
    for m in METHOD_LABELS:
        n_feat = TOP_N if m != "all" else X_all.shape[1]
        # We need to run CV where feature selection happens inside each outer fold
        # This requires a custom approach since the selection depends on the fold

        # For "all", it's straightforward - just run nested CV with all features
        if m == "all":
            pipe_factory = lambda: build_treatment_pipeline(
                "scaled", random_state=RANDOM_STATE
            )
            results = nested_cv_evaluation(pipe_factory, X_all, y, groups)
            best_params = results["best_params_per_fold"]
            best_k = int(best_params["knn__n_neighbors"].mode()[0])
            best_metric = best_params["knn__metric"].mode()[0]
            best_weights = best_params["knn__weights"].mode()[0]
            rows.append(
                {
                    "method": METHOD_LABELS[m],
                    "k": best_k,
                    "best_metric": best_metric,
                    "best_weights": best_weights,
                    "n_features_kept": int(n_feat),
                    "macro_f1_mean": round(float(results["macro_f1"][0]), 4),
                    "macro_f1_std": round(float(results["macro_f1"][1]), 4),
                    "accuracy_mean": round(float(results["accuracy"][0]), 4),
                    "accuracy_std": round(float(results["accuracy"][1]), 4),
                    "recall_Q1": round(float(results["recall_per_class"][0][0]), 4),
                    "recall_Q2": round(float(results["recall_per_class"][0][1]), 4),
                    "recall_Q3": round(float(results["recall_per_class"][0][2]), 4),
                    "recall_Q4": round(float(results["recall_per_class"][0][3]), 4),
                }
            )
        else:
            # For selection methods, we run a custom nested CV where selection
            # is done inside each outer fold, then kNN is tuned inside the inner fold
            # This mirrors the original run_selection_cv logic but using our evaluation framework

            # We'll do a manual nested CV that mimics the original but properly
            outer_cv = GroupKFold(n_splits=5)
            inner_cv = GroupKFold(n_splits=5)

            fold_f1 = []
            fold_acc = []
            fold_recall = []
            fold_best_k = []
            fold_best_metric = []
            fold_best_weights = []

            for train_idx, val_idx in outer_cv.split(X_all, y, groups):
                X_tr_outer, X_va_outer = X_all[train_idx], X_all[val_idx]
                y_tr_outer, y_va_outer = y[train_idx], y[val_idx]
                groups_tr_outer = groups[train_idx]

                # Selection happens on the outer training data
                kept, _, _ = selection_round(X_tr_outer, y_tr_outer)
                sel = kept[m]

                # Now do inner CV to tune kNN hyperparams on the selected features
                pipe_factory = build_selection_pipeline_factory(sel)
                # We need to manually do inner CV here since selection is already done
                # But we can reuse nested_cv_evaluation by creating a pipeline that
                # first selects, then does imputer/scaler/knn

                # Temporarily restrict to outer training data
                inner_results = nested_cv_evaluation(
                    pipe_factory, X_tr_outer, y_tr_outer, groups_tr_outer
                )

                # Get best params from inner CV
                best_params = inner_results["best_params_per_fold"]
                best_k = int(best_params["knn__n_neighbors"].mode()[0])
                best_metric = best_params["knn__metric"].mode()[0]
                best_weights = best_params["knn__weights"].mode()[0]

                # Train final model on full outer training data with best params
                # and evaluate on outer validation
                from sklearn.base import clone

                final_pipe = clone(pipe_factory())
                final_pipe.set_params(
                    knn__n_neighbors=best_k,
                    knn__metric=best_metric,
                    knn__weights=best_weights,
                )
                final_pipe.fit(X_tr_outer, y_tr_outer)
                pred = final_pipe.predict(X_va_outer)

                fold_f1.append(
                    f1_score(y_va_outer, pred, average="macro", zero_division=0)
                )
                fold_acc.append(accuracy_score(y_va_outer, pred))
                recall = recall_score(y_va_outer, pred, average=None, zero_division=0)
                fold_recall.append(recall)
                fold_best_k.append(best_k)
                fold_best_metric.append(best_metric)
                fold_best_weights.append(best_weights)

            fold_recall = np.array(fold_recall)
            rows.append(
                {
                    "method": METHOD_LABELS[m],
                    "k": int(np.median(fold_best_k)),  # representative k
                    "best_metric": pd.Series(fold_best_metric).mode()[0],
                    "best_weights": pd.Series(fold_best_weights).mode()[0],
                    "n_features_kept": int(n_feat),
                    "macro_f1_mean": round(float(np.mean(fold_f1)), 4),
                    "macro_f1_std": round(float(np.std(fold_f1)), 4),
                    "accuracy_mean": round(float(np.mean(fold_acc)), 4),
                    "accuracy_std": round(float(np.std(fold_acc)), 4),
                    "recall_Q1": round(float(np.mean(fold_recall[:, 0])), 4),
                    "recall_Q2": round(float(np.mean(fold_recall[:, 1])), 4),
                    "recall_Q3": round(float(np.mean(fold_recall[:, 2])), 4),
                    "recall_Q4": round(float(np.mean(fold_recall[:, 3])), 4),
                }
            )

    # Overlap table: kept in how many of the 5 folds; plus the MI score of
    # the whole training partition (Section 3 estimator) as a reference.
    mi_full = mutual_info_classif(
        preprocess_pipe().fit(X_all).transform(X_all),
        y,
        n_neighbors=3,
        random_state=RANDOM_STATE,
    )
    overlap = []
    for j, name in enumerate(feature_names):
        mi_k = int(sum(j in fk for fk in fold_kept["mi"]))
        rf_k = int(sum(j in fk for fk in fold_kept["rfe"]))
        l1_k = int(sum(j in fk for fk in fold_kept["l1"]))
        overlap.append(
            {
                "feature": name,
                "mi_score_train": round(float(mi_full[j]), 4),
                "kept_mi_folds": mi_k,
                "kept_rfe_folds": rf_k,
                "kept_l1_folds": l1_k,
                # survives a method if kept in a majority of the 5 folds
                "survived_all_three": int(min(mi_k, rf_k, l1_k) >= 3),
            }
        )
    overlap.sort(
        key=lambda r: (
            -r["survived_all_three"],
            -min(r["kept_mi_folds"], r["kept_rfe_folds"], r["kept_l1_folds"]),
        )
    )
    n_folds = 5
    costs = {m: round(clocks[m] / n_folds, 3) for m in ("mi", "rfe", "l1")}
    costs["rfe_fits_per_fold"] = round(rfe_fits_total / n_folds, 1)
    return rows, overlap, costs


# ---------------------------------------------------------------------------
# Part B -- transformations (refactored to use nested_cv_evaluation)
# ---------------------------------------------------------------------------
def run_transform_cv(mats, keepers, y_full, groups_full):
    rows = []
    for rep in ("engineered", "audio", "lyrics", "covers", "both"):
        keep = keepers[rep]
        X_all, y, groups = mats[rep][keep], y_full[keep], groups_full[keep]
        n_used = int(keep.sum())
        print(f"\n== {rep}: {n_used} tracks, raw dims={X_all.shape[1]}")

        for treatment in ("raw", *(f"pca{d}" for d in PCA_DIMS), "lda3"):
            # Use with_mean=False for pre-trained embeddings (audio, lyrics, covers, both)
            high_dim = rep in ("audio", "lyrics", "covers", "both")
            if treatment == "raw":
                pipe_factory = lambda: build_treatment_pipeline(
                    "scaled", random_state=RANDOM_STATE, high_dim_pretrained=high_dim
                )
            elif treatment == "lda3":
                pipe_factory = lambda: build_treatment_pipeline(
                    "lda", random_state=RANDOM_STATE, n_samples=len(y), high_dim_pretrained=high_dim
                )
            else:
                d = min(
                    int(treatment[3:]), X_all.shape[1]
                )  # cap at n_features (31 engineered)
                pipe_factory = lambda d=d: build_treatment_pipeline(
                    "pca", n_components=d, random_state=RANDOM_STATE, high_dim_pretrained=high_dim
                )

            results = nested_cv_evaluation(pipe_factory, X_all, y, groups)

            best_params = results["best_params_per_fold"]
            best_k = int(best_params["knn__n_neighbors"].mode()[0])
            best_metric = best_params["knn__metric"].mode()[0]
            best_weights = best_params["knn__weights"].mode()[0]

            # Determine output dims for this treatment
            if treatment == "raw":
                dims_desc = f"{X_all.shape[1]} dims"
            elif treatment == "lda3":
                dims_desc = "3 dims"
            else:
                d = int(treatment[3:])
                dims_desc = f"{min(d, X_all.shape[1])} dims"

            rows.append(
                {
                    "representation": rep,
                    "treatment": treatment,
                    "k": best_k,
                    "best_metric": best_metric,
                    "best_weights": best_weights,
                    "dims_out": dims_desc,
                    "n_tracks_used": n_used,
                    "macro_f1_mean": round(float(results["macro_f1"][0]), 4),
                    "macro_f1_std": round(float(results["macro_f1"][1]), 4),
                    "accuracy_mean": round(float(results["accuracy"][0]), 4),
                    "accuracy_std": round(float(results["accuracy"][1]), 4),
                    "recall_Q1": round(float(results["recall_per_class"][0][0]), 4),
                    "recall_Q2": round(float(results["recall_per_class"][0][1]), 4),
                    "recall_Q3": round(float(results["recall_per_class"][0][2]), 4),
                    "recall_Q4": round(float(results["recall_per_class"][0][3]), 4),
                }
            )
            print(
                f"  {rep:10s} {treatment:6s} -> k={best_k} macro-F1={results['macro_f1'][0]:.4f}±{results['macro_f1'][1]:.4f} ({dims_desc})"
            )
    return rows


# ---------------------------------------------------------------------------
# Figures (all fitted on the training partition only)
# ---------------------------------------------------------------------------
def make_figures(mats, keepers, y_full, overlap):
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # (a) explained-variance curves, one subplot per representation
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.4))
    for ax, rep in zip(axes, ("engineered", "audio", "lyrics", "covers", "both")):
        X = mats[rep][keepers[rep]]
        high_dim = rep in ("audio", "lyrics", "covers", "both")
        Xs = preprocess_pipe(high_dim_pretrained=high_dim).fit(X).transform(X)
        n_comp = min(max(PCA_DIMS) + 2, Xs.shape[1])
        pca = PCA(n_components=n_comp, random_state=RANDOM_STATE).fit(Xs)
        ev = np.cumsum(pca.explained_variance_ratio_)
        ax.semilogx(np.arange(1, len(ev) + 1), ev, color="#1f77b4", linewidth=1.6)
        for d in PCA_DIMS:
            ax.axvline(d, color="grey", linewidth=0.5, linestyle="--")
        ax.axhline(0.95, color="grey", linewidth=0.5, linestyle=":")
        ax.set_title(rep, fontsize=9)
        ax.set_xlim(1, n_comp)
        ax.set_ylim(0, 1.02)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("cumulative explained variance", fontsize=9)
    fig.suptitle(
        "Explained variance by component, per representation "
        "(fit on the training partition; dashed = target dims "
        "5/10/50/100, dotted = 95%)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG_DIR / "ev_curves.png", dpi=200)
    plt.close(fig)

    # (b) 2-D PCA / LDA projections, coloured by quadrant
    for rep in ("engineered", "audio", "lyrics", "covers", "both"):
        X = mats[rep][keepers[rep]]
        y = y_full[keepers[rep]]
        Xs = preprocess_pipe().fit(X).transform(X)
        p2 = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Xs)
        l2 = LinearDiscriminantAnalysis(n_components=2).fit(Xs, y).transform(Xs)
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
        for ax, P, title in (
            (axes[0], p2, "PCA, 2 components"),
            (axes[1], l2, "LDA, 2 of 3 components"),
        ):
            for q in ("Q1", "Q2", "Q3", "Q4"):
                m = y == q
                ax.scatter(
                    P[m, 0],
                    P[m, 1],
                    s=9,
                    color=QUADRANT_COLORS[q],
                    label=q,
                    alpha=0.7,
                    edgecolors="none",
                )
            ax.set_title(f"{rep} -- {title}", fontsize=10)
            ax.set_xlabel("component 1", fontsize=9)
            ax.set_ylabel("component 2", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"proj_2d_{rep}.png", dpi=200)
        plt.close(fig)

    # (c) overlap bar chart
    df = pd.DataFrame(overlap)
    order = df.iloc[
        np.argsort(
            -np.minimum.reduce(
                [df["kept_mi_folds"], df["kept_rfe_folds"], df["kept_l1_folds"]]
            )
        )
    ]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    xs = np.arange(len(order))
    w = 0.27
    series = (
        ("kept_mi_folds", "MI filter", "#1f77b4"),
        ("kept_rfe_folds", "RFE wrapper", "#ff7f0e"),
        ("kept_l1_folds", "L1 embedded", "#2ca02c"),
    )
    for i, (col, lab, c) in enumerate(series):
        ax.bar(xs + (i - 1) * w, order[col], width=w, label=lab, color=c)
        for j, v in enumerate(order[col]):
            if v:
                ax.text(j + (i - 1) * w, v + 0.06, str(v), ha="center", fontsize=7)
    ax.set_xticks(xs + w)
    ax.set_xticklabels(order["feature"], rotation=90, fontsize=7)
    ax.set_ylabel("kept in N of 5 folds", fontsize=9)
    ax.set_title(
        "Feature selection agreement: kept in how many folds, per method "
        "(features ordered by least-agreeing method)",
        fontsize=10,
    )
    ax.legend(fontsize=9, frameon=False)
    ax.set_ylim(0, 5.6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "selection_overlap_bar.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    print("loading cleaned data and frozen representation blocks...")
    train_df, test_df, audio, lyrics, covers = load_blocks()
    print(
        f"  train rows: {len(train_df)}, test rows: {len(test_df)} "
        f"(test partition unused in this experiment)"
    )
    y_full = train_df["Quadrant"].to_numpy()
    groups_full = train_df["Artist"].apply(normalize_artist).to_numpy()

    mats, keepers, feat_cols, n_missing = build_representations(
        train_df, audio, lyrics, covers
    )
    print(
        f"  engineered matrix: {len(train_df)} rows, {len(feat_cols)} features, "
        f"{n_missing} rows with unresolvable features (imputed in-fold)"
    )

    # ---- Part A: selection on the engineered features
    eng_keep = keepers["engineered"]
    X_sel = mats["engineered"][eng_keep]
    y_sel, g_sel = y_full[eng_keep], groups_full[eng_keep]
    print(
        f"\n== Part A: selection on {len(feat_cols)} engineered features "
        f"({len(X_sel)} tracks)"
    )
    sel_rows, overlap, costs = run_selection_cv(X_sel, y_sel, g_sel, feat_cols)
    sel_df = pd.DataFrame(sel_rows)
    best_by_method = {}
    for lab in sel_df["method"].unique():
        sub = sel_df[sel_df["method"] == lab]
        r = sub.loc[sub["macro_f1_mean"].idxmax()]
        best_by_method[lab] = {
            "k": int(r["k"]),
            "macro_f1_mean": r["macro_f1_mean"],
            "macro_f1_std": r["macro_f1_std"],
        }
        print(
            f"  {lab:22s} -> best k={int(r['k'])} "
            f"macro-F1={r['macro_f1_mean']:.4f} (+/- {r['macro_f1_std']:.4f})"
        )
    survived = [r["feature"] for r in overlap if r["survived_all_three"]]
    print(f"  features surviving all three methods: {survived}")
    print(
        f"  per-fold wall clock (s): MI={costs['mi']}, RFE={costs['rfe']} "
        f"({costs['rfe_fits_per_fold']:.0f} fits), L1={costs['l1']}"
    )

    # ---- Part B: transformations
    tr_rows = run_transform_cv(mats, keepers, y_full, groups_full)
    tr_df = pd.DataFrame(tr_rows)
    summary = (
        tr_df.sort_values(
            ["representation", "treatment", "macro_f1_mean"],
            ascending=[True, True, False],
        )
        .groupby(["representation", "treatment"], as_index=False)
        .first()
    )
    for (rep, tr), grp in summary.groupby(["representation", "treatment"], sort=False):
        g = grp.sort_values("macro_f1_mean", ascending=False).head(1).iloc[0]
        print(
            f"  {rep:10s} {tr:6s} -> k={int(g['k'])} "
            f"macro-F1={g['macro_f1_mean']:.4f} ({g['dims_out']})"
        )

    # ---- figures
    make_figures(mats, keepers, y_full, overlap)

    # ---- outputs
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sel_df.to_csv(RESULTS_DIR / "experiment5_selection_cv.csv", index=False)
    pd.DataFrame(overlap).to_csv(
        RESULTS_DIR / "experiment5_selection_overlap.csv", index=False
    )
    tr_df.to_csv(RESULTS_DIR / "experiment5_transform_cv.csv", index=False)
    summary.to_csv(RESULTS_DIR / "experiment5_transform_summary.csv", index=False)
    best_overall = tr_df.loc[tr_df["macro_f1_mean"].idxmax()]
    (RESULTS_DIR / "experiment5_summary.json").write_text(
        json.dumps(
            {
                "elapsed_seconds": round(time.time() - t0, 1),
                "protocol": "5-fold GroupKFold by normalized artist on the training partition; "
                "test partition unused (frozen until Section 14)",
                "k_grid": list(range(1, 32, 2)),
                "metric_grid": ["euclidean", "manhattan"],
                "weight_grid": ["uniform", "distance"],
                "selection": {
                    "top_n": TOP_N,
                    "n_tracks": int(len(X_sel)),
                    "n_features": int(X_sel.shape[1]),
                    "overlap_rule": "a feature survives a method if kept in >=3 of 5 folds; "
                    "survived_all_three requires all three methods",
                    "survived_all_three": survived,
                    "per_fold_wall_clock_seconds": costs,
                    "best_macro_f1": best_by_method,
                },
                "transform_best_per_treatment": summary.to_dict(orient="records"),
                "overall_transform_best": best_overall.to_dict(),
                "n_tracks_used": {k: int(v.sum()) for k, v in keepers.items()},
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"\nfigures in {FIG_DIR}; results in {RESULTS_DIR}")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
