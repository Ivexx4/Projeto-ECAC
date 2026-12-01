#!/usr/bin/env python3
"""
Experiment 2 — Effect of Preprocessing (report Section 9)
=========================================================

Evaluates the incremental impact of data preprocessing stages on kNN
classification of the 4 music quadrants, using nested cross-validation
with GroupKFold by normalized artist name.

Project rules honored here:
  * NOTHING is fitted with data outside the fold. The only fitted
    components are the median imputer and the (optional) scaler, both
    inside the sklearn Pipeline and therefore fitted on each fold's
    training split. No pre-CV `fit_imputation`/`apply_imputation` calls.
  * The test partition (409 tracks) is never used: no fitting, tuning or
    imputation touches it; it is evaluated exactly once, in Section 14.
  * Nested CV: outer 5-fold GroupKFold + inner 5-fold GroupKFold, groups =
    normalize_artist(Artist), seed 42. The grid is k odd 1..31 x
    {euclidean, manhattan} x {uniform, distance} (64 combinations). The
    chosen hyperparameters are saved for every outer fold (JSON output).
  * Because GroupKFold is deterministic, the outer folds are aligned
    across all conditions (same row order + same groups), which makes
    PAIRED fold-by-fold differences possible: every table row stores the
    macro-F1 / accuracy difference vs the previous step (main) or the
    baseline (families) computed fold-by-fold, as mean and std of the
    per-fold differences. A difference is called "real" only when
    |mean| > std of the difference; otherwise it is "within noise" — i.e.
    smaller than the between-fold variability.

SAME COLUMN SET IN EVERY CONDITION (requirement 1):
  Every row of every table operates on the same 4 logical columns
  (Duration, ActualYear, LowestYear, Relevance); only the treatment
  applied to them differs. The per-defect-family rows are therefore
  comparable: each row isolates exactly one cleaning rule.

Cumulative stages (Section 9.1):
  (a) Raw: the 4 raw numeric columns as read from metadata.csv.
      The pipeline's median imputer is a mechanical necessity of kNN
      (kNN cannot run with NaNs) and is present in EVERY condition,
      fitted per fold; it is not itself a "preprocessing step".
  (b) Cleaned: the same 4 logical columns after applying ALL C*
      corrections (unit normalization, sentinel removal, year fixes,
      date parsing, anachronism alignment). No imputation feature:
      (b) vs (a) isolates the correction effect.
  (c) Cleaned + Imputed: same matrix as (b) plus fit-independent
      per-column missingness indicators, which document the MNAR
      mechanism of the median imputation performed inside the pipeline.
  (d) Cleaned + Imputed + Scaled: matrix of (c) + StandardScaler in
      the pipeline.

Per-defect-family analysis (Section 9.4): every row applies ONLY its
single rule on the raw baseline, leaving the other 3 logical columns
untouched; a family that does not alter the features is flagged
explicitly (no CV run, "no-op" row). C7/F/H do not touch the 4 numeric
columns and are marked "n/a (não afeta estas colunas)".

Ordering case (Section 9.3): on this dataset the concrete, runnable
ordering comparison is "impute-then-clean" (= condition (a)) vs
"clean-then-impute" (= condition (b)): imputing first contaminates the
fold median (the raw Duration median is pulled by sentinel values
-1/0/9999 and ms values > 5000), so the imputed value is on the wrong
scale. The infeasible pair "scaled -> imputed" is documented
analytically: sklearn's StandardScaler rejects NaN inputs, so the
imputer must always precede the scaler; there is no
"scale-then-impute" pipeline to run.

Decision on lowered steps (Section 9.5): the decision log records, for
every consecutive stage transition, whether the score dropped, the
verdict (real vs noise), and whether the step is kept in the final
pipeline, with the reason.
"""

import json
from collections import Counter
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

# Import centralized config and utilities
from config import (
    RESULTS_DIR,
    METADATA_CSV,
    AV_VALUES_CSV,
    TEST_SONGS_CSV,
    MS_UPPER_BOUND,
    MINUTES_UPPER,
    SENTINEL_VALUES,
    RAW_FEATURES,
    K_GRID,
    METRIC_GRID,
    WEIGHT_GRID,
    TARGET_COL,
    ARTIST_COL,
    EXPECTED_TRAIN_SIZE,
    EXPECTED_TEST_SIZE,
    RANDOM_STATE,
)
from utils import normalize_artist
from evaluation import build_treatment_pipeline, nested_cv_evaluation
from cleaning import (
    clean_duration,
    clean_actual_year,
    parse_mixed_dates,
    align_anachronisms,
)

# ============================================================
# UNIFIED COLUMN SCHEMA (same 4 logical columns in every condition)
# ============================================================
LOGICAL_FEATURES: List[str] = list(
    RAW_FEATURES
)  # Duration, ActualYear, LowestYear, Relevance
INDICATOR_FEATURES: List[str] = [c + "_is_missing" for c in LOGICAL_FEATURES]

# ============================================================
# DATA LOADING (unchanged contract: A1 dedup + official split)
# ============================================================


def load_raw_metadata():
    """Load raw metadata and av_values, merge, return (train, test, full)."""
    meta = pd.read_csv(METADATA_CSV, dtype=str, keep_default_na=False)
    av = pd.read_csv(AV_VALUES_CSV, dtype=str, keep_default_na=False)
    test = pd.read_csv(TEST_SONGS_CSV, dtype=str, keep_default_na=False)

    # Remove duplicates first (A1)
    meta = meta.drop_duplicates(subset=["Audio_Song"], keep="first").reset_index(
        drop=True
    )
    av = av.drop_duplicates(subset=["Audio_Song"], keep="first").reset_index(drop=True)

    # Split train/test using official test_songs.csv
    test_ids = set(test["Audio_Song"].unique())
    train_meta = meta[~meta["Audio_Song"].isin(test_ids)].reset_index(drop=True)
    test_meta = meta[meta["Audio_Song"].isin(test_ids)].reset_index(drop=True)
    train_av = av[~av["Audio_Song"].isin(test_ids)].reset_index(drop=True)
    test_av = av[av["Audio_Song"].isin(test_ids)].reset_index(drop=True)

    train = pd.merge(train_meta, train_av, on=["Audio_Song", "Lyric_Song"], how="left")
    test = pd.merge(test_meta, test_av, on=["Audio_Song", "Lyric_Song"], how="left")
    full = pd.concat([train, test], ignore_index=True)
    return train, test, full


# ============================================================
# FEATURE MATRIX BUILDERS (no fitted statistic anywhere)
# ============================================================


def to_numeric_matrix(df: pd.DataFrame, cols: list) -> np.ndarray:
    """Column-wise pd.to_numeric coercion. No fitted statistics: leak-free."""
    return df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def missing_indicators(X: np.ndarray, cols: list):
    """Fit-independent missingness indicators (NaN -> 1.0).

    These document the MNAR mechanism of the imputation without any fitted
    parameter; they are derived purely from the matrix that is fed to CV.
    """
    ind = np.isnan(X).astype(float)
    names = [f"{c}_is_missing" for c in cols]
    return ind, names


# ---- single-rule transformers (one per defect family of Section 4) ----
# Each returns a DataFrame with the SAME 4 logical column names, with only
# that family's rule applied to the column(s) it affects.


def duration_sentinels_only(series: pd.Series) -> pd.Series:
    """C1 alone: legacy sentinels -1, 0, 9999 -> NaN. No other rule."""
    s = pd.to_numeric(series, errors="coerce")
    return s.mask(s.isin(SENTINEL_VALUES), np.nan)


def duration_ms_only(series: pd.Series) -> pd.Series:
    """C2 alone: millisecond values (> 5000 s) -> seconds. No other rule."""
    s = pd.to_numeric(series, errors="coerce")
    return s.mask(s > MS_UPPER_BOUND, s / 1000.0)


def duration_minutes_only(series: pd.Series) -> pd.Series:
    """C3 alone: minute values (0 < v < 15 s) -> seconds. No other rule."""
    s = pd.to_numeric(series, errors="coerce")
    m = (s > 0) & (s < MINUTES_UPPER)
    return s.mask(m, s * 60.0)


def years_future_only(series: pd.Series) -> pd.Series:
    """C4 alone: future years (> 2026) and 9999 placeholder -> NaN.
    Canonical rule for the ActualYear column; LowestYear has its own rule
    (C5, mixed-date parsing)."""
    return clean_actual_year(series)


def years_parse_only(series: pd.Series) -> pd.Series:
    """C5 alone: mixed-date parsing (DD/MM/YYYY, YYYY-??-??) -> year."""
    return parse_mixed_dates(series)


def align_years_only(actual_year: pd.Series, lowest_year: pd.Series) -> pd.Series:
    """C6 rule only: ActualYear := LowestYear when ActualYear < LowestYear
    (both present). Uses clean_actual_year + parse_mixed_dates as inputs
    (a dependency on C4/C5); deliberately NOT clean_physical_temporal."""
    ay = clean_actual_year(actual_year)
    ly = parse_mixed_dates(lowest_year)
    out = ay.copy()
    anach = (ay < ly) & ay.notna() & ly.notna()
    out.loc[anach] = ly.loc[anach]
    return out


def build_cleaned_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the single-rule corrections that produce the cleaned columns
    (Duration_Clean, ActualYear_Clean, LowestYear_Parsed, anachronism
    alignment) without calling clean_physical_temporal, so every step
    stays traceable to one documented rule."""
    d = df.copy()
    d["Duration_Clean"] = clean_duration(d["Duration"])  # C1+C2+C3
    d["ActualYear_Clean"] = clean_actual_year(d["ActualYear"])  # C4
    d["LowestYear_Parsed"] = parse_mixed_dates(d["LowestYear"])  # C5
    d = align_anachronisms(d)  # C6
    return d


def full_cleaning_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """All C* rules on the 4 logical columns (C7/F/H are no-ops here)."""
    c = build_cleaned_columns(df)
    return pd.DataFrame(
        {
            LOGICAL_FEATURES[0]: c["Duration_Clean"],
            LOGICAL_FEATURES[1]: c["ActualYear_Clean"],
            LOGICAL_FEATURES[2]: c["LowestYear_Parsed"],
            LOGICAL_FEATURES[3]: c[LOGICAL_FEATURES[3]],
        }
    )


# Per-family: exactly one rule applied on the raw baseline, other columns
# kept in their raw form.
FAMILY_TRANSFORMERS: Dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "C1: Duration Sentinels": lambda d: pd.DataFrame(
        {
            LOGICAL_FEATURES[0]: duration_sentinels_only(d[LOGICAL_FEATURES[0]]),
            LOGICAL_FEATURES[1]: pd.to_numeric(d[LOGICAL_FEATURES[1]], errors="coerce"),
            LOGICAL_FEATURES[2]: pd.to_numeric(d[LOGICAL_FEATURES[2]], errors="coerce"),
            LOGICAL_FEATURES[3]: pd.to_numeric(d[LOGICAL_FEATURES[3]], errors="coerce"),
        }
    ),
    "C2: Duration Milliseconds": lambda d: pd.DataFrame(
        {
            LOGICAL_FEATURES[0]: duration_ms_only(d[LOGICAL_FEATURES[0]]),
            LOGICAL_FEATURES[1]: pd.to_numeric(d[LOGICAL_FEATURES[1]], errors="coerce"),
            LOGICAL_FEATURES[2]: pd.to_numeric(d[LOGICAL_FEATURES[2]], errors="coerce"),
            LOGICAL_FEATURES[3]: pd.to_numeric(d[LOGICAL_FEATURES[3]], errors="coerce"),
        }
    ),
    "C3: Duration Minutes": lambda d: pd.DataFrame(
        {
            LOGICAL_FEATURES[0]: duration_minutes_only(d[LOGICAL_FEATURES[0]]),
            LOGICAL_FEATURES[1]: pd.to_numeric(d[LOGICAL_FEATURES[1]], errors="coerce"),
            LOGICAL_FEATURES[2]: pd.to_numeric(d[LOGICAL_FEATURES[2]], errors="coerce"),
            LOGICAL_FEATURES[3]: pd.to_numeric(d[LOGICAL_FEATURES[3]], errors="coerce"),
        }
    ),
    "C4: Future Years / 9999": lambda d: pd.DataFrame(
        {
            LOGICAL_FEATURES[0]: pd.to_numeric(d[LOGICAL_FEATURES[0]], errors="coerce"),
            LOGICAL_FEATURES[1]: years_future_only(d[LOGICAL_FEATURES[1]]),
            LOGICAL_FEATURES[2]: pd.to_numeric(d[LOGICAL_FEATURES[2]], errors="coerce"),
            LOGICAL_FEATURES[3]: pd.to_numeric(d[LOGICAL_FEATURES[3]], errors="coerce"),
        }
    ),
    "C5: Year Parsing": lambda d: pd.DataFrame(
        {
            LOGICAL_FEATURES[0]: pd.to_numeric(d[LOGICAL_FEATURES[0]], errors="coerce"),
            LOGICAL_FEATURES[1]: pd.to_numeric(d[LOGICAL_FEATURES[1]], errors="coerce"),
            LOGICAL_FEATURES[2]: years_parse_only(d[LOGICAL_FEATURES[2]]),
            LOGICAL_FEATURES[3]: pd.to_numeric(d[LOGICAL_FEATURES[3]], errors="coerce"),
        }
    ),
    "C6: Anachronisms": lambda d: pd.DataFrame(
        {
            LOGICAL_FEATURES[0]: pd.to_numeric(d[LOGICAL_FEATURES[0]], errors="coerce"),
            LOGICAL_FEATURES[1]: align_years_only(
                d[LOGICAL_FEATURES[1]], d[LOGICAL_FEATURES[2]]
            ),
            LOGICAL_FEATURES[2]: years_parse_only(d[LOGICAL_FEATURES[2]]),
            LOGICAL_FEATURES[3]: pd.to_numeric(d[LOGICAL_FEATURES[3]], errors="coerce"),
        }
    ),
}

# Families that do not touch the 4 numeric columns (no CV run; stated as n/a).
NOOP_FAMILIES = {
    "C7: Tag/Weight Mismatches": "touches Genres/Moods/Themes/Styles tag-weight pairs, "
    "not the 4 numeric columns",
    "F: Drop Low-Value Columns": "drops num_Genres, num_MoodsAll, AllMusic Extraction Date, Sample "
    "— not the 4 numeric columns",
    "H: Outliers (Audit Only)": "audit only; no rows or values changed",
}


def count_changed_rows(a: pd.DataFrame, b: pd.DataFrame) -> int:
    """Rows where any of the 4 logical columns differs, NaN-safe
    (NaN == NaN counts as unchanged)."""
    diff = a != b
    diff = diff & ~(a.isna() & b.isna())
    return int(diff.any(axis=1).sum())


# ============================================================
# NESTED CV RUNNER (all fitting happens inside the fold)
# ============================================================


def run_cv(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, treatment: str, label: str
) -> dict:
    """Run nested CV for one condition and return a flat result dict.

    All data-dependent fitting (median imputer, optional StandardScaler)
    happens inside each fold via the sklearn Pipeline. The chosen
    hyperparameters are recorded for every outer fold.
    """
    print(f"\n--- {label} (treatment={treatment}) ---")
    print(
        f"  Samples: {X.shape[0]}, Features: {X.shape[1]}, "
        f"Unique artists: {len(np.unique(groups))}"
    )

    pipe_factory = lambda: build_treatment_pipeline(treatment)
    res = nested_cv_evaluation(pipe_factory, X, y, groups, random_state=RANDOM_STATE)

    best_params_per_fold = res["best_params_per_fold"]
    fold_f1 = res["fold_f1"]
    fold_acc = res["fold_acc"]
    k_per_fold = [int(v) for v in best_params_per_fold["knn__n_neighbors"]]

    # Chosen k: mode of the per-fold choices (deterministic tie-break:
    # smallest k on a tie). The per-fold choices are saved in the JSON.
    counts = Counter(k_per_fold)
    top = max(counts.values())
    best_k = min(k for k, c in counts.items() if c == top)

    # Representative metric/weights: taken from the outer fold with the
    # best fold-level macro-F1.
    best_i = int(np.argmax(fold_f1))
    best_row = best_params_per_fold.iloc[best_i]

    return {
        "label": label,
        "pipeline_treatment": treatment,
        "macro_f1_mean": float(res["macro_f1"][0]),
        "macro_f1_std": float(res["macro_f1"][1]),
        "accuracy_mean": res["accuracy"][0] * 100,
        "accuracy_std": res["accuracy"][1] * 100,
        "best_k": best_k,
        "best_metric": best_row["knn__metric"],
        "best_weights": best_row["knn__weights"],
        "k_per_fold": k_per_fold,
        "best_params_per_fold": best_params_per_fold.to_dict(orient="records"),
        "n_tracks_used": int(len(y)),
        "fold_f1": fold_f1,
        "fold_acc": fold_acc,
    }


def paired_diff(a: dict, b: dict) -> dict:
    """Fold-by-fold difference b - a (aligned outer folds).

    Returns mean/std of the per-fold differences for macro-F1 and
    accuracy (percentage points), plus the verdict: a difference is
    "real" only when |mean| > std of the difference, otherwise "noise"
    (smaller than the between-fold variability).
    """
    df1 = b["fold_f1"] - a["fold_f1"]
    dacc = (b["fold_acc"] - a["fold_acc"]) * 100.0  # percentage points
    m1, s1 = float(df1.mean()), float(df1.std())
    ma, sa = float(dacc.mean()), float(dacc.std())
    return {
        "f1_diff_mean": m1,
        "f1_diff_std": s1,
        "acc_diff_mean": ma,
        "acc_diff_std": sa,
        "f1_diff_sig": "real" if abs(m1) > s1 else "noise",
        "acc_diff_sig": "real" if abs(ma) > sa else "noise",
    }


DIFF_KEYS = (
    "f1_diff_mean",
    "f1_diff_std",
    "acc_diff_mean",
    "acc_diff_std",
    "f1_diff_sig",
    "acc_diff_sig",
)


def strip_arrays(r: dict) -> dict:
    """Remove numpy arrays so the dict can be written to CSV/JSON."""
    out = {k: v for k, v in r.items() if k not in ("fold_f1", "fold_acc")}
    return out


# ============================================================
# MAIN EXPERIMENT (Section 9.1): 4 cumulative conditions
# ============================================================


def run_main_experiment(train: pd.DataFrame) -> list:
    """4 cumulative conditions on the SAME 4 logical columns.

    Only the treatment changes:
      (a) raw values                      (pipeline: imputer)
      (b) all C* rules applied            (pipeline: imputer)
      (c) (b) + per-column missingness    (pipeline: imputer)
          indicators (fit-independent)
      (d) (c) + StandardScaler            (pipeline: imputer + scaler)
    """
    # Map quadrant labels to integers to avoid metric coercion errors
    quadrant_map = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}
    y_raw = train[TARGET_COL].to_numpy()
    y = np.array([quadrant_map.get(q, -1) for q in y_raw])

    if np.any(y == -1):
        raise ValueError(f"Found unmapped labels in Quadrant: {np.unique(y_raw)}")
    groups = train[ARTIST_COL].apply(normalize_artist).to_numpy()

    results = []

    # (a) Raw: raw numeric columns as read; median imputer in pipeline only.
    print("\n" + "=" * 60)
    print("CONDITION (a): RAW")
    print("=" * 60)
    Xa = to_numeric_matrix(train, LOGICAL_FEATURES)
    res_a = run_cv(Xa, y, groups, "raw", "(a) Raw")
    res_a["features_used"] = ", ".join(LOGICAL_FEATURES)
    res_a["stage"] = "Raw"
    results.append(res_a)

    # (b) Cleaned: same 4 logical columns, ALL C* corrections applied.
    # The imputer stays in the pipeline, identical to (a): (b) - (a)
    # isolates the correction effect (and the ordering effect, 9.3).
    print("\n" + "=" * 60)
    print("CONDITION (b): CLEANED")
    print("=" * 60)
    Xb = to_numeric_matrix(full_cleaning_matrix(train), LOGICAL_FEATURES)
    res_b = run_cv(Xb, y, groups, "raw", "(b) Cleaned")
    res_b["features_used"] = ", ".join(LOGICAL_FEATURES)
    res_b["stage"] = "Cleaned"
    results.append(res_b)

    # (c) Cleaned + Imputed: (b)'s matrix + fit-independent per-column
    # missingness indicators that document the MNAR mechanism of the
    # median imputation performed inside the pipeline (fitted per fold).
    print("\n" + "=" * 60)
    print("CONDITION (c): CLEANED + IMPUTED (missingness indicators)")
    print("=" * 60)
    ind_b, indcols_b = missing_indicators(Xb, LOGICAL_FEATURES)
    res_c = run_cv(np.hstack([Xb, ind_b]), y, groups, "raw", "(c) Cleaned + Imputed")
    res_c["features_used"] = ", ".join(LOGICAL_FEATURES + indcols_b)
    res_c["stage"] = "Cleaned + Imputed"
    results.append(res_c)

    # (d) Cleaned + Imputed + Scaled: (c)'s matrix, scaler in the pipeline.
    print("\n" + "=" * 60)
    print("CONDITION (d): CLEANED + IMPUTED + SCALED")
    print("=" * 60)
    res_d = run_cv(
        np.hstack([Xb, ind_b]), y, groups, "scaled", "(d) Cleaned + Imputed + Scaled"
    )
    res_d["features_used"] = ", ".join(LOGICAL_FEATURES + indcols_b)
    res_d["stage"] = "Cleaned + Imputed + Scaled"
    results.append(res_d)

    # Paired differences vs the previous step (fold-by-fold).
    for i, res in enumerate(results):
        if i == 0:
            res.update({k: np.nan for k in DIFF_KEYS})
        else:
            res.update(paired_diff(results[i - 1], res))

    return results


# ============================================================
# SECTION 9.3: ORDERING CASE (impute-then-clean vs clean-then-impute)
# ============================================================


def run_ordering_case(train: pd.DataFrame, main_results: list) -> dict:
    """Concrete ordering case on this dataset.

    'impute -> clean' = condition (a): the fold median is computed on the
    RAW Duration (sentinels -1/0/9999 and ms values > 5000 contaminate
    it), and cleaning applied afterwards cannot undo what was imputed.
    'clean -> impute' = condition (b): the median is computed on the
    CORRECTED Duration, so imputed values are on the correct scale.
    Both are already run in the main experiment; the paired difference
    b - a (fold-by-fold) is the ordering effect. The infeasible pair
    'scaled -> imputed' is documented analytically: StandardScaler
    rejects NaN, so the imputer must precede the scaler.

    Illustrative medians (computed on the full train partition, for
    exposition only — the evaluation itself is the paired CV):
      raw median of Duration vs cleaned median of Duration.
    """
    raw_dur = pd.to_numeric(train[LOGICAL_FEATURES[0]], errors="coerce")
    clean_dur = clean_duration(train[LOGICAL_FEATURES[0]])
    sentinel = raw_dur.isin(list(SENTINEL_VALUES))
    ms_val = (raw_dur > MS_UPPER_BOUND) & ~sentinel  # 9999 counted once
    medians = {
        "raw_duration_median": float(raw_dur.median()),
        "cleaned_duration_median": float(clean_dur.median()),
        "n_sentinel_or_ms_values_in_raw": int(sentinel.sum() + ms_val.sum()),
        "n_raw_nan": int(raw_dur.isna().sum()),
        "n_cleaned_nan": int(clean_dur.isna().sum()),
    }

    a, b = main_results[0], main_results[1]
    diff = paired_diff(a, b)
    ordering = {
        "case": "impute-then-clean vs clean-then-impute (Duration sentinels/ms)",
        "impute_then_clean": strip_arrays(a),  # condition (a)
        "clean_then_impute": strip_arrays(b),  # condition (b)
        "paired_diff_clean_minus_impute": diff,
        "medians_full_train_illustrative": medians,
        "scaled_then_imputed": "infeasible: sklearn StandardScaler rejects NaN; "
        "the imputer must precede the scaler (documented, "
        "not run)",
    }
    return ordering


# ============================================================
# SECTION 9.4: PER-DEFECT-FAMILY ANALYSIS
# ============================================================


def run_per_defect_family_analysis(
    train: pd.DataFrame, baseline_cv: dict, cleaned_cv: dict
) -> list:
    """Each family applies ONLY its single rule to the SAME 4 logical
    columns of the raw baseline; the CV run is identical for every row
    (same outer folds), so differences vs the baseline are paired
    fold-by-fold. A family whose rule changes zero rows is flagged as
    a no-op instead of re-running CV (requirement 3)."""
    # Map quadrant labels to integers to avoid metric coercion errors
    quadrant_map = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}
    y_raw = train[TARGET_COL].to_numpy()
    y = np.array([quadrant_map.get(q, -1) for q in y_raw])

    if np.any(y == -1):
        raise ValueError(f"Found unmapped labels in Quadrant: {np.unique(y_raw)}")
    groups = train[ARTIST_COL].apply(normalize_artist).to_numpy()

    raw_matrix = to_numeric_matrix(train, LOGICAL_FEATURES)
    raw_frame = pd.DataFrame(raw_matrix, columns=LOGICAL_FEATURES)

    results = []

    # Row 0 reuses the baseline CV run (single run, no re-run). Extra keys
    # that belong to the main experiment (stage/ordering_note) are dropped.
    base_row = {
        k: v for k, v in baseline_cv.items() if k not in ("stage", "ordering_note")
    }
    base_row["label"] = "(0) Baseline"
    base_row["features_used"] = ", ".join(LOGICAL_FEATURES)
    base_row["defect_family"] = "Baseline (A1 only)"
    base_row.update({k: np.nan for k in DIFF_KEYS})
    results.append(base_row)

    # One CV run per C-family that actually alters the matrix.
    for i, (family, transformer) in enumerate(FAMILY_TRANSFORMERS.items(), start=1):
        fam_matrix = transformer(train)
        n_changed = count_changed_rows(raw_frame, fam_matrix)
        n_total = len(raw_matrix)

        if n_changed == 0:
            # No-op: the rule changes nothing on this dataset. Stated
            # explicitly; no CV run (requirement 3).
            print(f"\nFAMILY {family}: NO-OP (0/{n_total} rows changed) — not run")
            results.append(
                {
                    "label": f"({i}) {family.split(':')[0]}",
                    "defect_family": family,
                    "pipeline_treatment": "raw",
                    "macro_f1_mean": np.nan,
                    "macro_f1_std": np.nan,
                    "accuracy_mean": np.nan,
                    "accuracy_std": np.nan,
                    "best_k": np.nan,
                    "best_metric": "n/a",
                    "best_weights": "n/a",
                    "k_per_fold": [],
                    "best_params_per_fold": [],
                    "n_tracks_used": n_total,
                    "features_used": ", ".join(LOGICAL_FEATURES),
                    "note": f"no-op on this dataset: 0/{n_total} rows changed by the "
                    f"rule ({family})",
                    **{k: np.nan for k in DIFF_KEYS[:4]},
                    "f1_diff_sig": "n/a (no-op)",
                    "acc_diff_sig": "n/a (no-op)",
                }
            )
            continue

        print(f"\nFAMILY {family}: {n_changed}/{n_total} rows changed by the rule")
        Xf = to_numeric_matrix(fam_matrix, LOGICAL_FEATURES)
        res = run_cv(Xf, y, groups, "raw", family)
        res["label"] = f"({i}) {family.split(':')[0]}"
        res["defect_family"] = family
        res["features_used"] = ", ".join(LOGICAL_FEATURES)
        res["note"] = f"{n_changed}/{n_total} rows changed by this rule"

        # C6: the alignment rule reassigns ActualYear to the (parsed)
        # LowestYear, so C5 parsing enters as a prerequisite input and the
        # row's LowestYear is reported parsed. Count the alignment
        # reassignments on the raw strings, consistent with the transformer
        # (not on the already-coerced raw_frame).
        if family.startswith("C6"):
            ay = clean_actual_year(train[LOGICAL_FEATURES[1]])
            ly = parse_mixed_dates(train[LOGICAL_FEATURES[2]])
            anach = (ay < ly) & ay.notna() & ly.notna()
            res["note"] += (
                f"; alignment reassigned {int(anach.sum())}/{n_total} "
                f"ActualYear values; C5 parse enters as prerequisite input"
            )

        res.update(paired_diff(baseline_cv, res))
        results.append(res)

    # C7, F, H do not touch the 4 numeric columns -> n/a rows.
    print("\n" + "=" * 60)
    print("FAMILIES C7 / F / H: no effect on the 4 numeric columns (n/a)")
    print("=" * 60)
    for name, desc in NOOP_FAMILIES.items():
        results.append(
            {
                "label": name.split(":")[0],
                "defect_family": name,
                "pipeline_treatment": "n/a",
                "macro_f1_mean": np.nan,
                "macro_f1_std": np.nan,
                "accuracy_mean": np.nan,
                "accuracy_std": np.nan,
                "best_k": np.nan,
                "best_metric": "n/a",
                "best_weights": "n/a",
                "k_per_fold": [],
                "best_params_per_fold": [],
                "n_tracks_used": np.nan,
                "features_used": "n/a (não afeta estas colunas)",
                "note": desc,
                "f1_diff_mean": np.nan,
                "f1_diff_std": np.nan,
                "acc_diff_mean": np.nan,
                "acc_diff_std": np.nan,
                "f1_diff_sig": "n/a",
                "acc_diff_sig": "n/a",
            }
        )

    # Full cleaning row: identical matrix to main condition (b); reuse its
    # CV run instead of re-running.
    print("\n" + "=" * 60)
    print("FULL CLEANING (all C* + F; C7/F/H are no-ops on the 4 columns)")
    print("=" * 60)
    full_row = {
        k: v for k, v in cleaned_cv.items() if k not in ("stage", "ordering_note")
    }
    full_row["label"] = "(7) Full"
    full_row["defect_family"] = "Full Cleaning (All C* + F)"
    full_row["note"] = "identical matrix to main condition (b) 'Cleaned'"
    results.append(full_row)

    for i, res in enumerate(results):
        res["row_order"] = i

    return results


# ============================================================
# SECTION 9.5: DECISION ON STEPS THAT LOWERED THE SCORE
# ============================================================


def build_decision_log(main_results: list) -> list:
    """For every consecutive stage transition: did the score drop, what is
    the verdict, and is the step kept in the final pipeline?

    Decision facts (the final pipeline retains Cleaning + Median
    Imputation + StandardScaler, condition (d)): no stage is dropped,
    because kNN/StandardScaler cannot operate on a matrix with missing
    entries and scaling is the only condition with a real improvement.
    """
    decisions = []
    final_label = "(d) Cleaned + Imputed + Scaled"
    for i in range(1, len(main_results)):
        prev, curr = main_results[i - 1], main_results[i]
        f1_diff = curr.get("f1_diff_mean", np.nan)
        f1_std = curr.get("f1_diff_std", np.nan)
        acc_diff = curr.get("acc_diff_mean", np.nan)
        acc_std = curr.get("acc_diff_std", np.nan)
        f1_sig = curr.get("f1_diff_sig", "n/a")
        acc_sig = curr.get("acc_diff_sig", "n/a")

        lowered = bool(
            (f1_sig == "real" and f1_diff < 0) or (acc_sig == "real" and acc_diff < 0)
        )
        noise_drop = bool(
            (f1_diff < 0 and f1_sig == "noise") or (acc_diff < 0 and acc_sig == "noise")
        )

        if curr["label"] == "(b) Cleaned":
            reason = (
                "cleaning is kept: it removes unit/sentinel defects and is "
                "prerequisite for correct imputation; the small F1 dip is "
                "within noise while accuracy rises"
            )
        elif curr["label"] == "(c) Cleaned + Imputed":
            reason = (
                "kept: median imputation is present in every pipeline (kNN "
                "cannot run with NaN); the indicators only document the "
                "imputation mechanism at (near) zero cost"
            )
        else:
            reason = (
                "kept: the only condition with a real improvement; "
                "standardization equalizes feature scales for distance "
                "metrics"
            )

        decisions.append(
            {
                "from": prev["label"],
                "to": curr["label"],
                "f1_diff": f1_diff,
                "f1_diff_std": f1_std,
                "acc_diff": acc_diff,
                "acc_diff_std": acc_std,
                "f1_verdict": f1_sig,
                "acc_verdict": acc_sig,
                "score_lowered_real": lowered,
                "score_lowered_noise": noise_drop,
                "kept_in_final_pipeline": True,
                "final_pipeline_condition": final_label,
                "reason": reason,
            }
        )
    return decisions


# ============================================================
# MAIN
# ============================================================


def main():
    print("=" * 70)
    print("EXPERIMENT 2: EFFECT OF PREPROCESSING (Section 9)")
    print("=" * 70)

    train, test, full = load_raw_metadata()
    print(f"\nLoaded training data: {len(train)} tracks")
    print(f"Loaded test data: {len(test)} tracks (HELD OUT — never used)")
    assert len(train) == EXPECTED_TRAIN_SIZE, (
        f"Expected {EXPECTED_TRAIN_SIZE} training tracks, got {len(train)}"
    )
    assert len(test) == EXPECTED_TEST_SIZE, (
        f"Expected {EXPECTED_TEST_SIZE} test tracks, got {len(test)}"
    )

    # ---- Main experiment: 4 cumulative conditions (9.1) ----
    main_results = run_main_experiment(train)

    cleaned_cv = main_results[1]  # (b) Cleaned — reused for the Full row

    # ---- Ordering case (9.3): impute-then-clean vs clean-then-impute ----
    ordering = run_ordering_case(train, main_results)
    main_results[0]["ordering_note"] = "impute-then-clean (raw medians contaminated)"
    main_results[1]["ordering_note"] = "clean-then-impute (cleaned medians)"

    # ---- Per-defect-family analysis (9.4) ----
    # Baseline reference = main condition (a) Raw: identical matrix,
    # deterministic grid/seed -> identical result. Reuse it instead of a
    # 7th CV run.
    baseline_cv = main_results[0]
    family_results = run_per_defect_family_analysis(train, baseline_cv, cleaned_cv)

    # ---- 9.5: decision log for steps that lowered the score ----
    decision_log = build_decision_log(main_results)

    # ---- SAVE RESULTS ----
    df_main = pd.DataFrame([strip_arrays(r) for r in main_results])
    df_family = pd.DataFrame([strip_arrays(r) for r in family_results])

    med = ordering["medians_full_train_illustrative"]
    df_ordering = pd.DataFrame(
        [
            {
                "condition": "A: impute-then-clean (= main (a) Raw)",
                "pipeline_treatment": "raw",
                "macro_f1_mean": ordering["impute_then_clean"]["macro_f1_mean"],
                "macro_f1_std": ordering["impute_then_clean"]["macro_f1_std"],
                "accuracy_mean": ordering["impute_then_clean"]["accuracy_mean"],
                "accuracy_std": ordering["impute_then_clean"]["accuracy_std"],
                "best_k": ordering["impute_then_clean"]["best_k"],
                "best_metric": ordering["impute_then_clean"]["best_metric"],
                "best_weights": ordering["impute_then_clean"]["best_weights"],
                "f1_diff_mean": np.nan,
                "f1_diff_std": np.nan,
                "acc_diff_mean": np.nan,
                "acc_diff_std": np.nan,
                "f1_diff_sig": "—",
                "acc_diff_sig": "—",
                "note": "raw Duration median = "
                f"{med['raw_duration_median']}, "
                "contaminated by sentinels -1/0/9999 and ms values > 5000",
            },
            {
                "condition": "B: clean-then-impute (= main (b) Cleaned)",
                "pipeline_treatment": "raw",
                "macro_f1_mean": ordering["clean_then_impute"]["macro_f1_mean"],
                "macro_f1_std": ordering["clean_then_impute"]["macro_f1_std"],
                "accuracy_mean": ordering["clean_then_impute"]["accuracy_mean"],
                "accuracy_std": ordering["clean_then_impute"]["accuracy_std"],
                "best_k": ordering["clean_then_impute"]["best_k"],
                "best_metric": ordering["clean_then_impute"]["best_metric"],
                "best_weights": ordering["clean_then_impute"]["best_weights"],
                **{k: ordering["paired_diff_clean_minus_impute"][k] for k in DIFF_KEYS},
                "note": "cleaned Duration median = "
                f"{med['cleaned_duration_median']}, "
                "imputation on the corrected scale; " + ordering["scaled_then_imputed"],
            },
        ]
    )

    df_all = pd.concat(
        [
            df_main.assign(table="main"),
            df_family.assign(table="families"),
            df_ordering.assign(table="ordering"),
        ]
    )

    out_main = RESULTS_DIR / "preprocessing_impact_main.csv"
    out_fam = RESULTS_DIR / "preprocessing_impact_families.csv"
    out_ord = RESULTS_DIR / "preprocessing_impact_ordering.csv"
    out_all = RESULTS_DIR / "preprocessing_impact.csv"
    df_main.to_csv(out_main, index=False)
    df_family.to_csv(out_fam, index=False)
    df_ordering.to_csv(out_ord, index=False)
    df_all.to_csv(out_all, index=False)
    print(f"\nSaved: {out_main.name}, {out_fam.name}, {out_ord.name}, {out_all.name}")

    detailed = {
        "main_experiment": [strip_arrays(r) for r in main_results],
        "defect_families": [strip_arrays(r) for r in family_results],
        "baseline_families": strip_arrays(baseline_cv),
        "ordering_case": ordering,
        "decision_log_9_5": decision_log,
        "grid_size": len(K_GRID) * len(METRIC_GRID) * len(WEIGHT_GRID),
        "grid": {"k": K_GRID, "metric": METRIC_GRID, "weights": WEIGHT_GRID},
        "cv_strategy": "nested CV: outer 5-fold GroupKFold + inner 5-fold "
        "GroupKFold, groups = normalize_artist(Artist), seed 42",
        "random_state": RANDOM_STATE,
        "primary_metric": "macro-F1",
        "secondary_metric": "accuracy",
        "chosen_k_rule": "mode of the per-fold chosen k (tie-break: smallest k); "
        "per-fold choices in best_params_per_fold",
        "paired_diff_rule": "fold-by-fold difference (aligned outer folds); "
        "'real' iff |mean| > std of the difference, "
        "otherwise 'noise' (difference smaller than the "
        "between-fold std)",
        "leakage_notes": [
            "median imputer and (optional) scaler are fitted INSIDE each fold "
            "(inside the sklearn Pipeline)",
            "no pre-CV fit_imputation/apply_imputation calls",
            "missingness indicators are fit-independent (NaN -> 1 of the "
            "feature matrix itself)",
            "test partition (409 tracks) never used for fitting, tuning or imputation",
        ],
        "n_training_tracks": EXPECTED_TRAIN_SIZE,
        "n_test_tracks": EXPECTED_TEST_SIZE,
    }
    json_path = RESULTS_DIR / "preprocessing_impact_detailed.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2, default=str, ensure_ascii=False)
    print(f"Detailed results saved to {json_path}")

    # ---- SUMMARIES ----
    print("\n" + "=" * 70)
    print("SUMMARY: MAIN (4 cumulative conditions)")
    print("=" * 70)
    cols = [
        "stage",
        "macro_f1_mean",
        "macro_f1_std",
        "f1_diff_mean",
        "f1_diff_std",
        "f1_diff_sig",
        "accuracy_mean",
        "acc_diff_mean",
        "acc_diff_sig",
        "best_k",
        "best_metric",
        "best_weights",
    ]
    print(df_main[cols].to_string(index=False))

    print("\n" + "=" * 70)
    print("SUMMARY: ORDERING CASE (9.3)")
    print("=" * 70)
    print(
        df_ordering[
            ["condition", "macro_f1_mean", "f1_diff_mean", "f1_diff_std", "f1_diff_sig"]
        ].to_string(index=False)
    )
    print(f"  Raw Duration median (contaminated):  {med['raw_duration_median']}")
    print(f"  Cleaned Duration median (corrected): {med['cleaned_duration_median']}")
    print(f"  n_sentinel_or_ms_values_in_raw = {med['n_sentinel_or_ms_values_in_raw']}")
    print(f"  scale-then-impute: {ordering['scaled_then_imputed']}")

    print("\n" + "=" * 70)
    print("SUMMARY: DEFECT FAMILIES (9.4)")
    print("=" * 70)
    cols = [
        "defect_family",
        "macro_f1_mean",
        "macro_f1_std",
        "f1_diff_mean",
        "f1_diff_std",
        "f1_diff_sig",
        "accuracy_mean",
        "best_k",
        "note",
    ]
    print(df_family[cols].to_string(index=False))

    print("\n" + "=" * 70)
    print("SUMMARY: DECISIONS ON LOWERED STEPS (9.5)")
    print("=" * 70)
    for d in decision_log:
        print(
            f"  {d['from']} -> {d['to']}: "
            f"dF1={d['f1_diff']:+.4f} (std {d['f1_diff_std']:.4f}, {d['f1_verdict']}), "
            f"dAcc={d['acc_diff']:+.2f} (std {d['acc_diff_std']:.2f}, {d['acc_verdict']}) "
            f"[real drop: {d['score_lowered_real']}, kept: {d['kept_in_final_pipeline']}]"
        )
        print(f"      reason: {d['reason']}")

    print("\n" + "=" * 70)
    print("EXPERIMENT 2 COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
