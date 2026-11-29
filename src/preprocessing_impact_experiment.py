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
    training split. The previous pre-CV `fit_imputation`/`apply_imputation`
    calls were removed: they leaked the whole train partition into every
    fold.
  * The test partition (409 tracks) is never used: no fitting, tuning or
    imputation touches it.
  * Nested CV: outer 5-fold GroupKFold + inner 5-fold GroupKFold, groups =
    normalize_text(Artist), seed 42. The grid is k odd 1..31 x
    {euclidean, manhattan} x {uniform, distance} (64 combinations).
  * Because GroupKFold is deterministic, the outer folds are aligned
    across all conditions (same row order + same groups), which makes
    PAIRED fold-by-fold differences possible: every table row stores the
    macro-F1 / accuracy difference vs the previous step (main) or the
    baseline (families) computed fold-by-fold, as mean and std of the
    per-fold differences. A difference is called "real" only when
    |mean| > std of the difference; otherwise it is "within noise".

Conditions (cumulative, Section 9.1):
  (a) Raw: the 4 raw numeric columns as read from metadata.csv.
      The pipeline's median imputer is a mechanical necessity of kNN
      (kNN cannot run with NaNs) and is present in EVERY condition,
      fitted per fold; it is not itself a "preprocessing step".
  (b) Cleaned: the same 4 logical columns after applying the C*
      corrections (unit normalization, sentinel removal, year fixes,
      date parsing, anachronism alignment). No imputation feature:
      (b) vs (a) isolates the correction effect.
  (c) Cleaned + Imputed: same matrix as (b) plus fit-independent
      per-column missingness indicators (the Duration_is_missing
      family), which document the MNAR mechanism of the imputation.
  (d) Cleaned + Imputed + Scaled: matrix of (c) + StandardScaler in
      the pipeline.

Per-defect-family analysis (Section 9.4): every row uses the SAME 4
logical columns (Duration, ActualYear, LowestYear, Relevance — each in
the raw or cleaned/parsed form appropriate to that family); only the
correction applied changes. Each C-family is a function applying ONLY
that rule:
  - C1 (duration sentinels)  : clean_duration alone
  - C2 (duration ms)         : > 5000 -> /1000 alone
  - C3 (duration minutes)    : 0 < v < 15 -> *60 alone
  - C4 (future years / 9999)  : clean_actual_year alone
  - C5 (year parsing)        : parse_mixed_dates on LowestYear alone
  - C6 (anachronisms)        : alignment rule ActualYear := LowestYear
                               when ActualYear < LowestYear, using
                               clean_actual_year + parse_mixed_dates as
                               INPUTS (dependency on C4/C5) but NOT
                               clean_physical_temporal
  - Full Cleaning            : all duration rules + C4 + C5 + C6
                                (+ C7/F, which do not touch these 4 columns)
Families that do not touch the 4 numeric columns (C7, F, H) are marked
"n/a (não afeta estas colunas)" in the table instead of duplicate
baseline rows.

Ordering case (Section 9.3): on this dataset the concrete, runnable
ordering comparison is "impute-then-clean" vs "clean-then-impute" for
Duration with sentinels (-1, 0, 9999) and millisecond values (> 5000):
imputing first contaminates the fold median (the raw median is pulled
toward the sentinel/ms values), so the imputed value is wrong. The
infeasible pair "scaled -> imputed" is documented analytically:
sklearn's StandardScaler rejects NaN inputs, so the imputer must always
precede the scaler; there is no "scale-then-impute" pipeline to run.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import (
    build_treatment_pipeline,
    nested_cv_evaluation,
    K_GRID,
    METRIC_GRID,
    WEIGHT_GRID,
    PARAM_GRID,
)
from cleaning import (
    normalize_text,
    clean_duration,
    clean_actual_year,
    parse_mixed_dates,
    align_anachronisms,
    MS_UPPER_BOUND,
    MINUTES_UPPER,
    SENTINEL_VALUES,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RAW_DIR = ROOT / "data" / "raw" / "merge_ecac"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

METADATA_CSV = RAW_DIR / "metadata.csv"
AV_VALUES_CSV = RAW_DIR / "av_values.csv"
TEST_SONGS_CSV = RAW_DIR / "test_songs.csv"

# The 4 logical numeric features that every family row is built from.
RAW_FEATURES = ["Duration", "ActualYear", "LowestYear", "Relevance"]
CLEANED_FEATURES = ["Duration_Clean", "ActualYear_Clean",
                    "LowestYear_Parsed", "Relevance"]


# ============================================================
# DATA LOADING (unchanged contract: A1 dedup + official split)
# ============================================================

def load_raw_metadata() -> pd.DataFrame:
    """Load raw metadata and av_values, merge, return (train, test, full)."""
    meta = pd.read_csv(METADATA_CSV, dtype=str, keep_default_na=False)
    av = pd.read_csv(AV_VALUES_CSV, dtype=str, keep_default_na=False)
    test = pd.read_csv(TEST_SONGS_CSV, dtype=str, keep_default_na=False)

    # Remove duplicates first (A1)
    meta = meta.drop_duplicates(subset=['Audio_Song'], keep='first').reset_index(drop=True)
    av = av.drop_duplicates(subset=['Audio_Song'], keep='first').reset_index(drop=True)

    # Split train/test using official test_songs.csv
    test_ids = set(test['Audio_Song'].unique())
    train_meta = meta[~meta['Audio_Song'].isin(test_ids)].reset_index(drop=True)
    test_meta = meta[meta['Audio_Song'].isin(test_ids)].reset_index(drop=True)
    train_av = av[~av['Audio_Song'].isin(test_ids)].reset_index(drop=True)
    test_av = av[av['Audio_Song'].isin(test_ids)].reset_index(drop=True)

    train = pd.merge(train_meta, train_av, on=['Audio_Song', 'Lyric_Song'], how='left')
    test = pd.merge(test_meta, test_av, on=['Audio_Song', 'Lyric_Song'], how='left')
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


def duration_ms_only(series: pd.Series) -> pd.Series:
    """C2 alone: millisecond values (> 5000 s) -> seconds. No other rule."""
    s = pd.to_numeric(series, errors="coerce")
    return s.mask(s > MS_UPPER_BOUND, s / 1000.0)


def duration_minutes_only(series: pd.Series) -> pd.Series:
    """C3 alone: minute values (0 < v < 15 s) -> seconds. No other rule."""
    s = pd.to_numeric(series, errors="coerce")
    m = (s > 0) & (s < MINUTES_UPPER)
    return s.mask(m, s * 60.0)


def align_years(actual_year: pd.Series, lowest_year: pd.Series) -> pd.Series:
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
    d["Duration_Clean"] = clean_duration(d["Duration"])            # C1+C2+C3
    d["ActualYear_Clean"] = clean_actual_year(d["ActualYear"])     # C4
    d["LowestYear_Parsed"] = parse_mixed_dates(d["LowestYear"])    # C5
    d = align_anachronisms(d)                                      # C6
    return d


# ============================================================
# NESTED CV RUNNER (all fitting happens inside the fold)
# ============================================================

def run_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
           treatment: str, label: str) -> dict:
    """Run nested CV for one condition and return a flat result dict."""
    print(f"\n--- {label} (treatment={treatment}) ---")
    print(f"  Samples: {X.shape[0]}, Features: {X.shape[1]}, "
          f"Unique artists: {len(np.unique(groups))}")

    pipe_factory = lambda: build_treatment_pipeline(treatment)
    res = nested_cv_evaluation(pipe_factory, X, y, groups)

    best = res["best_params_per_fold"].iloc[-1]
    return {
        "label": label,
        "pipeline_treatment": treatment,
        "macro_f1_mean": res["macro_f1"][0],
        "macro_f1_std": res["macro_f1"][1],
        "accuracy_mean": res["accuracy"][0] * 100,
        "accuracy_std": res["accuracy"][1] * 100,
        "best_k": int(best["knn__n_neighbors"]),
        "best_metric": best["knn__metric"],
        "best_weights": best["knn__weights"],
        "n_tracks_used": int(len(y)),
        "fold_f1": res["fold_f1"],
        "fold_acc": res["fold_acc"],
    }


def paired_diff(a: dict, b: dict) -> dict:
    """Fold-by-fold difference b - a (aligned outer folds).

    Returns mean/std of the per-fold differences for macro-F1 and
    accuracy (percentage points), plus the 'real' verdict: a
    difference is real only when |mean| > std of the difference.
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


def strip_arrays(r: dict) -> dict:
    """Remove numpy arrays so the dict can be written to CSV/JSON."""
    out = {k: v for k, v in r.items() if k not in ("fold_f1", "fold_acc")}
    return out


# ============================================================
# MAIN EXPERIMENT (Section 9.1): 4 cumulative conditions
# ============================================================

def run_main_experiment(train: pd.DataFrame) -> list:
    y = train["Quadrant"].to_numpy()
    groups = train["Artist"].apply(normalize_text).to_numpy()
    base = build_cleaned_columns(train)

    results = []

    # (a) Raw: raw numeric columns as read; median imputer in pipeline only.
    print("\n" + "=" * 60)
    print("CONDITION (a): RAW")
    print("=" * 60)
    Xa = to_numeric_matrix(train, RAW_FEATURES)
    res_a = run_cv(Xa, y, groups, "raw", "(a) Raw")
    res_a["features_used"] = ", ".join(RAW_FEATURES)
    res_a["stage"] = "Raw"
    results.append(res_a)

    # (b) Cleaned: same 4 logical columns, corrections applied. No
    # imputation feature: the imputer stays in the pipeline, identical
    # to (a). (b) - (a) isolates the correction effect.
    print("\n" + "=" * 60)
    print("CONDITION (b): CLEANED")
    print("=" * 60)
    Xb = to_numeric_matrix(base, CLEANED_FEATURES)
    res_b = run_cv(Xb, y, groups, "raw", "(b) Cleaned")
    res_b["features_used"] = ", ".join(CLEANED_FEATURES)
    res_b["stage"] = "Cleaned"
    results.append(res_b)

    # (c) Cleaned + Imputed: (b)'s matrix + fit-independent per-column
    # missingness indicators (Duration_is_missing family) that document
    # the MNAR mechanism of the imputation performed inside the pipeline.
    print("\n" + "=" * 60)
    print("CONDITION (c): CLEANED + IMPUTED (missingness indicators)")
    print("=" * 60)
    ind_b, indcols_b = missing_indicators(Xb, CLEANED_FEATURES)
    res_c = run_cv(np.hstack([Xb, ind_b]), y, groups, "raw",
                   "(c) Cleaned + Imputed")
    res_c["features_used"] = ", ".join(CLEANED_FEATURES + indcols_b)
    res_c["stage"] = "Cleaned + Imputed"
    results.append(res_c)

    # (d) Cleaned + Imputed + Scaled: (c)'s matrix, scaler in the pipeline.
    print("\n" + "=" * 60)
    print("CONDITION (d): CLEANED + IMPUTED + SCALED")
    print("=" * 60)
    res_d = run_cv(np.hstack([Xb, ind_b]), y, groups, "scaled",
                   "(d) Cleaned + Imputed + Scaled")
    res_d["features_used"] = ", ".join(CLEANED_FEATURES + indcols_b)
    res_d["stage"] = "Cleaned + Imputed + Scaled"
    results.append(res_d)

    # Paired differences vs the previous step (fold-by-fold).
    for i, res in enumerate(results):
        if i == 0:
            res.update({k: np.nan for k in
                        ("f1_diff_mean", "f1_diff_std", "acc_diff_mean",
                         "acc_diff_std", "f1_diff_sig", "acc_diff_sig")})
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
    CORRECTED Duration_Clean, so imputed values are on the correct scale.
    Both are already run in the main experiment; the paired difference
    b - a (fold-by-fold) is the ordering effect. The infeasible pair
    'scaled -> imputed' is documented in the report: StandardScaler
    rejects NaN, so the imputer must precede the scaler.

    Illustrative medians (computed on the full train partition, for
    exposition only — the evaluation itself is the paired CV):
      raw median of Duration vs cleaned median of Duration_Clean.
    """
    raw_dur = pd.to_numeric(train["Duration"], errors="coerce")
    clean_dur = clean_duration(train["Duration"])
    medians = {
        "raw_duration_median": float(raw_dur.median()),
        "cleaned_duration_median": float(clean_dur.median()),
        "n_sentinel_or_ms_values_in_raw": int(
            raw_dur.isin(list(SENTINEL_VALUES)).sum()
            + (raw_dur > MS_UPPER_BOUND).sum()),
        "n_raw_nan": int(raw_dur.isna().sum()),
        "n_cleaned_nan": int(clean_dur.isna().sum()),
    }

    a, b = main_results[0], main_results[1]
    diff = paired_diff(a, b)
    ordering = {
        "case": "impute-then-clean vs clean-then-impute (Duration sentinels/ms)",
        "impute_then_clean": strip_arrays(a),   # condition (a)
        "clean_then_impute": strip_arrays(b),   # condition (b)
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

def run_per_defect_family_analysis(train: pd.DataFrame,
                                   baseline_cv: dict) -> list:
    """Each family applies ONLY its single rule to the same 4 logical
    columns; the CV run is identical for every row (same outer folds),
    so differences vs the baseline are paired fold-by-fold."""
    y = train["Quadrant"].to_numpy()
    groups = train["Artist"].apply(normalize_text).to_numpy()
    base = build_cleaned_columns(train)

    results = []
    diff_keys = ("f1_diff_mean", "f1_diff_std", "acc_diff_mean",
                 "acc_diff_std", "f1_diff_sig", "acc_diff_sig")

    # Row 0 reuses the baseline CV run passed in (single run, no re-run).
    base_row = dict(baseline_cv)
    base_row["label"] = "(0) Baseline"
    base_row["features_used"] = ", ".join(RAW_FEATURES)
    base_row["defect_family"] = "Baseline (A1 only)"
    base_row.update({k: np.nan for k in diff_keys})
    results.append(base_row)

    def add(label, family, cols, df=None, treatment="raw", note=None,
            diff_vs=None):
        frame = train if df is None else df
        X = to_numeric_matrix(frame, cols)
        res = run_cv(X, y, groups, treatment, family)
        res["features_used"] = ", ".join(cols)
        res["defect_family"] = family
        if note:
            res["note"] = note
        if diff_vs is None:
            res.update({k: np.nan for k in diff_keys})
        else:
            res.update(paired_diff(diff_vs, res))
        results.append(res)

    print("\n" + "=" * 60)
    print("FAMILY C1: DURATION SENTINELS (-1, 0, 9999 -> NaN)")
    print("=" * 60)
    add("(1) C1", "C1: Duration Sentinels",
        ["Duration_Clean", "ActualYear", "LowestYear", "Relevance"],
        df=base, diff_vs=baseline_cv)

    print("\n" + "=" * 60)
    print("FAMILY C2: DURATION MILLISECONDS (> 5000 -> /1000)")
    print("=" * 60)
    d2 = train.copy()
    d2["Duration_ms"] = duration_ms_only(train["Duration"])
    add("(2) C2", "C2: Duration Milliseconds",
        ["Duration_ms", "ActualYear", "LowestYear", "Relevance"],
        df=d2, diff_vs=baseline_cv)

    print("\n" + "=" * 60)
    print("FAMILY C3: DURATION MINUTES (0 < v < 15 -> *60)")
    print("=" * 60)
    d3 = train.copy()
    d3["Duration_min"] = duration_minutes_only(train["Duration"])
    add("(3) C3", "C3: Duration Minutes",
        ["Duration_min", "ActualYear", "LowestYear", "Relevance"],
        df=d3, diff_vs=baseline_cv)

    print("\n" + "=" * 60)
    print("FAMILY C4: FUTURE YEARS / 9999 -> NaN")
    print("=" * 60)
    add("(4) C4", "C4: Future Years / 9999",
        ["Duration", "ActualYear_Clean", "LowestYear", "Relevance"],
        df=base, diff_vs=baseline_cv)

    print("\n" + "=" * 60)
    print("FAMILY C5: MIXED-DATE PARSING (LowestYear)")
    print("=" * 60)
    add("(5) C5", "C5: Year Parsing",
        ["Duration", "ActualYear", "LowestYear_Parsed", "Relevance"],
        df=base, diff_vs=baseline_cv)

    print("\n" + "=" * 60)
    print("FAMILY C6: ANACHRONISMS (ActualYear := LowestYear, only rule)")
    print("=" * 60)
    d6 = train.copy()
    d6["ActualYear_Aligned"] = align_years(train["ActualYear"],
                                           train["LowestYear"])
    add("(6) C6", "C6: Anachronisms",
        ["Duration", "ActualYear_Aligned", "LowestYear", "Relevance"],
        df=d6, diff_vs=baseline_cv,
        note="alignment uses clean_actual_year + parse_mixed_dates as "
             "inputs (dependency on C4/C5); no clean_physical_temporal")

    # C7, F, H do not touch the 4 numeric columns -> n/a rows.
    print("\n" + "=" * 60)
    print("FAMILIES C7 / F / H: no effect on the 4 numeric columns (n/a)")
    print("=" * 60)
    for name, desc in (("C7: Tag/Weight Mismatches",
                        "touches Genres/Moods/Themes/Styles tag-weight pairs, "
                        "not the 4 numeric columns"),
                       ("F: Drop Low-Value Columns",
                        "drops num_Genres, num_MoodsAll, AllMusic Extraction "
                        "Date, Sample — not the 4 numeric columns"),
                       ("H: Outliers (Audit Only)",
                        "audit only; no rows or values changed")):
        results.append({
            "label": name.split(":")[0],
            "defect_family": name,
            "pipeline_treatment": "n/a",
            "macro_f1_mean": np.nan, "macro_f1_std": np.nan,
            "accuracy_mean": np.nan, "accuracy_std": np.nan,
            "best_k": np.nan, "best_metric": "n/a", "best_weights": "n/a",
            "n_tracks_used": np.nan,
            "features_used": "n/a (não afeta estas colunas)",
            "note": desc,
            "f1_diff_mean": np.nan, "f1_diff_std": np.nan,
            "acc_diff_mean": np.nan, "acc_diff_std": np.nan,
            "f1_diff_sig": "n/a", "acc_diff_sig": "n/a",
        })

    print("\n" + "=" * 60)
    print("FULL CLEANING (all C* + F; C7/F/H are no-ops on the 4 columns)")
    print("=" * 60)
    add("(7) Full", "Full Cleaning (All C* + F)", CLEANED_FEATURES,
        df=base, diff_vs=baseline_cv,
        note="identical matrix to main condition (b) 'Cleaned'")

    for i, res in enumerate(results):
        res["row_order"] = i

    return results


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
    assert len(train) == 914, f"Expected 914 training tracks, got {len(train)}"
    assert len(test) == 409, f"Expected 409 test tracks, got {len(test)}"

    # ---- Main experiment: 4 cumulative conditions (9.1) ----
    main_results = run_main_experiment(train)

    # ---- Ordering case (9.3): impute-then-clean vs clean-then-impute ----
    ordering = run_ordering_case(train, main_results)
    main_results[0]["ordering_note"] = "impute-then-clean (raw medians contaminated)"
    main_results[1]["ordering_note"] = "clean-then-impute (cleaned medians)"

    # ---- Per-defect-family analysis (9.4) ----
    baseline_cv = run_cv(
        to_numeric_matrix(train, RAW_FEATURES),
        train["Quadrant"].to_numpy(),
        train["Artist"].apply(normalize_text).to_numpy(),
        "raw", "BASELINE (families reference)")
    family_results = run_per_defect_family_analysis(train, baseline_cv)

    # ---- SAVE RESULTS ----
    df_main = pd.DataFrame([strip_arrays(r) for r in main_results])
    df_family = pd.DataFrame([strip_arrays(r) for r in family_results])

    df_ordering = pd.DataFrame([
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
            "f1_diff_mean": np.nan, "f1_diff_std": np.nan,
            "acc_diff_mean": np.nan, "acc_diff_std": np.nan,
            "f1_diff_sig": "—", "acc_diff_sig": "—",
            "note": "raw Duration median = "
                    f"{ordering['medians_full_train_illustrative']['raw_duration_median']}, "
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
            **{k: ordering["paired_diff_clean_minus_impute"][k]
               for k in ("f1_diff_mean", "f1_diff_std",
                         "acc_diff_mean", "acc_diff_std",
                         "f1_diff_sig", "acc_diff_sig")},
            "note": "cleaned Duration median = "
                    f"{ordering['medians_full_train_illustrative']['cleaned_duration_median']}, "
                    "imputation on the corrected scale; "
                    + ordering["scaled_then_imputed"],
        },
    ])

    df_all = pd.concat([
        df_main.assign(table="main"),
        df_family.assign(table="families"),
        df_ordering.assign(table="ordering"),
    ])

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
        "ordering_case": ordering,
        "grid_size": len(K_GRID) * len(METRIC_GRID) * len(WEIGHT_GRID),
        "grid": {"k": K_GRID, "metric": METRIC_GRID, "weights": WEIGHT_GRID},
        "cv_strategy": "nested CV: outer 5-fold GroupKFold + inner 5-fold "
                       "GroupKFold, groups = normalize_text(Artist), seed 42",
        "random_state": 42,
        "primary_metric": "macro-F1",
        "secondary_metric": "accuracy",
        "paired_diff_rule": "fold-by-fold difference (aligned outer folds); "
                             "'real' iff |mean| > std of the difference, "
                             "otherwise 'within noise'",
        "leakage_notes": [
            "median imputer and (optional) scaler are fitted INSIDE each fold "
            "(inside the sklearn Pipeline)",
            "no pre-CV fit_imputation/apply_imputation calls",
            "missingness indicators are fit-independent (NaN -> 1 of the "
            "feature matrix itself)",
            "test partition (409 tracks) never used for fitting, tuning or "
            "imputation",
        ],
        "n_training_tracks": 914,
        "n_test_tracks": 409,
    }
    json_path = RESULTS_DIR / "preprocessing_impact_detailed.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2, default=str)
    print(f"Detailed results saved to {json_path}")

    # ---- SUMMARIES ----
    print("\n" + "=" * 70)
    print("SUMMARY: MAIN (4 cumulative conditions)")
    print("=" * 70)
    cols = ["stage", "macro_f1_mean", "macro_f1_std", "f1_diff_mean",
            "f1_diff_std", "f1_diff_sig", "accuracy_mean", "acc_diff_mean",
            "acc_diff_sig", "best_k", "best_metric", "best_weights"]
    print(df_main[cols].to_string(index=False))

    print("\n" + "=" * 70)
    print("SUMMARY: ORDERING CASE (9.3)")
    print("=" * 70)
    print(df_ordering[["condition", "macro_f1_mean", "f1_diff_mean",
                       "f1_diff_std", "f1_diff_sig"]].to_string(index=False))
    med = ordering["medians_full_train_illustrative"]
    print(f"  Raw Duration median (contaminated): {med['raw_duration_median']}")
    print(f"  Cleaned Duration median:            {med['cleaned_duration_median']}")

    print("\n" + "=" * 70)
    print("SUMMARY: DEFECT FAMILIES (9.4)")
    print("=" * 70)
    cols = ["defect_family", "macro_f1_mean", "macro_f1_std",
            "f1_diff_mean", "f1_diff_std", "f1_diff_sig", "accuracy_mean",
            "best_k", "best_metric", "best_weights"]
    print(df_family[cols].to_string(index=False))

    print("\n" + "=" * 70)
    print("EXPERIMENT 2 COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
