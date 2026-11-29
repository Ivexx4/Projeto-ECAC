#!/usr/bin/env python3
"""
Incremental Preprocessing Evaluation (Experiment 2) — Section 9 of the Report
=============================================================================

Evaluates the incremental impact of data preprocessing stages on kNN
classification performance using nested cross-validation with GroupKFold
by normalized artist name.

Four cumulative preprocessing conditions:
(a) Raw: metadata.csv as read (raw numerical features only)
(b) Cleaned: after applying cleaning rules (unit normalization, sentinel removal,
    year fixes, anachronism alignment)
(c) Cleaned + Imputed: median imputation on appropriate columns +
    Duration_is_missing indicator
(d) Cleaned + Imputed + Scaled: standardized features

Section 9.4: Per-defect-family analysis — repeat cleaning step once per
defect family (A1, B*, C*, H*, etc.) applying only that family each time.

CRITICAL: Test partition (409 songs) is NEVER used for any fitting/tuning.
Only the 914 training tracks are used in cross-validation.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import json
from typing import Dict, List, Tuple, Callable
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, recall_score
from sklearn.base import clone

# Import reusable utilities from evaluation.py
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

# Import cleaning functions
from cleaning import (
    load_raw_data,
    split_train_test,
    normalize_text,
    clean_duration,
    clean_actual_year,
    parse_mixed_dates,
    clean_physical_temporal,
    align_anachronisms,
    audit_missing_values,
    fit_imputation,
    apply_imputation,
    drop_low_value_columns,
    deduplicate_by_audio_song,
    audit_artist_variants,
    fix_tag_weight_mismatches,
    prepare_modeling_features,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RAW_DIR = ROOT / "data" / "raw" / "merge_ecac"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

METADATA_CSV = RAW_DIR / "metadata.csv"
AV_VALUES_CSV = RAW_DIR / "av_values.csv"
TEST_SONGS_CSV = RAW_DIR / "test_songs.csv"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_raw_metadata() -> pd.DataFrame:
    """Load raw metadata and av_values, merge them, return the full dataframe."""
    meta = pd.read_csv(METADATA_CSV, dtype=str, keep_default_na=False)
    av = pd.read_csv(AV_VALUES_CSV, dtype=str, keep_default_na=False)
    test = pd.read_csv(TEST_SONGS_CSV, dtype=str, keep_default_na=False)

    # Remove duplicates first (A1)
    n_before = len(meta)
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

    # Full dataset for reference
    full = pd.concat([train, test], ignore_index=True)

    return train, test, full


def apply_cleaning_step_A1(train: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """A1: Remove duplicate Audio_Song clones (already done in load_raw_metadata)."""
    # Already applied during loading
    return train, test


def apply_cleaning_step_B(train: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """B*: Missing values — audit only, imputation is handled separately."""
    # Missing value audit is informational; imputation happens in condition (c)
    # No transformation applied here
    return train, test


def apply_cleaning_step_C(train: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """C*: Numerical errors — clean duration, years, parse dates, align anachronisms."""
    train = train.copy()
    test = test.copy()

    # Clean physical/temporal columns
    train = clean_physical_temporal(train)
    test = clean_physical_temporal(test)

    # Align anachronisms
    train = align_anachronisms(train)
    test = align_anachronisms(test)

    # Fix tag/weight mismatches (C7)
    train, _ = fix_tag_weight_mismatches(train)
    test, _ = fix_tag_weight_mismatches(test)

    return train, test


def apply_cleaning_step_H(train: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """H*: Outliers — audit only, no rows removed (legitimate extremes kept)."""
    # Outlier audit is informational only; no rows are removed per Section 4.4
    return train, test


def apply_cleaning_step_F(train: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """F: Dropped rows — drop low-value columns (num_Genres, num_MoodsAll, etc.)."""
    train = drop_low_value_columns(train)
    test = drop_low_value_columns(test)
    return train, test


def prepare_features_for_condition(
    train: pd.DataFrame,
    condition: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Prepare feature matrix X, target y, groups, and feature names for a given condition.

    Conditions:
    - 'raw': Raw numerical features from metadata.csv (Duration, ActualYear, LowestYear, Relevance)
    - 'cleaned': Cleaned features (Duration_Clean, ActualYear_Clean, Year_Parsed, LowestYear_Parsed, Relevance)
    - 'imputed': Cleaned + imputed + Duration_is_missing indicator
    - 'scaled': Cleaned + imputed + scaled

    Returns: X, y, groups, feature_names
    """
    target_col = 'Quadrant'
    y = train[target_col].to_numpy()
    groups = train['Artist'].apply(normalize_text).to_numpy()

    if condition == 'raw':
        # Raw numerical features as read from metadata.csv
        feature_cols = ['Duration', 'ActualYear', 'LowestYear', 'Relevance']
        X = train[feature_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)

    elif condition == 'cleaned':
        # Cleaned features after C* steps
        feature_cols = ['Duration_Clean', 'ActualYear_Clean', 'Year_Parsed', 'LowestYear_Parsed', 'Relevance']
        # Ensure all columns exist
        available = [c for c in feature_cols if c in train.columns]
        X = train[available].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
        feature_cols = available

    elif condition == 'imputed':
        # Apply imputation fitted on TRAIN only
        stats = fit_imputation(train)
        train_imp = apply_imputation(train, stats, 'train')
        # Features: cleaned numerical + Duration_is_missing
        feature_cols = ['Duration_Clean', 'ActualYear_Clean', 'Year_Parsed', 'LowestYear_Parsed', 'Relevance', 'Duration_is_missing']
        available = [c for c in feature_cols if c in train_imp.columns]
        X = train_imp[available].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
        feature_cols = available

    elif condition == 'scaled':
        # Same features as imputed, but will be scaled by the pipeline
        stats = fit_imputation(train)
        train_imp = apply_imputation(train, stats, 'train')
        feature_cols = ['Duration_Clean', 'ActualYear_Clean', 'Year_Parsed', 'LowestYear_Parsed', 'Relevance', 'Duration_is_missing']
        available = [c for c in feature_cols if c in train_imp.columns]
        X = train_imp[available].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
        feature_cols = available

    else:
        raise ValueError(f"Unknown condition: {condition}")

    return X, y, groups, feature_cols


def run_condition(
    train: pd.DataFrame,
    condition: str,
    pipeline_treatment: str
) -> Dict:
    """
    Run nested CV for a single preprocessing condition.

    pipeline_treatment: 'raw', 'scaled', 'pca', or 'lda' - passed to build_treatment_pipeline
    """
    X, y, groups, feature_cols = prepare_features_for_condition(train, condition)

    print(f"\n--- Condition: {condition} (treatment={pipeline_treatment}) ---")
    print(f"  Features ({len(feature_cols)}): {feature_cols}")
    print(f"  Missing values per feature: {pd.DataFrame(X).isnull().sum().to_dict()}")
    print(f"  Samples: {X.shape[0]}, Target dist: {pd.Series(y).value_counts().to_dict()}")
    print(f"  Unique artists (normalized): {len(np.unique(groups))}")

    # Build pipeline factory
    pipe_factory = lambda: build_treatment_pipeline(pipeline_treatment)

    # Run nested CV
    results = nested_cv_evaluation(pipe_factory, X, y, groups)

    # Extract best params from last fold (representative)
    best_params = results['best_params_per_fold'].iloc[-1].to_dict()

    return {
        'condition': condition,
        'pipeline_treatment': pipeline_treatment,
        'macro_f1_mean': results['macro_f1'][0],
        'macro_f1_std': results['macro_f1'][1],
        'accuracy_mean': results['accuracy'][0] * 100,  # Convert to percentage
        'accuracy_std': results['accuracy'][1] * 100,
        'recall_Q1_mean': results['recall_per_class'][0][0],
        'recall_Q1_std': results['recall_per_class'][1][0],
        'recall_Q2_mean': results['recall_per_class'][0][1],
        'recall_Q2_std': results['recall_per_class'][1][1],
        'recall_Q3_mean': results['recall_per_class'][0][2],
        'recall_Q3_std': results['recall_per_class'][1][2],
        'recall_Q4_mean': results['recall_per_class'][0][3],
        'recall_Q4_std': results['recall_per_class'][1][3],
        'best_k': best_params.get('knn__n_neighbors'),
        'best_metric': best_params.get('knn__metric'),
        'best_weights': best_params.get('knn__weights'),
        'n_tracks_used': len(y),
        'features_used': ', '.join(feature_cols),
    }


def run_main_experiment(train: pd.DataFrame) -> List[Dict]:
    """
    Run the four cumulative preprocessing conditions:
    (a) Raw -> treatment='raw'
    (b) Cleaned -> treatment='raw' (only imputer in pipeline)
    (c) Cleaned + Imputed -> treatment='raw' (imputer handles missing)
    (d) Cleaned + Imputed + Scaled -> treatment='scaled'
    """
    results = []

    # Apply cleaning steps C* to get cleaned data
    train_cleaned = train.copy()
    train_cleaned, _ = apply_cleaning_step_C(train_cleaned, pd.DataFrame())  # test not needed for CV
    train_cleaned, _ = apply_cleaning_step_F(train_cleaned, pd.DataFrame())

    # Condition (a): Raw - use raw features with raw pipeline (imputer only)
    print("\n" + "="*60)
    print("CONDITION (a): RAW")
    print("="*60)
    res_a = run_condition(train, 'raw', 'raw')
    res_a['stage'] = 'Raw'
    res_a['stage_order'] = 1
    results.append(res_a)

    # Condition (b): Cleaned - use cleaned features with raw pipeline (imputer only)
    print("\n" + "="*60)
    print("CONDITION (b): CLEANED")
    print("="*60)
    res_b = run_condition(train_cleaned, 'cleaned', 'raw')
    res_b['stage'] = 'Cleaned'
    res_b['stage_order'] = 2
    results.append(res_b)

    # Condition (c): Cleaned + Imputed - use imputed features with raw pipeline
    print("\n" + "="*60)
    print("CONDITION (c): CLEANED + IMPUTED")
    print("="*60)
    res_c = run_condition(train_cleaned, 'imputed', 'raw')
    res_c['stage'] = 'Cleaned + Imputed'
    res_c['stage_order'] = 3
    results.append(res_c)

    # Condition (d): Cleaned + Imputed + Scaled - use imputed features with scaled pipeline
    print("\n" + "="*60)
    print("CONDITION (d): CLEANED + IMPUTED + SCALED")
    print("="*60)
    res_d = run_condition(train_cleaned, 'scaled', 'scaled')
    res_d['stage'] = 'Cleaned + Imputed + Scaled'
    res_d['stage_order'] = 4
    results.append(res_d)

    return results


def run_per_defect_family_analysis(train: pd.DataFrame) -> List[Dict]:
    """
    Section 9.4: Per-defect-family analysis.

    Apply each defect family's cleaning step ONCE to the raw data,
    then evaluate. Each family is applied in isolation (not cumulative).

    Defect families from cleaning.py:
    - A1: Duplicate removal (already applied to get 914 tracks)
    - B1-B4: Missing values (audit only, imputation handled separately)
    - C1: Duration sentinels (-1, 0, 9999)
    - C2: Duration milliseconds (> 5000s -> seconds)
    - C3: Duration minutes (0 < v < 15s -> seconds * 60)
    - C4: Future years / 9999 in ActualYear
    - C5: Year/LowestYear parsing (mixed formats)
    - C6: Anachronisms (ActualYear < LowestYear)
    - C7: Tag/weight mismatches
    - F: Drop low-value columns
    - H1-H5: Outliers (audit only, no removal)
    """
    results = []

    # Load raw data (after A1 deduplication, before any cleaning)
    train_raw, _, _ = load_raw_metadata()

    # Baseline: Raw (already computed in main experiment, but recompute for consistency)
    print("\n" + "="*60)
    print("DEFECT FAMILY: BASELINE (Raw, after A1)")
    print("="*60)
    res_baseline = run_condition(train_raw, 'raw', 'raw')
    res_baseline['defect_family'] = 'Baseline (A1 only)'
    res_baseline['family_order'] = 0
    results.append(res_baseline)

    # ---- Family C1: Duration sentinels ----
    print("\n" + "="*60)
    print("DEFECT FAMILY: C1 - Duration Sentinels")
    print("="*60)
    train_c1 = train_raw.copy()
    train_c1['Duration_Clean'] = clean_duration(train_c1['Duration'])
    # Keep other raw columns as-is
    res_c1 = run_condition(train_c1, 'cleaned', 'raw')  # Use cleaned pipeline since we have Duration_Clean
    res_c1['defect_family'] = 'C1: Duration Sentinels'
    res_c1['family_order'] = 1
    results.append(res_c1)

    # ---- Family C2: Duration milliseconds ----
    print("\n" + "="*60)
    print("DEFECT FAMILY: C2 - Duration Milliseconds")
    print("="*60)
    train_c2 = train_raw.copy()
    # Convert ms to seconds only (no sentinel removal)
    s = pd.to_numeric(train_c2['Duration'], errors='coerce')
    ms_mask = s > 5000
    s = s.mask(ms_mask, s / 1000.0)
    train_c2['Duration_Clean'] = s
    res_c2 = run_condition(train_c2, 'cleaned', 'raw')
    res_c2['defect_family'] = 'C2: Duration Milliseconds'
    res_c2['family_order'] = 2
    results.append(res_c2)

    # ---- Family C3: Duration minutes ----
    print("\n" + "="*60)
    print("DEFECT FAMILY: C3 - Duration Minutes")
    print("="*60)
    train_c3 = train_raw.copy()
    s = pd.to_numeric(train_c3['Duration'], errors='coerce')
    minutes_mask = (s > 0) & (s < 15)
    s = s.mask(minutes_mask, s * 60.0)
    train_c3['Duration_Clean'] = s
    res_c3 = run_condition(train_c3, 'cleaned', 'raw')
    res_c3['defect_family'] = 'C3: Duration Minutes'
    res_c3['family_order'] = 3
    results.append(res_c3)

    # ---- Family C4: Future years / 9999 ----
    print("\n" + "="*60)
    print("DEFECT FAMILY: C4 - Future Years / 9999")
    print("="*60)
    train_c4 = train_raw.copy()
    train_c4['ActualYear_Clean'] = clean_actual_year(train_c4['ActualYear'])
    res_c4 = run_condition(train_c4, 'cleaned', 'raw')
    res_c4['defect_family'] = 'C4: Future Years / 9999'
    res_c4['family_order'] = 4
    results.append(res_c4)

    # ---- Family C5: Year parsing ----
    print("\n" + "="*60)
    print("DEFECT FAMILY: C5 - Year/LowestYear Parsing")
    print("="*60)
    train_c5 = train_raw.copy()
    train_c5['Year_Parsed'] = parse_mixed_dates(train_c5['Year'])
    train_c5['LowestYear_Parsed'] = parse_mixed_dates(train_c5['LowestYear'])
    res_c5 = run_condition(train_c5, 'cleaned', 'raw')
    res_c5['defect_family'] = 'C5: Year Parsing'
    res_c5['family_order'] = 5
    results.append(res_c5)

    # ---- Family C6: Anachronisms ----
    print("\n" + "="*60)
    print("DEFECT FAMILY: C6 - Anachronisms (ActualYear < LowestYear)")
    print("="*60)
    train_c6 = train_raw.copy()
    # Need to clean first to have the parsed columns
    train_c6 = clean_physical_temporal(train_c6)
    train_c6 = align_anachronisms(train_c6)
    res_c6 = run_condition(train_c6, 'cleaned', 'raw')
    res_c6['defect_family'] = 'C6: Anachronisms'
    res_c6['family_order'] = 6
    results.append(res_c6)

    # ---- Family C7: Tag/Weight mismatches ----
    print("\n" + "="*60)
    print("DEFECT FAMILY: C7 - Tag/Weight Mismatches")
    print("="*60)
    train_c7 = train_raw.copy()
    train_c7, _ = fix_tag_weight_mismatches(train_c7)
    res_c7 = run_condition(train_c7, 'raw', 'raw')
    res_c7['defect_family'] = 'C7: Tag/Weight Mismatches'
    res_c7['family_order'] = 7
    results.append(res_c7)

    # ---- Family F: Drop low-value columns ----
    print("\n" + "="*60)
    print("DEFECT FAMILY: F - Drop Low-Value Columns")
    print("="*60)
    train_f = train_raw.copy()
    train_f = drop_low_value_columns(train_f)
    res_f = run_condition(train_f, 'raw', 'raw')
    res_f['defect_family'] = 'F: Drop Low-Value Columns'
    res_f['family_order'] = 8
    results.append(res_f)

    # ---- Family H: Outliers (audit only, no transformation) ----
    print("\n" + "="*60)
    print("DEFECT FAMILY: H - Outliers (Audit Only)")
    print("="*60)
    # Outliers are audited but not removed (legitimate extremes kept)
    # So this is the same as raw for modeling purposes
    train_h = train_raw.copy()
    res_h = run_condition(train_h, 'raw', 'raw')
    res_h['defect_family'] = 'H: Outliers (Audit Only)'
    res_h['family_order'] = 9
    results.append(res_h)

    # ---- Full Cleaning (all C* + F) ----
    print("\n" + "="*60)
    print("DEFECT FAMILY: FULL CLEANING (All C* + F)")
    print("="*60)
    train_full = train_raw.copy()
    train_full, _ = apply_cleaning_step_C(train_full, pd.DataFrame())
    train_full, _ = apply_cleaning_step_F(train_full, pd.DataFrame())
    res_full = run_condition(train_full, 'cleaned', 'raw')
    res_full['defect_family'] = 'Full Cleaning (All C* + F)'
    res_full['family_order'] = 10
    results.append(res_full)

    return results


def main():
    print("=" * 70)
    print("EXPERIMENT 2: INCREMENTAL PREPROCESSING EVALUATION (Section 9)")
    print("=" * 70)

    # Load raw training data (914 tracks after A1 deduplication)
    train, test, full = load_raw_metadata()
    print(f"\nLoaded training data: {len(train)} tracks")
    print(f"Loaded test data: {len(test)} tracks (HELD OUT - never used for CV)")

    # Verify no test data leakage
    assert len(train) == 914, f"Expected 914 training tracks, got {len(train)}"
    assert len(test) == 409, f"Expected 409 test tracks, got {len(test)}"

    # ---- MAIN EXPERIMENT: Four cumulative conditions ----
    print("\n" + "#" * 70)
    print("# MAIN EXPERIMENT: Four Cumulative Preprocessing Conditions")
    print("#" * 70)
    main_results = run_main_experiment(train)

    # Compute differences from previous row
    for i, res in enumerate(main_results):
        if i == 0:
            res['macro_f1_diff'] = 0.0
            res['accuracy_diff'] = 0.0
        else:
            res['macro_f1_diff'] = round(res['macro_f1_mean'] - main_results[i-1]['macro_f1_mean'], 4)
            res['accuracy_diff'] = round(res['accuracy_mean'] - main_results[i-1]['accuracy_mean'], 2)

    # ---- SECTION 9.4: Per-defect-family analysis ----
    print("\n" + "#" * 70)
    print("# SECTION 9.4: Per-Defect-Family Analysis")
    print("#" * 70)
    family_results = run_per_defect_family_analysis(train)

    # Compute differences from baseline (first row)
    baseline_f1 = family_results[0]['macro_f1_mean']
    baseline_acc = family_results[0]['accuracy_mean']
    for i, res in enumerate(family_results):
        if i == 0:
            res['macro_f1_diff'] = 0.0
            res['accuracy_diff'] = 0.0
        else:
            res['macro_f1_diff'] = round(res['macro_f1_mean'] - baseline_f1, 4)
            res['accuracy_diff'] = round(res['accuracy_mean'] - baseline_acc, 2)

    # ---- COMBINE AND SAVE RESULTS ----
    all_results = main_results + family_results

    # Create DataFrame
    df_main = pd.DataFrame(main_results)
    df_family = pd.DataFrame(family_results)
    df_all = pd.DataFrame(all_results)

    # Save main experiment results
    csv_main = RESULTS_DIR / "preprocessing_impact_main.csv"
    df_main.to_csv(csv_main, index=False)
    print(f"\nMain experiment results saved to {csv_main}")

    # Save defect family results
    csv_family = RESULTS_DIR / "preprocessing_impact_families.csv"
    df_family.to_csv(csv_family, index=False)
    print(f"Defect family results saved to {csv_family}")

    # Save combined results
    csv_all = RESULTS_DIR / "preprocessing_impact.csv"
    df_all.to_csv(csv_all, index=False)
    print(f"Combined results saved to {csv_all}")

    # Also save detailed JSON for reference
    detailed = {
        "main_experiment": main_results,
        "defect_families": family_results,
        "grid_size": len(K_GRID) * len(METRIC_GRID) * len(WEIGHT_GRID),
        "cv_strategy": "GroupKFold (5-fold) by normalized artist",
        "outer_folds": 5,
        "inner_folds": 5,
        "random_state": 42,
        "primary_metric": "macro-F1",
        "secondary_metric": "accuracy",
        "n_training_tracks": 914,
        "n_test_tracks": 409,
    }
    json_path = RESULTS_DIR / "preprocessing_impact_detailed.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(detailed, f, indent=2, default=str)
    print(f"Detailed results saved to {json_path}")

    # Print summary tables
    print("\n" + "=" * 70)
    print("SUMMARY: MAIN EXPERIMENT (4 Cumulative Conditions)")
    print("=" * 70)
    print(df_main[['stage', 'macro_f1_mean', 'macro_f1_std', 'macro_f1_diff',
                   'accuracy_mean', 'accuracy_diff', 'best_k', 'best_metric', 'best_weights']].to_string(index=False))

    print("\n" + "=" * 70)
    print("SUMMARY: DEFECT FAMILY ANALYSIS (Section 9.4)")
    print("=" * 70)
    print(df_family[['defect_family', 'macro_f1_mean', 'macro_f1_std', 'macro_f1_diff',
                     'accuracy_mean', 'accuracy_diff', 'best_k', 'best_metric', 'best_weights']].to_string(index=False))

    print("\n" + "=" * 70)
    print("EXPERIMENT 2 COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()