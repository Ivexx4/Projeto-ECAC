#!/usr/bin/env python3
"""
ECAC Music Emotion Recognition — Main Orchestration Script
===========================================================

Runs the complete experimental pipeline in the correct dependency order:

1. EDA (Sections 2-3)                    -> results/eda*, report tables/figures
2. Data Cleaning (Section 4)             -> results/cleaning_report.json, clean data files
3. Class Distribution (Section 5)        -> results/class_distribution*, report table
4. Engineered Features (Section 10.1)    -> data/processed/engineered_features.csv
5. Feature Extraction (Section 10.2)     -> results/features/*.csv (skipped if present)
6. Cleaning Evaluation (Section 6)       -> results/cleaning_evaluation_stats.csv
7. The Classifier & Baseline (Section 7) -> results/classifier_stats.json
8. Experiment 1: Validation Protocol     -> results/experiment1_cv_comparison.csv (Section 8)
9. Experiment 2: Effect of Preprocessing -> results/preprocessing_impact*.csv (Section 9)
10. Experiments 2-4: Pre-trained Features-> results/experiment2_4_cv.csv (Section 10)
11. Experiment 5: Selection & Transform  -> results/experiment5_*.csv (Section 11)

All experiments honor the project's methodological constraints:
- GroupKFold 5-fold CV by normalized artist name
- Nested CV for hyperparameter selection (k∈{1,3,...,31} × {euclidean,manhattan} × {uniform,distance})
- Frozen pre-trained feature extractors (PANNs CNN14, all-MiniLM-L6-v2, ResNet-50)
- Leakage prevention: Arousal/Valence/Moods excluded, nothing fitted on test partition
- Test partition (409 tracks) frozen until Section 14

Usage:
    python src/main.py
"""

from pathlib import Path
import sys
import time

# Ensure src is on path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import (
    ensure_dirs, ROOT, RESULTS_DIR,
    AUDIO_FEATURES_CSV, LYRICS_FEATURES_CSV, COVERS_FEATURES_CSV,
    ENGINEERED_FEATURES_CSV, MEDIA_BASE,
)

# The three pre-trained feature CSVs that gate the (slow) extraction step
EXTRACTION_OUTPUTS = [AUDIO_FEATURES_CSV, LYRICS_FEATURES_CSV, COVERS_FEATURES_CSV]


def run_step(name: str, module_name: str, func_name: str = "main"):
    """Import and run a step, reporting timing."""
    print(f"\n{'='*70}")
    print(f"STEP: {name}")
    print(f"{'='*70}")
    t0 = time.time()
    try:
        module = __import__(module_name)
        getattr(module, func_name)()
        print(f"\n[OK] {name} completed in {time.time() - t0:.0f} s")
        return True
    except Exception as e:
        print(f"\n[FAILED] {name}: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_engineered_features() -> bool:
    """Run hand-crafted feature extraction (Section 10.1) unless the output
    CSV already exists. The step iterates over ~1300 media files and takes
    ~25 minutes, so it is skipped when its output is already on disk."""
    print(f"\n{'='*70}")
    print(f"STEP: Engineered Features (Section 10.1)")
    print(f"{'='*70}")

    if ENGINEERED_FEATURES_CSV.is_file():
        print(f"[skip] {ENGINEERED_FEATURES_CSV.relative_to(ROOT)} already exists — skipping engineered feature extraction")
        return True

    t0 = time.time()
    try:
        module = __import__("engineered_features")
        module.main()
        print(f"\n[OK] Engineered Features completed in {time.time() - t0:.0f} s")
        return True
    except Exception as e:
        print(f"\n[FAILED] Engineered Features: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_extraction() -> bool:
    """Run the pre-trained feature extractors (Section 10.2) unless all three
    output CSVs already exist. Extraction is the slowest step of the whole
    pipeline (model download + per-file embedding), so it is skipped when the
    frozen representations are already on disk."""
    print(f"\n{'='*70}")
    print(f"STEP: Feature Extraction (Section 10.2)")
    print(f"{'='*70}")

    missing = [p for p in EXTRACTION_OUTPUTS if not p.is_file()]
    if not missing:
        print("All pre-trained feature files already exist — skipping extraction:")
        for p in EXTRACTION_OUTPUTS:
            print(f"  [skip] {p.relative_to(ROOT)}")
        return True

    # Make sure the media tree is present before attempting extraction
    if not MEDIA_BASE.is_dir():
        print(f"[ERROR] media base directory not found: {MEDIA_BASE}")
        print("Pre-trained feature extraction requires the dataset folder "
              "dataset/dataset/{audio,lyrics,album_covers}.")
        return False

    t0 = time.time()
    try:
        from ecac_extractors.cli import main as extractor_main
        rc = extractor_main([
            "extract",
            "--media", str(MEDIA_BASE),
            "--out", str(RESULTS_DIR / "features"),
            "--domains", "audio", "lyrics", "covers",
        ])
        if rc:
            print(f"\n[FAILED] extractor CLI returned exit code {rc}")
            return False
        print(f"\n[OK] Feature Extraction completed in {time.time() - t0:.0f} s")
        return True
    except Exception as e:
        print(f"\n[FAILED] Feature Extraction: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    t_start = time.time()
    ensure_dirs()

    print("=" * 70)
    print("ECAC MUSIC EMOTION RECOGNITION — FULL PIPELINE")
    print("=" * 70)
    print(f"Root directory: {ROOT}")
    print(f"Results directory: {RESULTS_DIR}")

    # Define all steps in dependency order
    steps = [
        ("EDA (Sections 2-3)", "eda_analysis"),
        ("Data Cleaning (Section 4)", "cleaning"),
        ("Audit: Duplicates (Section 4.1)", "audit_duplicates", "run_duplicate_audit"),
        ("Audit: Detailed Duplicates (Section 4.1)", "detailed_duplicate_audit", "compute_hashes_detailed"),
        ("Class Distribution (Section 5)", "class_distribution"),
    ]

    results = {}
    for name, module in steps:
        results[name] = run_step(name, module)

    # These steps are skipped if their output already exists
    results["Engineered Features (Section 10.1)"] = run_engineered_features()
    results["Feature Extraction (Section 10.2)"] = run_extraction()

    # Remaining stages depend on the cleaned data and the feature files
    remaining = [
        ("Cleaning Evaluation (Section 6)", "cleaning_evaluation"),
        ("The Classifier & Baseline (Section 7)", "the_classifier"),
        ("Experiment 1: Validation Protocol (Section 8)", "validation_protocol_experiment"),
        ("Experiment 2: Effect of Preprocessing (Section 9)", "preprocessing_impact_experiment"),
        ("Experiments 2-4: Pre-trained Features (Section 10)", "pretrained_features_experiment"),
        ("Experiment 5: Feature Selection & Transformation (Section 11)", "feature_selection_experiment"),
    ]
    for name, module in remaining:
        results[name] = run_step(name, module)

    # Summary
    print("\n" + "=" * 70)
    print("PIPELINE SUMMARY")
    print("=" * 70)
    all_ok = True
    for name, ok in results.items():
        status = "[OK]" if ok else "[FAILED]"
        print(f"  {status}: {name}")
        if not ok:
            all_ok = False

    print(f"\nTotal elapsed: {time.time() - t_start:.0f} s")
    print(f"Results in: {RESULTS_DIR}")

    if not all_ok:
        print("\nWARNING: Some steps failed. Check output above for details.")
        sys.exit(1)
    else:
        print("\nAll steps completed successfully.")


if __name__ == "__main__":
    main()