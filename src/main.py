#!/usr/bin/env python3
"""
ECAC Music Emotion Recognition — Main Orchestration Script
===========================================================

Runs the complete experimental pipeline in the correct order:

1. Data Cleaning (Section 4)           -> results/cleaning_report.json, clean data files
2. Experiment 1: Validation Protocol   -> results/experiment1_cv_comparison.csv (Section 8)
3. Experiment 2: Effect of Preprocessing -> results/preprocessing_impact*.csv (Section 9)
4. Experiments 2-4: Pre-trained Features -> results/experiment2_4_cv.csv (Section 10)
5. Experiment 5: Feature Selection & Transformation -> results/experiment5_*.csv (Section 11)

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

from config import ensure_dirs, ROOT, RESULTS_DIR


def run_step(name: str, module_name: str, func_name: str = "main"):
    """Import and run a step, reporting timing."""
    print(f"\n{'='*70}")
    print(f"STEP: {name}")
    print(f"{'='*70}")
    t0 = time.time()
    try:
        module = __import__(module_name)
        getattr(module, func_name)()
        print(f"\n✓ {name} completed in {time.time() - t0:.0f} s")
        return True
    except Exception as e:
        print(f"\n✗ {name} FAILED: {e}")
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

    # Define all steps in order
    steps = [
        ("Data Cleaning (Section 4)", "cleaning"),
        ("Experiment 1: Validation Protocol (Section 8)", "validation_protocol_experiment"),
        ("Experiment 2: Effect of Preprocessing (Section 9)", "preprocessing_impact_experiment"),
        ("Experiments 2-4: Pre-trained Features (Section 10)", "pretrained_features_experiment"),
        ("Experiment 5: Feature Selection & Transformation (Section 11)", "feature_selection_experiment"),
    ]

    results = {}
    for name, module in steps:
        results[name] = run_step(name, module)

    # Summary
    print("\n" + "=" * 70)
    print("PIPELINE SUMMARY")
    print("=" * 70)
    all_ok = True
    for name, ok in results.items():
        status = "✓ OK" if ok else "✗ FAILED"
        print(f"  {status}: {name}")
        if not ok:
            all_ok = False

    print(f"\nTotal elapsed: {time.time() - t_start:.0f} s")
    print(f"Results in: {RESULTS_DIR}")

    if not all_ok:
        print("\n⚠ Some steps failed. Check output above for details.")
        sys.exit(1)
    else:
        print("\n✓ All steps completed successfully.")


if __name__ == "__main__":
    main()