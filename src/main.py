#!/usr/bin/env python3
"""
ECAC Music Emotion Recognition — Main Orchestration Script
===========================================================

Runs the complete experimental pipeline in the correct dependency order:

1. EDA (Sections 2-3)                          -> results/eda*, report tables/figures
2. Data Cleaning (Section 4)                   -> results/cleaning_report.json, clean data files
3. Audit: Duplicates (Section 4.1)             -> results/duplicate_audit.json
4. Audit: Detailed Duplicates (Section 4.1)    -> results/detailed_duplicate_audit.json
5. Class Distribution (Section 5)              -> results/class_distribution*, report table
6. Engineered Features (Section 10.1)          -> data/processed/engineered_features.csv
7. Feature Extraction (Section 10.2)           -> results/features/*.csv (skipped if present)
8. Cleaning Evaluation (Section 6)             -> results/cleaning_evaluation_stats.csv
9. The Classifier & Baseline (Section 7)       -> results/classifier_stats.json
10. Experiment 1: Validation Protocol (Sec 8)  -> results/experiment1_cv_comparison.csv
11. Experiment 2: Effect of Preprocessing      -> results/preprocessing_impact*.csv (Sec 9)
12. Experiments 2-4: Pre-trained Features      -> results/experiment2_4_cv.csv (Sec 10)
13. Experiment 5: Selection & Transformation   -> results/experiment5_*.csv (Sec 11)
14. Tag Encoding Experiment (Section 10.5)     -> results/tag_encoding_*.csv
15. Experiments 3-4: Representation vs Treatment -> results/section12_*.csv (Sec 12)
16. Class Balancing Experiment (Section 13)     -> results/section13_*.csv
17. Generate All Required Results              -> results/required_*.csv, report/tables/
18. Generate Section 4 Figures                 -> report/figures/elbow_wcss.png, knn_dist_dbscan.png,
                                                   cover_dimensions.png, dist_audio_duration.png
19. Final model and one-time test evaluation   -> results/section14_*.json/csv, report/tables/
20. Model interpretation (Section 15)          -> results/section15_*.csv/json, report figures/tables

All experiments honor the project's methodological constraints:
- GroupKFold 5-fold CV by normalized artist name
- Nested CV for hyperparameter selection (k∈{1,3,...,31} × {euclidean,manhattan} × {uniform,distance})
- Frozen pre-trained feature extractors (PANNs CNN14, all-MiniLM-L6-v2, ResNet-50)
- Leakage prevention: Arousal/Valence/Moods excluded, nothing fitted on test partition
- Test targets and evaluation metrics frozen until Section 14; Section 3.5 reads
  only test track IDs and artist names for the prescribed overlap audit

Usage:
    python src/main.py
"""

import os

# Set BLAS thread environment variables to prevent contention on Windows
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import importlib
import sys
import time
from pathlib import Path

# Ensure src is on path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import (
    AUDIO_FEATURES_CSV,
    COVERS_FEATURES_CSV,
    ENGINEERED_FEATURES_CSV,
    LYRICS_FEATURES_CSV,
    MEDIA_BASE,
    RESULTS_DIR,
    ROOT,
    ensure_dirs,
)


# Compatibility shim: librosa 0.10+ made `size` keyword-only in pad_center,
# but torchlibrosa 0.0.2 calls it positionally. Patch at runtime before
# ecac_extractors is imported.
def _patch_librosa_pad_center():
    import librosa.util

    _original_pad_center = librosa.util.pad_center

    def _patched_pad_center(data, size, axis=-1, **kwargs):
        return _original_pad_center(data, size=size, axis=axis, **kwargs)

    librosa.util.pad_center = _patched_pad_center


_patch_librosa_pad_center()

# The three pre-trained feature CSVs that gate the (slow) extraction step
EXTRACTION_OUTPUTS = [AUDIO_FEATURES_CSV, LYRICS_FEATURES_CSV, COVERS_FEATURES_CSV]


def run_step(name: str, action) -> bool:
    """Run a pipeline step and report its timing and result."""
    print(f"\n{'=' * 70}")
    print(f"STEP: {name}")
    print(f"{'=' * 70}")
    t0 = time.time()
    try:
        if action() is False:
            print(f"\n[FAILED] {name}")
            return False
        print(f"\n[OK] {name} completed in {time.time() - t0:.0f} s")
        return True
    except Exception as e:
        print(f"\n[FAILED] {name}: {e}")
        import traceback

        traceback.print_exc()
        return False


def run_module(module_name: str, func_name: str = "main"):
    """Return a callable that imports and runs a module function."""

    def action():
        module = importlib.import_module(module_name)
        getattr(module, func_name)()

    return action


def run_sections_02_03() -> bool:
    """Run the data-understanding and exploratory-analysis sections in order."""
    run_module("section_02")()
    run_module("section_03")()
    return True


def run_engineered_features() -> bool:
    """Run hand-crafted feature extraction unless its output already exists."""
    if ENGINEERED_FEATURES_CSV.is_file():
        print(
            f"[skip] {ENGINEERED_FEATURES_CSV.relative_to(ROOT)} already exists — skipping engineered feature extraction"
        )
        return True
    run_module("section_10", "run_engineered_features")()
    return True


def run_extraction() -> bool:
    """Run pre-trained extractors unless all three output CSVs already exist."""
    missing = [p for p in EXTRACTION_OUTPUTS if not p.is_file()]
    if not missing:
        print("All pre-trained feature files already exist — skipping extraction:")
        for p in EXTRACTION_OUTPUTS:
            print(f"  [skip] {p.relative_to(ROOT)}")
        return True
    if not MEDIA_BASE.is_dir():
        print(f"[ERROR] media base directory not found: {MEDIA_BASE}")
        print(
            "Pre-trained feature extraction requires the dataset folder "
            "dataset/dataset/{audio,lyrics,album_covers}."
        )
        return False
    from ecac_extractors.cli import main as extractor_main

    rc = extractor_main(
        [
            "extract",
            "--media",
            str(MEDIA_BASE),
            "--out",
            str(RESULTS_DIR / "features"),
            "--domains",
            "audio",
            "lyrics",
            "covers",
        ]
    )
    if rc:
        raise RuntimeError(f"extractor CLI returned exit code {rc}")
    return True


# Unified single list of pipeline steps
STEPS = [
    ("1. EDA (Sections 2-3)", run_sections_02_03),
    ("2. Data Cleaning (Section 4)", run_module("section_04", "run_cleaning")),
    (
        "3. Audit: Duplicates (Section 4.1)",
        run_module("section_04", "run_duplicate_audit"),
    ),
    (
        "4. Audit: Detailed Duplicates (Section 4.1)",
        run_module("section_04", "compute_hashes_detailed"),
    ),
    ("5. Class Distribution (Section 5)", run_module("section_05")),
    ("6. Engineered Features (Section 10.1)", run_engineered_features),
    ("7. Feature Extraction (Section 10.2)", run_extraction),
    ("8. Cleaning Evaluation (Section 6)", run_module("section_06")),
    ("9. The Classifier & Baseline (Section 7)", run_module("section_07")),
    (
        "10. Experiment 1: Validation Protocol (Section 8)",
        run_module("section_08"),
    ),
    (
        "11. Experiment 2: Effect of Preprocessing (Section 9)",
        run_module("section_09"),
    ),
    (
        "12. Experiments 2-4: Pre-trained Features (Section 10)",
        run_module("section_10", "run_pretrained_features"),
    ),
    (
        "13. Experiment 5: Feature Selection & Transformation (Section 11)",
        run_module("section_11"),
    ),
    (
        "14. Tag Encoding Experiment (Section 10.5)",
        run_module("section_10", "run_tag_encoding"),
    ),
    (
        "15. Experiments 3-4: Representation vs Treatment (Section 12)",
        run_module("section_12"),
    ),
    (
        "16. Class Balancing Experiment (Section 13)",
        run_module("section_13"),
    ),
    (
        "17. Generate All Required Results",
        run_module("section_04", "generate_required_results"),
    ),
    (
        "18. Generate Section 4 Figures",
        run_module("section_04", "generate_section4_figures"),
    ),
    (
        "19. Final model and test evaluation (Section 14)",
        run_module("section_14"),
    ),
    (
        "20. Model interpretation (Section 15)",
        run_module("section_15"),
    ),
]


def main():
    t_start = time.time()
    ensure_dirs()

    print("=" * 70)
    print("ECAC MUSIC EMOTION RECOGNITION — FULL PIPELINE")
    print("=" * 70)
    print(f"Root directory: {ROOT}")
    print(f"Results directory: {RESULTS_DIR}")

    results = {}
    for name, action in STEPS:
        ok = run_step(name, action)
        results[name] = ok
        if not ok:
            print(f"\nPipeline stopped at failed step: {name}")
            break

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
        print("\nPipeline FAILED. Check output above for details.")
        sys.exit(1)
    else:
        print("\nAll steps completed successfully.")


if __name__ == "__main__":
    main()
