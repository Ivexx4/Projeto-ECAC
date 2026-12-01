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
15. Generate All Required Results              -> results/required_*.csv, report/tables/
16. Generate Section 4 Figures                 -> report/figures/elbow_wcss.png, knn_dist_dbscan.png,
                                                   cover_dimensions.png, dist_audio_duration.png

All experiments honor the project's methodological constraints:
- GroupKFold 5-fold CV by normalized artist name
- Nested CV for hyperparameter selection (k∈{1,3,...,31} × {euclidean,manhattan} × {uniform,distance})
- Frozen pre-trained feature extractors (PANNs CNN14, all-MiniLM-L6-v2, ResNet-50)
- Leakage prevention: Arousal/Valence/Moods excluded, nothing fitted on test partition
- Test partition (409 tracks) frozen until Section 14

Usage:
    python src/main.py
"""

import os
# Set BLAS thread environment variables to prevent contention on Windows
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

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


def run_step(name: str, module_name: str, func_name: str = "main") -> bool:
    """Import and run a step, reporting timing. Returns True on success, False on failure."""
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

    # Step 1-5: Initial analysis & data cleaning
    early_steps = [
        ("EDA (Sections 2-3)", "eda_analysis", "main"),
        ("Data Cleaning (Section 4)", "cleaning", "main"),
        ("Audit: Duplicates (Section 4.1)", "audit_duplicates", "run_duplicate_audit"),
        ("Audit: Detailed Duplicates (Section 4.1)", "detailed_duplicate_audit", "compute_hashes_detailed"),
        ("Class Distribution (Section 5)", "class_distribution", "main"),
    ]

    results = {}
    for name, module, func in early_steps:
        ok = run_step(name, module, func)
        results[name] = ok
        if not ok:
            print(f"\nPipeline stopped at failed step: {name}")
            break

    # Feature generation/extraction (skipped if output files already exist)
    if all(results.values()):
        ok_eng = run_engineered_features()
        results["Engineered Features (Section 10.1)"] = ok_eng
        if not ok_eng:
            print("\nPipeline stopped at failed step: Engineered Features (Section 10.1)")

    if all(results.values()):
        ok_ext = run_extraction()
        results["Feature Extraction (Section 10.2)"] = ok_ext
        if not ok_ext:
            print("\nPipeline stopped at failed step: Feature Extraction (Section 10.2)")

    # Downstream experiments and results generation
    late_steps = [
        ("Cleaning Evaluation (Section 6)", "cleaning_evaluation", "main"),
        ("The Classifier & Baseline (Section 7)", "the_classifier", "main"),
        ("Experiment 1: Validation Protocol (Section 8)", "validation_protocol_experiment", "main"),
        ("Experiment 2: Effect of Preprocessing (Section 9)", "preprocessing_impact_experiment", "main"),
        ("Experiments 2-4: Pre-trained Features (Section 10)", "pretrained_features_experiment", "main"),
        ("Experiment 5: Feature Selection & Transformation (Section 11)", "feature_selection_experiment", "main"),
        ("Tag Encoding Experiment (Section 10.5)", "tag_encoding_experiment", "main"),
        ("Generate All Required Results", "generate_all_required_results", "main"),
        ("Generate Section 4 Figures", "generate_section4_figures", "main"),
    ]

    if all(results.values()):
        for name, module, func in late_steps:
            ok = run_step(name, module, func)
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