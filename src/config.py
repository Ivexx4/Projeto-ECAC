"""
Centralized configuration for the ECAC Music Emotion Recognition project.

All paths, constants, and hyperparameters are defined here to ensure
consistency across the entire pipeline.
"""

from pathlib import Path

# ============================================================
# ROOT DIRECTORY
# ============================================================
ROOT = Path(__file__).resolve().parents[1]

# ============================================================
# DATA DIRECTORIES
# ============================================================
# Raw data (as provided by the dataset)
# Raw data (as provided by the dataset)
RAW_DIR = ROOT / "dataset" / "build" / "MERGE_ECAC"
RAW_MERGE_ECAC = RAW_DIR / "merge_ecac"
RAW_MERGE_ORIGINAL = RAW_DIR / "merge_original"
TRUTH_DIR = RAW_DIR / "truth"

# Cleaned / processed data
CLEAN_DIR = ROOT / "data" / "clean"

# Media files (audio, lyrics, album covers)
MEDIA_BASE = ROOT / "dataset" / "dataset"
AUDIO_DIR = MEDIA_BASE / "audio"
LYRICS_DIR = MEDIA_BASE / "lyrics"
COVERS_DIR = MEDIA_BASE / "album_covers"

# Extracted features (output of ecac_extractors)
FEATURES_DIR = ROOT / "results" / "features"

# Results and outputs
RESULTS_DIR = ROOT / "results"

# Report directory
REPORT_DIR = ROOT / "report"
REPORT_TABLES_DIR = REPORT_DIR / "tables"
REPORT_SECTIONS_DIR = REPORT_DIR / "sections"

# ============================================================
# RAW DATA FILES
# ============================================================
METADATA_CSV = RAW_MERGE_ECAC / "metadata.csv"
AV_VALUES_CSV = RAW_MERGE_ECAC / "av_values.csv"
TEST_SONGS_CSV = RAW_MERGE_ECAC / "test_songs.csv"
ORIGINAL_METADATA_CSV = RAW_MERGE_ORIGINAL / "metadata.csv"

# ============================================================
# CLEANED DATA FILES
# ============================================================
CLEAN_DATASET_CSV = CLEAN_DIR / "clean_dataset.csv"
TRAIN_CLEANED_PARQUET = CLEAN_DIR / "train_cleaned.parquet"
TEST_CLEANED_PARQUET = CLEAN_DIR / "test_cleaned.parquet"
TRAIN_MODELING_PARQUET = CLEAN_DIR / "train_modeling.parquet"
TEST_MODELING_PARQUET = CLEAN_DIR / "test_modeling.parquet"

# ============================================================
# FEATURE EXTRACTION OUTPUT FILES
# ============================================================
AUDIO_FEATURES_CSV = FEATURES_DIR / "audio_panns.csv"
LYRICS_FEATURES_CSV = FEATURES_DIR / "lyrics_sbert.csv"
COVERS_FEATURES_CSV = FEATURES_DIR / "covers_resnet50.csv"

# ============================================================
# PROCESSED FEATURES
# ============================================================
PROCESSED_DIR = ROOT / "data" / "processed"
ENGINEERED_FEATURES_CSV = PROCESSED_DIR / "engineered_features.csv"

# ============================================================
# RESULTS FILES
# ============================================================
CLEANING_REPORT_JSON = RESULTS_DIR / "cleaning_report.json"
EXPERIMENT1_CV_COMPARISON_CSV = RESULTS_DIR / "experiment1_cv_comparison.csv"
EXPERIMENT1_DETAILED_JSON = RESULTS_DIR / "experiment1_detailed.json"
EXPERIMENT2_4_CV_CSV = RESULTS_DIR / "experiment2_4_cv.csv"
EXPERIMENT2_4_SUMMARY_JSON = RESULTS_DIR / "experiment2_4_summary.json"
EXPERIMENT5_TRANSFORM_SUMMARY_JSON = RESULTS_DIR / "experiment5_transform_summary.json"

# ============================================================
# REPORT LATEX TABLE FILES
# ============================================================
TAB_CLEANING_AUDIT_TEX = REPORT_TABLES_DIR / "tab_cleaning_audit.tex"
TAB_PREPROCESSING_IMPACT_MAIN_TEX = (
    REPORT_TABLES_DIR / "tab_preprocessing_impact_main.tex"
)
TAB_PREPROCESSING_IMPACT_ORDERING_TEX = (
    REPORT_TABLES_DIR / "tab_preprocessing_impact_ordering.tex"
)
TAB_PREPROCESSING_IMPACT_FAMILIES_TEX = (
    REPORT_TABLES_DIR / "tab_preprocessing_impact_families.tex"
)
TAB_EXPERIMENT5_TRANSFORM_SUMMARY_TEX = (
    REPORT_TABLES_DIR / "tab_experiment5_transform_summary.tex"
)

# ============================================================
# THRESHOLDS & CONSTANTS (from Section 4)
# ============================================================
# Duration cleaning
MS_UPPER_BOUND = 5000  # duration > 5000 s is stored in milliseconds
MINUTES_UPPER = 15  # 0 < duration < 15 s is stored in minutes

# Year cleaning
FUTURE_YEAR_MAX = 2026  # release years above the current study window
SENTINEL_VALUES = (-1.0, 0.0, 9999.0)

# Cover aspect ratio
COVER_SQUARE_TOL = 0.05  # aspect ratio within [0.95, 1.05] is treated as square

# Outlier detection
KMEANS_K = 4
DBSCAN_MINPTS = 5
DBSCAN_EPS = 1.35
TUKEY_IQR = 1.5
ZSCORE_MAX = 3.0
MODZ_MAX = 3.5

# Column role classification (from Section 2.1)
IDENTIFIER_COLS = [
    "Audio_Song",
    "Lyric_Song",
    "AllMusic Id",
    "Title",
    "Artist",
    "AppearancesTrackIDs",
    "AppearancesAlbumIDs",
    "SampleURL",
]
ALLMUSIC_ID_COL = "AllMusic Id"
LEAKAGE_COLS = ["Arousal", "Valence", "MoodsAll", "Moods"]

# ============================================================
# MODELING CONSTANTS
# ============================================================
TARGET_COL = "Quadrant"
ARTIST_COL = "Artist"
RANDOM_STATE = 42

# Parallelism for GridSearchCV. Capped instead of -1 because on Windows
# joblib spawns one process per core (~20 here); on a memory-constrained
# machine the OS kills a worker mid-run ("worker process ... unexpectedly
# terminated"). 4 keeps the search parallel without oversubscribing RAM.
CV_JOBS = 2

# Hyperparameter grid (shared across all experiments)
K_GRID = list(range(1, 32, 2))  # odd k from 1 to 31 (16 values)
METRIC_GRID = ["euclidean", "manhattan"]
WEIGHT_GRID = ["uniform", "distance"]

PARAM_GRID = {
    "knn__n_neighbors": K_GRID,
    "knn__metric": METRIC_GRID,
    "knn__weights": WEIGHT_GRID,
}

# Expected data split sizes
EXPECTED_TRAIN_SIZE = 914
EXPECTED_TEST_SIZE = 409

# ============================================================
# PRE-TRAINED EXTRACTOR CONFIGURATION
# ============================================================
# Audio: PANNs CNN14
AUDIO_SAMPLE_RATE = 32000
AUDIO_WINDOW_SECONDS = 10.0
AUDIO_DIMENSION = 2048
AUDIO_CHECKPOINT_NAME = "Cnn14_mAP=0.431.pth"
AUDIO_CHECKPOINT_URL = (
    "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
)

# Lyrics: all-MiniLM-L6-v2
LYRICS_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LYRICS_DIMENSION = 384

# Covers: ResNet-50 IMAGENET1K_V2
COVERS_DIMENSION = 2048

# ============================================================
# FEATURE SETS
# ============================================================
# FS0: metadata baseline (Relevance, Duration_Clean, missing flag)
# FS1: FS0 + audio (PANNs CNN14, 2048 dims)
# FS2: FS1 + lyrics (all-MiniLM-L6-v2, 384 dims)
# FS3: FS2 + covers (ResNet-50, 2048 dims)

BASE_FEATURE_COLS = ["Relevance", "Duration_Clean"]
BASE_FEATURE_DIM = 3  # Relevance, Duration_Clean, Duration_is_missing

# Experiment 2 feature sets (Section 9)
RAW_FEATURES = ["Duration", "ActualYear", "LowestYear", "Relevance"]
CLEANED_FEATURES = [
    "Duration_Clean",
    "ActualYear_Clean",
    "LowestYear_Parsed",
    "Relevance",
]

# ============================================================
# TREATMENTS
# ============================================================
# T0: raw     - median imputation only
# T1: scaled  - median imputation + StandardScaler
# T2: pca     - T1 + PCA (95% variance)
# T3: lda     - T1 + LDA (C-1 = 3 components)

TREATMENTS = ["raw", "scaled", "pca", "lda"]


# ============================================================
# UTILITY FUNCTIONS
# ============================================================
def ensure_dirs():
    """Create all required output directories."""
    for d in [
        CLEAN_DIR,
        PROCESSED_DIR,
        RESULTS_DIR,
        FEATURES_DIR,
        REPORT_TABLES_DIR,
        REPORT_SECTIONS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def get_feature_set_name(fs: int) -> str:
    """Get human-readable name for feature set."""
    names = {
        0: "FS0 metadata",
        1: "FS1 +audio",
        2: "FS2 +lyrics",
        3: "FS3 +covers",
    }
    return names.get(fs, f"FS{fs}")


def get_treatment_name(treatment: str) -> str:
    """Get human-readable name for treatment."""
    names = {
        "raw": "Raw (imputer only)",
        "scaled": "Scaled (imputer + StandardScaler)",
        "pca": "PCA (95% variance)",
        "lda": "LDA (3 components)",
    }
    return names.get(treatment, treatment)
