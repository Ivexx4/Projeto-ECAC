"""Shared configuration, data access, normalization, media, and experiment helpers."""

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

# ===== config helpers =====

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
QUADRANTS = ("Q1", "Q2", "Q3", "Q4")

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


# ===== utils helpers =====


def normalize_artist(s: Optional[str]) -> str:
    """
    Canonical artist name normalization for GroupKFold fold assignment.

    This is the SINGLE canonical normalization function used throughout
    the project. It replaces the previous multiple normalization implementations
    that existed in cleaning.py, validation_protocol_experiment.py, and
    pretrained_features_experiment.py.

    Normalization steps:
    1. Handle None/non-string input -> empty string
    2. Unicode NFKD normalization (decompose accents)
    3. Remove non-ASCII characters (encode to ASCII, ignore errors)
    4. Remove all non-alphanumeric characters (keep only a-z, 0-9)
    5. Convert to lowercase
    6. Collapse multiple spaces to single space, strip

    This matches the "Graphophonetic variants" canonicalization described
    in Section 4.1 of the report: lowercase, drop punctuation and
    internal whitespace.

    Args:
        s: Artist name string (or None)

    Returns:
        Normalized artist name string suitable for group-based splitting

    Examples:
        >>> normalize_artist("The Beatles")
        'thebeatles'
        >>> normalize_artist("Beyoncé")
        'beyonce'
        >>> normalize_artist("A. R. Rahman")
        'arrahman'
        >>> normalize_artist(None)
        ''
    """
    if not isinstance(s, str):
        return ""

    # NFKD normalization decomposes accented characters (é -> e + ´)
    s_norm = unicodedata.normalize("NFKD", s)
    # Encode to ASCII, ignoring non-convertible characters, then decode back
    s_ascii = s_norm.encode("ascii", "ignore").decode("utf-8")
    # Remove all non-alphanumeric characters (keep only a-z, 0-9)
    s_clean = re.sub(r"[^a-z0-9]+", "", s_ascii.lower())
    return s_clean


def normalize_title(s: Optional[str]) -> str:
    """
    Title normalization for duplicate detection.

    Simple normalization: lowercase and strip whitespace.
    Does NOT remove punctuation or collapse internal spaces, as title
    qualifiers (e.g., "Remastered", "Live") are meaningful for grouping.

    Args:
        s: Title string (or None)

    Returns:
        Normalized title string
    """
    if not isinstance(s, str):
        return ""
    return s.lower().strip()


def normalize_duplicate_title(s: Optional[str]) -> Optional[str]:
    """Lowercase a title and remove punctuation while preserving spaces."""
    if not isinstance(s, str):
        return s
    return re.sub(r"[^\w\s]", "", s.lower()).strip()


def macro_f1_score(y_true, y_pred) -> float:
    """
    Macro F1 score with zero_division=0.

    This is the standard scoring function used across all experiments.

    Args:
        y_true: True labels
        y_pred: Predicted labels

    Returns:
        Macro-averaged F1 score
    """
    from sklearn.metrics import f1_score

    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def save_json(data, path) -> None:
    """Save data as JSON with UTF-8 encoding."""
    import json
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str, ensure_ascii=False)


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ===== media_utils helpers =====

MISSING_MEDIA = "missing"


def find_media_file(base_dir: Path, song_id: str, extension: str) -> Path | None:
    """Find a song's media file in the first matching quadrant directory."""
    if not isinstance(song_id, str) or not song_id:
        return None

    for quadrant in QUADRANTS:
        path = base_dir / quadrant / f"{song_id}.{extension}"
        if path.is_file():
            return path
    return None


def get_lyrics_hash(lyric_song: str, missing: str = MISSING_MEDIA) -> str:
    path = find_media_file(LYRICS_DIR, lyric_song, "txt")
    return hashlib.md5(path.read_bytes()).hexdigest() if path else missing


def get_audio_file_size(audio_song: str, missing: int | None = 0) -> int | None:
    path = find_media_file(AUDIO_DIR, audio_song, "mp3")
    return path.stat().st_size if path else missing


# ===== data helpers =====

#!/usr/bin/env python3


# Assuming config is in the same directory (src/)


def load_raw_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load metadata, av_values, and test_songs consistently."""
    # Using keep_default_na=False and dtype=str to maintain string identifiers
    meta = pd.read_csv(METADATA_CSV, dtype=str, keep_default_na=False)
    av = pd.read_csv(AV_VALUES_CSV, dtype=str, keep_default_na=False)
    test = pd.read_csv(TEST_SONGS_CSV, dtype=str, keep_default_na=False)
    return meta, av, test


def load_ecac_partitions() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load deduplicated ECAC metadata and return train, test, and full partitions."""
    meta, av, test = load_raw_data()

    meta = meta.drop_duplicates(subset=["Audio_Song"], keep="first").reset_index(
        drop=True
    )
    av = av.drop_duplicates(subset=["Audio_Song"], keep="first").reset_index(drop=True)
    test_ids = set(test["Audio_Song"].unique())

    train_meta = meta[~meta["Audio_Song"].isin(test_ids)].reset_index(drop=True)
    test_meta = meta[meta["Audio_Song"].isin(test_ids)].reset_index(drop=True)
    train_av = av[~av["Audio_Song"].isin(test_ids)].reset_index(drop=True)
    test_av = av[av["Audio_Song"].isin(test_ids)].reset_index(drop=True)

    train = pd.merge(train_meta, train_av, on=["Audio_Song", "Lyric_Song"], how="left")
    test = pd.merge(test_meta, test_av, on=["Audio_Song", "Lyric_Song"], how="left")
    full = pd.concat([train, test], ignore_index=True)
    return train, test, full


def add_test_partition(
    meta: pd.DataFrame,
    test_ids: set,
) -> pd.DataFrame:
    """Return a copy of metadata labelled as train or test."""
    partition = meta["Audio_Song"].isin(test_ids).map({True: "test", False: "train"})
    return meta.assign(Partition=partition)


# ===== data_io helpers =====


def load_raw_metadata() -> pd.DataFrame:
    """Load the original metadata CSV (the bridge table)."""
    return pd.read_csv(ORIGINAL_METADATA_CSV)


def load_clean_dataset() -> pd.DataFrame:
    """Load the cleaned ECAC dataset CSV."""
    return pd.read_csv(CLEAN_DATASET_CSV)


def load_test_songs() -> pd.Series:
    """Load the official list of test song IDs."""
    return pd.read_csv(TEST_SONGS_CSV)["Audio_Song"]


def load_modeling_data() -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """
    Load and split the data into train/test sets and load deep feature blocks.

    Returns:
        train_df: Training set metadata (914 tracks)
        test_df: Test set metadata (409 tracks)
        audio_features: Deep audio features (indexed by Audio_Song)
        lyrics_features: Deep lyrics features (indexed by Lyric_Song)
        covers_features: Deep cover features (indexed by Audio_Song)
    """
    clean = load_clean_dataset()
    orig = load_raw_metadata()

    # Build A-format -> MT mapping from original metadata (bridge table)
    a_to_mt = (
        orig[["Audio_Song", ALLMUSIC_ID_COL]]
        .dropna(subset=[ALLMUSIC_ID_COL])
        .drop_duplicates("Audio_Song")
        .set_index("Audio_Song")[ALLMUSIC_ID_COL]
    )

    # Load official test set (mixes A-format and MT-format IDs)
    raw_test = load_test_songs()
    test_ids = {
        str(v)
        for v in raw_test.map(
            lambda v: v if str(v).startswith("MT") else a_to_mt.get(v, v)
        )
    }

    # Split using MT_id (AllMusic Id from cleaned data)
    clean["MT_id"] = clean[ALLMUSIC_ID_COL]
    train = clean[~clean["MT_id"].isin(test_ids)].copy()
    test = clean[clean["MT_id"].isin(test_ids)].copy()

    # Verify train/test split
    if len(train) != EXPECTED_TRAIN_SIZE:
        print(f"WARNING: Expected {EXPECTED_TRAIN_SIZE} train tracks, got {len(train)}")
    if len(test) != EXPECTED_TEST_SIZE:
        print(f"WARNING: Expected {EXPECTED_TEST_SIZE} test tracks, got {len(test)}")

    audio = pd.read_csv(AUDIO_FEATURES_CSV).set_index("Audio_Song")
    lyrics = pd.read_csv(LYRICS_FEATURES_CSV).set_index("Lyric_Song")
    covers = pd.read_csv(COVERS_FEATURES_CSV).set_index("Audio_Song")

    return train, test, audio, lyrics, covers


def load_engineered_features() -> pd.DataFrame:
    """Load the engineered features CSV."""
    return pd.read_csv(ENGINEERED_FEATURES_CSV)


def get_engineered_feature_cols(df: pd.DataFrame) -> list:
    """Get the list of feature columns from the engineered features DataFrame."""
    return [c for c in df.columns if c not in ("Audio_Song", "Lyric_Song", "Quadrant")]


def get_target_and_groups(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract target labels (Quadrant) and artist groups for CV.

    Returns:
        y: Target labels
        groups: Artist groups (normalized)
    """
    y = df["Quadrant"].to_numpy()
    groups = df["Artist"].apply(normalize_artist).to_numpy()
    return y, groups


def sanitize_features(X: np.ndarray) -> np.ndarray:
    """
    Float matrix with +-inf folded into NaN.

    Commonly used for engineered features where some descriptors might have inf values.
    """
    X = np.asarray(X, dtype=np.float64)
    return np.where(np.isfinite(X), X, np.nan)


# ===== experiment_utils helpers =====


def get_best_hyperparams(best_params_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Extract the most frequent best hyperparameters from a CV results DataFrame.
    """
    best_k = best_params_df["knn__n_neighbors"].mode()[0]
    best_metric = best_params_df["knn__metric"].mode()[0]
    best_weights = best_params_df["knn__weights"].mode()[0]
    return {"k": int(best_k), "metric": best_metric, "weights": best_weights}


def format_metrics_row(
    results: Dict[str, Any], extra_info: Dict[str, Any] = None
) -> Dict[str, Any]:
    """
    Format nested CV results into a flat dictionary for CSV output.

    Args:
        results: Dictionary from nested_cv_evaluation
        extra_info: Additional columns to add (e.g., feature_set, treatment)
    """
    macro_f1_mean, macro_f1_std = results["macro_f1"]
    acc_mean, acc_std = results["accuracy"]
    recall_mean, _ = results["recall_per_class"]
    best_params_df = results["best_params_per_fold"]

    best_hp = get_best_hyperparams(best_params_df)

    row = {
        "best_k": best_hp["k"],
        "best_metric": best_hp["metric"],
        "best_weights": best_hp["weights"],
        "macro_f1_mean": round(float(macro_f1_mean), 4),
        "macro_f1_std": round(float(macro_f1_std), 4),
        "accuracy_mean": round(float(acc_mean), 4),
        "accuracy_std": round(float(acc_std), 4),
        "recall_Q1": round(float(recall_mean[0]), 4),
        "recall_Q2": round(float(recall_mean[1]), 4),
        "recall_Q3": round(float(recall_mean[2]), 4),
        "recall_Q4": round(float(recall_mean[3]), 4),
    }

    if extra_info:
        # Put extra_info at the beginning
        full_row = extra_info.copy()
        full_row.update(row)
        return full_row

    return row
