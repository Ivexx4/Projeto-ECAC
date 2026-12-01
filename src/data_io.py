"""
Data Input/Output utilities for the ECAC Music Emotion Recognition project.
"""
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Set
from config import (
    CLEAN_DATASET_CSV, ORIGINAL_METADATA_CSV, TEST_SONGS_CSV,
    AUDIO_FEATURES_CSV, LYRICS_FEATURES_CSV, COVERS_FEATURES_CSV,
    ENGINEERED_FEATURES_CSV, ALLMUSIC_ID_COL,
    EXPECTED_TRAIN_SIZE, EXPECTED_TEST_SIZE,
    TRUTH_DIR
)
from utils import normalize_artist

def load_raw_metadata() -> pd.DataFrame:
    """Load the original metadata CSV (the bridge table)."""
    return pd.read_csv(ORIGINAL_METADATA_CSV)

def load_clean_dataset() -> pd.DataFrame:
    """Load the cleaned ECAC dataset CSV."""
    return pd.read_csv(CLEAN_DATASET_CSV)

def load_test_songs() -> pd.Series:
    """Load the official list of test song IDs."""
    return pd.read_csv(TEST_SONGS_CSV)["Audio_Song"]

def load_modeling_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
    a_to_mt = (orig[["Audio_Song", ALLMUSIC_ID_COL]]
               .dropna(subset=[ALLMUSIC_ID_COL])
               .drop_duplicates("Audio_Song")
               .set_index("Audio_Song")[ALLMUSIC_ID_COL])

    # Load official test set (mixes A-format and MT-format IDs)
    raw_test = load_test_songs()
    test_ids = {str(v) for v in raw_test.map(
        lambda v: v if str(v).startswith("MT") else a_to_mt.get(v, v))}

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

def load_truth_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the audit record (truth_rows and truth_cells)."""
    tr = pd.read_csv(TRUTH_DIR / "truth_rows.csv", dtype=str)
    tc = pd.read_csv(TRUTH_DIR / "truth_cells.csv", dtype=str)
    return tr, tc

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
