"""
Shared utility functions for the ECAC Music Emotion Recognition project.

This module consolidates common functionality used across multiple scripts
to ensure consistency and avoid code duplication.
"""
import re
import unicodedata
from typing import Optional
import numpy as np
import pandas as pd


def normalize_artist(s: Optional[str]) -> str:
    """
    Canonical artist name normalization for GroupKFold fold assignment.

    This is the SINGLE canonical normalization function used throughout
    the project. It replaces the multiple `normalize_text` implementations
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


def normalize_text_general(s: Optional[str]) -> str:
    """
    General text normalization (less aggressive than normalize_artist).

    Used for general text cleaning where some word boundaries should be preserved.
    Keeps spaces but removes punctuation.

    Args:
        s: Input string (or None)

    Returns:
        Normalized string with preserved word boundaries
    """
    if not isinstance(s, str):
        return ""
    s_norm = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("utf-8")
    # Remove punctuation but keep spaces
    s_clean = re.sub(r"[^\w\s]", "", s_norm)
    # Collapse whitespace
    s_clean = re.sub(r"\s+", " ", s_clean).strip().lower()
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
    return f1_score(y_true, y_pred, average='macro', zero_division=0)


def ensure_dir(path) -> None:
    """Ensure directory exists (Path.mkdir with parents=True, exist_ok=True)."""
    from pathlib import Path
    Path(path).mkdir(parents=True, exist_ok=True)


def load_parquet_safe(path, **kwargs) -> pd.DataFrame:
    """Load parquet file with error handling."""
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Parquet file not found: {p}")
    return pd.read_parquet(p, **kwargs)


def save_json(data, path) -> None:
    """Save data as JSON with UTF-8 encoding."""
    from pathlib import Path
    import json
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=str, ensure_ascii=False)


def load_json(path) -> dict:
    """Load JSON file with UTF-8 encoding."""
    from pathlib import Path
    import json
    with open(Path(path), 'r', encoding='utf-8') as f:
        return json.load(f)


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def print_subsection(title: str) -> None:
    """Print a formatted subsection header."""
    print(f"\n--- {title} ---")


def format_duration(seconds: float) -> str:
    """Format duration in human-readable form."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"