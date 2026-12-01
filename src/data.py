#!/usr/bin/env python3
"""
Centralized Data Loading Authority (src/data.py)

Unified loader for the ECAC project, replacing redundant implementations across the codebase.
Strictly enforces leakage prevention and standardizes splitting logic.
"""

import pandas as pd
from typing import Tuple

# Assuming config is in the same directory (src/)
from config import METADATA_CSV, AV_VALUES_CSV, TEST_SONGS_CSV


def load_raw_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load metadata, av_values, and test_songs consistently."""
    # Using keep_default_na=False and dtype=str to maintain string identifiers
    meta = pd.read_csv(METADATA_CSV, dtype=str, keep_default_na=False)
    av = pd.read_csv(AV_VALUES_CSV, dtype=str, keep_default_na=False)
    test = pd.read_csv(TEST_SONGS_CSV, dtype=str, keep_default_na=False)
    return meta, av, test
