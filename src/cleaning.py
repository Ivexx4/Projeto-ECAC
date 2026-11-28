#!/usr/bin/env python3
"""
Data Cleaning Pipeline — Section 4 of the Report
=================================================

Every number quoted in Section 4 (report/sections/04_data_cleaning.tex) is
computed here and written to results/cleaning_report.json (audit block).
Nothing is hard-coded: if the data changes, the report JSON changes with it.

Pipeline
--------
4.1 Duplicates      : remove the 25 exact Audio_Song clones (1348 -> 1323),
                      audit artist spelling/capitalization variants
                      (canonical `normalize_text` for GroupKFold folds)
4.2 Missing Values  : audit omission mechanisms (MNAR/MCAR/MAR), drop
                      near-empty count columns, median imputation fitted on
                      the TRAIN partition only, Duration_is_missing indicator
4.3 Numerical Errors: sanitize sentinels (-1.0, 0, 9999), normalize units
                      (ms > 5000 s, minutes < 15 s), eliminate future years
                      (> 2026), align anachronisms (ActualYear < LowestYear)
4.4 Outliers        : audit Tukey / Z / modified-Z(MAD) candidates on train
                      plus K-Means and DBSCAN noise; legitimate extremes kept
4.5 Media           : verify per-track audio/lyrics/covers, decode every MP3
                      with mutagen, aspect-ratio audit of covers (PIL)
4.6 Clean Dataset   : clean_dataset.csv (N=1323) + train/test parquet files
                      + JSON audit

Key constraints from EDA (Section 3):
- Arousal/Valence excluded (definitional leakage: 76.4%/74.8% H(Y))
- MoodsAll/Moods excluded (target leakage: 97.7%/92.4% H(Y))
- GroupKFold by Artist mandatory (artist overlap between partitions)
"""

from pathlib import Path
import time
import pandas as pd
import numpy as np
import json
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# PATHS & CONFIG
# ============================================================
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "merge_ecac"
RESULTS_DIR = ROOT / "results"
CLEAN_DIR = ROOT / "data" / "clean"
MEDIA_BASE = ROOT / "dataset" / "dataset"      # audio/ lyrics/ album_covers/
CLEAN_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

METADATA_CSV = RAW_DIR / "metadata.csv"
AV_VALUES_CSV = RAW_DIR / "av_values.csv"
TEST_SONGS_CSV = RAW_DIR / "test_songs.csv"

AUDIO_DIR = MEDIA_BASE / "audio"
LYRICS_DIR = MEDIA_BASE / "lyrics"
COVERS_DIR = MEDIA_BASE / "album_covers"

# --- Thresholds (mirroring the report's claims) ---------------
MS_UPPER_BOUND = 5000      # duration > 5000 s is stored in milliseconds
MINUTES_UPPER = 15         # 0 < duration < 15 s is stored in minutes
FUTURE_YEAR_MAX = 2026     # release years above the current study window
SENTINEL_VALUES = (-1.0, 0.0, 9999.0)
COVER_SQUARE_TOL = 0.05    # aspect ratio within [0.95, 1.05] is treated as square
KMEANS_K = 4
DBSCAN_MINPTS = 5
DBSCAN_EPS = 1.35          # from the sorted k-NN distance inflection
TUKEY_IQR = 1.5
ZSCORE_MAX = 3.0
MODZ_MAX = 3.5

# Column role classification (from Section 2.1)
IDENTIFIER_COLS = ['Audio_Song', 'Lyric_Song', 'AllMusic Id', 'Title', 'Artist',
                   'AppearancesTrackIDs', 'AppearancesAlbumIDs', 'SampleURL']
LEAKAGE_COLS = ['Arousal', 'Valence', 'MoodsAll', 'Moods']

# ============================================================
# 4.1 LOADING, SPLIT, AND DUPLICATES
# ============================================================
def load_raw_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load metadata, av_values, and test_songs."""
    meta = pd.read_csv(METADATA_CSV, dtype=str, keep_default_na=False)
    av = pd.read_csv(AV_VALUES_CSV, dtype=str, keep_default_na=False)
    test = pd.read_csv(TEST_SONGS_CSV, dtype=str, keep_default_na=False)
    return meta, av, test

def deduplicate_by_audio_song(meta: pd.DataFrame, av: pd.DataFrame,
                              audit: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove exact duplicate Audio_Song rows (keep first) — Section 4.1.
    Logs n_clones_removed in the audit dict.
    """
    n_before = len(meta)
    meta_d = meta.drop_duplicates(subset=['Audio_Song'], keep='first').reset_index(drop=True)
    av_d = av.drop_duplicates(subset=['Audio_Song'], keep='first').reset_index(drop=True)
    audit.update({
        'rows_before_dedup': int(n_before),
        'rows_after_dedup': int(len(meta_d)),
        'clones_removed': int(n_before - len(meta_d)),
    })
    print(f"  Duplicates: {n_before} -> {len(meta_d)} ({audit['clones_removed']} clones removed)")
    return meta_d, av_d

def split_train_test(meta: pd.DataFrame, av: pd.DataFrame,
                      test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split into train/test partitions using the official test_songs.csv
    segregation (Section 1). The 409 held-out tracks are the a-priori
    test universe; the remaining 914 form the training universe used
    for GroupKFold cross-validation (Section 4.1, Section 6).
    """
    test_ids = set(test['Audio_Song'].unique())
    train_meta = meta[~meta['Audio_Song'].isin(test_ids)].reset_index(drop=True)
    test_meta = meta[meta['Audio_Song'].isin(test_ids)].reset_index(drop=True)
    train_av = av[~av['Audio_Song'].isin(test_ids)].reset_index(drop=True)
    test_av = av[av['Audio_Song'].isin(test_ids)].reset_index(drop=True)
    train = pd.merge(train_meta, train_av, on=['Audio_Song', 'Lyric_Song'], how='left')
    test = pd.merge(test_meta, test_av, on=['Audio_Song', 'Lyric_Song'], how='left')
    print(f"  Train: {len(train)} tracks, Test: {len(test)} tracks")
    return train, test

def normalize_text(s: str) -> str:
    """
    Canonical artist name for fold assignment (Section 4.1, Graphophonetic
    variants): lowercase, drop punctuation and internal whitespace.
    """
    import re
    if not isinstance(s, str):
        return ''
    return re.sub(r'[^a-z0-9]+', '', s.lower())

def audit_artist_variants(train: pd.DataFrame, test: pd.DataFrame, audit: Dict) -> None:
    """
    Count spelling-variant groups and capitalization inconsistencies in
    Artist, and the train/test artist overlap that mandates GroupKFold.
    The canonical spelling is the most frequent raw form within a group.
    """
    both = pd.concat([train['Artist'], test['Artist']])
    groups = both.groupby(both.map(normalize_text))
    spelling_groups, cap_groups = 0, 0
    for _, g in groups:
        raw_forms = sorted(set(x for x in g if isinstance(x, str) and x.strip() != ''))
        if len(raw_forms) > 1:
            # case-insensitive equality? -> pure capitalization inconsistency
            forms_ci = {f.lower() for f in raw_forms}
            if len(forms_ci) == 1:
                cap_groups += 1
            else:
                spelling_groups += 1
    train_norm = set(train['Artist'].map(normalize_text))
    test_norm = set(test['Artist'].map(normalize_text))
    shared = train_norm & test_norm
    test_tracks_shared = int(test['Artist'].map(normalize_text).isin(shared).sum())
    audit.update({
        'artist_spelling_variant_groups': int(spelling_groups),
        'artist_capitalization_variant_groups': int(cap_groups),
        'shared_artists_train_test': int(len(shared)),
        'test_artists': int(len(test_norm)),
        'test_tracks_sharing_train_artist': int(test_tracks_shared),
    })
    print(f"  Artist audit: {spelling_groups} spelling-variant groups, "
          f"{cap_groups} capitalization groups, "
          f"{audit['shared_artists_train_test']} shared artists "
          f"(of {len(test_norm)} test artists; "
          f"{test_tracks_shared} test tracks)")

# ============================================================
# 4.3 NUMERICAL ERRORS (sentinels, units, years, anachronisms)
# ============================================================
def clean_duration(series: pd.Series, audit: Dict = None, label: str = '') -> pd.Series:
    """
    Clean Duration (Section 4.3):
    - legacy sentinels -1.0 / 0 / 9999 -> NaN
    - milliseconds (> 5000 s) -> seconds  (/1000)
    - minutes   (0 < v < 15 s) -> seconds (*60)
    - legitimate long tracks (e.g. jazz) are PRESERVED, no upper cap
    """
    s = pd.to_numeric(series, errors='coerce')
    sentinel_mask = s.isin(SENTINEL_VALUES)
    s = s.where(~sentinel_mask, np.nan)

    ms_mask = s > MS_UPPER_BOUND
    s = s.mask(ms_mask, s / 1000.0)
    minutes_mask = (s > 0) & (s < MINUTES_UPPER)
    s = s.mask(minutes_mask, s * 60.0)

    if audit is not None:
        audit[f'sentinels_{label or "full"}'] = int(sentinel_mask.sum())
        audit[f'durations_ms_{label or "full"}'] = int(ms_mask.sum())
        audit[f'durations_minutes_{label or "full"}'] = int(minutes_mask.sum())
    return s

def clean_actual_year(series: pd.Series, audit: Dict = None, label: str = '') -> pd.Series:
    """
    Clean ActualYear (Section 4.3): 9999 placeholder -> NaN and future years
    (> 2026, outside the study window) eliminated -> NaN.
    """
    s = pd.to_numeric(series, errors='coerce')
    future_mask = s > FUTURE_YEAR_MAX
    s = s.replace(9999, np.nan)
    s = s.mask(future_mask, np.nan)
    if audit is not None:
        audit[f'future_years_{label or "full"}'] = int(future_mask.sum())
        audit[f'year_9999_{label or "full"}'] = int(pd.to_numeric(series, errors='coerce').eq(9999).sum())
    return s

def parse_mixed_dates(series: pd.Series) -> pd.Series:
    """
    Parse Year/LowestYear with mixed formats:
    - DD/MM/YYYY (e.g., 27/07/2004)
    - YYYY-??-?? (e.g., 1989-??-??)
    Returns year as integer or NaN.
    """
    def parse_one(val):
        if not isinstance(val, str):
            return np.nan
        val = val.strip()
        if val in ('', 'nan', 'NaN', 'None'):
            return np.nan
        if '-??' in val:                       # YYYY-??-??
            return int(val[:4]) if val[:4].isdigit() else np.nan
        if '/' in val:                         # DD/MM/YYYY
            parts = val.split('/')
            if len(parts) == 3 and parts[2].isdigit():
                return int(parts[2])
            return np.nan
        return int(val) if val.isdigit() else np.nan
    return series.apply(parse_one)

def clean_physical_temporal(df: pd.DataFrame, audit: Dict = None,
                            label: str = '') -> pd.DataFrame:
    """Produce the cleaned physical/temporal measurement columns."""
    df = df.copy()
    if 'Duration' in df.columns:
        df['Duration_Clean'] = clean_duration(df['Duration'], audit, label)
    if 'ActualYear' in df.columns:
        df['ActualYear_Clean'] = clean_actual_year(df['ActualYear'], audit, label)
    if 'Year' in df.columns:
        df['Year_Parsed'] = parse_mixed_dates(df['Year'])
    if 'LowestYear' in df.columns:
        df['LowestYear_Parsed'] = parse_mixed_dates(df['LowestYear'])
    return df

def align_anachronisms(df: pd.DataFrame, audit: Dict = None,
                       label: str = '') -> pd.DataFrame:
    """
    Section 4.3 inter-column rule: ActualYear must be >= LowestYear.
    Violations are aligned to the oldest reliable record
    (ActualYear := LowestYear) and flagged for the audit log.
    """
    df = df.copy()
    if {'ActualYear_Clean', 'LowestYear_Parsed'}.issubset(df.columns):
        anach = (df['ActualYear_Clean'] < df['LowestYear_Parsed']) & \
                df['ActualYear_Clean'].notna() & df['LowestYear_Parsed'].notna()
        df['anachronism'] = anach
        df.loc[anach, 'ActualYear_Clean'] = df.loc[anach, 'LowestYear_Parsed']
        if audit is not None:
            audit[f'anachronisms_{label or "full"}'] = int(anach.sum())
    return df

def fix_tag_weight_mismatches(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict]]:
    """
    Fix count mismatches between tag columns and their weight columns:
    tags are authoritative, weights are truncated/padded to match.
    """
    df = df.copy()
    mismatches_log: List[Dict] = []
    pairs = [
        ('Genres', 'GenreWeights'),
        ('MoodsAll', 'MoodsAllWeights'),
        ('Themes', 'ThemeWeights'),
        ('Styles', 'StyleWeights'),
    ]

    def count_items(val):
        if not isinstance(val, str) or val.strip() == '':
            return 0
        return len([t for t in val.split(',') if t.strip()])

    for tag_col, weight_col in pairs:
        if tag_col not in df.columns or weight_col not in df.columns:
            continue
        tag_counts = df[tag_col].apply(count_items)
        weight_counts = df[weight_col].apply(count_items)
        mismatch_mask = tag_counts != weight_counts
        if not mismatch_mask.any():
            continue
        mismatches_log.append({'pair': f'{tag_col}/{weight_col}',
                               'count': int(mismatch_mask.sum())})

        def fix_row(row, mismatch_mask=mismatch_mask):
            if not mismatch_mask[row.name]:
                return row[weight_col]
            tags = [t.strip() for t in (row[tag_col] or '').split(',') if t.strip()]
            weights = [w.strip() for w in (row[weight_col] or '').split(',') if w.strip()]
            n = min(len(tags), len(weights))
            return ','.join(weights[:n]) if n > 0 else ''
        df[weight_col] = df.apply(fix_row, axis=1)
    return df, mismatches_log

# ============================================================
# 4.2 MISSING VALUES (imputation fitted on train only)
# ============================================================
def audit_missing_values(df: pd.DataFrame, audit: Dict, label: str = 'full') -> None:
    """Count missing values per omission mechanism (Section 4.2)."""
    def miss(col):
        s = df[col].astype(str).str.strip()
        return int(s.isin(['', 'nan', 'NaN', 'None']).sum())
    n = len(df)
    audit.update({
        f'missing_{label}_duration': miss('Duration'),
        f'missing_{label}_duration_pct': round(100 * miss('Duration') / n, 2),
        f'missing_{label}_relevance': miss('Relevance'),
        f'missing_{label}_relevance_pct': round(100 * miss('Relevance') / n, 2),
        f'missing_{label}_actualyear': miss('ActualYear'),
        f'incomplete_{label}_num_genres_pct': round(
            100 * miss('num_Genres') / n, 2) if 'num_Genres' in df.columns else None,
        f'incomplete_{label}_num_moodsall_pct': round(
            100 * miss('num_MoodsAll') / n, 2) if 'num_MoodsAll' in df.columns else None,
    })

def fit_imputation(train: pd.DataFrame) -> Dict[str, float]:
    """
    Fit median imputers strictly on the TRAIN partition (Section 4.2):
    no test information may flow into the statistics.
    """
    stats = {}
    for col in ['Relevance', 'ActualYear_Clean', 'Duration_Clean']:
        s = pd.to_numeric(train[col], errors='coerce') if col == 'Relevance' else train[col]
        stats[col] = float(s.median()) if s.notna().any() else np.nan
    return stats

def apply_imputation(df: pd.DataFrame, stats: Dict[str, float],
                     partition: str, audit: Dict = None) -> pd.DataFrame:
    """
    Apply the training-fold medians to a partition. For Duration, the
    Boolean indicator `Duration_is_missing` is added before imputation so
    the MNAR mechanism stays visible to the model (Section 4.2).
    """
    df = df.copy()
    df['Relevance'] = pd.to_numeric(df['Relevance'], errors='coerce')
    df['Relevance'] = df['Relevance'].fillna(stats['Relevance'])
    df['ActualYear_Clean'] = df['ActualYear_Clean'].fillna(stats['ActualYear_Clean'])
    df['Duration_is_missing'] = df['Duration_Clean'].isna().astype(int)
    df['Duration_Clean'] = df['Duration_Clean'].fillna(stats['Duration_Clean'])
    if audit is not None:
        audit[f'duration_imputed_from_{partition}_median'] = True
    return df

def drop_low_value_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop near-empty count columns (num_Genres, num_MoodsAll, >98% incomplete)
    and zero-utility administrative columns.
    """
    drop_cols = ['num_Genres', 'num_MoodsAll', 'AllMusic Extraction Date', 'Sample']
    return df.drop(columns=[c for c in drop_cols if c in df.columns])

# ============================================================
# 4.4 OUTLIER AUDIT (candidates only — legitimate extremes are kept)
# ============================================================
def _z_scores(s: pd.Series) -> pd.Series:
    m, sd = s.mean(), s.std(ddof=0)
    return (s - m) / sd if sd else pd.Series(np.nan, index=s.index)

def detect_outliers(df: pd.DataFrame, audit: Dict, label: str = 'train') -> None:
    """
    Section 4.4: compare Tukey fences (1.5 x IQR), Z-Score (|z| > 3.0) and
    modified Z-Score / MAD (|M| > 3.5) on the train partition, plus
    multivariate K-Means (k=4) and DBSCAN (MinPts=5, eps=1.35).
    Counts are audited; no rows are removed (authentic extremes preserved).
    """
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.preprocessing import StandardScaler

    feats = pd.DataFrame({
        'Relevance': pd.to_numeric(df['Relevance'], errors='coerce'),
        'Duration_Clean': pd.to_numeric(df['Duration_Clean'], errors='coerce'),
    }).dropna()

    for name, s in feats.items():
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        tukey = (s < q1 - TUKEY_IQR * iqr) | (s > q3 + TUKEY_IQR * iqr)
        z = _z_scores(s).abs() > ZSCORE_MAX
        med = s.median()
        mad = (s - med).abs().median()
        modz = 0.6745 * (s - med) / mad if mad > 0 else pd.Series(0.0, index=s.index)
        audit[f'{name}_outliers_tukey_{label}'] = int(tukey.sum())
        audit[f'{name}_outliers_z_{label}'] = int(z.sum())
        audit[f'{name}_outliers_mad_{label}'] = int(modz.abs().gt(MODZ_MAX).sum())

    X = StandardScaler().fit_transform(feats)
    km = KMeans(n_clusters=KMEANS_K, n_init=10, random_state=42).fit(X)
    labels = km.labels_
    audit['kmeans_inertia'] = float(km.inertia_)
    audit['kmeans_cluster_sizes'] = [int((labels == k).sum()) for k in range(KMEANS_K)]
    db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MINPTS).fit(X)
    audit['dbscan_noise_points'] = int((db.labels_ == -1).sum())
    print(f"  [{label}] Outlier audit: "
          + ", ".join(f"{k}={v}" for k, v in audit.items()
                      if label in k and ('outliers' in k or 'dbscan' in k or 'kmeans' in k)))

# ============================================================
# 4.5 MULTIMEDIA INSPECTION
# ============================================================
def verify_media_integrity(df: pd.DataFrame, partition: str, audit: Dict) -> None:
    """
    Section 4.5 / 4.1: per-track existence of audio, lyrics and cover files.
    Files live per quadrant:  dataset/dataset/<media>/<Quadrant>/<id>.<ext>
    Only counts and up to 10 examples are logged (not full ID lists).
    """
    stat = {'total': 0, 'audio': 0, 'lyrics': 0, 'covers': 0,
            'missing_audio': [], 'missing_lyrics': [], 'missing_covers': []}
    for q, aid, lid in zip(df['Quadrant'], df['Audio_Song'], df['Lyric_Song']):
        stat['total'] += 1
        if (AUDIO_DIR / q / f'{aid}.mp3').exists():
            stat['audio'] += 1
        elif len(stat['missing_audio']) < 10:
            stat['missing_audio'].append(aid)
        if (LYRICS_DIR / q / f'{lid}.txt').exists():
            stat['lyrics'] += 1
        elif len(stat['missing_lyrics']) < 10:
            stat['missing_lyrics'].append(lid)
        if (COVERS_DIR / q / f'{aid}.jpg').exists():
            stat['covers'] += 1
        elif len(stat['missing_covers']) < 10:
            stat['missing_covers'].append(aid)
    stat['missing_audio_count'] = stat['total'] - stat['audio']
    stat['missing_lyrics_count'] = stat['total'] - stat['lyrics']
    stat['missing_covers_count'] = stat['total'] - stat['covers']
    stat['partition'] = partition
    audit[f'media_{partition}'] = stat
    print(f"  [{partition}] Audio: {stat['audio']}/{stat['total']}, "
          f"Lyrics: {stat['lyrics']}/{stat['total']}, "
          f"Covers: {stat['covers']}/{stat['total']}")

def inspect_audio_bitstreams(audit: Dict) -> None:
    """
    Section 4.5: decode every MP3 on disk with mutagen (no bitstream errors
    expected) and report the mean decode time.
    """
    try:
        from mutagen import File as MutagenFile
    except ImportError:
        audit['mp3_decode'] = {'skipped': 'mutagen not installed'}
        return
    files = [p for p in AUDIO_DIR.rglob('*.mp3')
             if '__MACOSX' not in str(p) and not p.name.startswith('._')]
    ok, total_ms = 0, 0.0
    for p in files:
        t0 = time.perf_counter()
        audio = MutagenFile(str(p))
        total_ms += time.perf_counter() - t0
        if audio is not None:
            ok += 1
    audit['mp3_decode'] = {
        'files_on_disk': len(files),
        'decoded_ok': int(ok),
        'errors': int(len(files) - ok),
        'mean_decode_s_per_file': round(total_ms / len(files), 3) if files else None,
    }
    print(f"  MP3 decode: {ok}/{len(files)} bitstreams valid, "
          f"mean {audit['mp3_decode']['mean_decode_s_per_file']} s/file")

def inspect_cover_aspect_ratios(audit: Dict) -> None:
    """
    Section 4.5: cover aspect-ratio audit. Images whose ratio falls outside
    [1-tol, 1+tol] (tol = 0.05, i.e. more than 5% off square) are the
    candidates for center-cropping before the visual encoder.
    """
    from PIL import Image
    total = non_square = 0
    ratios = []
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        d = COVERS_DIR / q
        if not d.is_dir():
            continue
        for f in d.glob('*.jpg'):
            if f.name.startswith('._'):
                continue
            total += 1
            with Image.open(f) as im:
                r = im.size[0] / im.size[1]
            ratios.append(r)
            if not (1.0 - COVER_SQUARE_TOL <= r <= 1.0 + COVER_SQUARE_TOL):
                non_square += 1
    audit['covers'] = {
        'total_files': total,
        'non_square': int(non_square),
        'non_square_pct': round(100 * non_square / total, 2) if total else None,
        'square_tolerance': COVER_SQUARE_TOL,
        'ratio_min': round(min(ratios), 2) if ratios else None,
        'ratio_max': round(max(ratios), 2) if ratios else None,
    }
    print(f"  Covers: {audit['covers']['non_square']}/{total} non-square "
          f"({audit['covers']['non_square_pct']}%), ratios "
          f"{audit['covers']['ratio_min']}-{audit['covers']['ratio_max']}")

# ============================================================
# 4.6 MODELING FEATURES & OUTPUTS
# ============================================================
def prepare_modeling_features(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    """
    Final feature set (Section 4.6):
    - exclude leakage columns (Arousal, Valence, MoodsAll, Moods)
    - exclude identifier columns
    - exclude raw dirty columns in favor of cleaned versions
    - keep: Genres, Themes, Styles, Artist, Title, Relevance,
            Duration_Clean, Duration_is_missing  (+ target Quadrant)
    """
    df = df.copy()
    keep = ['Genres', 'Themes', 'Styles', 'Artist', 'Title',
            'Relevance', 'Duration_Clean', 'Duration_is_missing', 'Quadrant']
    keep = [c for c in keep if c in df.columns]
    out = df[keep].copy()
    out['Artist'] = out['Artist'].map(normalize_text)   # canonical folds
    print(f"  [{partition}] Modeling shape: {out.shape}")
    return out

def emit_cleaning_audit_tex(audit: Dict, out_path: Path) -> None:
    """Write tab_cleaning_audit.tex: per-intervention cost audit for §4.6.2.

    Every number is pulled from the ``audit`` dict that is also persisted to
    ``results/cleaning_report.json``; nothing is hard-coded.  The table is a
    ``table*`` (wide) with three grouped columns: intervention, train cost,
    test cost / notes.
    """
    # ---- helpers -----------------------------------------------------------
    def g(key, default='--'):
        """Flat access to the audit dict."""
        return audit.get(key, default)

    def num(key, default='--'):
        v = g(key, default=default)
        return str(v) if v is not None and v != default else '--'

    def esc(v):
        """Escape TeX special characters in emitted values (a bare %
        would start a comment and swallow the trailing \\ of the row)."""
        s = str(v)
        for k, rep in {'&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
                       '_': r'\_', '{': r'\{', '}': r'\}'}.items():
            s = s.replace(k, rep)
        return s

    # ---- extract values from the audit ------------------------------------
    rows = []  # (intervention, train, test/full)

    # A1 clones removed
    rows.append(('Exact duplicate rows (A1 clones)', (num('clones_removed'), '--')))

    # sentinels sanitized (full corpus)
    rows.append(('Sentinel codes sanitized (full)', ('--', num('sentinels_full'))))

    # unit errors
    ms_f = num('durations_ms_full')
    mn_f = num('durations_minutes_full')
    rows.append(('Duration in milliseconds (C1)', ('--', f'{ms_f} ms / {mn_f} min' if ms_f != '--' else '--')))

    # future years + 9999
    fy_f = num('future_years_full')
    y9_f = num('year_9999_full')
    rows.append(('Future / not-yet-valid years (C4)', ('--', f'{fy_f} future / {y9_f} 9999' if fy_f != '--' else '--')))

    # anachronisms
    rows.append(('Anachronism year < LowestYear (C6)', ('--', num('anachronisms_full'))))

    # missing values (full corpus)
    dur_m = num('missing_full_duration')
    dur_p = g('missing_full_duration_pct')
    rel_m = num('missing_full_relevance')
    rel_p = g('missing_full_relevance_pct')
    yr_m = num('missing_full_actualyear')
    rows.append(('Duration missing (B1, MNAR)', ('--', esc(f'{dur_m} ({dur_p}%)') if dur_m != '--' else '--')))
    rows.append(('Relevance missing (B4, MCAR)', ('--', esc(f'{rel_m} ({rel_p}%)') if rel_m != '--' else '--')))
    rows.append(('Release year missing (B2, MAR)', ('--', yr_m)))

    # tag/weight mismatches
    def sum_tw(key):
        val = g(key, default=[])
        if isinstance(val, list):
            return str(sum(item.get('count', 0) for item in val))
        return str(val)
    rows.append(('Tag/weight list mismatch (C7)', (sum_tw('tag_weight_mismatches_train'), sum_tw('tag_weight_mismatches_test'))))

    # imputation medians (train)
    imp = g('imputation_stats_train', default={})
    if isinstance(imp, dict):
        imp_str = (f"median: Relevance {imp.get('Relevance', '--')}, "
                   f"Year {imp.get('ActualYear_Clean', '--')}, "
                   f"Duration {imp.get('Duration_Clean', '--')} s")
    else:
        imp_str = '--'
    rows.append(('Imputation fitted on train fold', ('--', imp_str)))

    # outlier audit (train)
    r_t = g('Relevance_outliers_tukey_train')
    r_z = g('Relevance_outliers_z_train')
    r_m = g('Relevance_outliers_mad_train')
    d_t = g('Duration_Clean_outliers_tukey_train')
    outl_str = f"Rel Tukey {r_t}/Z {r_z}/MAD {r_m}; Dur Tukey {d_t}"
    rows.append(('Univariate outlier union (train)', (outl_str, '--')))

    # KMeans / DBSCAN
    km_raw = g('kmeans_inertia', default='--')
    km = f'{km_raw:.3f}' if isinstance(km_raw, float) else str(km_raw)
    dbs = num('dbscan_noise_points')
    rows.append(('K-Means inertia / DBSCAN noise', (f'inertia {km}', f'noise pts {dbs}')))

    # media integrity
    m_tr = g('media_train', default={})
    m_te = g('media_test', default={})
    cov_tr = m_tr.get('missing_covers_count', '--') if isinstance(m_tr, dict) else '--'
    cov_te = m_te.get('missing_covers_count', '--') if isinstance(m_te, dict) else '--'
    rows.append(('Covers missing (integrity)', (str(cov_tr), str(cov_te))))

    # mp3 decode
    mp3 = g('mp3_decode', default={})
    if isinstance(mp3, dict):
        ok = mp3.get('decoded_ok', '--')
        total = mp3.get('files_on_disk', '--')
        mp3_str = f'{ok}/{total} OK' if ok != '--' else '--'
    else:
        mp3_str = '--'
    rows.append(('MP3 bitstream decode', (mp3_str, '--')))

    # covers aspect
    cov = g('covers', default={})
    if isinstance(cov, dict):
        total = cov.get('total_files', '--')
        non_sq = cov.get('non_square', '--')
        rmin = cov.get('ratio_min', '--')
        rmax = cov.get('ratio_max', '--')
        cov_str = (f'{total} covers, {non_sq} non-square, '
                   f'ratio {rmin}--{rmax}')
    else:
        cov_str = '--'
    rows.append(('Cover aspect ratios', ('--', cov_str)))

    # final shapes
    tr_sh = g('train_shape', default=['--', '--'])
    te_sh = g('test_shape', default=['--', '--'])
    trm_sh = g('train_modeling_shape', default=['--', '--'])
    tem_sh = g('test_modeling_shape', default=['--', '--'])
    if isinstance(tr_sh, list): tr_sh = f"{tr_sh[0]}x{tr_sh[1]}"
    if isinstance(te_sh, list): te_sh = f"{te_sh[0]}x{te_sh[1]}"
    if isinstance(trm_sh, list): trm_sh = f"{trm_sh[0]}x{trm_sh[1]}"
    if isinstance(tem_sh, list): tem_sh = f"{tem_sh[0]}x{tem_sh[1]}"
    rows.append(('Final shape (rows x cols)', (str(tr_sh), str(te_sh))))
    rows.append(('Modeling shape (rows x cols)', (str(trm_sh), str(tem_sh))))

    # target distribution
    td_tr = g('target_distribution_train', default={})
    td_te = g('target_distribution_test', default={})
    if isinstance(td_tr, dict) and td_tr:
        td_str = ', '.join(f'{k}:{v}' for k, v in sorted(td_tr.items()))
    else:
        td_str = '--'
    rows.append(('Target (Quadrant) train', (td_str, '--')))
    if isinstance(td_te, dict) and td_te:
        td_te_str = ', '.join(f'{k}:{v}' for k, v in sorted(td_te.items()))
        rows.append(('Target (Quadrant) test', ('--', td_te_str)))

    # ---- write the .tex ---------------------------------------------------
    lines = []
    lines.append(r'\begin{table*}[t]')
    lines.append(r'    \centering')
    lines.append(r'    \footnotesize')
    lines.append(r'    \caption{Cost of each cleaning intervention, audited from')
    lines.append(r'    the pipeline log persisted to \texttt{results/cleaning\_report.json}.}')
    lines.append(r'    \label{tab:cleaning_audit}')
    lines.append(r'    \begin{tabular}{l p{3.5cm} p{5.5cm}}')
    lines.append(r'        \toprule')
    lines.append(r'        \textbf{Intervention} & \textbf{Train} & \textbf{Test / full} \\')
    lines.append(r'        \midrule')
    for intervention, (t_val, o_val) in rows:
        lines.append(r'        {} & {} & {} \\'.format(intervention, t_val, o_val))
    lines.append(r'        \bottomrule')
    lines.append(r'    \end{tabular}')
    lines.append(r'\end{table*}')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"  Wrote: {out_path}")

def save_outputs(clean_full: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame,
                 train_modeling: pd.DataFrame, test_modeling: pd.DataFrame,
                 audit: Dict) -> None:
    """Write the clean dataset, partition parquets, and the JSON audit."""
    clean_full.to_csv(CLEAN_DIR / "clean_dataset.csv", index=False)
    train.to_parquet(CLEAN_DIR / "train_cleaned.parquet", index=False)
    test.to_parquet(CLEAN_DIR / "test_cleaned.parquet", index=False)
    train_modeling.to_parquet(CLEAN_DIR / "train_modeling.parquet", index=False)
    test_modeling.to_parquet(CLEAN_DIR / "test_modeling.parquet", index=False)

    audit['train_shape'] = list(train.shape)
    audit['test_shape'] = list(test.shape)
    audit['train_modeling_shape'] = list(train_modeling.shape)
    audit['test_modeling_shape'] = list(test_modeling.shape)
    audit['modeling_features'] = [c for c in train_modeling.columns if c != 'Quadrant']
    audit['target'] = 'Quadrant'
    audit['target_distribution_train'] = train_modeling['Quadrant'].value_counts().to_dict()
    audit['target_distribution_test'] = test_modeling['Quadrant'].value_counts().to_dict()
    audit['excluded_leakage_columns'] = LEAKAGE_COLS
    audit['excluded_identifier_columns'] = IDENTIFIER_COLS
    audit['imputation_stats_train'] = audit.get('imputation_stats_train')

    with open(RESULTS_DIR / "cleaning_report.json", 'w', encoding='utf-8') as f:
        json.dump(audit, f, indent=2, default=str, ensure_ascii=False)

    # Generate the §4.6.2 audit table from the same dict
    emit_cleaning_audit_tex(audit, Path(__file__).resolve().parent.parent /
                            "report" / "tables" / "tab_cleaning_audit.tex")

    print(f"\nSaved clean_dataset.csv + parquets to {CLEAN_DIR}")
    print(f"Saved audit to {RESULTS_DIR}/cleaning_report.json")

# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    print("=" * 60)
    print("SECTION 4: DATA CLEANING PIPELINE")
    print("=" * 60)
    audit: Dict = {}

    # [1] Load
    print("\n[1] Loading raw data...")
    meta, av, test_songs = load_raw_data()
    print(f"  Metadata: {meta.shape}, AV values: {av.shape}, Test songs: {test_songs.shape}")

    # [2] 4.1 Duplicates: remove clones, then split partitions
    print("\n[2] Removing duplicate Audio_Song clones and splitting...")
    meta, av = deduplicate_by_audio_song(meta, av, audit)
    train, test = split_train_test(meta, av, test_songs)

    # [3] 4.1 Artist normalization audit
    print("\n[3] Auditing artist variants and train/test overlap...")
    audit_artist_variants(train, test, audit)

    # [4] 4.3 Numerical errors: units, sentinels, years, anachronisms
    print("\n[4] Cleaning physical/temporal columns...")
    train = clean_physical_temporal(train, audit, 'train')
    test = clean_physical_temporal(test, audit, 'test')
    full = pd.concat([train, test], ignore_index=True)
    clean_physical_temporal(full, audit, 'full')
    train = align_anachronisms(train, audit, 'train')
    test = align_anachronisms(test, audit, 'test')
    align_anachronisms(full, audit, 'full')

    # [5] 4.2 Missing values: audit + imputation fitted on TRAIN only
    print("\n[5] Auditing missing values and fitting imputation on train...")
    audit_missing_values(full, audit, 'full')
    train, mm_train = fix_tag_weight_mismatches(train)
    test, mm_test = fix_tag_weight_mismatches(test)
    audit['tag_weight_mismatches_train'] = mm_train
    audit['tag_weight_mismatches_test'] = mm_test

    stats = fit_imputation(train)
    audit['imputation_stats_train'] = {k: round(v, 3) if np.isfinite(v) else None
                                        for k, v in stats.items()}
    train = apply_imputation(train, stats, 'train', audit)
    test = apply_imputation(test, stats, 'test', audit)
    train = drop_low_value_columns(train)
    test = drop_low_value_columns(test)
    audit['imputed_partitions'] = ['train', 'test (with train-fold statistics)']

    # [6] 4.4 Outlier audit (train partition, N=914)
    print("\n[6] Auditing outliers (Tukey / Z / MAD / K-Means / DBSCAN)...")
    detect_outliers(train, audit, 'train')

    # [7] 4.5 Media integrity + bitstream/covers inspection
    print("\n[7] Verifying media integrity...")
    verify_media_integrity(train, 'train', audit)
    verify_media_integrity(test, 'test', audit)
    inspect_audio_bitstreams(audit)
    inspect_cover_aspect_ratios(audit)

    # [8] 4.6 Modeling feature sets
    print("\n[8] Preparing modeling feature sets...")
    train_modeling = prepare_modeling_features(train, 'train')
    test_modeling = prepare_modeling_features(test, 'test')

    # [9] Save
    save_outputs(full, train, test, train_modeling, test_modeling, audit)

    print("\n" + "=" * 60)
    print("CLEANING COMPLETE")
    print("=" * 60)
    print(f"Modeling features: {audit['modeling_features']}")
    print(f"Leakage columns EXCLUDED: {LEAKAGE_COLS}")

if __name__ == "__main__":
    main()
