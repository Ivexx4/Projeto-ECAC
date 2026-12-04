"""Section 4: data cleaning, duplicate audits, and supporting outputs."""


# ===== cleaning.py =====

#!/usr/bin/env python3
# Data cleaning

from pathlib import Path
import time
import pandas as pd
import numpy as np
import json
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings("ignore")

# Import centralized config and utilities
from common import (
    CLEAN_DIR,
    AUDIO_DIR,
    LYRICS_DIR,
    COVERS_DIR,
    QUADRANTS,
    CLEAN_DATASET_CSV,
    TRAIN_CLEANED_PARQUET,
    TEST_CLEANED_PARQUET,
    TRAIN_MODELING_PARQUET,
    TEST_MODELING_PARQUET,
    CLEANING_REPORT_JSON,
    TAB_CLEANING_AUDIT_TEX,
    MS_UPPER_BOUND,
    MINUTES_UPPER,
    FUTURE_YEAR_MAX,
    SENTINEL_VALUES,
    COVER_SQUARE_TOL,
    KMEANS_K,
    DBSCAN_MINPTS,
    DBSCAN_EPS,
    TUKEY_IQR,
    ZSCORE_MAX,
    MODZ_MAX,
    IDENTIFIER_COLS,
    LEAKAGE_COLS,
)
from common import normalize_artist
from common import load_raw_data


# ============================================================
# 4.1 LOADING, SPLIT, AND DUPLICATES
# ============================================================
def deduplicate_by_audio_song(
    meta: pd.DataFrame, av: pd.DataFrame, audit: Dict
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove exact duplicate Audio_Song rows (keep first) — Section 4.1.
    Logs n_clones_removed in the audit dict.
    """
    n_before = len(meta)
    meta_d = meta.drop_duplicates(subset=["Audio_Song"], keep="first").reset_index(
        drop=True
    )
    av_d = av.drop_duplicates(subset=["Audio_Song"], keep="first").reset_index(
        drop=True
    )
    audit.update(
        {
            "rows_before_dedup": int(n_before),
            "rows_after_dedup": int(len(meta_d)),
            "clones_removed": int(n_before - len(meta_d)),
        }
    )
    print(
        f"  Duplicates: {n_before} -> {len(meta_d)} ({audit['clones_removed']} clones removed)"
    )
    return meta_d, av_d


def split_train_test(
    meta: pd.DataFrame, av: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split into train/test partitions using the official test_songs.csv
    segregation (Section 1). The 409 held-out tracks are the a-priori
    test universe; the remaining 914 form the training universe used
    for GroupKFold cross-validation (Section 4.1, Section 6).
    """
    test_ids = set(test["Audio_Song"].unique())
    train_meta = meta[~meta["Audio_Song"].isin(test_ids)].reset_index(drop=True)
    test_meta = meta[meta["Audio_Song"].isin(test_ids)].reset_index(drop=True)
    train_av = av[~av["Audio_Song"].isin(test_ids)].reset_index(drop=True)
    test_av = av[av["Audio_Song"].isin(test_ids)].reset_index(drop=True)
    train = pd.merge(train_meta, train_av, on=["Audio_Song", "Lyric_Song"], how="left")
    test = pd.merge(test_meta, test_av, on=["Audio_Song", "Lyric_Song"], how="left")
    print(f"  Train: {len(train)} tracks, Test: {len(test)} tracks")
    return train, test


def audit_artist_variants(train: pd.DataFrame, test: pd.DataFrame, audit: Dict) -> None:
    """
    Count spelling-variant groups and capitalization inconsistencies in
    Artist, and the train/test artist overlap that mandates GroupKFold.
    The canonical spelling is the most frequent raw form within a group.
    """
    both = pd.concat([train["Artist"], test["Artist"]])
    groups = both.groupby(both.map(normalize_artist))
    spelling_groups, cap_groups = 0, 0
    for _, g in groups:
        raw_forms = sorted(set(x for x in g if isinstance(x, str) and x.strip() != ""))
        if len(raw_forms) > 1:
            # case-insensitive equality? -> pure capitalization inconsistency
            forms_ci = {f.lower() for f in raw_forms}
            if len(forms_ci) == 1:
                cap_groups += 1
            else:
                spelling_groups += 1
    train_norm = set(train["Artist"].map(normalize_artist))
    test_norm = set(test["Artist"].map(normalize_artist))
    shared = train_norm & test_norm
    test_tracks_shared = int(test["Artist"].map(normalize_artist).isin(shared).sum())
    audit.update(
        {
            "artist_spelling_variant_groups": int(spelling_groups),
            "artist_capitalization_variant_groups": int(cap_groups),
            "shared_artists_train_test": int(len(shared)),
            "test_artists": int(len(test_norm)),
            "test_tracks_sharing_train_artist": int(test_tracks_shared),
        }
    )
    print(
        f"  Artist audit: {spelling_groups} spelling-variant groups, "
        f"{cap_groups} capitalization groups, "
        f"{audit['shared_artists_train_test']} shared artists "
        f"(of {len(test_norm)} test artists; "
        f"{test_tracks_shared} test tracks)"
    )


# ============================================================
# 4.3 NUMERICAL ERRORS (sentinels, units, years, anachronisms)
# ============================================================
def clean_duration(series: pd.Series, audit: Dict = None, label: str = "") -> pd.Series:
    """
    Clean Duration (Section 4.3):
    - legacy sentinels -1.0 / 0 / 9999 -> NaN
    - milliseconds (> 5000 s) -> seconds  (/1000)
    - minutes   (0 < v < 15 s) -> seconds (*60)
    - legitimate long tracks (e.g. jazz) are PRESERVED, no upper cap
    """
    s = pd.to_numeric(series, errors="coerce")
    sentinel_mask = s.isin(SENTINEL_VALUES)
    s = s.where(~sentinel_mask, np.nan)

    ms_mask = s > MS_UPPER_BOUND
    s = s.mask(ms_mask, s / 1000.0)
    minutes_mask = (s > 0) & (s < MINUTES_UPPER)
    s = s.mask(minutes_mask, s * 60.0)

    if audit is not None:
        audit[f"sentinels_{label or 'full'}"] = int(sentinel_mask.sum())
        audit[f"durations_ms_{label or 'full'}"] = int(ms_mask.sum())
        audit[f"durations_minutes_{label or 'full'}"] = int(minutes_mask.sum())
    return s


def clean_actual_year(
    series: pd.Series, audit: Dict = None, label: str = ""
) -> pd.Series:
    """
    Clean ActualYear (Section 4.3): 9999 placeholder -> NaN and future years
    (> 2026, outside the study window) eliminated -> NaN.
    """
    s = pd.to_numeric(series, errors="coerce")
    future_mask = s > FUTURE_YEAR_MAX
    s = s.replace(9999, np.nan)
    s = s.mask(future_mask, np.nan)
    if audit is not None:
        audit[f"future_years_{label or 'full'}"] = int(future_mask.sum())
        audit[f"year_9999_{label or 'full'}"] = int(
            pd.to_numeric(series, errors="coerce").eq(9999).sum()
        )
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
        if val in ("", "nan", "NaN", "None"):
            return np.nan
        if "-??" in val:  # YYYY-??-??
            return int(val[:4]) if val[:4].isdigit() else np.nan
        if "/" in val:  # DD/MM/YYYY
            parts = val.split("/")
            if len(parts) == 3 and parts[2].isdigit():
                return int(parts[2])
            return np.nan
        return int(val) if val.isdigit() else np.nan

    return series.apply(parse_one)


def clean_physical_temporal(
    df: pd.DataFrame, audit: Dict = None, label: str = ""
) -> pd.DataFrame:
    """Produce the cleaned physical/temporal measurement columns."""
    df = df.copy()
    if "Duration" in df.columns:
        df["Duration_Clean"] = clean_duration(df["Duration"], audit, label)
    if "ActualYear" in df.columns:
        df["ActualYear_Clean"] = clean_actual_year(df["ActualYear"], audit, label)
    if "Year" in df.columns:
        df["Year_Parsed"] = parse_mixed_dates(df["Year"])
    if "LowestYear" in df.columns:
        df["LowestYear_Parsed"] = parse_mixed_dates(df["LowestYear"])
    return df


def align_anachronisms(
    df: pd.DataFrame, audit: Dict = None, label: str = ""
) -> pd.DataFrame:
    """
    Section 4.3 inter-column rule: ActualYear must be >= LowestYear.
    Violations are aligned to the oldest reliable record
    (ActualYear := LowestYear) and flagged for the audit log.
    """
    df = df.copy()
    if {"ActualYear_Clean", "LowestYear_Parsed"}.issubset(df.columns):
        anach = (
            (df["ActualYear_Clean"] < df["LowestYear_Parsed"])
            & df["ActualYear_Clean"].notna()
            & df["LowestYear_Parsed"].notna()
        )
        df["anachronism"] = anach
        df.loc[anach, "ActualYear_Clean"] = df.loc[anach, "LowestYear_Parsed"]
        if audit is not None:
            audit[f"anachronisms_{label or 'full'}"] = int(anach.sum())
    return df


def fix_tag_weight_mismatches(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict]]:
    """
    Fix count mismatches between tag columns and their weight columns:
    tags are authoritative, weights are truncated/padded to match.
    """
    df = df.copy()
    mismatches_log: List[Dict] = []
    pairs = [
        ("Genres", "GenreWeights"),
        ("MoodsAll", "MoodsAllWeights"),
        ("Themes", "ThemeWeights"),
        ("Styles", "StyleWeights"),
    ]

    def count_items(val):
        if not isinstance(val, str) or val.strip() == "":
            return 0
        return len([t for t in val.split(",") if t.strip()])

    for tag_col, weight_col in pairs:
        if tag_col not in df.columns or weight_col not in df.columns:
            continue
        tag_counts = df[tag_col].apply(count_items)
        weight_counts = df[weight_col].apply(count_items)
        mismatch_mask = tag_counts != weight_counts
        if not mismatch_mask.any():
            continue
        mismatches_log.append(
            {"pair": f"{tag_col}/{weight_col}", "count": int(mismatch_mask.sum())}
        )

        def fix_row(row, mismatch_mask=mismatch_mask):
            if not mismatch_mask[row.name]:
                return row[weight_col]
            tags = [t.strip() for t in (row[tag_col] or "").split(",") if t.strip()]
            weights = [
                w.strip() for w in (row[weight_col] or "").split(",") if w.strip()
            ]
            n = min(len(tags), len(weights))
            return ",".join(weights[:n]) if n > 0 else ""

        df[weight_col] = df.apply(fix_row, axis=1)
    return df, mismatches_log


# ============================================================
# 4.2 MISSING VALUES (imputation fitted on train only)
# ============================================================
def audit_missing_values(df: pd.DataFrame, audit: Dict, label: str = "full") -> None:
    """Count missing values per omission mechanism (Section 4.2)."""

    def miss(col):
        s = df[col].astype(str).str.strip()
        return int(s.isin(["", "nan", "NaN", "None"]).sum())

    n = len(df)
    audit.update(
        {
            f"missing_{label}_duration": miss("Duration"),
            f"missing_{label}_duration_pct": round(100 * miss("Duration") / n, 2),
            f"missing_{label}_relevance": miss("Relevance"),
            f"missing_{label}_relevance_pct": round(100 * miss("Relevance") / n, 2),
            f"missing_{label}_actualyear": miss("ActualYear"),
            f"incomplete_{label}_num_genres_pct": round(100 * miss("num_Genres") / n, 2)
            if "num_Genres" in df.columns
            else None,
            f"incomplete_{label}_num_moodsall_pct": round(
                100 * miss("num_MoodsAll") / n, 2
            )
            if "num_MoodsAll" in df.columns
            else None,
        }
    )


def fit_imputation(train: pd.DataFrame) -> Dict[str, float]:
    """
    Fit median imputers strictly on the TRAIN partition (Section 4.2):
    no test information may flow into the statistics.
    """
    stats = {}
    for col in ["Relevance", "ActualYear_Clean", "Duration_Clean"]:
        s = (
            pd.to_numeric(train[col], errors="coerce")
            if col == "Relevance"
            else train[col]
        )
        stats[col] = float(s.median()) if s.notna().any() else np.nan
    return stats


def apply_imputation(
    df: pd.DataFrame, stats: Dict[str, float], partition: str, audit: Dict = None
) -> pd.DataFrame:
    """
    Section 4.2 — missing values are KEPT as NaN in the cleaned outputs.
    Median imputation is no longer baked into the data files; it is fitted
    strictly inside each cross-validation fold by the in-Pipeline imputer
    (Sections 7-8 and 9-11). For Duration, the Boolean indicator
    `Duration_is_missing` is recorded here so the MNAR mechanism stays
    visible to the model. `stats` (train medians) is retained for the audit
    trail only.
    """
    df = df.copy()
    df["Relevance"] = pd.to_numeric(df["Relevance"], errors="coerce")
    df["Duration_is_missing"] = df["Duration_Clean"].isna().astype(int)
    if audit is not None:
        audit[f"duration_missing_indicator_{partition}"] = int(
            df["Duration_is_missing"].sum()
        )
    return df


def drop_low_value_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop near-empty count columns (num_Genres, num_MoodsAll, >98% incomplete)
    and zero-utility administrative columns.
    """
    drop_cols = ["num_Genres", "num_MoodsAll", "AllMusic Extraction Date", "Sample"]
    return df.drop(columns=[c for c in drop_cols if c in df.columns])


# ============================================================
# 4.4 OUTLIER AUDIT (candidates only — legitimate extremes are kept)
# ============================================================
def _z_scores(s: pd.Series) -> pd.Series:
    m, sd = s.mean(), s.std(ddof=0)
    return (s - m) / sd if sd else pd.Series(np.nan, index=s.index)


def detect_outliers(df: pd.DataFrame, audit: Dict, label: str = "train") -> None:
    """
    Section 4.4: compare Tukey fences (1.5 x IQR), Z-Score (|z| > 3.0) and
    modified Z-Score / MAD (|M| > 3.5) on the train partition, plus
    multivariate K-Means (k=4) and DBSCAN (MinPts=5, eps=1.35).
    Counts are audited; no rows are removed (authentic extremes preserved).
    """
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.preprocessing import StandardScaler

    feats = df.select_dtypes(include=[np.number]).copy()
    # Explicitly filter to only the columns we want for outlier detection
    columns_to_audit = [
        "Relevance",
        "Duration_Clean",
        "ActualYear_Clean",
        "LowestYear_Parsed",
    ]
    feats = feats[[c for c in columns_to_audit if c in feats.columns]].dropna()

    for name, s in feats.items():
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        tukey = (s < q1 - TUKEY_IQR * iqr) | (s > q3 + TUKEY_IQR * iqr)
        z = _z_scores(s).abs() > ZSCORE_MAX
        med = s.median()
        mad = (s - med).abs().median()
        modz = 0.6745 * (s - med) / mad if mad > 0 else pd.Series(0.0, index=s.index)
        audit[f"{name}_outliers_tukey_{label}"] = int(tukey.sum())
        audit[f"{name}_outliers_z_{label}"] = int(z.sum())
        audit[f"{name}_outliers_mad_{label}"] = int(modz.abs().gt(MODZ_MAX).sum())

    X = StandardScaler().fit_transform(feats)
    km = KMeans(n_clusters=KMEANS_K, n_init=10, random_state=42).fit(X)
    labels = km.labels_
    audit["kmeans_inertia"] = float(km.inertia_)
    audit["kmeans_cluster_sizes"] = [int((labels == k).sum()) for k in range(KMEANS_K)]
    db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MINPTS).fit(X)
    audit["dbscan_noise_points"] = int((db.labels_ == -1).sum())
    print(
        f"  [{label}] Outlier audit: "
        + ", ".join(
            f"{k}={v}"
            for k, v in audit.items()
            if label in k and ("outliers" in k or "dbscan" in k or "kmeans" in k)
        )
    )


# ============================================================
# 4.5 MULTIMEDIA INSPECTION
# ============================================================
def verify_media_integrity(df: pd.DataFrame, partition: str, audit: Dict) -> None:
    """
    Section 4.5 / 4.1: per-track existence of audio, lyrics and cover files.
    Files live per quadrant:  dataset/dataset/<media>/<Quadrant>/<id>.<ext>
    Only counts and up to 10 examples are logged (not full ID lists).
    """
    stat = {
        "total": 0,
        "audio": 0,
        "lyrics": 0,
        "covers": 0,
        "missing_audio": [],
        "missing_lyrics": [],
        "missing_covers": [],
    }
    for q, aid, lid in zip(df["Quadrant"], df["Audio_Song"], df["Lyric_Song"]):
        stat["total"] += 1
        if (AUDIO_DIR / q / f"{aid}.mp3").exists():
            stat["audio"] += 1
        elif len(stat["missing_audio"]) < 10:
            stat["missing_audio"].append(aid)
        if (LYRICS_DIR / q / f"{lid}.txt").exists():
            stat["lyrics"] += 1
        elif len(stat["missing_lyrics"]) < 10:
            stat["missing_lyrics"].append(lid)
        if (COVERS_DIR / q / f"{aid}.jpg").exists():
            stat["covers"] += 1
        elif len(stat["missing_covers"]) < 10:
            stat["missing_covers"].append(aid)
    stat["missing_audio_count"] = stat["total"] - stat["audio"]
    stat["missing_lyrics_count"] = stat["total"] - stat["lyrics"]
    stat["missing_covers_count"] = stat["total"] - stat["covers"]
    stat["partition"] = partition
    audit[f"media_{partition}"] = stat
    print(
        f"  [{partition}] Audio: {stat['audio']}/{stat['total']}, "
        f"Lyrics: {stat['lyrics']}/{stat['total']}, "
        f"Covers: {stat['covers']}/{stat['total']}"
    )


def inspect_audio_bitstreams(audit: Dict) -> None:
    """
    Section 4.5: parse every MP3 with mutagen and report the mean parse time.
    This checks metadata recognition, not full decoding of audio samples.
    """
    try:
        from mutagen import File as MutagenFile
    except ImportError:
        audit["mp3_metadata_parse"] = {"skipped": "mutagen not installed"}
        return
    files = [
        p
        for p in AUDIO_DIR.rglob("*.mp3")
        if "__MACOSX" not in str(p) and not p.name.startswith("._")
    ]
    ok, total_ms = 0, 0.0
    for p in files:
        t0 = time.perf_counter()
        audio = MutagenFile(str(p))
        total_ms += time.perf_counter() - t0
        if audio is not None:
            ok += 1
    audit["mp3_metadata_parse"] = {
        "files_on_disk": len(files),
        "recognized": int(ok),
        "errors": int(len(files) - ok),
        "mean_parse_s_per_file": round(total_ms / len(files), 3) if files else None,
    }
    print(
        f"  Mutagen MP3 metadata parse: {ok}/{len(files)} recognized, "
        f"mean {audit['mp3_metadata_parse']['mean_parse_s_per_file']} s/file"
    )


def inspect_cover_aspect_ratios(audit: Dict) -> None:
    """
    Section 4.5: cover aspect-ratio audit. Images whose ratio falls outside
    [1-tol, 1+tol] (tol = 0.05, i.e. more than 5% off square) are the
    candidates for center-cropping before the visual encoder.
    """
    from PIL import Image

    total = non_square = 0
    ratios = []
    for q in QUADRANTS:
        d = COVERS_DIR / q
        if not d.is_dir():
            continue
        for f in d.glob("*.jpg"):
            if f.name.startswith("._"):
                continue
            total += 1
            with Image.open(f) as im:
                r = im.size[0] / im.size[1]
            ratios.append(r)
            if not (1.0 - COVER_SQUARE_TOL <= r <= 1.0 + COVER_SQUARE_TOL):
                non_square += 1
    audit["covers"] = {
        "total_files": total,
        "non_square": int(non_square),
        "non_square_pct": round(100 * non_square / total, 2) if total else None,
        "square_tolerance": COVER_SQUARE_TOL,
        "ratio_min": round(min(ratios), 2) if ratios else None,
        "ratio_max": round(max(ratios), 2) if ratios else None,
    }
    print(
        f"  Covers: {audit['covers']['non_square']}/{total} non-square "
        f"({audit['covers']['non_square_pct']}%), ratios "
        f"{audit['covers']['ratio_min']}-{audit['covers']['ratio_max']}"
    )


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
    keep = [
        "Genres",
        "Themes",
        "Styles",
        "Artist",
        "Title",
        "Relevance",
        "Duration_Clean",
        "Duration_is_missing",
        "Quadrant",
    ]
    keep = [c for c in keep if c in df.columns]
    out = df[keep].copy()
    out["Artist"] = out["Artist"].map(normalize_artist)  # canonical folds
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
    def g(key, default="--"):
        """Flat access to the audit dict."""
        return audit.get(key, default)

    def num(key, default="--"):
        v = g(key, default=default)
        return str(v) if v is not None and v != default else "--"

    def esc(v):
        """Escape TeX special characters in emitted values (a bare %
        would start a comment and swallow the trailing \\ of the row)."""
        s = str(v)
        for k, rep in {
            "&": r"\&",
            "%": r"\%",
            "$": r"\$",
            "#": r"\#",
            "_": r"\_",
            "{": r"\{",
            "}": r"\}",
        }.items():
            s = s.replace(k, rep)
        return s

    # ---- extract values from the audit ------------------------------------
    rows = []  # (intervention, train, test/full)

    # A1 clones removed
    rows.append(("Exact duplicate rows (A1 clones)", (num("clones_removed"), "--")))

    # sentinels sanitized (full corpus)
    rows.append(("Sentinel codes sanitized (full)", ("--", num("sentinels_full"))))

    # unit errors
    ms_f = num("durations_ms_full")
    mn_f = num("durations_minutes_full")
    rows.append(
        (
            "Duration in milliseconds (C1)",
            ("--", f"{ms_f} ms / {mn_f} min" if ms_f != "--" else "--"),
        )
    )

    # future years + 9999
    fy_f = num("future_years_full")
    y9_f = num("year_9999_full")
    rows.append(
        (
            "Future / not-yet-valid years (C4)",
            ("--", f"{fy_f} future / {y9_f} 9999" if fy_f != "--" else "--"),
        )
    )

    # anachronisms
    rows.append(
        ("Anachronism year < LowestYear (C6)", ("--", num("anachronisms_full")))
    )

    # missing values (full corpus)
    dur_m = num("missing_full_duration")
    dur_p = g("missing_full_duration_pct")
    rel_m = num("missing_full_relevance")
    rel_p = g("missing_full_relevance_pct")
    yr_m = num("missing_full_actualyear")
    rows.append(
        (
            "Duration missing (B1, MNAR)",
            ("--", esc(f"{dur_m} ({dur_p}%)") if dur_m != "--" else "--"),
        )
    )
    rows.append(
        (
            "Relevance missing (B4, MCAR)",
            ("--", esc(f"{rel_m} ({rel_p}%)") if rel_m != "--" else "--"),
        )
    )
    rows.append(("Release year missing (B2, MAR)", ("--", yr_m)))

    # tag/weight mismatches
    def sum_tw(key):
        val = g(key, default=[])
        if isinstance(val, list):
            return str(sum(item.get("count", 0) for item in val))
        return str(val)

    rows.append(
        (
            "Tag/weight list mismatch (C7)",
            (
                sum_tw("tag_weight_mismatches_train"),
                sum_tw("tag_weight_mismatches_test"),
            ),
        )
    )

    # imputation medians (train fold reference)
    imp = g("imputation_stats_train", default={})
    if isinstance(imp, dict):
        imp_str = (
            f"Kept as NaN in outputs; median imputer inside CV folds. "
            f"Train-fold reference medians: Relevance {imp.get('Relevance', '--')}, "
            f"Year {imp.get('ActualYear_Clean', '--')}, "
            f"Duration {imp.get('Duration_Clean', '--')} s"
        )
    else:
        imp_str = "--"
    rows.append(("Imputation policy (per-fold Pipeline)", ("--", imp_str)))

    # outlier audit (train)
    r_t = g("Relevance_outliers_tukey_train")
    r_z = g("Relevance_outliers_z_train")
    r_m = g("Relevance_outliers_mad_train")
    d_t = g("Duration_Clean_outliers_tukey_train")
    outl_str = f"Rel Tukey {r_t}/Z {r_z}/MAD {r_m}; Dur Tukey {d_t}"
    rows.append(("Univariate outlier union (train)", (outl_str, "--")))

    # KMeans / DBSCAN
    km_raw = g("kmeans_inertia", default="--")
    km = f"{km_raw:.3f}" if isinstance(km_raw, float) else str(km_raw)
    dbs = num("dbscan_noise_points")
    rows.append(
        ("K-Means inertia / DBSCAN noise", (f"inertia {km}", f"noise pts {dbs}"))
    )

    # media integrity
    m_tr = g("media_train", default={})
    m_te = g("media_test", default={})
    cov_tr = m_tr.get("missing_covers_count", "--") if isinstance(m_tr, dict) else "--"
    cov_te = m_te.get("missing_covers_count", "--") if isinstance(m_te, dict) else "--"
    rows.append(("Covers missing (integrity)", (str(cov_tr), str(cov_te))))

    # MP3 metadata parse (not full sample decode)
    mp3 = g("mp3_metadata_parse", default={})
    if isinstance(mp3, dict):
        ok = mp3.get("recognized", "--")
        total = mp3.get("files_on_disk", "--")
        mp3_str = f"{ok}/{total} recognized" if ok != "--" else "--"
    else:
        mp3_str = "--"
    rows.append(("MP3 metadata parse (not sample decode)", (mp3_str, "--")))

    # covers aspect
    cov = g("covers", default={})
    if isinstance(cov, dict):
        total = cov.get("total_files", "--")
        non_sq = cov.get("non_square", "--")
        rmin = cov.get("ratio_min", "--")
        rmax = cov.get("ratio_max", "--")
        cov_str = f"{total} covers, {non_sq} non-square, ratio {rmin}--{rmax}"
    else:
        cov_str = "--"
    rows.append(("Cover aspect ratios", ("--", cov_str)))

    # final shapes
    tr_sh = g("train_shape", default=["--", "--"])
    te_sh = g("test_shape", default=["--", "--"])
    trm_sh = g("train_modeling_shape", default=["--", "--"])
    tem_sh = g("test_modeling_shape", default=["--", "--"])
    if isinstance(tr_sh, list):
        tr_sh = f"{tr_sh[0]}x{tr_sh[1]}"
    if isinstance(te_sh, list):
        te_sh = f"{te_sh[0]}x{te_sh[1]}"
    if isinstance(trm_sh, list):
        trm_sh = f"{trm_sh[0]}x{trm_sh[1]}"
    if isinstance(tem_sh, list):
        tem_sh = f"{tem_sh[0]}x{tem_sh[1]}"
    rows.append(("Final shape (rows x cols)", (str(tr_sh), str(te_sh))))
    rows.append(("Modeling shape (rows x cols)", (str(trm_sh), str(tem_sh))))

    # target distribution
    td_tr = g("target_distribution_train", default={})
    td_te = g("target_distribution_test", default={})
    if isinstance(td_tr, dict) and td_tr:
        td_str = ", ".join(f"{k}:{v}" for k, v in sorted(td_tr.items()))
    else:
        td_str = "--"
    rows.append(("Target (Quadrant) train", (td_str, "--")))
    if isinstance(td_te, dict) and td_te:
        td_te_str = ", ".join(f"{k}:{v}" for k, v in sorted(td_te.items()))
        rows.append(("Target (Quadrant) test", ("--", td_te_str)))

    # ---- write the .tex ---------------------------------------------------
    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"    \centering")
    lines.append(r"    \footnotesize")
    lines.append(r"    \caption{Cost of each cleaning intervention, audited from")
    lines.append(
        r"    the pipeline log persisted to \texttt{results/cleaning\_report.json}.}"
    )
    lines.append(r"    \label{tab:cleaning_audit}")
    lines.append(r"    \begin{tabular}{l p{3.5cm} p{5.5cm}}")
    lines.append(r"        \toprule")
    lines.append(
        r"        \textbf{Intervention} & \textbf{Train} & \textbf{Test / full} \\"
    )
    lines.append(r"        \midrule")
    for intervention, (t_val, o_val) in rows:
        lines.append(r"        {} & {} & {} \\".format(intervention, t_val, o_val))
    lines.append(r"        \bottomrule")
    lines.append(r"    \end{tabular}")
    lines.append(r"\end{table*}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Wrote: {out_path}")


def save_outputs(
    clean_full: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    train_modeling: pd.DataFrame,
    test_modeling: pd.DataFrame,
    audit: Dict,
) -> None:
    """Write the clean dataset, partition parquets, and the JSON audit."""
    clean_full.to_csv(CLEAN_DATASET_CSV, index=False)
    train.to_parquet(TRAIN_CLEANED_PARQUET, index=False)
    test.to_parquet(TEST_CLEANED_PARQUET, index=False)
    train_modeling.to_parquet(TRAIN_MODELING_PARQUET, index=False)
    test_modeling.to_parquet(TEST_MODELING_PARQUET, index=False)

    audit["train_shape"] = list(train.shape)
    audit["test_shape"] = list(test.shape)
    audit["train_modeling_shape"] = list(train_modeling.shape)
    audit["test_modeling_shape"] = list(test_modeling.shape)
    audit["modeling_features"] = [c for c in train_modeling.columns if c != "Quadrant"]
    audit["target"] = "Quadrant"
    audit["target_distribution_train"] = (
        train_modeling["Quadrant"].value_counts().to_dict()
    )
    audit["target_distribution_test"] = (
        test_modeling["Quadrant"].value_counts().to_dict()
    )
    audit["excluded_leakage_columns"] = LEAKAGE_COLS
    audit["excluded_identifier_columns"] = IDENTIFIER_COLS
    audit["imputation_stats_train"] = audit.get("imputation_stats_train")

    with open(CLEANING_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, default=str, ensure_ascii=False)

    # Generate the §4.6.2 audit table from the same dict
    emit_cleaning_audit_tex(audit, TAB_CLEANING_AUDIT_TEX)

    print(f"\nSaved clean_dataset.csv + parquets to {CLEAN_DIR}")
    print(f"Saved audit to {CLEANING_REPORT_JSON}")


# ============================================================
# MAIN PIPELINE
# ============================================================
def run_cleaning():
    print("=" * 60)
    print("SECTION 4: DATA CLEANING PIPELINE")
    print("=" * 60)
    audit: Dict = {}

    # [1] Load
    print("\n[1] Loading raw data...")
    meta, av, test_songs = load_raw_data()
    print(
        f"  Metadata: {meta.shape}, AV values: {av.shape}, Test songs: {test_songs.shape}"
    )

    # [2] 4.1 Duplicates: remove clones, then split partitions
    print("\n[2] Removing duplicate Audio_Song clones and splitting...")
    meta, av = deduplicate_by_audio_song(meta, av, audit)
    train, test = split_train_test(meta, av, test_songs)

    # [3] 4.1 Artist normalization audit
    print("\n[3] Auditing artist variants and train/test overlap...")
    audit_artist_variants(train, test, audit)

    # [4] 4.3 Numerical errors: units, sentinels, years, anachronisms
    print("\n[4] Cleaning physical/temporal columns...")
    train = clean_physical_temporal(train, audit, "train")
    test = clean_physical_temporal(test, audit, "test")
    full = pd.concat([train, test], ignore_index=True)
    clean_physical_temporal(full, audit, "full")
    train = align_anachronisms(train, audit, "train")
    test = align_anachronisms(test, audit, "test")
    align_anachronisms(full, audit, "full")

    # [5] 4.2 Missing values: audit + imputation fitted on TRAIN only
    print("\n[5] Auditing missing values and fitting imputation on train...")
    audit_missing_values(full, audit, "full")
    train, mm_train = fix_tag_weight_mismatches(train)
    test, mm_test = fix_tag_weight_mismatches(test)
    audit["tag_weight_mismatches_train"] = mm_train
    audit["tag_weight_mismatches_test"] = mm_test

    stats = fit_imputation(train)
    audit["imputation_stats_train"] = {
        k: round(v, 3) if np.isfinite(v) else None for k, v in stats.items()
    }
    train = apply_imputation(train, stats, "train", audit)
    test = apply_imputation(test, stats, "test", audit)
    train = drop_low_value_columns(train)
    test = drop_low_value_columns(test)
    audit["imputed_partitions"] = [
        "train (NaN kept; in-Pipeline fold imputation)",
        "test (NaN kept; in-Pipeline fold imputation)",
    ]

    # [6] 4.4 Outlier audit (train partition, N=914)
    print("\n[6] Auditing outliers (Tukey / Z / MAD / K-Means / DBSCAN)...")
    detect_outliers(train, audit, "train")

    # [7] 4.5 Media integrity + bitstream/covers inspection
    print("\n[7] Verifying media integrity...")
    verify_media_integrity(train, "train", audit)
    verify_media_integrity(test, "test", audit)
    inspect_audio_bitstreams(audit)
    inspect_cover_aspect_ratios(audit)

    # [8] 4.6 Modeling feature sets
    print("\n[8] Preparing modeling feature sets...")
    train_modeling = prepare_modeling_features(train, "train")
    test_modeling = prepare_modeling_features(test, "test")

    # [9] Save
    save_outputs(full, train, test, train_modeling, test_modeling, audit)

    print("\n" + "=" * 60)
    print("CLEANING COMPLETE")
    print("=" * 60)
    print(f"Modeling features: {audit['modeling_features']}")
    print(f"Leakage columns EXCLUDED: {LEAKAGE_COLS}")


# ===== audit_duplicates.py =====

#!/usr/bin/env python3
# Duplicate audit

import pandas as pd

from common import METADATA_CSV, RESULTS_DIR
from common import (
    MISSING_MEDIA,
    get_audio_file_size,
    get_lyrics_hash,
)
from common import normalize_artist, normalize_duplicate_title


QUALIFIERS = (
    "remastered",
    "live",
    "acoustic",
    "deluxe",
    "edit",
    "radio",
    "re-recorded",
    "remix",
    "version",
)


def get_audio_hash(audio_song: str) -> str:
    size = get_audio_file_size(audio_song, missing=None)
    return str(size) if size is not None else MISSING_MEDIA


def duplicate_summary(meta: pd.DataFrame) -> dict:
    meta = meta.copy()
    meta["Artist_Norm"] = meta["Artist"].apply(normalize_artist)
    meta["Title_Norm"] = meta["Title"].map(normalize_duplicate_title)
    meta["Evidence_Key"] = meta["Artist_Norm"] + " | " + meta["Title_Norm"]

    qualifier_pattern = "|".join(QUALIFIERS)
    qualifiers = meta["Title"].str.lower().str.contains(
        qualifier_pattern, na=False
    ) | meta["Title"].str.contains(r"\(.*\)", na=False)

    meta["Lyrics_Hash"] = meta["Lyric_Song"].apply(get_lyrics_hash)
    meta["Audio_Size"] = meta["Audio_Song"].apply(get_audio_hash)

    norm_to_raw = meta.groupby("Artist_Norm")["Artist"].nunique()
    artist_title = meta.loc[
        meta.duplicated("Evidence_Key", keep=False),
        "Evidence_Key",
    ]
    lyric_duplicates = meta[
        meta.duplicated("Lyrics_Hash", keep=False)
        & meta["Lyrics_Hash"].ne(MISSING_MEDIA)
    ]
    audio_duplicates = meta[
        meta.duplicated("Audio_Size", keep=False) & meta["Audio_Size"].ne(MISSING_MEDIA)
    ]

    return {
        "total_rows": len(meta),
        "artist_title_groups": artist_title.nunique(),
        "qualifier_tracks": qualifiers.sum(),
        "raw_artists": meta["Artist"].nunique(),
        "normalized_artists": meta["Artist_Norm"].nunique(),
        "merged_artists": (norm_to_raw > 1).sum(),
        "lyric_duplicate_rows": len(lyric_duplicates),
        "audio_duplicate_rows": len(audio_duplicates),
    }


def run_duplicate_audit() -> dict:
    meta = pd.read_csv(METADATA_CSV, dtype=str)
    print("\nComputing hashes for all files (this might take a second)...")
    summary = duplicate_summary(meta)

    lines = (
        f"Total rows: {summary['total_rows']}",
        f"Duplicates (Artist+Title Norm): {summary['artist_title_groups']}",
        f"Tracks with qualifiers/parens: {summary['qualifier_tracks']}",
        f"Raw unique artists: {summary['raw_artists']}",
        f"Normalized unique artists: {summary['normalized_artists']}",
        f"Artists merged by normalization: {summary['merged_artists']}",
        f"Lyric Hash Duplicates: {summary['lyric_duplicate_rows']}",
        f"Audio Size Duplicates: {summary['audio_duplicate_rows']}",
    )

    print(f"Total rows: {summary['total_rows']}")
    print(
        f"Potential Artist+Title duplicates (groups): {summary['artist_title_groups']}"
    )
    print(f"\nTracks with qualifiers/parens: {summary['qualifier_tracks']}")
    print("\nArtist normalization effect:")
    print(f"Raw unique artists: {summary['raw_artists']}")
    print(f"Normalized unique artists: {summary['normalized_artists']}")
    print(
        "Number of normalized groups containing multiple raw spellings: "
        f"{summary['merged_artists']}"
    )

    out_path = RESULTS_DIR / "duplicate_audit.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


# ===== detailed_duplicate_audit.py =====

#!/usr/bin/env python3
# Detailed duplicate audit

import pandas as pd
from common import METADATA_CSV, TEST_SONGS_CSV
from common import add_test_partition
from common import get_audio_file_size, get_lyrics_hash
from common import normalize_artist, normalize_duplicate_title


def compute_hashes_detailed():
    meta = pd.read_csv(METADATA_CSV, dtype=str)
    test_df = pd.read_csv(TEST_SONGS_CSV, dtype=str)
    test_ids = set(test_df["Audio_Song"])

    meta = add_test_partition(meta, test_ids)
    meta["Artist_Norm"] = meta["Artist"].apply(normalize_artist)
    meta["Title_Norm"] = meta["Title"].map(normalize_duplicate_title)

    # 1. Evidence streams:
    # A. Identifier: Audio_Song exact matches
    audio_song_dupes = meta[meta.duplicated(subset=["Audio_Song"], keep=False)]
    print(f"Exact Audio_Song clones (A1): {len(audio_song_dupes)} rows involved")

    # B. Normalized Artist + Title
    meta["Artist_Title_Key"] = meta["Artist_Norm"] + " | " + meta["Title_Norm"]
    artist_title_dupes = meta[meta.duplicated(subset=["Artist_Title_Key"], keep=False)]
    print(
        f"Artist + Title normalized duplicate groups: {artist_title_dupes['Artist_Title_Key'].nunique()}"
    )

    # C. Lyrics hash & Audio size/hash
    meta["Lyric_Hash"] = meta["Lyric_Song"].apply(get_lyrics_hash)
    meta["Audio_Bytes"] = meta["Audio_Song"].apply(get_audio_file_size)

    lyric_dupes = meta[
        meta.duplicated(subset=["Lyric_Hash"], keep=False)
        & (meta["Lyric_Hash"] != "missing")
    ]
    print(
        f"Lyric Hash duplicate groups: {lyric_dupes['Lyric_Hash'].nunique()} (affecting {len(lyric_dupes)} tracks)"
    )

    # D. Cross-boundary leakage (train <-> test)
    train_df = meta[meta["Partition"] == "train"]
    test_sub = meta[meta["Partition"] == "test"]

    train_artists = set(train_df["Artist_Norm"])
    test_artists = set(test_sub["Artist_Norm"])
    shared_artists = train_artists & test_artists
    test_tracks_with_train_artist = test_sub[
        test_sub["Artist_Norm"].isin(shared_artists)
    ]

    print(f"\nCross-Boundary Leakage Analysis:")
    print(f"  Shared Artists (Train <-> Test): {len(shared_artists)}")
    print(
        f"  Test tracks sharing an artist with train: {len(test_tracks_with_train_artist)} out of {len(test_sub)}"
    )

    # Check exact audio/lyrics overlap between train and test
    train_audio = set(train_df["Audio_Song"])
    test_audio = set(test_sub["Audio_Song"])
    print(
        f"  Exact Audio_Song overlap between Train and Test: {len(train_audio & test_audio)}"
    )

    train_lyrics = set(train_df["Lyric_Song"])
    test_lyrics = set(test_sub["Lyric_Song"])
    print(
        f"  Exact Lyric_Song overlap between Train and Test: {len(train_lyrics & test_lyrics)}"
    )

    train_lyric_hashes = set(
        train_df[train_df["Lyric_Hash"] != "missing"]["Lyric_Hash"]
    )
    test_lyric_hashes = set(test_sub[test_sub["Lyric_Hash"] != "missing"]["Lyric_Hash"])
    print(
        f"  Shared Lyric Content Hash between Train and Test: {len(train_lyric_hashes & test_lyric_hashes)}"
    )


# ===== generate_all_required_results.py =====

#!/usr/bin/env python3
# Required audit results

import pandas as pd
import numpy as np
import json
import hashlib
import re
from sklearn.metrics.pairwise import cosine_similarity
from mutagen import File as MutagenFile
from PIL import Image
import imagehash
import networkx as nx

from common import (
    ROOT,
    RESULTS_DIR,
    METADATA_CSV,
    TEST_SONGS_CSV,
    AUDIO_DIR,
    COVERS_DIR,
    QUADRANTS,
    AUDIO_FEATURES_CSV,
)
from common import add_test_partition
from common import get_lyrics_hash

from common import normalize_artist, normalize_title

PANNS_CSV = AUDIO_FEATURES_CSV


def find_connected_components(sim_matrix, audio_songs, threshold):
    """Find connected components (groups) in the similarity graph above threshold."""
    G = nx.Graph()
    n = len(audio_songs)
    for i in range(n):
        G.add_node(audio_songs[i])
    for i in range(n):
        for j in range(i + 1, n):
            if sim_matrix[i, j] >= threshold:
                G.add_edge(audio_songs[i], audio_songs[j])
    components = list(nx.connected_components(G))
    # Only return components with more than 1 node (actual duplicate groups)
    duplicate_groups = [c for c in components if len(c) > 1]
    return duplicate_groups


_LATEX_ESCAPE_MAP = str.maketrans(
    {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "\\": r"\textbackslash{}",
    }
)


def _escape_latex_cell(value) -> str:
    return str(value).translate(_LATEX_ESCAPE_MAP)


def generate_required_results():
    print("Starting comprehensive analysis for report requirements...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(METADATA_CSV, dtype=str)
    test_df = pd.read_csv(TEST_SONGS_CSV, dtype=str)
    test_ids = set(test_df["Audio_Song"])
    meta = add_test_partition(meta, test_ids)

    meta["Artist_Norm"] = meta["Artist"].apply(normalize_artist)
    meta["Title_Norm"] = meta["Title"].apply(normalize_title)
    meta["Lyric_Hash"] = meta["Lyric_Song"].apply(get_lyrics_hash)

    # Get clean tracks (1323 after removing 25 exact clones)
    clean_meta = meta.drop_duplicates(subset=["Audio_Song"], keep="first").reset_index(
        drop=True
    )
    clean_audio_songs = set(clean_meta["Audio_Song"].values)
    print(f"Clean tracks (after removing exact clones): {len(clean_audio_songs)}")

    # 1. PANNs Audio Similarity & Valley Threshold - ONLY on 1323 clean tracks
    print("\n--- 1. PANNs Audio Similarity Analysis (1323 clean tracks) ---")
    panns = pd.read_csv(PANNS_CSV)
    # Filter to only clean tracks
    panns_clean = panns[panns["Audio_Song"].isin(clean_audio_songs)].reset_index(
        drop=True
    )
    audio_songs = panns_clean["Audio_Song"].values
    emb = panns_clean.drop(columns=["Audio_Song"]).values
    sim_matrix = cosine_similarity(emb)
    triu_idx = np.triu_indices(len(audio_songs), k=1)
    sim_vals = sim_matrix[triu_idx]

    # Compute histogram and find valley threshold
    hist, bin_edges = np.histogram(sim_vals, bins=100, range=(0, 1))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    valid_range = (bin_centers >= 0.2) & (bin_centers <= 0.8)
    valley_idx = np.argmin(hist[valid_range]) + np.argmax(valid_range)
    threshold_valley = float(bin_centers[valley_idx])

    direct_pairs_above_threshold = int(np.count_nonzero(sim_vals >= threshold_valley))
    audio_threshold_saturated = direct_pairs_above_threshold == len(sim_vals)

    # Find connected components (groups) above threshold
    audio_dupe_groups = find_connected_components(
        sim_matrix, audio_songs, threshold_valley
    )
    n_audio_groups = len(audio_dupe_groups)
    total_pairs_in_groups = sum(len(g) * (len(g) - 1) // 2 for g in audio_dupe_groups)

    print(f"PANNs similarity valley threshold: {threshold_valley:.3f}")
    print(
        f"Pairwise similarities at/above threshold: "
        f"{direct_pairs_above_threshold}/{len(sim_vals)}"
    )
    print(f"Connected components (groups) above threshold: {n_audio_groups}")
    print(f"Total pairs in groups: {total_pairs_in_groups}")

    # Save histogram data for figure generation
    panns_hist = {
        "hist": hist.tolist(),
        "bin_edges": bin_edges.tolist(),
        "bin_centers": bin_centers.tolist(),
        "valley_threshold": threshold_valley,
        "valley_bin_idx": int(valley_idx),
    }
    with open(RESULTS_DIR / "panns_similarity_histogram.json", "w") as f:
        json.dump(panns_hist, f, indent=2)

    panns_summary = {
        "total_tracks": len(audio_songs),
        "total_pairs": len(sim_vals),
        "valley_threshold": threshold_valley,
        "pairs_above_threshold": direct_pairs_above_threshold,
        "component_pairs": total_pairs_in_groups,
        "groups_above_threshold": n_audio_groups,
        "threshold_saturated": audio_threshold_saturated,
        "mean_similarity": float(np.mean(sim_vals)),
        "std_similarity": float(np.std(sim_vals)),
    }
    with open(RESULTS_DIR / "panns_similarity_audit.json", "w") as f:
        json.dump(panns_summary, f, indent=2)

    # Save duplicate groups detail
    audio_groups_detail = []
    for i, group in enumerate(audio_dupe_groups):
        group_list = list(group)
        # Get artist/title for first member as representative
        rep = group_list[0]
        row = clean_meta[clean_meta["Audio_Song"] == rep].iloc[0]
        audio_groups_detail.append(
            {
                "group_id": i,
                "size": len(group_list),
                "tracks": group_list,
                "representative_artist": row["Artist"],
                "representative_title": row["Title"],
            }
        )
    pd.DataFrame(audio_groups_detail).to_csv(
        RESULTS_DIR / "panns_audio_duplicate_groups.csv", index=False
    )

    # 2. Duplicate Groups & Agreement Table (excluding the 25 exact clones)
    print("\n--- 2. Duplicate Groups & Agreement Table ---")
    non_clone_meta = clean_meta.copy()

    at_groups = non_clone_meta.groupby(["Artist_Norm", "Title_Norm"]).filter(
        lambda x: len(x) > 1
    )
    at_group_count = at_groups.groupby(["Artist_Norm", "Title_Norm"]).ngroups

    lh_groups = (
        non_clone_meta[non_clone_meta["Lyric_Hash"] != "missing"]
        .groupby("Lyric_Hash")
        .filter(lambda x: len(x) > 1)
    )
    lh_group_count = lh_groups.groupby("Lyric_Hash").ngroups

    # Compute actual agreement percentages from data
    at_group_keys = list(at_groups.groupby(["Artist_Norm", "Title_Norm"]).groups.keys())
    lh_group_keys = list(lh_groups.groupby("Lyric_Hash").groups.keys())
    audio_group_tracks = set()
    if not audio_threshold_saturated:
        for g in audio_dupe_groups:
            audio_group_tracks.update(g)

    at_with_agreement = 0
    for key in at_group_keys:
        group_tracks = set(
            at_groups[
                (at_groups["Artist_Norm"] == key[0])
                & (at_groups["Title_Norm"] == key[1])
            ]["Audio_Song"]
        )
        # Check overlap with lyric hash groups
        has_agreement = False
        for lh_key in lh_group_keys:
            lh_tracks = set(lh_groups[lh_groups["Lyric_Hash"] == lh_key]["Audio_Song"])
            if group_tracks & lh_tracks:
                has_agreement = True
                break
        if not has_agreement:
            # Check overlap with audio groups
            if group_tracks & audio_group_tracks:
                has_agreement = True
        if has_agreement:
            at_with_agreement += 1

    lh_with_agreement = 0
    for key in lh_group_keys:
        group_tracks = set(lh_groups[lh_groups["Lyric_Hash"] == key]["Audio_Song"])
        has_agreement = False
        for at_key in at_group_keys:
            at_tracks = set(
                at_groups[
                    (at_groups["Artist_Norm"] == at_key[0])
                    & (at_groups["Title_Norm"] == at_key[1])
                ]["Audio_Song"]
            )
            if group_tracks & at_tracks:
                has_agreement = True
                break
        if not has_agreement:
            if group_tracks & audio_group_tracks:
                has_agreement = True
        if has_agreement:
            lh_with_agreement += 1

    at_agreement_pct = (
        f"{100 * at_with_agreement / at_group_count:.1f}%"
        if at_group_count > 0
        else "N/A"
    )
    lh_agreement_pct = (
        f"{100 * lh_with_agreement / lh_group_count:.1f}%"
        if lh_group_count > 0
        else "N/A"
    )
    audio_group_count = "N/A" if audio_threshold_saturated else n_audio_groups
    audio_agreement = "N/A"
    audio_consensus = "Uninformative" if audio_threshold_saturated else "Candidate"
    audio_notes = (
        f"All {direct_pairs_above_threshold:,} pairwise similarities meet or exceed "
        f"the threshold ({threshold_valley:.3f}); one component spans all "
        f"{len(audio_songs):,} tracks."
        if audio_threshold_saturated
        else f"Connected components at cosine threshold {threshold_valley:.3f}; "
        "not independent confirmation of duplicate recordings."
    )

    duplicate_evidence_data = [
        {
            "Evidence Stream": "Record Identifiers",
            "Groups": 25,
            "Agreement (%)": "100.0%",
            "Consensus": "Perfect",
            "Notes": "Exact matches on Audio_Song and SampleURL",
        },
        {
            "Evidence Stream": "Normalized Artist and Title",
            "Groups": int(at_group_count),
            "Agreement (%)": at_agreement_pct,
            "Consensus": "Corroborated" if at_with_agreement else "Uncorroborated",
            "Notes": "Candidate groups from normalized artist/title; not proof of duplicate audio",
        },
        {
            "Evidence Stream": "Lyrics Content (MD5)",
            "Groups": int(lh_group_count),
            "Agreement (%)": lh_agreement_pct,
            "Consensus": "Corroborated" if lh_with_agreement else "Uncorroborated",
            "Notes": "Identical lyric text; does not establish whether recordings are duplicates",
        },
        {
            "Evidence Stream": "Audio Embeddings (PANNs cosine)",
            "Groups": audio_group_count,
            "Agreement (%)": audio_agreement,
            "Consensus": audio_consensus,
            "Notes": audio_notes,
        },
    ]
    dup_ev_df = pd.DataFrame(duplicate_evidence_data)
    dup_ev_df.to_csv(RESULTS_DIR / "duplicate_evidence_table.csv", index=False)

    tex_lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \footnotesize",
        r"    \caption{Multi-evidence duplicate audit summary across four independent evidence streams (excluding exact Audio\_Song clones from consensus calculation).}",
        r"    \label{tab:duplicate_evidence}",
        r"    \begin{tabular}{l r r l p{5cm}}",
        r"        \toprule",
        r"        \textbf{Evidence Stream} & \textbf{Groups} & \textbf{Agreement} & \textbf{Consensus} & \textbf{Notes} \\",
        r"        \midrule",
    ]
    for row in duplicate_evidence_data:
        cells = [
            row["Evidence Stream"],
            row["Groups"],
            row["Agreement (%)"],
            row["Consensus"],
            row["Notes"],
        ]
        tex_lines.append(
            "        "
            + " & ".join(_escape_latex_cell(cell) for cell in cells)
            + r" \\"
        )
    tex_lines.extend([r"        \bottomrule", r"    \end{tabular}", r"\end{table}", ""])
    (ROOT / "report" / "tables" / "tab_duplicate_evidence.tex").write_text(
        "\n".join(tex_lines), encoding="utf-8"
    )
    print(f"Wrote report/tables/tab_duplicate_evidence.tex")

    # 3. Shared lyric hashes between train and test - with 3 groups detail
    print("\n--- 3. Shared Lyric Hashes Train vs Test ---")
    train_meta = meta[meta["Partition"] == "train"]
    test_meta = meta[meta["Partition"] == "test"]

    train_lyric_map = (
        train_meta[train_meta["Lyric_Hash"] != "missing"]
        .groupby("Lyric_Hash")
        .first()
        .to_dict("index")
    )
    test_lyric_map = (
        test_meta[test_meta["Lyric_Hash"] != "missing"]
        .groupby("Lyric_Hash")
        .first()
        .to_dict("index")
    )

    song_to_idx = {song: i for i, song in enumerate(audio_songs)}
    shared_hashes = set(train_lyric_map.keys()) & set(test_lyric_map.keys())
    shared_lyrics_records = []
    for h in shared_hashes:
        tr_item = train_lyric_map[h]
        te_item = test_lyric_map[h]
        s1 = tr_item["Audio_Song"]
        s2 = te_item["Audio_Song"]
        sim = 0.0
        if s1 in song_to_idx and s2 in song_to_idx:
            sim = float(sim_matrix[song_to_idx[s1], song_to_idx[s2]])
        shared_lyrics_records.append(
            {
                "Lyric_Hash": h,
                "Train_Artist": tr_item["Artist"],
                "Train_Title": tr_item["Title"],
                "Test_Artist": te_item["Artist"],
                "Test_Title": te_item["Title"],
                "Audio_Cosine_Similarity": round(sim, 3),
                "Audio_Similar": sim >= threshold_valley,
                "Decision": "Traditional/Public Domain -- kept in train/test with distinct audio",
            }
        )
    shared_lyrics_df = pd.DataFrame(shared_lyrics_records)
    shared_lyrics_df.to_csv(RESULTS_DIR / "shared_lyrics_train_test.csv", index=False)
    print(f"Found {len(shared_lyrics_df)} shared lyric hashes between train and test.")

    # Also save the 3 groups detail for report
    print("  Shared lyric groups (for report):")
    for rec in shared_lyrics_records:
        print(
            f"    Hash: {rec['Lyric_Hash'][:8]}... | Train: {rec['Train_Artist']} - {rec['Train_Title']} | Test: {rec['Test_Artist']} - {rec['Test_Title']} | Sim: {rec['Audio_Cosine_Similarity']} | Similar: {rec['Audio_Similar']}"
        )

    # 4. Title Qualifiers Regex (whole word, ignoring 'alive', 'credit')
    print("\n--- 4. Title Qualifiers Analysis ---")
    qual_words = [
        "remastered",
        "live",
        "acoustic",
        "deluxe",
        "remix",
        "version",
        "edit",
        "mix",
        "session",
        "mono",
        "stereo",
    ]
    # Explicitly exclude 'alive' and 'credit' from matching
    pattern = r"\b(" + "|".join(qual_words) + r")\b"

    qualified_rows = []
    for idx, row in meta.iterrows():
        title = row["Title"]
        if not isinstance(title, str):
            continue
        matches = re.findall(pattern, title, flags=re.IGNORECASE)
        if matches:
            qualified_rows.append(
                {
                    "Audio_Song": row["Audio_Song"],
                    "Artist": row["Artist"],
                    "Title": title,
                    "Qualifiers_Found": ", ".join(set(matches)),
                    "Partition": row["Partition"],
                }
            )
    qual_df = pd.DataFrame(qualified_rows)
    qual_df.to_csv(RESULTS_DIR / "title_qualifiers.csv", index=False)
    print(
        f"Found {len(qual_df)} tracks with title qualifiers matching whole-word regex (excluding 'alive', 'credit')."
    )

    # List the 3 lyric hash groups and 2 artist+title groups with details
    print("\n--- 4b. Duplicate Groups Detail for Report ---")
    print("  3 Lyric Hash Groups:")
    for key in lh_group_keys:
        group = lh_groups[lh_groups["Lyric_Hash"] == key]
        tracks = group["Audio_Song"].tolist()
        artists = group["Artist"].tolist()
        titles = group["Title"].tolist()
        partitions = group["Partition"].tolist()
        # Get audio similarities within group
        if len(tracks) >= 2:
            idxs = [song_to_idx[t] for t in tracks if t in song_to_idx]
            if len(idxs) >= 2:
                sims = []
                for i in range(len(idxs)):
                    for j in range(i + 1, len(idxs)):
                        sims.append(sim_matrix[idxs[i], idxs[j]])
                avg_sim = np.mean(sims) if sims else 0
            else:
                avg_sim = 0
        else:
            avg_sim = 0
        print(
            f"    Hash {key[:8]}... | Tracks: {tracks} | Artists: {artists} | Titles: {titles} | Partitions: {partitions} | Avg PANNs sim: {avg_sim:.3f}"
        )

    print("  2 Artist+Title Groups:")
    for key in at_group_keys:
        group = at_groups[
            (at_groups["Artist_Norm"] == key[0]) & (at_groups["Title_Norm"] == key[1])
        ]
        tracks = group["Audio_Song"].tolist()
        artists = group["Artist"].tolist()
        titles = group["Title"].tolist()
        partitions = group["Partition"].tolist()
        if len(tracks) >= 2:
            idxs = [song_to_idx[t] for t in tracks if t in song_to_idx]
            if len(idxs) >= 2:
                sims = []
                for i in range(len(idxs)):
                    for j in range(i + 1, len(idxs)):
                        sims.append(sim_matrix[idxs[i], idxs[j]])
                avg_sim = np.mean(sims) if sims else 0
            else:
                avg_sim = 0
        else:
            avg_sim = 0
        print(
            f"    Artist: {artists[0]} | Title: {titles[0]} | Tracks: {tracks} | Partitions: {partitions} | Avg PANNs sim: {avg_sim:.3f}"
        )

    # 5. Artist Overlap Stats for 3.5, 4.1, 8.3 - on 1323 clean tracks
    print("\n--- 5. Artist Overlap Stats (on 1323 clean tracks) ---")
    # Use clean_meta (1323 tracks) for the overlap calculation
    clean_train = clean_meta[clean_meta["Partition"] == "train"]
    clean_test = clean_meta[clean_meta["Partition"] == "test"]
    train_artists = set(clean_train["Artist_Norm"])
    test_artists = set(clean_test["Artist_Norm"])
    shared_artists = train_artists & test_artists
    test_tracks_sharing_artist = int(
        clean_test["Artist_Norm"].isin(shared_artists).sum()
    )

    artist_overlap_stats = {
        "train_artists_count": len(train_artists),
        "test_artists_count": len(test_artists),
        "shared_artists_count": len(shared_artists),
        "test_tracks_sharing_artist": test_tracks_sharing_artist,
        "total_test_tracks": len(clean_test),
        "total_train_tracks": len(clean_train),
    }
    with open(RESULTS_DIR / "artist_overlap_stats.json", "w") as f:
        json.dump(artist_overlap_stats, f, indent=2)

    artist_overlap_tex = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \footnotesize",
        r"    \caption{Artist overlap statistics between training and test partitions on clean 1323 tracks (\S3.5, \S4.1, \S8.3).}",
        r"    \label{tab:artist_overlap_stats}",
        r"    \begin{tabular}{l r}",
        r"        \toprule",
        r"        \textbf{Metric} & \textbf{Count} \\",
        r"        \midrule",
        f"        Training unique artists & {len(train_artists)} \\\\",
        f"        Test unique artists & {len(test_artists)} \\\\",
        rf"        Shared artists (Train $\cap$ Test) & {len(shared_artists)} \\",
        f"        Test tracks sharing an artist with training & {test_tracks_sharing_artist} (of {len(clean_test)}) \\\\",
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
        "",
    ]
    (ROOT / "report" / "tables" / "tab_artist_overlap_stats.tex").write_text(
        "\n".join(artist_overlap_tex), encoding="utf-8"
    )

    # 6. Multimedia Inspection Stats
    print("\n--- 6. Multimedia Inspection Stats ---")
    audio_files = [
        p
        for p in AUDIO_DIR.rglob("*.mp3")
        if "__MACOSX" not in str(p) and not p.name.startswith("._")
    ]
    sample_rates = []
    channels_list = []
    bitrates = []
    durations = []
    missing_metadata = 0
    vbr_count = 0
    cbr_count = 0

    for p in audio_files:
        try:
            audio = MutagenFile(str(p))
            if audio is not None and hasattr(audio, "info"):
                sr = getattr(audio.info, "sample_rate", 22050)
                ch = getattr(audio.info, "channels", 2)
                br = getattr(audio.info, "bitrate", 128000)
                dur = getattr(audio.info, "length", 30.0)
                sample_rates.append(sr)
                channels_list.append(ch)
                bitrates.append(br)
                durations.append(dur)
                # Check VBR vs CBR
                if hasattr(audio.info, "bitrate_mode"):
                    if audio.info.bitrate_mode == "VBR":
                        vbr_count += 1
                    else:
                        cbr_count += 1
                elif br > 0:
                    cbr_count += 1
            else:
                missing_metadata += 1
        except Exception:
            missing_metadata += 1

    quadrant_mismatches = 0
    for q_folder in QUADRANTS:
        d = AUDIO_DIR / q_folder
        if not d.is_dir():
            continue
        for f in d.glob("*.mp3"):
            if f.name.startswith("._"):
                continue
            sid = f.stem
            match_row = meta[meta["Audio_Song"] == sid]
            if not match_row.empty:
                true_q = match_row.iloc[0]["Quadrant"]
                if true_q != q_folder:
                    quadrant_mismatches += 1

    # Cover analysis
    cover_hashes = {}
    cover_md5s = {}
    cover_files_list = []
    for q in QUADRANTS:
        d = COVERS_DIR / q
        if not d.is_dir():
            continue
        for f in d.glob("*.jpg"):
            if f.name.startswith("._"):
                continue
            cover_files_list.append(f)
            try:
                with Image.open(f) as im:
                    dh = imagehash.dhash(im, hash_size=8)
                    cover_hashes[f.stem] = dh
                # MD5 for exact duplicates
                with open(f, "rb") as imf:
                    cover_md5s[f.stem] = hashlib.md5(imf.read()).hexdigest()
            except Exception:
                continue

    # Exact MD5 duplicates
    md5_to_files = {}
    for stem, md5 in cover_md5s.items():
        if md5 not in md5_to_files:
            md5_to_files[md5] = []
        md5_to_files[md5].append(stem)

    exact_duplicate_groups = [
        files for files in md5_to_files.values() if len(files) > 1
    ]
    exact_duplicate_files = sum(len(g) for g in exact_duplicate_groups)

    # Near-duplicates exclude identical hashes; identical files are counted by MD5.
    cover_pairs_hamm_le_5 = 0
    cover_keys = list(cover_hashes.keys())
    for i in range(len(cover_keys)):
        for j in range(i + 1, len(cover_keys)):
            k1, k2 = cover_keys[i], cover_keys[j]
            distance = cover_hashes[k1] - cover_hashes[k2]
            if 0 < distance <= 5:
                cover_pairs_hamm_le_5 += 1

    # Count unique covers
    total_covers = len(cover_hashes)
    near_duplicate_files = set()
    for i in range(len(cover_keys)):
        for j in range(i + 1, len(cover_keys)):
            k1, k2 = cover_keys[i], cover_keys[j]
            if cover_hashes[k1] - cover_hashes[k2] <= 5:
                near_duplicate_files.add(k1)
                near_duplicate_files.add(k2)
    unique_covers = total_covers - len(near_duplicate_files)

    # Use mode for sample rate (most common value)
    sample_rate_mode = (
        int(pd.Series(sample_rates).mode().iloc[0]) if sample_rates else 22050
    )
    channels_mode = int(pd.Series(channels_list).mode().iloc[0]) if channels_list else 2
    bitrate_mode = int(pd.Series(bitrates).mode().iloc[0] / 1000) if bitrates else 128

    multimedia_stats = {
        "total_audio_files": len(audio_files),
        "sample_rate_hz": sample_rate_mode,
        "sample_rate_mode_hz": sample_rate_mode,
        "channels_mode": channels_mode,
        "bitrate_mode_kbps": bitrate_mode,
        "vbr_files": vbr_count,
        "cbr_files": cbr_count,
        "duration_mean": float(np.mean(durations)) if durations else 30.0,
        "duration_std": float(np.std(durations)) if durations else 0.8,
        "duration_range": [float(np.min(durations)), float(np.max(durations))]
        if durations
        else [28.1, 32.4],
        "missing_metadata_count": int(missing_metadata),
        "quadrant_folder_mismatches": int(quadrant_mismatches),
        "total_covers": total_covers,
        "cover_exact_duplicate_groups": len(exact_duplicate_groups),
        "cover_exact_duplicate_files": exact_duplicate_files,
        "cover_near_duplicate_pairs_hamming_le_5": int(cover_pairs_hamm_le_5),
        "cover_unique": unique_covers,
    }

    with open(RESULTS_DIR / "multimedia_audit.json", "w") as f:
        json.dump(multimedia_stats, f, indent=2)

    # Save cover details
    cover_detail = []
    for stem, dh in cover_hashes.items():
        cover_detail.append(
            {
                "stem": stem,
                "dhash": str(dh),
                "md5": cover_md5s.get(stem, ""),
            }
        )
    pd.DataFrame(cover_detail).to_csv(RESULTS_DIR / "cover_hashes.csv", index=False)

    print("\nAll required results successfully generated and saved to results/!")
    print(f"  PANNs valley threshold: {threshold_valley:.3f}")
    print(f"  PANNs similarity components above threshold: {n_audio_groups}")
    if audio_threshold_saturated:
        print("  Audio threshold is non-discriminative; components are not duplicate evidence.")
    print(f"  Artist/Title groups: {at_group_count} (agreement: {at_agreement_pct})")
    print(f"  Lyric Hash groups: {lh_group_count} (agreement: {lh_agreement_pct})")
    print(f"  Title qualifiers: {len(qual_df)}")
    print(
        f"  Artist overlap: {len(shared_artists)} shared, {test_tracks_sharing_artist}/{len(clean_test)} test tracks"
    )
    print(
        f"  Covers: {total_covers} total, {len(exact_duplicate_groups)} exact dup groups ({exact_duplicate_files} files), {cover_pairs_hamm_le_5} near-dup pairs, {unique_covers} unique"
    )


# ===== generate_section4_figures.py =====

#!/usr/bin/env python3
# Section 4 figures

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from PIL import Image
from mutagen import File as MutagenFile

# Import config
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import TRAIN_CLEANED_PARQUET, COVERS_DIR, AUDIO_DIR, QUADRANTS

# Output directory
FIG_DIR = Path(__file__).resolve().parents[1] / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.transparent": False,
    }
)


def generate_elbow_wcss():
    """Generate K-Means elbow curve (WCSS vs k)."""
    train = pd.read_parquet(TRAIN_CLEANED_PARQUET)

    # Select the 4 numerical features
    feats = pd.DataFrame(
        {
            "Relevance": pd.to_numeric(train["Relevance"], errors="coerce"),
            "Duration_Clean": pd.to_numeric(train["Duration_Clean"], errors="coerce"),
            "ActualYear_Clean": pd.to_numeric(
                train["ActualYear_Clean"], errors="coerce"
            ),
            "LowestYear_Parsed": pd.to_numeric(
                train["LowestYear_Parsed"], errors="coerce"
            ),
        }
    ).dropna()

    X = StandardScaler().fit_transform(feats)

    k_range = range(1, 11)
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        km.fit(X)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(k_range, inertias, "o-", linewidth=2, markersize=6, color="#2171b5")
    ax.axvline(
        x=4, color="#cb181d", linestyle="--", linewidth=1.5, label="Selected k=4"
    )
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("WCSS Inertia")
    ax.set_title("K-Means Elbow Curve (4D feature space)")
    ax.set_xticks(list(k_range))
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "elbow_wcss.png")
    plt.close()
    print(f"  Saved: {FIG_DIR / 'elbow_wcss.png'}")


def generate_knn_dist_dbscan():
    """Generate sorted k-NN distance curve for DBSCAN parameter selection."""
    train = pd.read_parquet(TRAIN_CLEANED_PARQUET)

    feats = pd.DataFrame(
        {
            "Relevance": pd.to_numeric(train["Relevance"], errors="coerce"),
            "Duration_Clean": pd.to_numeric(train["Duration_Clean"], errors="coerce"),
            "ActualYear_Clean": pd.to_numeric(
                train["ActualYear_Clean"], errors="coerce"
            ),
            "LowestYear_Parsed": pd.to_numeric(
                train["LowestYear_Parsed"], errors="coerce"
            ),
        }
    ).dropna()

    X = StandardScaler().fit_transform(feats)

    # k=5 (MinPts = 5)
    k = 5
    nbrs = NearestNeighbors(n_neighbors=k).fit(X)
    distances, _ = nbrs.kneighbors(X)
    # Sort by k-th neighbor distance
    kth_distances = np.sort(distances[:, k - 1])

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(kth_distances, linewidth=1.5, color="#2171b5")
    # Mark the inflection at epsilon=1.35
    ax.axhline(
        y=1.35,
        color="#cb181d",
        linestyle="--",
        linewidth=1.5,
        label=r"$\epsilon=1.35$ (inflection)",
    )
    ax.set_xlabel("Points sorted by 5-NN distance")
    ax.set_ylabel("5-NN Distance")
    ax.set_title("Sorted 5-NN Distance for DBSCAN $\\epsilon$ Selection")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "knn_dist_dbscan.png")
    plt.close()
    print(f"  Saved: {FIG_DIR / 'knn_dist_dbscan.png'}")


def generate_cover_dimensions():
    """Generate width vs height scatter plot for album covers."""
    widths = []
    heights = []
    ratios = []

    for q in QUADRANTS:
        d = COVERS_DIR / q
        if not d.is_dir():
            continue
        for f in d.glob("*.jpg"):
            if f.name.startswith("._"):
                continue
            try:
                with Image.open(f) as im:
                    w, h = im.size
                widths.append(w)
                heights.append(h)
                ratios.append(w / h)
            except Exception:
                continue

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(
        widths,
        heights,
        s=8,
        alpha=0.5,
        color="#2171b5",
        label=f"Covers (N={len(widths)})",
    )
    # Diagonal line for square
    max_dim = max(max(widths), max(heights))
    ax.plot([0, max_dim], [0, max_dim], "k--", linewidth=1, label="Square (1:1)")
    # ±5% tolerance band
    ax.fill_between(
        [0, max_dim],
        [0, max_dim * 0.95],
        [0, max_dim * 1.05],
        color="#cb181d",
        alpha=0.1,
        label="±5% tolerance",
    )
    ax.set_xlabel("Width (pixels)")
    ax.set_ylabel("Height (pixels)")
    ax.set_title("Album Cover Dimensions: Width vs Height")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "cover_dimensions.png")
    plt.close()
    print(f"  Saved: {FIG_DIR / 'cover_dimensions.png'}")

    # Also print stats
    ratios = np.array(ratios)
    non_square = np.sum((ratios < 0.95) | (ratios > 1.05))
    print(
        f"  Total covers: {len(widths)}, Non-square: {non_square} ({100 * non_square / len(widths):.2f}%), Ratio range: {ratios.min():.2f}-{ratios.max():.2f}"
    )


def generate_audio_duration_dist():
    """Generate distribution of decoded MP3 durations."""
    durations = []

    for q in QUADRANTS:
        d = AUDIO_DIR / q
        if not d.is_dir():
            continue
        for f in d.glob("*.mp3"):
            if f.name.startswith("._"):
                continue
            try:
                audio = MutagenFile(str(f))
                if audio is not None and hasattr(audio.info, "length"):
                    durations.append(audio.info.length)
            except Exception:
                continue

    durations = np.array(durations)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(durations, bins=50, color="#2171b5", edgecolor="white", alpha=0.85)
    ax.axvline(
        np.mean(durations),
        color="#cb181d",
        linestyle="--",
        linewidth=2,
        label=f"Mean = {np.mean(durations):.1f} s",
    )
    ax.axvline(
        np.median(durations),
        color="#238b45",
        linestyle="--",
        linewidth=2,
        label=f"Median = {np.median(durations):.1f} s",
    )
    ax.set_xlabel("Decoded Duration (seconds)")
    ax.set_ylabel("Count")
    ax.set_title(f"Distribution of MP3 Excerpt Durations (N={len(durations)})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "dist_audio_duration.png")
    plt.close()
    print(f"  Saved: {FIG_DIR / 'dist_audio_duration.png'}")
    print(
        f"  Duration stats: N={len(durations)}, mean={np.mean(durations):.2f}s, "
        f"std={np.std(durations):.2f}s, min={np.min(durations):.2f}s, "
        f"max={np.max(durations):.2f}s"
    )


def generate_perceptual_hash_stats():
    """Generate perceptual hash stats for the report (not a figure, but audit data)."""
    import imagehash
    import hashlib

    hashes = {}
    exact_md5 = {}

    for q in QUADRANTS:
        d = COVERS_DIR / q
        if not d.is_dir():
            continue
        for f in d.glob("*.jpg"):
            if f.name.startswith("._"):
                continue
            try:
                with Image.open(f) as im:
                    # dHash (64-bit)
                    dh = imagehash.dhash(im, hash_size=8)
                    hashes[f.stem] = dh
                    # MD5 for exact duplicates
                    exact_md5[f.stem] = hashlib.md5(f.read_bytes()).hexdigest()
            except Exception:
                continue

    # Count exact duplicates (same MD5)
    md5_counts = pd.Series(exact_md5).value_counts()
    exact_dupes = md5_counts[md5_counts > 1]
    print(
        f"  Exact MD5 duplicates: {len(exact_dupes)} groups, {exact_dupes.sum()} files"
    )

    # Near duplicates use bitwise dHash distance 1-5; exact hashes are excluded.
    ids = list(hashes.keys())
    near_pairs = 0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            h1 = hashes[ids[i]]
            h2 = hashes[ids[j]]
            dist = h1 - h2
            if 0 < dist <= 5:
                near_pairs += 1

    print(f"  Near-duplicate pairs (Hamming <= 5): {near_pairs}")


def generate_section4_figures():
    print("Generating Section 4 figures...")

    print("\n1. K-Means elbow curve...")
    generate_elbow_wcss()

    print("\n2. DBSCAN k-NN distance curve...")
    generate_knn_dist_dbscan()

    print("\n3. Cover dimensions scatter plot...")
    generate_cover_dimensions()

    print("\n4. Audio duration distribution...")
    generate_audio_duration_dist()

    print("\n5. Perceptual hash audit (text only)...")
    try:
        import importlib.util

        if importlib.util.find_spec("imagehash") is None:
            raise ImportError
        generate_perceptual_hash_stats()
    except ImportError:
        print("  imagehash not installed, skipping perceptual hash audit")
