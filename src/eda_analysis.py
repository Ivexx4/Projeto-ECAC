#!/usr/bin/env python3
"""
Exploratory Data Analysis for ECAC Music Dataset
Project: Feature Engineering for Machine Learning - Music Emotion Recognition

Covers:
- Section 2: Data Understanding (2.1 Column roles, 2.2 Relational integrity, 2.3 Prior leakage suspicion)
- Section 3: Exploratory Analysis (3.1-3.5)

Uses train/test split from test_songs.csv (409 tracks held out).
All analysis on TRAIN partition only (N=914) to prevent leakage.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder
import warnings
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# Import centralized config and data loader
from config import (
    ROOT,
    RAW_DIR,
    RAW_MERGE_ECAC,
    RAW_MERGE_ORIGINAL,
    METADATA_CSV,
    AV_VALUES_CSV,
    TEST_SONGS_CSV,
    RESULTS_DIR,
    ensure_dirs,
)
from data import load_raw_data

PROJECT_ROOT = ROOT
DATA_DIR = RAW_MERGE_ECAC

METADATA_PATH = METADATA_CSV
AV_VALUES_PATH = AV_VALUES_CSV
TEST_SONGS_PATH = TEST_SONGS_CSV

MERGE_ORIGINAL_DIR = RAW_MERGE_ORIGINAL
MEDIA_DIR = RAW_DIR

OUTPUT_DIR = RESULTS_DIR

ensure_dirs()

# Column role classification per Section 2.1
COLUMN_ROLES = {
    # Identifiers (8)
    "Audio_Song": "identifier",
    "Lyric_Song": "identifier",
    "AllMusic Id": "identifier",
    "Artist": "identifier",
    "Title": "identifier",
    "SampleURL": "identifier",
    "AppearancesTrackIDs": "identifier",
    "AppearancesAlbumIDs": "identifier",
    # Physical/Temporal Measurements (5)
    "Duration": "physical_temporal",
    "ActualYear": "physical_temporal",
    "LowestYear": "physical_temporal",
    "Year": "physical_temporal",
    "Relevance": "physical_temporal",
    # Psychometric/Taxonomic (14: 7 tags + 7 weights)
    "Genres": "psychometric_taxonomic",
    "GenreWeights": "psychometric_taxonomic",
    "Moods": "psychometric_taxonomic",
    "MoodsAll": "psychometric_taxonomic",
    "MoodsAllWeights": "psychometric_taxonomic",
    "Themes": "psychometric_taxonomic",
    "ThemeWeights": "psychometric_taxonomic",
    "Styles": "psychometric_taxonomic",
    "StyleWeights": "psychometric_taxonomic",
    # Target and Administrative (6)
    "Quadrant": "target",
    "AllMusic Extraction Date": "administrative",
    "Sample": "administrative",
    "num_Genres": "administrative",  # damaged - effectively empty
    "num_MoodsAll": "administrative",  # damaged - effectively empty
    # Derived (from av_values.csv)
    "Arousal": "target_continuous",
    "Valence": "target_continuous",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def load_data():
    """Load and merge metadata with arousal/valence values."""
    meta, av, _ = load_raw_data()
    merged = meta.merge(av, on=["Audio_Song", "Lyric_Song"], how="left")
    return meta, av, merged


# ============================================================
# SECTION 2: DATA UNDERSTANDING
# ============================================================


def section_2_1_column_roles(meta, av, merged):
    """Section 2.1: What is each column supposed to contain? Which are measurements, which are identifiers, which are administrative?"""
    print("\n" + "=" * 80)
    print("SECTION 2.1: COLUMN CONTENT, ROLE, AND TYPOLOGY")
    print("=" * 80)

    print("\nColumn classification (per DATA_DICTIONARY.md and project brief):")
    print("-" * 80)

    role_groups = {}
    for col, role in COLUMN_ROLES.items():
        if role not in role_groups:
            role_groups[role] = []
        role_groups[role].append(col)

    role_labels = {
        "identifier": "Identifiers (8)",
        "physical_temporal": "Physical/Temporal Measurements (5)",
        "psychometric_taxonomic": "Psychometric/Taxonomic (14: 7 tags + 7 weights)",
        "target": "Target (1)",
        "target_continuous": "Target Continuous (2: Arousal, Valence)",
        "administrative": "Target and Administrative (6)",
    }

    for role, cols in role_groups.items():
        print(f"\n{role_labels.get(role, role)}: {len(cols)} columns")
        for col in cols:
            in_meta = col in meta.columns
            in_av = col in av.columns
            source = []
            if in_meta:
                source.append("metadata.csv")
            if in_av:
                source.append("av_values.csv")
            print(f"  {col:<30} Source: {', '.join(source)}")

    print(f"\nTotal columns in merged: {len(merged.columns)}")
    print(f"Columns from metadata.csv: {len(meta.columns)}")
    print(f"Columns from av_values.csv: {len(av.columns)}")

    # Missing rates for key columns
    print("\nMissing rates for target/admin columns:")
    for col in [
        "Quadrant",
        "AllMusic Extraction Date",
        "Sample",
        "num_Genres",
        "num_MoodsAll",
    ]:
        if col in merged.columns:
            null_pct = merged[col].isnull().sum() / len(merged) * 100
            print(f"  {col:<30} {null_pct:.1f}% null")


def section_2_2_relational_integrity(meta, av, merged):
    """Section 2.2: Do the four sources join one to one? If not, where does it break, and what follows from that?"""
    print("\n" + "=" * 80)
    print("SECTION 2.2: RELATIONAL INTEGRITY OF THE FOUR SOURCES")
    print("=" * 80)

    # 1. Metadata-Target Join
    print("\n1. Metadata-Target Join (metadata.csv <-> av_values.csv):")
    meta_audio = set(meta["Audio_Song"].unique())
    av_audio = set(av["Audio_Song"].unique())

    print(f"   Unique Audio_Song in metadata: {len(meta_audio)}")
    print(f"   Unique Audio_Song in av_values: {len(av_audio)}")
    print(f"   Intersection: {len(meta_audio & av_audio)}")
    print(f"   In metadata only: {len(meta_audio - av_audio)}")
    print(f"   In av_values only: {len(av_audio - meta_audio)}")

    # Check 1:1 join on merged
    merged_dedup = merged.drop_duplicates(subset="Audio_Song", keep="first")
    print(f"   Merged (deduplicated): {len(merged_dedup)} unique tracks")

    # 2. Multimedia Coverage
    print("\n2. Multimedia Coverage:")

    # Count audio files
    audio_dir = MEDIA_DIR / "audio"
    lyric_dir = MEDIA_DIR / "lyrics"
    cover_dir = MEDIA_DIR / "album_covers"

    audio_files = set()
    if audio_dir.exists():
        for q in ["Q1", "Q2", "Q3", "Q4"]:
            q_dir = audio_dir / q
            if q_dir.exists():
                audio_files.update(f.stem for f in q_dir.glob("*.mp3"))

    lyric_files = set()
    if lyric_dir.exists():
        for q in ["Q1", "Q2", "Q3", "Q4"]:
            q_dir = lyric_dir / q
            if q_dir.exists():
                lyric_files.update(f.stem for f in q_dir.glob("*.txt"))

    cover_files = set()
    if cover_dir.exists():
        for q in ["Q1", "Q2", "Q3", "Q4"]:
            q_dir = cover_dir / q
            if q_dir.exists():
                cover_files.update(f.stem for f in q_dir.glob("*.jpg"))

    print(f"   Audio files (MP3): {len(audio_files)}")
    print(f"   Lyric files (TXT): {len(lyric_files)}")
    print(f"   Cover files (JPG): {len(cover_files)}")
    print(f"   Clean tracks (merged_dedup): {len(merged_dedup)}")

    clean_audio_ids = set(merged_dedup["Audio_Song"].unique())
    missing_audio = clean_audio_ids - audio_files
    missing_lyrics = clean_audio_ids - lyric_files
    missing_covers = clean_audio_ids - cover_files

    print(f"   Missing audio: {len(missing_audio)}")
    print(f"   Missing lyrics: {len(missing_lyrics)}")
    print(f"   Missing covers: {len(missing_covers)}")

    # 3. Methodological Consequence
    print("\n3. Methodological Consequence:")
    print(f"   The multimodal pipeline never discards tracks due to missing covers,")
    print(f"   relying instead on neutral latent imputation or conditional processing.")


def section_2_3_prior_leakage_suspicion():
    """Section 2.3: From the documentation alone, before computing anything: which columns are suspected of giving away the target?"""
    print("\n" + "=" * 80)
    print("SECTION 2.3: PRIOR SUSPICION OF TARGET LEAKAGE VIA DOCUMENTATION")
    print("=" * 80)

    print(
        "\nCritical reading of DATA_DICTIONARY.md and Louro et al. (2026) prior to computation:"
    )
    print("established the following a priori list of suspect columns:")

    print("\n1. CRITICAL SUSPICION / FATAL LEAKAGE:")
    print("   - MoodsAll: MERGE annotations project AllMusic tags onto Russell's axes")
    print("     via Warriner et al.'s norms for 13,915 English lemmas [4].")
    print(
        "   - Moods: Reduced vocabulary derived from MoodsAll; retains target information."
    )

    print("\n2. INTERMEDIATE SUSPICION:")
    print(
        "   - Genres: Strong a priori correlations with affect (e.g., 'Classical' -> Q4,"
    )
    print("     'Metal' -> Q2). Not definitional but highly predictive.")
    print("   - Styles: Similar to Genres; style tags carry emotional connotations.")
    print(
        "   - Themes: Thematic tags (e.g., 'Love', 'Death', 'Celebration') directly map"
    )
    print("     to valence/arousal regions.")

    print("\n3. NO THEORETICAL RISK (require empirical testing):")
    print("   - Physical attributes: Duration, ActualYear, Relevance")
    print(
        "   - Administrative: AllMusic Extraction Date, Sample, num_Genres, num_MoodsAll"
    )
    print("   - Identifiers: Audio_Song, Lyric_Song, AllMusic Id, Artist, Title,")
    print("     SampleURL, AppearancesTrackIDs, AppearancesAlbumIDs")
    print("   - Temporal: Year, LowestYear (release dates, not composition)")

    print(
        "\nRecorded before any computation. This list will be compared with empirical MI in Section 3.4."
    )

    return {
        "critical": ["MoodsAll", "Moods"],
        "intermediate": ["Genres", "Styles", "Themes"],
        "no_risk": [
            "Duration",
            "ActualYear",
            "Relevance",
            "Year",
            "LowestYear",
            "AllMusic Extraction Date",
            "Sample",
            "num_Genres",
            "num_MoodsAll",
            "Audio_Song",
            "Lyric_Song",
            "AllMusic Id",
            "Artist",
            "Title",
            "SampleURL",
            "AppearancesTrackIDs",
            "AppearancesAlbumIDs",
        ],
    }


def generate_histograms(df, output_dir):
    """Generate histograms for each numeric column (Section 3.1 suggested output)."""
    print("\n" + "=" * 80)
    print("GENERATING HISTOGRAMS FOR NUMERIC COLUMNS")
    print("=" * 80)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Exclude target columns and identifier-like numerics
    exclude = {"Quadrant", "Arousal", "Valence", "Sample"}
    plot_cols = [c for c in numeric_cols if c not in exclude]

    if not plot_cols:
        print("  No numeric columns to plot")
        return

    n_cols = 3
    n_rows = (len(plot_cols) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes

    for i, col in enumerate(plot_cols):
        ax = axes[i]
        data = df[col].dropna()
        if len(data) > 0:
            ax.hist(data, bins=30, edgecolor="black", alpha=0.7)
            ax.set_title(f"{col} (n={len(data)}, nulls={df[col].isnull().sum()})")
            ax.set_xlabel(col)
            ax.set_ylabel("Frequency")

    # Hide unused subplots
    for i in range(len(plot_cols), len(axes)):
        axes[i].set_visible(False)

    plt.suptitle("Histograms of Numeric Columns (Train Partition)", fontsize=14)
    plt.tight_layout()
    hist_path = output_dir / "histograms_numeric.png"
    plt.savefig(hist_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {hist_path}")


def generate_mi_bar_chart(mi_df, output_dir, dataset_name="Train"):
    """Generate sorted bar chart of MI with target (Section 3.3 suggested output)."""
    print("\n" + "=" * 80)
    print(f"GENERATING MI BAR CHART ({dataset_name})")
    print("=" * 80)

    # Filter out error rows
    plot_df = mi_df.dropna(subset=["mi_nats"]).copy()

    plt.figure(figsize=(10, max(8, len(plot_df) * 0.3)))
    colors = [
        "red" if row["is_identifier"] else "steelblue" for _, row in plot_df.iterrows()
    ]

    plt.barh(range(len(plot_df)), plot_df["mi_nats"], color=colors, edgecolor="black")
    plt.yticks(range(len(plot_df)), plot_df["column"])
    plt.xlabel("Mutual Information (nats)")
    plt.title(
        f"MI with Quadrant - Sorted ({dataset_name} Partition, N={len(plot_df)} columns)"
    )
    plt.gca().invert_yaxis()

    # Add value labels
    for i, (_, row) in enumerate(plot_df.iterrows()):
        plt.text(
            row["mi_nats"] + 0.01, i, f"{row['mi_nats']:.3f}", va="center", fontsize=8
        )

    # Legend
    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor="steelblue", edgecolor="black", label="Metadata feature"),
        Patch(
            facecolor="red", edgecolor="black", label="Identifier (spuriously high MI)"
        ),
    ]
    plt.legend(handles=legend_elements, loc="lower right")

    plt.tight_layout()
    chart_path = output_dir / f"mi_bar_chart_{dataset_name.lower()}.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {chart_path}")


def split_train_test(merged):
    """Split merged data into train/test using test_songs.csv.
    First deduplicate by Audio_Song (keep first occurrence).
    """
    # Deduplicate by Audio_Song first
    merged_dedup = merged.drop_duplicates(
        subset="Audio_Song", keep="first"
    ).reset_index(drop=True)
    print(
        f"After deduplication: {len(merged_dedup)} unique tracks (was {len(merged)} rows)"
    )

    test_songs = pd.read_csv(TEST_SONGS_PATH)
    test_audio_ids = set(test_songs["Audio_Song"].unique())

    # Split on Audio_Song
    is_test = merged_dedup["Audio_Song"].isin(test_audio_ids)
    test_df = merged_dedup[is_test].copy()
    train_df = merged_dedup[~is_test].copy()

    print(
        f"Test partition: {len(test_df)} rows, {test_df['Audio_Song'].nunique()} unique tracks"
    )
    print(
        f"Train partition: {len(train_df)} rows, {train_df['Audio_Song'].nunique()} unique tracks"
    )
    print(
        f"Test Quadrant distribution:\n{test_df['Quadrant'].value_counts().sort_index()}"
    )
    print(
        f"Train Quadrant distribution:\n{train_df['Quadrant'].value_counts().sort_index()}"
    )

    return train_df, test_df


def clean_duration(df):
    """Clean Duration: handle -1 sentinel, convert ms to s where needed."""
    dur = df["Duration"].copy()
    # -1 is sentinel for missing
    dur = dur.replace(-1, np.nan)
    # Values > 5000 are likely milliseconds (5000ms = 5s, but tracks are ~200s)
    # Actually: median is ~200s, so > 5000s is definitely wrong (ms would be 200,000)
    # Wait: 505,000 max. If ms: 505,000ms = 505s (reasonable). If s: 505,000s = 5.8 days (wrong)
    # Median 200s. Values > 1000s are suspicious.
    # Let's assume: values > 10000 are ms, values 1000-10000 are ambiguous, < 1000 are seconds
    # Actually simpler: if value > 1000, divide by 1000 (ms -> s)
    dur_clean = dur.copy()
    mask_ms = dur_clean > 1000
    dur_clean[mask_ms] = dur_clean[mask_ms] / 1000
    return dur_clean


def clean_actual_year(df):
    """Clean ActualYear: replace 9999 with NaN, convert to numeric."""
    ay = df["ActualYear"].copy()
    # Replace 9999 with NaN
    ay = ay.replace(9999, np.nan)
    # Convert to numeric
    ay = pd.to_numeric(ay, errors="coerce")
    return ay


def describe_columns(df, name="Dataset"):
    """Print comprehensive description of all columns."""
    print("=" * 80)
    print(f"1. COLUMN-BY-COLUMN DESCRIPTION ({name}, N={len(df)})")
    print("=" * 80)

    for col in df.columns:
        nulls = df[col].isnull().sum()
        null_pct = nulls / len(df) * 100
        unique = df[col].nunique()
        dtype = df[col].dtype

        print(f"\n--- {col} ---")
        print(f"  Type: {dtype} | Nulls: {nulls} ({null_pct:.1f}%) | Unique: {unique}")

        if pd.api.types.is_numeric_dtype(df[col]):
            print(
                f"  Stats: min={df[col].min():.3f}, max={df[col].max():.3f}, "
                f"mean={df[col].mean():.3f}, median={df[col].median():.3f}"
            )
        else:
            top_vals = df[col].value_counts().head(5)
            print(f"  Top values:\n{top_vals.to_string()}")


def check_empty_constant_columns(df):
    """Identify completely empty, constant, and near-constant columns."""
    print("\n" + "=" * 80)
    print("2. DATA QUALITY: EMPTY / CONSTANT COLUMNS")
    print("=" * 80)

    empty_cols = []
    constant_cols = []
    near_constant_cols = []

    for col in df.columns:
        null_pct = df[col].isnull().sum() / len(df) * 100
        nunique = df[col].nunique()

        if null_pct == 100:
            empty_cols.append(col)
        elif nunique <= 1:
            constant_cols.append(col)
        elif nunique == 2:
            vc = df[col].value_counts(normalize=True)
            if vc.iloc[0] > 0.95:
                near_constant_cols.append((col, null_pct, vc.iloc[0] * 100))

    print(f"\nCompletely empty (100% null): {empty_cols if empty_cols else 'None'}")
    print(f"Constant (nunique=1): {constant_cols if constant_cols else 'None'}")
    print(f"Near-constant (nunique=2, one value >95%):")
    for col, null_pct, dominant_pct in near_constant_cols:
        print(f"  {col}: null%={null_pct:.1f}%, dominant%={dominant_pct:.1f}%")


def check_semantic_mismatches(df):
    """Identify columns measuring something different from their name."""
    print("\n" + "=" * 80)
    print("3. DATA QUALITY: SEMANTIC MISMATCHES (name vs content)")
    print("=" * 80)

    issues = []

    # Duration: should be seconds > 0, but has negatives and huge values
    if "Duration" in df.columns:
        dur = df["Duration"].dropna()
        neg = (dur < 0).sum()
        huge = (dur > 1000).sum()
        huge_pct = huge / len(dur) * 100
        if neg > 0 or huge_pct > 1:
            issues.append(
                f"Duration: {neg} negative values, {huge} values >1000s ({huge_pct:.1f}%) - likely mixed units (ms vs s)"
            )

    # Year/LowestYear: mixed formats
    for col in ["Year", "LowestYear"]:
        if col in df.columns:
            sample = df[col].dropna().astype(str).head(20)
            has_slash = sample.str.contains("/").any()
            has_dash = sample.str.contains("-").any()
            if has_slash and has_dash:
                issues.append(f"{col}: Mixed formats (DD/MM/YYYY and YYYY-??-??)")

    # ActualYear: 9999 placeholder
    if "ActualYear" in df.columns:
        n_9999 = (df["ActualYear"] == 9999).sum()
        if n_9999 > 0:
            issues.append(
                f"ActualYear: {n_9999} rows have value 9999 (placeholder for unknown)"
            )

    # num_Genres / num_MoodsAll: nearly empty
    for col in ["num_Genres", "num_MoodsAll"]:
        if col in df.columns:
            null_pct = df[col].isnull().sum() / len(df) * 100
            if null_pct > 90:
                issues.append(f"{col}: {null_pct:.1f}% null (effectively empty)")

    # Tag/Weight count mismatches
    tag_weight_pairs = [
        ("Genres", "GenreWeights"),
        ("MoodsAll", "MoodsAllWeights"),
        ("Themes", "ThemeWeights"),
        ("Styles", "StyleWeights"),
    ]
    for tag_col, weight_col in tag_weight_pairs:
        if tag_col in df.columns and weight_col in df.columns:
            mismatches = 0
            for idx, row in df.iterrows():
                if pd.notna(row[tag_col]) and pd.notna(row[weight_col]):
                    n_tags = len(str(row[tag_col]).split(","))
                    n_weights = len(str(row[weight_col]).split(","))
                    if n_tags != n_weights:
                        mismatches += 1
            if mismatches > 0:
                issues.append(
                    f"{tag_col}/{weight_col}: {mismatches} rows have tag/weight count mismatch"
                )

    # Moods vs MoodsAll: should be reduced vocabulary
    if "Moods" in df.columns and "MoodsAll" in df.columns:
        identical = 0
        for idx, row in df.iterrows():
            if pd.notna(row["Moods"]) and pd.notna(row["MoodsAll"]):
                if str(row["Moods"]) == str(row["MoodsAll"]):
                    identical += 1
        if identical > 0:
            issues.append(
                f"Moods/MoodsAll: {identical} rows have identical values (Moods not actually reduced)"
            )

    # Duplicate Audio_Song
    if "Audio_Song" in df.columns:
        dup_count = df["Audio_Song"].duplicated().sum()
        if dup_count > 0:
            issues.append(
                f"Audio_Song: {dup_count} duplicate values ({dup_count * 2} rows)"
            )

    # Anacronismos: ActualYear < LowestYear (after cleaning)
    if "ActualYear" in df.columns and "LowestYear" in df.columns:
        # Parse LowestYear to extract year for comparison
        ly = df["LowestYear"].dropna().astype(str)
        # Extract year from formats like "1994-??-??" or "DD/MM/YYYY"
        ly_years = ly.str.extract(r"(\d{4})")[0]
        ly_years = pd.to_numeric(ly_years, errors="coerce")

        ay = pd.to_numeric(df["ActualYear"].replace(9999, np.nan), errors="coerce")

        # Align indices
        common_idx = ay.dropna().index.intersection(ly_years.dropna().index)
        if len(common_idx) > 0:
            ay_clean = ay.loc[common_idx]
            ly_clean = ly_years.loc[common_idx]
            anachronisms = (ay_clean < ly_clean).sum()
            if anachronisms > 0:
                issues.append(
                    f"Anacronismos: {int(anachronisms)} rows have ActualYear < LowestYear"
                )

    for issue in issues:
        print(f"  - {issue}")
    if not issues:
        print("  No major semantic mismatches found.")


def compute_mutual_information(df, target_col="Quadrant"):
    """Compute MI between each column and Quadrant target."""
    print("\n" + "=" * 80)
    print("4. MUTUAL INFORMATION WITH QUADRANT (target)")
    print("=" * 80)

    if target_col not in df.columns:
        print(f"  {target_col} column not found!")
        return None

    # Encode target
    le_target = LabelEncoder()
    y = le_target.fit_transform(df[target_col])
    target_classes = le_target.classes_
    print(f"  Target classes: {target_classes}")
    print(f"  Class distribution: {pd.Series(y).value_counts().sort_index().to_dict()}")

    # Target entropy
    from scipy.stats import entropy

    target_probs = pd.Series(y).value_counts(normalize=True).sort_index()
    target_entropy = entropy(target_probs, base=np.e)
    print(f"  Target entropy H(Y): {target_entropy:.3f} nats")

    # Identifier columns that are essentially unique (high cardinality = spuriously high MI)
    identifier_cols = {
        "Audio_Song",
        "Lyric_Song",
        "AllMusic Id",
        "Title",
        "SampleURL",
        "AppearancesTrackIDs",
        "AppearancesAlbumIDs",
    }

    mi_results = []

    for col in df.columns:
        if col == target_col:
            continue

        is_identifier = col in identifier_cols

        try:
            if pd.api.types.is_numeric_dtype(df[col]):
                # Numeric column
                X = df[col].fillna(df[col].median()).values.reshape(-1, 1)
                mi = mutual_info_classif(X, y, random_state=42, n_neighbors=3)[0]
                col_type = "numeric"
            else:
                # Categorical column - label encode
                X = df[col].fillna("MISSING").astype(str)
                le = LabelEncoder()
                X_encoded = le.fit_transform(X).reshape(-1, 1)

                # Permutation-based null correction for cardinality/overfitting
                # Calculate MI for the real target
                mi = mutual_info_classif(
                    X_encoded, y, random_state=42, n_neighbors=3, discrete_features=True
                )[0]

                # Estimate null MI via target permutation (baseline)
                null_mi_scores = []
                rng = np.random.default_rng(seed=100)
                for _ in range(100):  # 100 permutations
                    y_perm = rng.permutation(y)
                    null_mi = mutual_info_classif(
                        X_encoded,
                        y_perm,
                        random_state=42,
                        n_neighbors=3,
                        discrete_features=True,
                    )[0]
                    null_mi_scores.append(null_mi)

                mi = max(0, mi - np.mean(null_mi_scores))
                col_type = "categorical"

            mi_results.append(
                {
                    "column": col,
                    "mi_nats": mi,
                    "mi_pct_H": (mi / target_entropy * 100)
                    if target_entropy > 0
                    else 0,
                    "type": col_type,
                    "null_pct": df[col].isnull().sum() / len(df) * 100,
                    "nunique": df[col].nunique(),
                    "is_identifier": is_identifier,
                }
            )
        except Exception as e:
            print(f"  Error computing MI for {col}: {e}")
            mi_results.append(
                {
                    "column": col,
                    "mi_nats": np.nan,
                    "mi_pct_H": np.nan,
                    "type": "error",
                    "null_pct": df[col].isnull().sum() / len(df) * 100,
                    "nunique": df[col].nunique(),
                    "is_identifier": is_identifier,
                }
            )

    # Sort by MI descending
    mi_df = (
        pd.DataFrame(mi_results)
        .sort_values("mi_nats", ascending=False)
        .reset_index(drop=True)
    )
    mi_df["rank"] = range(1, len(mi_df) + 1)

    print(
        f"\n{'Rank':<5} {'Column':<30} {'MI (nats)':<10} {'%H(Y)':<8} {'Type':<12} {'Null%':<7} {'Unique':<7} {'Note'}"
    )
    print("-" * 100)
    for _, row in mi_df.iterrows():
        mi_str = f"{row['mi_nats']:.4f}" if not np.isnan(row["mi_nats"]) else "ERROR"
        pct_str = f"{row['mi_pct_H']:.1f}%" if not np.isnan(row["mi_pct_H"]) else "N/A"
        note = " (ID column - spurious MI)" if row["is_identifier"] else ""
        print(
            f"{int(row['rank']):<5} {row['column']:<30} {mi_str:<10} {pct_str:<8} {row['type']:<12} {row['null_pct']:<7.1f} {int(row['nunique']):<7} {note}"
        )

    return mi_df, target_entropy


def quadrant_continuous_stats(df):
    """Show mean of continuous variables per quadrant."""
    print("\n" + "=" * 80)
    print("5. CONTINUOUS VARIABLE MEANS PER QUADRANT")
    print("=" * 80)

    # Use cleaned versions where available
    continuous_cols = [
        "Arousal",
        "Valence",
        "Relevance",
        "Duration_Clean",
        "ActualYear_Clean",
    ]
    available = [c for c in continuous_cols if c in df.columns]

    if available:
        stats = df.groupby("Quadrant")[available].mean()
        print(stats.round(3).to_string())

    # Also show Arousal/Valence ranges per quadrant
    if "Arousal" in df.columns and "Valence" in df.columns:
        print("\nArousal/Valence ranges per quadrant:")
        for q in sorted(df["Quadrant"].unique()):
            subset = df[df["Quadrant"] == q]
            print(
                f"  {q}: Arousal [{subset['Arousal'].min():.3f}, {subset['Arousal'].max():.3f}] "
                f"| Valence [{subset['Valence'].min():.3f}, {subset['Valence'].max():.3f}]"
            )


def check_identifier_formats(df):
    """Analyze Audio_Song / Lyric_Song format patterns."""
    print("\n" + "=" * 80)
    print("6. IDENTIFIER FORMAT ANALYSIS")
    print("=" * 80)

    if "Audio_Song" in df.columns and "Lyric_Song" in df.columns:
        mt_audio = df["Audio_Song"].str.startswith("MT").sum()
        a_audio = df["Audio_Song"].str.startswith("A").sum()
        other_audio = len(df) - mt_audio - a_audio

        print(f"Audio_Song formats: MT={mt_audio}, A={a_audio}, Other={other_audio}")

        match = (df["Audio_Song"] == df["Lyric_Song"]).sum()
        mismatch = len(df) - match
        print(f"Audio_Song == Lyric_Song: {match} match, {mismatch} mismatch")

        if "AllMusic Id" in df.columns:
            not_found = (df["AllMusic Id"] == "not_found").sum()
            print(f"AllMusic Id == 'not_found': {not_found}")


def analyze_artist_overlap(train_df, test_df):
    """Analyze artist concentration and train/test overlap."""
    print("\n" + "=" * 80)
    print("7. ARTIST CONCENTRATION AND TRAIN/TEST OVERLAP")
    print("=" * 80)

    # Overall artist stats
    all_artists = pd.concat([train_df["Artist"], test_df["Artist"]])
    artist_counts = all_artists.value_counts()
    n_unique = len(artist_counts)
    n_single = (artist_counts == 1).sum()
    n_multi = (artist_counts >= 2).sum()

    print(f"Total unique artists: {n_unique}")
    print(f"Artists with 1 track: {n_single} ({n_single / n_unique * 100:.1f}%)")
    print(f"Artists with >=2 tracks: {n_multi} ({n_multi / n_unique * 100:.1f}%)")
    print(f"Top artists:\n{artist_counts.head(10).to_string()}")

    # Train/Test artist sets
    train_artists = set(train_df["Artist"].unique())
    test_artists = set(test_df["Artist"].unique())

    shared_artists = train_artists & test_artists
    train_only = train_artists - test_artists
    test_only = test_artists - train_artists

    print(f"\nTrain artists: {len(train_artists)}")
    print(f"Test artists: {len(test_artists)}")
    print(f"Shared artists: {len(shared_artists)}")
    print(f"Train-only artists: {len(train_only)}")
    print(f"Test-only artists: {len(test_only)}")

    # Test songs with artist in train
    test_songs_shared = test_df[test_df["Artist"].isin(shared_artists)]
    n_test_shared = len(test_songs_shared)
    pct_test_shared = n_test_shared / len(test_df) * 100

    print(
        f"\nTest songs sharing artist with train: {n_test_shared} / {len(test_df)} ({pct_test_shared:.2f}%)"
    )

    # With orthographic normalization (lowercase, strip)
    train_artists_norm = {a.lower().strip() for a in train_artists}
    test_artists_norm = {a.lower().strip() for a in test_artists}
    shared_norm = train_artists_norm & test_artists_norm

    test_songs_shared_norm = test_df[
        test_df["Artist"].str.lower().str.strip().isin(shared_norm)
    ]
    n_test_shared_norm = len(test_songs_shared_norm)
    pct_test_shared_norm = n_test_shared_norm / len(test_df) * 100

    print(
        f"Test songs sharing artist (normalized): {n_test_shared_norm} / {len(test_df)} ({pct_test_shared_norm:.2f}%)"
    )

    return {
        "train_artist_counts": train_df["Artist"].value_counts(),
        "test_artist_counts": test_df["Artist"].value_counts(),
        "n_train_artists": len(train_artists),
        "n_test_artists": len(test_artists),
        "n_shared_artists": len(shared_artists),
        "n_test_songs_overlap": n_test_shared,
        "pct_test_songs_overlap": pct_test_shared,
        "n_test_songs_overlap_norm": n_test_shared_norm,
        "pct_test_songs_overlap_norm": pct_test_shared_norm,
    }


def generate_correlation_plots(train_df, output_dir):
    """Generate correlation matrix and pairwise scatter plots."""
    print("\n" + "=" * 80)
    print("8. GENERATING CORRELATION PLOTS")
    print("=" * 80)

    continuous_cols = ["Arousal", "Valence", "Relevance", "Duration"]
    available = [c for c in continuous_cols if c in train_df.columns]

    if len(available) < 2:
        print("  Not enough continuous columns for plots")
        return

    # Clean duration for plotting
    plot_df = train_df[available + ["Quadrant"]].copy()
    if "Duration" in plot_df.columns:
        plot_df["Duration"] = clean_duration(plot_df)

    # 1. Correlation matrix
    plt.figure(figsize=(8, 6))
    corr_matrix = plot_df[available].corr()
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        center=0,
        square=True,
        cbar_kws={"label": "Pearson r"},
    )
    plt.title("Pearson Correlation Matrix (Train Partition)")
    plt.tight_layout()
    corr_path = output_dir / "correlation_matrix.png"
    plt.savefig(corr_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {corr_path}")

    # 2. Pairwise scatter matrix
    try:
        g = sns.pairplot(
            plot_df,
            vars=available,
            hue="Quadrant",
            palette="tab10",
            corner=True,
            height=2.5,
        )
        g.fig.suptitle(
            "Bivariate Scatter with Marginal Density per Quadrant (Train)", y=1.02
        )
        scatter_path = output_dir / "pairwise_scatter_matrix.png"
        plt.savefig(scatter_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {scatter_path}")
    except Exception as e:
        print(f"  Error generating pairplot: {e}")


def emit_column_summary_tex(
    train_clean: pd.DataFrame, full_clean: pd.DataFrame, out_path: Path
) -> None:
    """Generate tab_column_summary.tex with per-column descriptive stats.

    Writes a table* environment with per-column min/median/IQR on train (N=914)
    and full clean corpus (N=1323), side by side. Consistent with §3.1 prose
    values and the "30 columns (27 original + 3 derived)" claim.
    """

    # Columns to report: all columns present in train_clean
    all_cols = list(train_clean.columns)

    def compute_stats(df, n):
        """Return dict: col -> {min, median, iqr} for numeric cols."""
        stats = {}
        for col in all_cols:
            if col not in df.columns:
                continue
            col_data = df[col].dropna()
            if len(col_data) == 0:
                continue
            null_pct = df[col].isnull().sum() / n * 100
            unique = col_data.nunique()
            if pd.api.types.is_numeric_dtype(col_data):
                stats[col] = {
                    "min": float(col_data.min()),
                    "median": float(col_data.median()),
                    "iqr": float(col_data.quantile(0.75) - col_data.quantile(0.25)),
                    "null_pct": null_pct,
                    "unique": unique,
                }
        return stats

    train_stats = compute_stats(train_clean, len(train_clean))
    full_stats = compute_stats(full_clean, len(full_clean))

    # Build LaTeX table*
    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"    \centering")
    lines.append(r"    \footnotesize")
    lines.append(
        r"    \caption{Per-column descriptive statistics for the ECAC corpus,}"
    )
    lines.append(r"    \label{tab:column_summary}")
    lines.append(r"    \begin{tabular}{l l r r r r r r}")
    lines.append(r"        \toprule")
    lines.append(
        r"        \textbf{Column} & \textbf{Type} & \multicolumn{3}{c}{\textbf{Train} ($N=914$)} & \multicolumn{3}{c}{\textbf{Full clean} ($N=1323$)} \\"
    )
    lines.append(r"        & & Min & Median & IQR & Min & Median & IQR \\")
    lines.append(r"        \midrule")

    for col in all_cols:
        if col not in train_stats and col not in full_stats:
            continue

        # Determine type tag
        if col in {"Duration_Clean", "ActualYear_Clean"}:
            type_tag = "cleaned"
        elif col in {"Arousal", "Valence"}:
            type_tag = "derived"
        elif col in {"Duration", "ActualYear", "Relevance", "Year", "LowestYear"}:
            type_tag = "raw"
        else:
            type_tag = "other"

        def fmt(v):
            if v is None:
                return "--"
            if isinstance(v, float) and v == int(v):
                return f"{int(v):d}"
            return f"{v:.1f}"

        ts = train_stats.get(col, {})
        fs = full_stats.get(col, {})

        train_min = fmt(ts.get("min"))
        train_median = fmt(ts.get("median"))
        train_iqr = fmt(ts.get("iqr"))
        full_min = fmt(fs.get("min"))
        full_median = fmt(fs.get("median"))
        full_iqr = fmt(fs.get("iqr"))

        lines.append(
            r"        {} & {} & {} & {} & {} & {} & {} & {} \\".format(
                col.replace("_", r"\_"),
                type_tag,
                train_min,
                train_median,
                train_iqr,
                full_min,
                full_median,
                full_iqr,
            )
        )

    lines.append(r"        \bottomrule")
    lines.append(r"    \end{tabular}")
    lines.append(r"\end{table*}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Wrote: {out_path}")


def main():
    print("=" * 80)
    print("EXPLORATORY DATA ANALYSIS - ECAC MUSIC EMOTION RECOGNITION")
    print("Sections 2 (Data Understanding) and 3 (Exploratory Analysis)")
    print("=" * 80)

    print("\nLoading data...")
    meta, av, merged = load_data()

    print(f"metadata.csv: {meta.shape[0]} rows, {meta.shape[1]} cols")
    print(f"av_values.csv: {av.shape[0]} rows, {av.shape[1]} cols")
    print(f"Merged (full): {merged.shape[0]} rows, {merged.shape[1]} cols")

    # ============================================================
    # SECTION 2: DATA UNDERSTANDING
    # ============================================================
    section_2_1_column_roles(meta, av, merged)
    section_2_2_relational_integrity(meta, av, merged)
    prior_suspicion = section_2_3_prior_leakage_suspicion()

    # ============================================================
    # SECTION 3: EXPLORATORY ANALYSIS (on TRAIN partition only)
    # ============================================================

    # Split train/test FIRST (with deduplication)
    train_df, test_df = split_train_test(merged)

    # Also create full clean corpus (deduplicated merged)
    full_clean = merged.drop_duplicates(subset="Audio_Song", keep="first").reset_index(
        drop=True
    )
    full_clean["Duration_Clean"] = clean_duration(full_clean)
    full_clean["ActualYear_Clean"] = clean_actual_year(full_clean)
    print(f"Clean corpus (full): {len(full_clean)} unique tracks")

    # Clean key columns for train analysis
    train_clean = train_df.copy()
    train_clean["Duration_Clean"] = clean_duration(train_clean)
    train_clean["ActualYear_Clean"] = clean_actual_year(train_clean)

    # 3.1 Describe every column: distribution, range, missing values
    print("\n" + "=" * 80)
    print("SECTION 3.1: DESCRIBE EVERY COLUMN")
    print("=" * 80)
    describe_columns(train_clean, "Train Partition (N=914)")
    generate_histograms(train_clean, OUTPUT_DIR)

    # 3.2 Which columns are nearly empty? Which are constant? Which measure something other than what their name says?
    print("\n" + "=" * 80)
    print("SECTION 3.2: EMPTY / CONSTANT / MISLEADING COLUMNS")
    print("=" * 80)
    check_empty_constant_columns(train_clean)
    check_semantic_mismatches(train_clean)

    # 3.3 Measure how well each column alone predicts the quadrant
    print("\n" + "=" * 80)
    print("SECTION 3.3: MUTUAL INFORMATION WITH QUADRANT (Train Partition, N=914)")
    print("=" * 80)
    mi_df_train, target_entropy_train = compute_mutual_information(train_clean)
    generate_mi_bar_chart(mi_df_train, OUTPUT_DIR, "Train")

    # 3.3b Mutual Information on FULL CLEAN CORPUS (for comparison with LaTeX)
    print("\n" + "=" * 80)
    print("SECTION 3.3b: MUTUAL INFORMATION WITH QUADRANT (Clean Corpus, N=1323)")
    print("=" * 80)
    mi_df_full, target_entropy_full = compute_mutual_information(full_clean)
    generate_mi_bar_chart(mi_df_full, OUTPUT_DIR, "FullClean")

    # 3.4 Compare 3.3 with the list of 2.3
    print("\n" + "=" * 80)
    print("SECTION 3.4: COMPARISON WITH PRIOR SUSPICION (Section 2.3)")
    print("=" * 80)

    # Check which suspected columns actually show high MI
    mi_df_train_clean = mi_df_train.dropna(subset=["mi_nats"]).copy()

    print("\nPrior suspicion vs. empirical MI (Train):")
    print("-" * 80)

    all_suspected = prior_suspicion["critical"] + prior_suspicion["intermediate"]
    for col in all_suspected:
        match = mi_df_train_clean[mi_df_train_clean["column"] == col]
        if len(match) > 0:
            mi_val = match.iloc[0]["mi_nats"]
            pct = match.iloc[0]["mi_pct_H"]
            print(
                f"  {col:<25} MI={mi_val:.3f} nats ({pct:.1f}% H(Y)) - {'CONFIRMED' if pct > 50 else 'moderate' if pct > 20 else 'low'}"
            )
        else:
            print(f"  {col:<25} NOT FOUND IN TRAIN DATA")

    print("\nNo-risk columns with unexpectedly high MI:")
    for col in prior_suspicion["no_risk"]:
        match = mi_df_train_clean[mi_df_train_clean["column"] == col]
        if len(match) > 0:
            mi_val = match.iloc[0]["mi_nats"]
            pct = match.iloc[0]["mi_pct_H"]
            if pct > 20:  # unexpectedly high
                print(
                    f"  {col:<25} MI={mi_val:.3f} nats ({pct:.1f}% H(Y)) - UNEXPECTED!"
                )

    # Proportion obtainable by reading alone
    critical_confirmed = sum(
        1
        for col in prior_suspicion["critical"]
        if any(mi_df_train_clean["column"] == col)
        and mi_df_train_clean[mi_df_train_clean["column"] == col].iloc[0]["mi_pct_H"]
        > 50
    )
    print(
        f"\nCritical suspicion confirmed: {critical_confirmed}/{len(prior_suspicion['critical'])} columns"
    )
    print(
        f"Proportion of leakage identifiable by documentation alone: {critical_confirmed / len(prior_suspicion['critical']) * 100:.0f}%"
    )

    # 3.5 How many songs does each artist have? How many test songs share an artist with the rest of the data?
    print("\n" + "=" * 80)
    print("SECTION 3.5: ARTIST CONCENTRATION AND TRAIN/TEST OVERLAP")
    print("=" * 80)
    quadrant_continuous_stats(train_clean)
    check_identifier_formats(train_clean)
    artist_stats = analyze_artist_overlap(train_clean, test_df)

    # Generate correlation plots
    generate_correlation_plots(train_clean, OUTPUT_DIR)

    # Save MI results to CSV
    if mi_df_train is not None:
        mi_output = OUTPUT_DIR / "mutual_information_scores_train.csv"
        mi_df_train.to_csv(mi_output, index=False)
        print(f"\nMI scores (train) saved to: {mi_output}")

    if mi_df_full is not None:
        mi_output_full = OUTPUT_DIR / "mutual_information_scores_full.csv"
        mi_df_full.to_csv(mi_output_full, index=False)
        print(f"MI scores (full clean) saved to: {mi_output_full}")

    # Save artist stats
    artist_output = OUTPUT_DIR / "artist_overlap_stats.csv"
    pd.DataFrame(
        [
            {
                "n_train_artists": artist_stats["n_train_artists"],
                "n_test_artists": artist_stats["n_test_artists"],
                "n_shared_artists": artist_stats["n_shared_artists"],
                "n_test_songs_overlap": artist_stats["n_test_songs_overlap"],
                "pct_test_songs_overlap": artist_stats["pct_test_songs_overlap"],
                "n_test_songs_overlap_norm": artist_stats["n_test_songs_overlap_norm"],
                "pct_test_songs_overlap_norm": artist_stats[
                    "pct_test_songs_overlap_norm"
                ],
            }
        ]
    ).to_csv(artist_output, index=False)
    print(f"Artist overlap stats saved to: {artist_output}")

    # Generate column summary table for §3.1
    print("\n" + "=" * 80)
    print("GENERATING COLUMN SUMMARY TABLE (tab_column_summary.tex)")
    print("=" * 80)
    emit_column_summary_tex(
        train_clean,
        full_clean,
        OUTPUT_DIR / ".." / "report" / "tables" / "tab_column_summary.tex",
    )

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE - Sections 2 and 3")
    print("=" * 80)
    print(f"Outputs saved to: {OUTPUT_DIR}")
    print("  - mutual_information_scores_train.csv")
    print("  - mutual_information_scores_full.csv")
    print("  - artist_overlap_stats.csv")
    print("  - correlation_matrix.png")
    print("  - pairwise_scatter_matrix.png")
    print("  - histograms_numeric.png")
    print("  - mi_bar_chart_train.png")
    print("  - mi_bar_chart_fullclean.png")


if __name__ == "__main__":
    main()
