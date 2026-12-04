"""Section 3: exploratory analysis of the ECAC music dataset."""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

from common import IDENTIFIER_COLS, REPORT_DIR, RESULTS_DIR, TEST_SONGS_CSV, ensure_dirs
from section_02 import load_data, section_2_3_prior_leakage_suspicion

warnings.filterwarnings("ignore")

OUTPUT_DIR = RESULTS_DIR
FIGURES_DIR = REPORT_DIR / "figures"
NUMERIC_EDA_COLUMNS = (
    "Duration",
    "ActualYear",
    "Arousal",
    "Valence",
    "Relevance",
    "Sample",
    "num_Genres",
    "num_MoodsAll",
)

ensure_dirs()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def normalize_eda_values(df):
    """Normalize blank cells and numeric fields for descriptive analysis."""
    normalized = df.copy()
    text_columns = normalized.select_dtypes(include=["object", "string"]).columns
    normalized[text_columns] = normalized[text_columns].replace(
        r"^\s*$", np.nan, regex=True
    )
    for column in NUMERIC_EDA_COLUMNS:
        if column in normalized.columns:
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    return normalized


def generate_histograms(df, output_dir):
    """Generate histograms for each numeric column (Section 3.1 suggested output)."""
    print("\n" + "=" * 80)
    print("GENERATING HISTOGRAMS FOR NUMERIC COLUMNS")
    print("=" * 80)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude = {"Quadrant"}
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
    """Generate a sorted bar chart of permutation-corrected MI with the target."""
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
    plt.xlabel("Permutation-corrected MI (nats)")
    plt.title(
        f"Corrected MI with Quadrant ({dataset_name}, N={len(plot_df)} columns)"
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
            facecolor="red", edgecolor="black", label="Identifier (not a predictor)"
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

    test_songs = pd.read_csv(TEST_SONGS_CSV)
    test_audio_ids = set(test_songs["Audio_Song"].unique())

    # Split on Audio_Song
    is_test = merged_dedup["Audio_Song"].isin(test_audio_ids)
    test_df = merged_dedup[is_test].drop(
        columns=["Quadrant", "Arousal", "Valence"], errors="ignore"
    ).copy()
    train_df = merged_dedup[~is_test].copy()

    print(
        f"Test partition: {len(test_df)} rows, {test_df['Audio_Song'].nunique()} unique tracks"
    )
    print(
        f"Train partition: {len(train_df)} rows, {train_df['Audio_Song'].nunique()} unique tracks"
    )
    print(
        f"Train Quadrant distribution:\n{train_df['Quadrant'].value_counts().sort_index()}"
    )

    return train_df, test_df


def prepare_duration_for_eda(df):
    """Create the preliminary duration values used by Section 3 analysis."""
    dur = pd.to_numeric(df["Duration"], errors="coerce")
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


def prepare_actual_year_for_eda(df):
    """Create the preliminary year values used by Section 3 analysis."""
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
        dur = pd.to_numeric(df["Duration"], errors="coerce").dropna()
        if not dur.empty:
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
        actual_year = pd.to_numeric(df["ActualYear"], errors="coerce")
        n_9999 = (actual_year == 9999).sum()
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
    """Compute permutation-corrected MI between each column and the target."""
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
    print("  MI uses the same 100-permutation null correction for every column.")

    # Identifier columns that are essentially unique (high cardinality = spuriously high MI)
    identifier_cols = set(IDENTIFIER_COLS)

    mi_results = []

    for col in df.columns:
        if col == target_col:
            continue

        is_identifier = col in identifier_cols

        try:
            if pd.api.types.is_numeric_dtype(df[col]):
                X = df[col].fillna(df[col].median()).values.reshape(-1, 1)
                discrete_features = False
                col_type = "numeric"
            else:
                X = LabelEncoder().fit_transform(
                    df[col].fillna("MISSING").astype(str)
                ).reshape(-1, 1)
                discrete_features = True
                col_type = "categorical"

            mi = mutual_info_classif(
                X,
                y,
                random_state=42,
                n_neighbors=3,
                discrete_features=discrete_features,
            )[0]

            null_mi_scores = []
            rng = np.random.default_rng(seed=100)
            for _ in range(100):
                y_perm = rng.permutation(y)
                null_mi = mutual_info_classif(
                    X,
                    y_perm,
                    random_state=42,
                    n_neighbors=3,
                    discrete_features=discrete_features,
                )[0]
                null_mi_scores.append(null_mi)

            mi = max(0, mi - np.mean(null_mi_scores))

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
        numeric = df[available].apply(pd.to_numeric, errors="coerce")
        stats = numeric.groupby(df["Quadrant"]).mean()
        print(stats.round(3).to_string())

    # Also show Arousal/Valence ranges per quadrant
    if "Arousal" in df.columns and "Valence" in df.columns:
        print("\nArousal/Valence ranges per quadrant:")
        for q in sorted(df["Quadrant"].unique()):
            subset = numeric.loc[df["Quadrant"] == q]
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
        plot_df["Duration"] = prepare_duration_for_eda(plot_df)
    plot_df[available] = plot_df[available].apply(pd.to_numeric, errors="coerce")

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
    train: pd.DataFrame, mi_results: pd.DataFrame, out_path: Path
) -> None:
    """Write a train-only profile for every column, including target association."""
    mi_by_column = mi_results.set_index("column").to_dict("index")
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }

    def escape_latex(value):
        return "".join(replacements.get(char, char) for char in str(value))

    def summary_for(column):
        values = train[column].dropna()
        if values.empty:
            return "--"
        if pd.api.types.is_numeric_dtype(train[column]):
            values = values.astype(float)
            q1, q3 = values.quantile([0.25, 0.75])
            return (
                f"min={values.min():.3g}; median={values.median():.3g}; "
                f"IQR={q3 - q1:.3g}; max={values.max():.3g}"
            )
        counts = values.value_counts()
        mode = str(counts.index[0])
        if len(mode) > 28:
            mode = mode[:25] + "..."
        return f"mode={mode} (n={int(counts.iloc[0])})"

    lines = [
        r"\begin{table*}[htbp]",
        r"    \centering",
        r"    \scriptsize",
        r"    \caption{Type, missingness, distribution summary, and training-only mutual information with the quadrant target ($N=914$). MI is corrected against 100 target permutations for every column. Numeric summaries report range, median, and IQR; categorical summaries report the mode.}",
        r"    \label{tab:column_summary}",
        r"    \resizebox{\textwidth}{!}{",
        r"    \begin{tabular}{l l r r p{5.3cm} r r}",
        r"        \toprule",
        r"        \textbf{Column} & \textbf{Type} & \textbf{Missing} & "
        r"\textbf{Unique} & \textbf{Distribution / range} & "
        r"\textbf{MI (nats)} & \textbf{\% $H(Y)$} \\",
        r"        \midrule",
    ]

    for column in train.columns:
        values = train[column]
        if column == "Quadrant":
            column_type = "target"
        elif column in {"Arousal", "Valence"}:
            column_type = "target axis"
        elif column in IDENTIFIER_COLS:
            column_type = "identifier"
        elif pd.api.types.is_numeric_dtype(values):
            column_type = "numeric"
        else:
            column_type = "categorical"

        mi = mi_by_column.get(column)
        mi_nats = "--" if mi is None or pd.isna(mi["mi_nats"]) else f"{mi['mi_nats']:.3f}"
        mi_pct = (
            "--"
            if mi is None or pd.isna(mi["mi_pct_H"])
            else f"{mi['mi_pct_H']:.1f}\\%"
        )
        if column == "Quadrant":
            mi_nats = mi_pct = "--"

        lines.append(
            "        "
            + " & ".join(
                [
                    escape_latex(column),
                    column_type,
                    f"{values.isna().mean() * 100:.1f}\\%",
                    str(values.nunique(dropna=True)),
                    escape_latex(summary_for(column)),
                    mi_nats,
                    mi_pct,
                ]
            )
            + r" \\"
        )

    lines.extend(
        [
            r"        \bottomrule",
            r"    \end{tabular}}",
            r"\end{table*}",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  Wrote: {out_path}")


def main():
    print("=" * 80)
    print("SECTION 3: EXPLORATORY ANALYSIS")
    print("=" * 80)

    print("\nLoading data...")
    _, _, merged = load_data()
    prior_suspicion = section_2_3_prior_leakage_suspicion(print_report=False)

    # ============================================================
    # SECTION 3: EXPLORATORY ANALYSIS (on TRAIN partition only)
    # ============================================================

    # Split train/test FIRST (with deduplication)
    train_df, test_df = split_train_test(merged)

    # Keep empirical summaries inside the training partition.
    train_clean = normalize_eda_values(train_df)
    train_clean["Duration_Clean"] = prepare_duration_for_eda(train_clean)
    train_clean["ActualYear_Clean"] = prepare_actual_year_for_eda(train_clean)

    # 3.1 Describe every column: distribution, range, missing values
    print("\n" + "=" * 80)
    print("SECTION 3.1: DESCRIBE EVERY COLUMN")
    print("=" * 80)
    describe_columns(train_clean, "Train Partition (N=914)")
    generate_histograms(train_clean, FIGURES_DIR)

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
    generate_mi_bar_chart(mi_df_train, FIGURES_DIR, "Train")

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
    critical_count = len(prior_suspicion["critical"])
    documented_pct = 100 if critical_count else 0
    confirmed_pct = critical_confirmed / critical_count * 100 if critical_count else 0
    print(
        f"\nCritical candidates recorded before analysis: "
        f"{critical_count}/{critical_count} ({documented_pct:.0f}%)"
    )
    print(
        f"Critical candidates above 50% corrected MI: "
        f"{critical_confirmed}/{critical_count} ({confirmed_pct:.0f}%)"
    )

    # 3.5 How many songs does each artist have? How many test songs share an artist with the rest of the data?
    print("\n" + "=" * 80)
    print("SECTION 3.5: ARTIST CONCENTRATION AND TRAIN/TEST OVERLAP")
    print("=" * 80)
    quadrant_continuous_stats(train_clean)
    check_identifier_formats(train_clean)
    artist_stats = analyze_artist_overlap(train_clean, test_df)

    # Generate correlation plots
    generate_correlation_plots(train_clean, FIGURES_DIR)

    # Save MI results to CSV
    if mi_df_train is not None:
        mi_output = OUTPUT_DIR / "mutual_information_scores_train.csv"
        mi_df_train.to_csv(mi_output, index=False)
        print(f"\nMI scores (train) saved to: {mi_output}")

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
        mi_df_train,
        OUTPUT_DIR / ".." / "report" / "tables" / "tab_column_summary.tex",
    )

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE - Section 3")
    print("=" * 80)
    print(f"Data outputs saved to: {OUTPUT_DIR}")
    print(f"Report figures saved to: {FIGURES_DIR}")
    print("  - mutual_information_scores_train.csv")
    print("  - artist_overlap_stats.csv")
    print("  - correlation_matrix.png")
    print("  - pairwise_scatter_matrix.png")
    print("  - histograms_numeric.png")
    print("  - mi_bar_chart_train.png")


if __name__ == "__main__":
    main()
