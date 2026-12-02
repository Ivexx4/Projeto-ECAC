"""Section 2: data understanding and leakage-risk assessment."""

import pandas as pd

from common import (
    MEDIA_BASE,
    QUADRANTS,
    TEST_SONGS_CSV,
    load_raw_data,
)

MEDIA_DIR = MEDIA_BASE

COLUMN_ROLES = {
    "Audio_Song": "identifier",
    "Lyric_Song": "identifier",
    "AllMusic Id": "identifier",
    "Artist": "identifier",
    "Title": "identifier",
    "SampleURL": "identifier",
    "AppearancesTrackIDs": "identifier",
    "AppearancesAlbumIDs": "identifier",
    "Duration": "physical_temporal",
    "ActualYear": "physical_temporal",
    "LowestYear": "physical_temporal",
    "Year": "physical_temporal",
    "Relevance": "physical_temporal",
    "Genres": "psychometric_taxonomic",
    "GenreWeights": "psychometric_taxonomic",
    "Moods": "psychometric_taxonomic",
    "MoodsAll": "psychometric_taxonomic",
    "MoodsAllWeights": "psychometric_taxonomic",
    "Themes": "psychometric_taxonomic",
    "ThemeWeights": "psychometric_taxonomic",
    "Styles": "psychometric_taxonomic",
    "StyleWeights": "psychometric_taxonomic",
    "Quadrant": "target",
    "AllMusic Extraction Date": "administrative",
    "Sample": "administrative",
    "num_Genres": "administrative",
    "num_MoodsAll": "administrative",
    "Arousal": "target_continuous",
    "Valence": "target_continuous",
}


def load_data():
    """Load and merge metadata with arousal/valence values."""
    meta, av, _ = load_raw_data()
    merged = meta.merge(av, on=["Audio_Song", "Lyric_Song"], how="left")
    return meta, av, merged


def section_2_1_column_roles(meta, av, merged):
    """Describe each column's role and source."""
    print("\n" + "=" * 80)
    print("SECTION 2.1: COLUMN CONTENT, ROLE, AND TYPOLOGY")
    print("=" * 80)
    print("\nColumn classification (per DATA_DICTIONARY.md and project brief):")
    print("-" * 80)

    role_groups = {}
    for column, role in COLUMN_ROLES.items():
        role_groups.setdefault(role, []).append(column)

    role_labels = {
        "identifier": "Identifiers",
        "physical_temporal": "Physical/Temporal Measurements",
        "psychometric_taxonomic": "Psychometric/Taxonomic Tags and Weights",
        "target": "Categorical Target",
        "target_continuous": "Continuous Target Values",
        "administrative": "Administrative Fields",
    }

    for role, columns in role_groups.items():
        print(f"\n{role_labels.get(role, role)}: {len(columns)} columns")
        for column in columns:
            sources = []
            if column in meta.columns:
                sources.append("metadata.csv")
            if column in av.columns:
                sources.append("av_values.csv")
            print(f"  {column:<30} Source: {', '.join(sources)}")

    print(f"\nTotal columns in merged: {len(merged.columns)}")
    print(f"Columns from metadata.csv: {len(meta.columns)}")
    print(f"Columns from av_values.csv: {len(av.columns)}")

    print("\nMissing rates for target/admin columns:")
    for column in (
        "Quadrant",
        "AllMusic Extraction Date",
        "Sample",
        "num_Genres",
        "num_MoodsAll",
    ):
        if column in merged.columns:
            null_pct = merged[column].isnull().sum() / len(merged) * 100
            print(f"  {column:<30} {null_pct:.1f}% null")


def section_2_2_relational_integrity(meta, av, merged):
    """Report source joins and multimedia coverage."""
    print("\n" + "=" * 80)
    print("SECTION 2.2: RELATIONAL INTEGRITY OF THE FOUR SOURCES")
    print("=" * 80)

    print("\n1. Metadata-Target Join (metadata.csv <-> av_values.csv):")
    print(f"   Metadata rows: {len(meta)}")
    print(f"   av_values rows: {len(av)}")
    print(
        "   Duplicate Audio_Song rows: "
        f"metadata={int(meta['Audio_Song'].duplicated().sum())}, "
        f"av_values={int(av['Audio_Song'].duplicated().sum())}"
    )

    meta_audio = set(meta["Audio_Song"].unique())
    av_audio = set(av["Audio_Song"].unique())

    print(f"   Unique Audio_Song in metadata: {len(meta_audio)}")
    print(f"   Unique Audio_Song in av_values: {len(av_audio)}")
    print(f"   Intersection: {len(meta_audio & av_audio)}")
    print(f"   In metadata only: {len(meta_audio - av_audio)}")
    print(f"   In av_values only: {len(av_audio - meta_audio)}")

    meta_keys = set(zip(meta["Audio_Song"], meta["Lyric_Song"]))
    av_keys = set(zip(av["Audio_Song"], av["Lyric_Song"]))
    print(
        "   Matching (Audio_Song, Lyric_Song) keys: "
        f"{len(meta_keys & av_keys)}; metadata-only={len(meta_keys - av_keys)}; "
        f"av_values-only={len(av_keys - meta_keys)}"
    )

    merged_dedup = merged.drop_duplicates(
        subset=["Audio_Song", "Lyric_Song"], keep="first"
    )
    print(f"   Merged (deduplicated): {len(merged_dedup)} unique tracks")

    test_songs = pd.read_csv(TEST_SONGS_CSV)
    test_ids = set(test_songs["Audio_Song"].dropna().unique())
    print(
        "\n   Official test partition: "
        f"{len(test_songs)} rows, {len(test_ids)} unique tracks, "
        f"{len(test_ids - meta_audio)} IDs absent from metadata"
    )

    print("\n2. Multimedia Coverage:")
    media_files = {}
    for media_type, extension in (
        ("audio", "*.mp3"),
        ("lyrics", "*.txt"),
        ("album_covers", "*.jpg"),
    ):
        files = set()
        media_dir = MEDIA_DIR / media_type
        if media_dir.exists():
            for quadrant in QUADRANTS:
                quadrant_dir = media_dir / quadrant
                if quadrant_dir.exists():
                    files.update(file.stem for file in quadrant_dir.glob(extension))
        media_files[media_type] = files

    print(f"   Audio files (MP3): {len(media_files['audio'])}")
    print(f"   Lyric files (TXT): {len(media_files['lyrics'])}")
    print(f"   Cover files (JPG): {len(media_files['album_covers'])}")
    print(f"   Clean tracks (merged_dedup): {len(merged_dedup)}")

    clean_audio_ids = set(merged_dedup["Audio_Song"].unique())
    for label, media_type in (
        ("audio", "audio"),
        ("lyrics", "lyrics"),
        ("covers", "album_covers"),
    ):
        missing = clean_audio_ids - media_files[media_type]
        print(f"   Missing {label}: {len(missing)}")

    print("\n3. Methodological Consequence:")
    print("   The multimodal pipeline never discards tracks due to missing covers,")
    print("   relying instead on neutral latent imputation or conditional processing.")


def section_2_3_prior_leakage_suspicion(print_report=True):
    """Record suspected target-leaking columns before empirical analysis."""
    if print_report:
        print("\n" + "=" * 80)
        print("SECTION 2.3: PRIOR SUSPICION OF TARGET LEAKAGE VIA DOCUMENTATION")
        print("=" * 80)
        print(
            "\nCritical reading of DATA_DICTIONARY.md and Louro et al. (2026) prior to computation:"
        )
        print("established the following a priori list of suspect columns:")
        print("\n1. CRITICAL SUSPICION / FATAL LEAKAGE:")
        print(
            "   - MoodsAll: MERGE annotations project AllMusic tags onto Russell's axes"
        )
        print("     via Warriner et al.'s norms for 13,915 English lemmas [4].")
        print(
            "   - Moods: Reduced vocabulary derived from MoodsAll; retains target information."
        )
        print("\n2. INTERMEDIATE SUSPICION:")
        print(
            "   - Genres: Strong a priori correlations with affect (e.g., 'Classical' -> Q4,"
        )
        print("     'Metal' -> Q2). Not definitional but highly predictive.")
        print(
            "   - Styles: Similar to Genres; style tags carry emotional connotations."
        )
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


def main():
    print("=" * 80)
    print("SECTION 2: DATA UNDERSTANDING")
    print("=" * 80)

    meta, av, merged = load_data()
    print(f"metadata.csv: {meta.shape[0]} rows, {meta.shape[1]} cols")
    print(f"av_values.csv: {av.shape[0]} rows, {av.shape[1]} cols")
    print(f"Merged (full): {merged.shape[0]} rows, {merged.shape[1]} cols")

    section_2_1_column_roles(meta, av, merged)
    section_2_2_relational_integrity(meta, av, merged)
    section_2_3_prior_leakage_suspicion()


if __name__ == "__main__":
    main()
