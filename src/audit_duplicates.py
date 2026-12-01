#!/usr/bin/env python3
"""
Section 4.1 duplicate audit and multi-evidence investigation.
"""

import hashlib
from pathlib import Path

import pandas as pd

from config import AUDIO_DIR, LYRICS_DIR, METADATA_CSV, RESULTS_DIR
from utils import normalize_artist


QUADRANTS = ("Q1", "Q2", "Q3", "Q4")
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
MISSING = "missing"
MISSING_MEDIA = MISSING


def find_media_file(base_dir: Path, song_id: str, extension: str) -> Path | None:
    if pd.isna(song_id):
        return None
    return next(
        (
            path
            for quadrant in QUADRANTS
            if (path := base_dir / quadrant / f"{song_id}.{extension}").is_file()
        ),
        None,
    )


def get_lyrics_hash(lyric_song: str) -> str:
    path = find_media_file(LYRICS_DIR, lyric_song, "txt")
    return hashlib.md5(path.read_bytes()).hexdigest() if path else MISSING


def get_audio_hash(audio_song: str) -> str:
    path = find_media_file(AUDIO_DIR, audio_song, "mp3")
    return str(path.stat().st_size) if path else MISSING


def duplicate_summary(meta: pd.DataFrame) -> dict:
    meta = meta.copy()
    meta["Artist_Norm"] = meta["Artist"].apply(normalize_artist)
    meta["Title_Norm"] = (
        meta["Title"].str.lower().str.replace(r"[^\w\s]", "", regex=True).str.strip()
    )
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
        meta.duplicated("Lyrics_Hash", keep=False) & meta["Lyrics_Hash"].ne(MISSING)
    ]
    audio_duplicates = meta[
        meta.duplicated("Audio_Size", keep=False) & meta["Audio_Size"].ne(MISSING)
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


if __name__ == "__main__":
    run_duplicate_audit()
