#!/usr/bin/env python3
"""
Detailed multi-evidence duplication and cross-boundary leakage audit for Section 4.1.
"""

import pandas as pd
import hashlib
from config import METADATA_CSV, TEST_SONGS_CSV, AUDIO_DIR, LYRICS_DIR
from utils import normalize_artist


def compute_hashes_detailed():
    meta = pd.read_csv(METADATA_CSV, dtype=str)
    test_df = pd.read_csv(TEST_SONGS_CSV, dtype=str)
    test_ids = set(test_df["Audio_Song"])

    meta["Partition"] = meta["Audio_Song"].apply(
        lambda x: "test" if x in test_ids else "train"
    )
    meta["Artist_Norm"] = meta["Artist"].apply(normalize_artist)
    meta["Title_Norm"] = (
        meta["Title"].str.lower().str.replace(r"[^\w\s]", "", regex=True).str.strip()
    )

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
    def get_lyric_hash(lid):
        for q in ["Q1", "Q2", "Q3", "Q4"]:
            p = LYRICS_DIR / q / f"{lid}.txt"
            if p.exists():
                return hashlib.md5(p.read_bytes()).hexdigest()
        return "missing"

    def get_audio_size(aid):
        for q in ["Q1", "Q2", "Q3", "Q4"]:
            p = AUDIO_DIR / q / f"{aid}.mp3"
            if p.exists():
                return p.stat().st_size
        return 0

    meta["Lyric_Hash"] = meta["Lyric_Song"].apply(get_lyric_hash)
    meta["Audio_Bytes"] = meta["Audio_Song"].apply(get_audio_size)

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


if __name__ == "__main__":
    compute_hashes_detailed()
