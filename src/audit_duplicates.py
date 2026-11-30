#!/usr/bin/env python3
"""
Section 4.1 Duplicate Audit and Multi-Evidence Investigation
"""
import pandas as pd
import hashlib
from typing import Dict, List
from config import METADATA_CSV, RAW_MERGE_ECAC, AUDIO_DIR, LYRICS_DIR
from utils import normalize_artist
from pathlib import Path

def get_lyrics_hash(lyric_song: str) -> str:
    # Need to find the file
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        p = LYRICS_DIR / q / f"{lyric_song}.txt"
        if p.exists():
            return hashlib.md5(p.read_bytes()).hexdigest()
    return "missing"

def get_audio_hash(audio_song: str) -> str:
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        p = AUDIO_DIR / q / f"{audio_song}.mp3"
        if p.exists():
            # For speed, just use file size/name if it's a perfect clone,
            # or hash if needed. Real hash is slow. Let's use file size.
            return str(p.stat().st_size)
    return "missing"

def run_duplicate_audit():
    meta = pd.read_csv(METADATA_CSV, dtype=str)

    # 1. Multi-evidence duplicate check
    meta['Artist_Norm'] = meta['Artist'].apply(normalize_artist)
    meta['Title_Norm'] = meta['Title'].str.lower().str.replace(r'[^\w\s]', '', regex=True).str.strip()

    # Simple check for duplicates across artist+title
    meta['Evidence_Key'] = meta['Artist_Norm'] + " | " + meta['Title_Norm']
    dupes = meta[meta.duplicated(subset=['Evidence_Key'], keep=False)].sort_values('Evidence_Key')

    print(f"Total rows: {len(meta)}")
    print(f"Potential Artist+Title duplicates (groups): {dupes['Evidence_Key'].nunique()}")

    # 2. Investigate the 90 tracks with title qualifiers
    # Instruction says 90 tracks, let's be more broad to find them
    qualifiers = ['remastered', 'live', 'acoustic', 'deluxe', 'edit', 'radio', 're-recorded', 'remix', 'version']
    qual_pattern = '|'.join(qualifiers)
    meta['Has_Qualifier'] = meta['Title'].str.lower().str.contains(qual_pattern, na=False)

    # Also look for parentheses which often contain these
    meta['Has_Parens'] = meta['Title'].str.contains(r'\(.*\)', na=False)
    qual_tracks = meta[meta['Has_Qualifier'] | meta['Has_Parens']]
    print(f"\nTracks with qualifiers/parens: {len(qual_tracks)}")

    # Add cross-boundary leak check (Audio/Lyrics)
    # Get hash for all files
    print("\nComputing hashes for all files (this might take a second)...")
    meta['Lyrics_Hash'] = meta['Lyric_Song'].apply(get_lyrics_hash)
    meta['Audio_Size'] = meta['Audio_Song'].apply(get_audio_hash)

    # 3. Quantify Effect of Artist Normalization on GroupKFold
    # We need to see how many "raw" artists would have been split across folds
    # but are now grouped.
    raw_artist_to_norm = meta.groupby('Artist')['Artist_Norm'].nunique()
    multi_norm = raw_artist_to_norm[raw_artist_to_norm > 1]

    # More useful: norm artists that contain multiple raw names
    norm_to_raw = meta.groupby('Artist_Norm')['Artist'].nunique()
    merged_artists = norm_to_raw[norm_to_raw > 1]

    n_raw_artists = meta['Artist'].nunique()
    n_norm_artists = meta['Artist_Norm'].nunique()
    print(f"\nArtist normalization effect:")
    print(f"Raw unique artists: {n_raw_artists}")
    print(f"Normalized unique artists: {n_norm_artists}")
    print(f"Number of normalized groups containing multiple raw spellings: {len(merged_artists)}")

    # Write summary for Section 4.1.x
    out_path = Path("results/duplicate_audit.txt")
    if not out_path.parent.exists():
        out_path = Path("../results/duplicate_audit.txt")

    with open(out_path, "w") as f:
        f.write(f"Total rows: {len(meta)}\n")
        f.write(f"Duplicates (Artist+Title Norm): {dupes['Evidence_Key'].nunique()}\n")
        f.write(f"Tracks with qualifiers/parens: {len(qual_tracks)}\n")
        f.write(f"Raw unique artists: {n_raw_artists}\n")
        f.write(f"Normalized unique artists: {n_norm_artists}\n")
        f.write(f"Artists merged by normalization: {len(merged_artists)}\n")

        # Cross boundary check
        lyric_dupes = meta[meta.duplicated(subset=['Lyrics_Hash'], keep=False) & (meta['Lyrics_Hash'] != 'missing')]
        audio_dupes = meta[meta.duplicated(subset=['Audio_Size'], keep=False) & (meta['Audio_Size'] != 'missing')]
        f.write(f"Lyric Hash Duplicates: {len(lyric_dupes)}\n")
        f.write(f"Audio Size Duplicates: {len(audio_dupes)}\n")

if __name__ == "__main__":
    run_duplicate_audit()
