import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import audit_duplicates


def test_find_media_file(tmp_path):
    lyrics_dir = tmp_path / "lyrics"
    media_path = lyrics_dir / "Q2" / "track-1.txt"
    media_path.parent.mkdir(parents=True)
    media_path.write_text("lyrics", encoding="utf-8")

    found = audit_duplicates.find_media_file(
        lyrics_dir, "track-1", "txt"
    )
    missing = audit_duplicates.find_media_file(
        lyrics_dir, "track-2", "txt"
    )

    assert found == media_path
    assert missing is None


def test_duplicate_summary(monkeypatch):
    meta = pd.DataFrame(
        {
            "Artist": ["The Beatles", "The Beatles", "Radiohead"],
            "Title": ["Let It Be", "Let It Be (Remastered)", "Creep"],
            "Lyric_Song": ["lyric-1", "lyric-2", "lyric-3"],
            "Audio_Song": ["audio-1", "audio-2", "audio-3"],
        }
    )

    monkeypatch.setattr(
        audit_duplicates,
        "get_lyrics_hash",
        lambda _: audit_duplicates.MISSING_MEDIA,
    )
    monkeypatch.setattr(
        audit_duplicates,
        "get_audio_hash",
        lambda _: audit_duplicates.MISSING_MEDIA,
    )

    summary = audit_duplicates.duplicate_summary(meta)

    assert summary["total_rows"] == 3
    assert summary["raw_artists"] == 2
    assert summary["normalized_artists"] == 2
    assert summary["qualifier_tracks"] == 1
