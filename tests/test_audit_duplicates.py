import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import section_04 as audit_duplicates
from common import add_test_partition, find_media_file, normalize_duplicate_title


def test_find_media_file(tmp_path):
    lyrics_dir = tmp_path / "lyrics"
    media_path = lyrics_dir / "Q2" / "track-1.txt"
    media_path.parent.mkdir(parents=True)
    media_path.write_text("lyrics", encoding="utf-8")

    found = find_media_file(lyrics_dir, "track-1", "txt")
    missing = find_media_file(lyrics_dir, "track-2", "txt")

    assert found == media_path
    assert missing is None


def test_shared_media_fingerprints(tmp_path, monkeypatch):
    import common as media_utils

    lyrics_dir = tmp_path / "lyrics"
    audio_dir = tmp_path / "audio"
    lyrics_file = lyrics_dir / "Q1" / "lyric-1.txt"
    audio_file = audio_dir / "Q1" / "audio-1.mp3"
    lyrics_file.parent.mkdir(parents=True)
    audio_file.parent.mkdir(parents=True)
    lyrics_file.write_bytes(b"same lyrics")
    audio_file.write_bytes(b"audio bytes")

    monkeypatch.setattr(media_utils, "LYRICS_DIR", lyrics_dir)
    monkeypatch.setattr(media_utils, "AUDIO_DIR", audio_dir)

    assert (
        media_utils.get_lyrics_hash("lyric-1")
        == hashlib.md5(b"same lyrics").hexdigest()
    )
    assert media_utils.get_lyrics_hash("unknown") == "missing"
    assert media_utils.get_audio_file_size("audio-1") == len(b"audio bytes")
    assert media_utils.get_audio_file_size("unknown") == 0
    assert media_utils.get_audio_file_size("unknown", missing=None) is None


def test_duplicate_title_normalization_preserves_missing():
    assert (
        normalize_duplicate_title("Let It Be (Remastered)!") == "let it be remastered"
    )
    assert pd.isna(normalize_duplicate_title(float("nan")))


def test_add_test_partition_does_not_mutate_input():
    meta = pd.DataFrame({"Audio_Song": ["train-1", "test-1"]})

    partitioned = add_test_partition(meta, {"test-1"})

    assert partitioned["Partition"].tolist() == ["train", "test"]
    assert "Partition" not in meta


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
