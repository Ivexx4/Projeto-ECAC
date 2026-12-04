import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from section_15 import _choose_examples, _latex_escape, build_feature_groups


def test_feature_groups_cover_fs2_blocks_without_overlap():
    groups = build_feature_groups(audio_dimensions=2048, lyrics_dimensions=384)

    assert [group["name"] for group in groups] == [
        "Relevance",
        "Duration_Clean",
        "Duration_is_missing",
        "PANNs audio embedding",
        "MiniLM lyrics embedding",
    ]
    assert groups[0]["start"] == 0
    assert groups[-1]["stop"] == 2435
    assert sum(group["stop"] - group["start"] for group in groups) == 2435


def test_example_selection_prefers_distinct_classes_and_error_pairs():
    examples = [
        {
            "song_id": "A1",
            "true_label": "Q1",
            "predicted_label": "Q1",
            "correct": True,
            "confidence": 0.9,
        },
        {
            "song_id": "A2",
            "true_label": "Q1",
            "predicted_label": "Q1",
            "correct": True,
            "confidence": 0.8,
        },
        {
            "song_id": "A3",
            "true_label": "Q2",
            "predicted_label": "Q2",
            "correct": True,
            "confidence": 0.7,
        },
        {
            "song_id": "A4",
            "true_label": "Q4",
            "predicted_label": "Q3",
            "correct": False,
            "confidence": 0.85,
        },
        {
            "song_id": "A5",
            "true_label": "Q4",
            "predicted_label": "Q3",
            "correct": False,
            "confidence": 0.8,
        },
        {
            "song_id": "A6",
            "true_label": "Q2",
            "predicted_label": "Q1",
            "correct": False,
            "confidence": 0.75,
        },
    ]

    chosen = _choose_examples(examples)

    assert [row["song_id"] for row in chosen] == ["A1", "A3", "A4", "A6"]


def test_latex_escape_protects_song_metadata_in_generated_tables():
    assert _latex_escape("Song_50% & #1") == r"Song\_50\% \& \#1"
