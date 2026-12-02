import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import common
import main
import section_02
import section_03


def test_sections_2_and_3_have_separate_entry_points():
    assert callable(section_02.main)
    assert callable(section_03.main)
    assert hasattr(section_02, "section_2_1_column_roles")
    assert not hasattr(section_03, "section_2_1_column_roles")


def test_eda_runner_executes_sections_in_order(monkeypatch):
    executed = []
    monkeypatch.setattr(
        main,
        "run_module",
        lambda module_name: lambda: executed.append(module_name),
    )

    assert main.run_sections_02_03()
    assert executed == ["section_02", "section_03"]


def test_ecac_partition_loader_preserves_deduplication_and_split(monkeypatch):
    metadata = pd.DataFrame(
        {
            "Audio_Song": ["train", "train", "test"],
            "Lyric_Song": ["lyric-train", "lyric-duplicate", "lyric-test"],
            "Artist": ["A", "duplicate", "B"],
        }
    )
    av_values = pd.DataFrame(
        {
            "Audio_Song": ["train", "train", "test"],
            "Lyric_Song": ["lyric-train", "lyric-duplicate", "lyric-test"],
            "Arousal": ["1", "duplicate", "2"],
        }
    )
    test_songs = pd.DataFrame({"Audio_Song": ["test"]})
    monkeypatch.setattr(
        common,
        "load_raw_data",
        lambda: (metadata.copy(), av_values.copy(), test_songs),
    )

    train, test, full = common.load_ecac_partitions()

    assert train["Audio_Song"].tolist() == ["train"]
    assert test["Audio_Song"].tolist() == ["test"]
    assert full["Audio_Song"].tolist() == ["train", "test"]
    assert train.iloc[0]["Artist"] == "A"
    assert train.iloc[0]["Arousal"] == "1"
