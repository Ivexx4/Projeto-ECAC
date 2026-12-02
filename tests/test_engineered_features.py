import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from section_10 import get_cover_features, get_lyrics_features


def test_engineered_features_non_constant():
    # Test with dummy/mock files or actual files if available
    # Create temporary dummy files to test that feature extractors return distinct feature vectors
    import tempfile

    import PIL.Image

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        # Create two different dummy images
        img1_path = tmp_path / "img1.jpg"
        img2_path = tmp_path / "img2.jpg"

        img_arr1 = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        img_arr2 = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        PIL.Image.fromarray(img_arr1).save(img1_path)
        PIL.Image.fromarray(img_arr2).save(img2_path)

        f1 = get_cover_features(img1_path)
        f2 = get_cover_features(img2_path)

        assert len(f1) == 10
        assert len(f2) == 10
        assert not np.allclose(f1, f2), (
            "Cover features should not be constant across different inputs"
        )

        # Create two different lyrics files
        txt1_path = tmp_path / "lyric1.txt"
        txt2_path = tmp_path / "lyric2.txt"

        txt1_path.write_text(
            "Happy love joy smile light wonderful sun day!", encoding="utf-8"
        )
        txt2_path.write_text(
            "Sad bad pain cry dark sorrow night lonely tear!", encoding="utf-8"
        )

        l1 = get_lyrics_features([txt1_path])
        l2 = get_lyrics_features([txt2_path])

        assert len(l1) == 11
        assert len(l2) == 11
        assert not np.allclose(l1, l2), (
            "Lyrics features should not be constant across different inputs"
        )
        assert l1[7] != 0.3 or l2[7] != 0.3, (
            "Stopword ratio should be dynamically calculated"
        )
        print(
            "Test passed: engineered features are non-constant and correctly calculated."
        )


if __name__ == "__main__":
    test_engineered_features_non_constant()
