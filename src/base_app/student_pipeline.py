"""Inference adapter for the frozen Section 14 model."""

from __future__ import annotations

import hashlib
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
SOURCE_DIR = APP_DIR.parent
if str(APP_DIR) in sys.path:
    sys.path.remove(str(APP_DIR))
sys.path.insert(0, str(APP_DIR))
if str(SOURCE_DIR) not in sys.path:
    sys.path.append(str(SOURCE_DIR))

_DATASET = next(
    (
        candidate
        for candidate in (APP_DIR.parent / "dataset", APP_DIR.parent.parent / "dataset")
        if candidate.is_dir()
    ),
    APP_DIR.parent / "dataset",
)
_TABLES = _DATASET / "build" / "MERGE_ECAC" / "merge_ecac"
_MEDIA = _DATASET / "dataset"
METADATA_CSV = _TABLES / "metadata.csv"
AUDIO_DIR = _MEDIA / "audio"
LYRICS_DIR = _MEDIA / "lyrics"
COVERS_DIR = _MEDIA / "album_covers"
MODEL_PATH = APP_DIR / "model.joblib"
_CACHE_DIR = Path.home() / ".cache" / "ecac_section16"

QUADRANTS = ("Q1", "Q2", "Q3", "Q4")
AUDIO_DIMENSION = 2048
LYRICS_DIMENSION = 384
AUDIO_COLUMNS = tuple(f"panns_{index:04d}" for index in range(AUDIO_DIMENSION))
LYRICS_COLUMNS = tuple(f"sbert_{index:03d}" for index in range(LYRICS_DIMENSION))
MODEL_COLUMNS = (
    "Relevance",
    "Duration_Clean",
    "Duration_is_missing",
    *AUDIO_COLUMNS,
    *LYRICS_COLUMNS,
)

AUDIO_CHECKPOINT_SHA256 = "0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31"
LYRICS_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
AUDIO_CACHE_NAME = f"PANNs-CNN14:{AUDIO_CHECKPOINT_SHA256}"
LYRICS_CACHE_NAME = f"all-MiniLM-L6-v2:{LYRICS_MODEL_REVISION}:chunks"

_SENTINELS = {-1.0, 0.0, 9999.0}


@lru_cache(maxsize=1)
def _audio_embedder():
    import librosa.util

    from ecac_extractors import audio as audio_module
    from ecac_extractors.audio import AudioEmbedder

    original_pad_center = librosa.util.pad_center

    def pad_center_compat(data, size, axis=-1, **kwargs):
        return original_pad_center(data, size=size, axis=axis, **kwargs)

    librosa.util.pad_center = pad_center_compat
    audio_module.CHECKPOINT_SHA256 = AUDIO_CHECKPOINT_SHA256
    return AudioEmbedder(device="cpu")


@lru_cache(maxsize=1)
def _lyrics_embedder():
    from ecac_extractors import LyricsEmbedder

    return LyricsEmbedder(
        revision=LYRICS_MODEL_REVISION,
        device="cpu",
        mode="chunks",
    )


@lru_cache(maxsize=1)
def _model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Frozen Section 14 model is missing: {MODEL_PATH}"
        )
    model = joblib.load(MODEL_PATH)
    if not callable(getattr(model, "predict", None)) or not callable(
        getattr(model, "predict_proba", None)
    ):
        raise TypeError("model.joblib must contain the fitted Section 14 estimator")
    if getattr(model, "n_features_in_", None) != len(MODEL_COLUMNS):
        raise ValueError(
            f"Frozen model expects {getattr(model, 'n_features_in_', 'unknown')} "
            f"features; the application supplies {len(MODEL_COLUMNS)}"
        )
    if set(model.classes_) != set(range(len(QUADRANTS))):
        raise ValueError(f"Unexpected class labels in frozen model: {model.classes_}")
    return model


def _number(value) -> float:
    if value is None:
        return np.nan
    number = pd.to_numeric(value, errors="coerce")
    return float(number) if pd.notna(number) else np.nan


def _clean_duration(value) -> float:
    duration = _number(value)
    if not np.isfinite(duration) or duration in _SENTINELS:
        return np.nan
    if duration > 5000:
        duration /= 1000.0
    if 0 < duration < 15:
        duration *= 60.0
    return duration


def metadata_features(metadata: dict | None) -> dict[str, float]:
    """Apply Section 4 duration rules and return the three FS2 metadata inputs."""
    metadata = metadata or {}
    duration = _clean_duration(metadata.get("Duration"))
    return {
        "Relevance": _number(metadata.get("Relevance")),
        "Duration_Clean": duration,
        "Duration_is_missing": float(not np.isfinite(duration)),
    }


def _cached_embedding(
    path,
    columns: tuple[str, ...],
    compute,
    cache_name: str,
) -> dict[str, float]:
    if path is None:
        vector = np.full(len(columns), np.nan, dtype=np.float64)
    else:
        vector = cached_vector(path, compute, cache_name)
        if vector.shape != (len(columns),):
            raise ValueError(
                f"{cache_name} returned {vector.size} values; expected {len(columns)}"
            )
        vector = np.where(np.isfinite(vector), vector, np.nan)
        vector = np.array(
            [float(f"{value:.6g}") if np.isfinite(value) else np.nan for value in vector],
            dtype=np.float64,
        )
    return dict(zip(columns, vector.tolist()))


def audio_features(audio_path=None) -> dict[str, float]:
    """Return PANNs CNN14 features, or missing values when no audio was supplied."""
    return _cached_embedding(
        audio_path,
        AUDIO_COLUMNS,
        lambda path: _audio_embedder()(path),
        AUDIO_CACHE_NAME,
    )


def lyric_features(lyrics_path=None) -> dict[str, float]:
    """Return MiniLM features, or missing values for an absent/empty lyric."""
    if lyrics_path is None:
        return dict.fromkeys(LYRICS_COLUMNS, np.nan)

    from ecac_extractors.lyrics import read_lyrics

    if not read_lyrics(lyrics_path):
        return dict.fromkeys(LYRICS_COLUMNS, np.nan)
    return _cached_embedding(
        lyrics_path,
        LYRICS_COLUMNS,
        lambda path: _lyrics_embedder()(Path(path)),
        LYRICS_CACHE_NAME,
    )


def cover_features(cover_path=None) -> dict[str, float]:
    """The frozen Section 14 FS2 model does not use cover-image features."""
    del cover_path
    return {}


def feature_row(metadata, audio_path=None, lyrics_path=None, cover_path=None) -> dict:
    """Build the exact 2435-column input expected by the frozen estimator."""
    row = {}
    for features in (
        metadata_features(metadata),
        audio_features(audio_path),
        lyric_features(lyrics_path),
        cover_features(cover_path),
    ):
        overlap = row.keys() & features.keys()
        if overlap:
            raise ValueError(f"Feature names occur more than once: {sorted(overlap)}")
        row.update(features)
    if row.keys() != set(MODEL_COLUMNS):
        missing = sorted(set(MODEL_COLUMNS) - row.keys())
        extra = sorted(row.keys() - set(MODEL_COLUMNS))
        raise ValueError(f"Application feature schema mismatch; missing={missing}, extra={extra}")
    return row


def cached_vector(path, compute, cache_name: str) -> np.ndarray:
    """Cache an embedding by model version and file contents."""
    path = Path(path)
    digest = hashlib.sha256()
    digest.update(cache_name.encode("utf-8"))
    digest.update(b"\0")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    stored = _CACHE_DIR / digest.hexdigest()[:2] / f"{digest.hexdigest()}.npy"
    if stored.is_file():
        return np.asarray(np.load(stored, allow_pickle=False), dtype=np.float64)
    vector = np.asarray(compute(path), dtype=np.float64).reshape(-1)
    stored.parent.mkdir(parents=True, exist_ok=True)
    np.save(stored, vector)
    return vector


def predict(
    metadata,
    audio_path=None,
    lyrics_path=None,
    cover_path=None,
    model_path=None,
) -> dict:
    """Predict with the stored estimator; never fits or refits any transformation."""
    model = _model() if model_path is None else _load_model(Path(model_path))
    features = feature_row(metadata, audio_path, lyrics_path, cover_path)
    vector = np.asarray([[features[name] for name in MODEL_COLUMNS]], dtype=np.float64)
    prediction = int(model.predict(vector)[0])
    probabilities = {
        QUADRANTS[int(class_index)]: float(probability)
        for class_index, probability in zip(
            model.classes_, model.predict_proba(vector)[0]
        )
    }
    return {
        "quadrant": QUADRANTS[prediction],
        "confidence": max(probabilities.values()),
        "probabilities": probabilities,
    }


def _load_model(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Frozen model not found: {path}")
    model = joblib.load(path)
    if getattr(model, "n_features_in_", None) != len(MODEL_COLUMNS):
        raise ValueError("The stored model does not match the Section 14 FS2 schema")
    return model


def train(metadata_csv=None, test_csv=None, model_path=None) -> Path:
    """The deployed pipeline is frozen; training belongs to Section 14."""
    del metadata_csv, test_csv, model_path
    raise RuntimeError(
        "The deployment application does not fit models. Use the frozen "
        "Section 14 model artifact."
    )


if __name__ == "__main__":
    _model()
    print(f"Frozen Section 14 model is ready: {MODEL_PATH}")
