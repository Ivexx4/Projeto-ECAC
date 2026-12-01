"""
Engineered Feature Extraction for ECAC.

This script extracts 31 hand-crafted features across three modalities:
- Audio (10 features): librosa-based acoustic descriptors.
- Lyrics (11 features): text-based linguistic descriptors.
- Covers (10 features): PIL-based visual descriptors.

The features are output to data/processed/engineered_features.csv.
"""

import logging
import re
import numpy as np
import pandas as pd
import librosa
import PIL.Image
from tqdm import tqdm
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from config import (
    MEDIA_BASE,
    CLEAN_DATASET_CSV,
    ORIGINAL_METADATA_CSV,
    ENGINEERED_FEATURES_CSV,
)

DATA_ROOT = MEDIA_BASE
METADATA_CSV = ORIGINAL_METADATA_CSV
OUTPUT_CSV = ENGINEERED_FEATURES_CSV

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def get_audio_features(path):
    if not path or not path.exists():
        return [np.nan] * 10
    try:
        y, sr = librosa.load(path, sr=22050, duration=10)  # 10s for speed
        rms = np.mean(librosa.feature.rms(y=y))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y=y))
        cent = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        rolloff = np.mean(
            librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
        )
        flux = np.mean(librosa.onset.onset_strength(y=y, sr=sr))
        flatness = np.mean(librosa.feature.spectral_flatness(y=y))
        energy = librosa.feature.rms(y=y)[0]
        ler = np.mean(energy < np.mean(energy))
        bw = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
        tempo_res = librosa.beat.beat_track(y=y, sr=sr)
        tempo = tempo_res[0]
        if hasattr(tempo, "__len__"):
            tempo = tempo[0]
        tempo = float(tempo)
        contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr), axis=1)
        feats = [
            float(rms),
            float(zcr),
            float(cent),
            float(rolloff),
            float(flux),
            float(flatness),
            float(ler),
            float(bw),
            tempo,
            float(np.mean(contrast)),
        ]
        return [f if np.isfinite(f) else np.nan for f in feats]
    except Exception as e:
        logger.error(f"Error extracting audio features from {path}: {e}")
        return [np.nan] * 10


def get_lyrics_features(paths):
    if not paths:
        return [np.nan] * 11
    path = paths[0]
    try:
        text = path.read_text(encoding="utf-8", errors="replace").lower()
        words = re.findall(r"\b\w+\b", text)
        if not words:
            return [np.nan] * 11
        w_count = len(words)
        ttr = len(set(words)) / w_count
        avg_w = np.mean([len(w) for w in words])
        punc = len(re.findall(r"[^\w\s]", text)) / len(text)
        neg_words = {"sad", "bad", "pain", "cry", "dark"}
        pos_words = {"happy", "love", "light", "joy", "smile"}
        neg_den = len([w for w in words if w in neg_words]) / w_count
        pos_den = len([w for w in words if w in pos_words]) / w_count
        sentiment = (
            len([w for w in words if w in pos_words])
            - len([w for w in words if w in neg_words])
        ) / w_count
        stopword_ratio = len([w for w in words if w in ENGLISH_STOP_WORDS]) / w_count
        return [
            float(w_count),
            float(len(text)),
            ttr,
            avg_w,
            punc,
            text.count("!") / w_count,
            text.count("?") / w_count,
            float(stopword_ratio),
            pos_den,
            neg_den,
            sentiment,
        ]
    except Exception as e:
        logger.error(f"Error extracting lyrics features from {path}: {e}")
        return [np.nan] * 11


def get_cover_features(path):
    if not path or not path.exists():
        return [np.nan] * 10
    try:
        img = PIL.Image.open(path).convert("RGB")
        arr = np.array(img) / 255.0
        bright = np.mean(arr, axis=2)
        hsv = PIL.Image.fromarray((arr * 255).astype(np.uint8)).convert("HSV")
        hsv_arr = np.array(hsv)

        # Calculate Shannon entropy of the hue histogram (normalized to [0, 1])
        hue_channel = hsv_arr[:, :, 0].flatten()
        hist, _ = np.histogram(hue_channel, bins=16, range=(0, 256), density=True)
        hist = hist[hist > 0]
        color_entropy = -np.sum(hist * np.log2(hist)) / np.log2(
            16
        )  # normalized Shannon entropy

        return [
            float(np.mean(bright)),
            float(np.std(bright)),
            float(np.mean(hsv_arr[:, :, 1]) / 255.0),
            float(color_entropy),
            float(
                np.sum((hsv_arr[:, :, 0] < 30) | (hsv_arr[:, :, 0] > 150)) / arr.size
            ),
            float(
                np.sum((hsv_arr[:, :, 0] >= 30) & (hsv_arr[:, :, 0] <= 150)) / arr.size
            ),
            float(np.sum(bright < 0.2) / bright.size),
            float(np.mean(hsv_arr[:, :, 0])),
            float(img.width / img.height if img.height > 0 else 1.0),
            float(np.mean(np.gradient(bright))),
        ]
    except Exception as e:
        logger.error(f"Error extracting cover features from {path}: {e}")
        return [np.nan] * 10


def main():
    print("Building indices...")
    bridge_df = pd.read_csv(METADATA_CSV)
    mt_to_a = bridge_df.set_index("AllMusic Id")["Audio_Song"].to_dict()

    audio_idx, lyrics_idx, covers_idx = {}, {}, {}
    for q in ["Q1", "Q2", "Q3", "Q4"]:
        for p in (DATA_ROOT / "audio" / q).glob("*.mp3"):
            audio_idx[p.stem] = p
            audio_idx[p.stem.split("-")[0]] = p

        for p in (DATA_ROOT / "album_covers" / q).iterdir():
            covers_idx[p.stem] = p
            covers_idx[p.stem.split("-")[0]] = p

        for p in (DATA_ROOT / "lyrics" / q).glob("*.txt"):
            stem = re.match(r"(L\d+(?:-\d+)?|MT\d+)", p.name)
            if stem:
                lyrics_idx[stem.group(1)] = [p]

    df = pd.read_csv(CLEAN_DATASET_CSV)
    results = []
    failed_counts = {"audio": 0, "lyrics": 0, "covers": 0}

    print("Generating features...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        mt_id = row["Audio_Song"]
        a_id = mt_to_a.get(mt_id, mt_id)
        audio_path = audio_idx.get(a_id) or audio_idx.get(mt_id)
        cover_path = covers_idx.get(a_id) or covers_idx.get(mt_id)

        l_id = row.get("Lyric_Song")
        lyric_paths = lyrics_idx.get(l_id)

        audio_feats = get_audio_features(audio_path)
        if np.isnan(audio_feats[0]):
            failed_counts["audio"] += 1

        lyrics_feats = get_lyrics_features(lyric_paths)
        if np.isnan(lyrics_feats[0]):
            failed_counts["lyrics"] += 1

        cover_feats = get_cover_features(cover_path)
        if np.isnan(cover_feats[0]):
            failed_counts["covers"] += 1

        results.append(
            [row["Audio_Song"], row.get("Lyric_Song", l_id), row["Quadrant"]]
            + audio_feats
            + lyrics_feats
            + cover_feats
        )

    print(f"Extraction completed. Failures by domain: {failed_counts}")

    cols = (
        ["Audio_Song", "Lyric_Song", "Quadrant"]
        + [
            "audio_rms_energy",
            "audio_zcr",
            "audio_spectral_centroid",
            "audio_spectral_rolloff_85",
            "audio_spectral_flux",
            "audio_spectral_flatness",
            "audio_low_energy_ratio",
            "audio_spectral_bandwidth",
            "audio_tempo_bpm_est",
            "audio_spectral_contrast",
        ]
        + [
            "lyrics_word_count",
            "lyrics_char_count",
            "lyrics_ttr",
            "lyrics_avg_word_length",
            "lyrics_punctuation_density",
            "lyrics_exclamation_freq",
            "lyrics_question_freq",
            "lyrics_stopword_ratio",
            "lyrics_pos_density",
            "lyrics_neg_density",
            "lyrics_sentiment_polarity",
        ]
        + [
            "cover_mean_brightness",
            "cover_std_brightness",
            "cover_mean_saturation",
            "cover_color_entropy",
            "cover_warm_tone_ratio",
            "cover_cool_tone_ratio",
            "cover_dark_pixel_ratio",
            "cover_dominant_hue",
            "cover_aspect_ratio",
            "cover_edge_density",
        ]
    )
    pd.DataFrame(results, columns=cols).to_csv(OUTPUT_CSV, index=False)


if __name__ == "__main__":
    main()
