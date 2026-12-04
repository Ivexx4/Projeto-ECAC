"""Section 10: engineered and pre-trained representations, including tag encoding."""


# ===== engineered_features.py =====

# Hand-crafted feature extraction

import logging
import re

import librosa
import numpy as np
import pandas as pd
import PIL.Image
import soundfile as sf
import soxr
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from tqdm import tqdm

from common import (
    CLEAN_DATASET_CSV,
    ENGINEERED_FEATURES_CSV,
    MEDIA_BASE,
    ORIGINAL_METADATA_CSV,
    QUADRANTS,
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
        file_rate = sf.info(path).samplerate
        data, sr = sf.read(
            path,
            dtype="float32",
            always_2d=True,
            frames=int(file_rate * 10),
        )
        y = data.mean(axis=1)
        if sr != 22050:
            y = soxr.resample(y, sr, 22050, quality="HQ")
        sr = 22050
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


def run_engineered_features():
    print("Building indices...")
    bridge_df = pd.read_csv(METADATA_CSV)
    mt_to_a = bridge_df.set_index("AllMusic Id")["Audio_Song"].to_dict()

    audio_idx, lyrics_idx, covers_idx = {}, {}, {}
    for q in QUADRANTS:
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


# ===== pretrained_features_experiment.py =====

#!/usr/bin/env python3
# Pre-trained feature experiment

import os

# Set BLAS thread environment variables to prevent contention on Windows
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import time

import numpy as np
import pandas as pd

# Import centralized config and utilities
from common import (
    RANDOM_STATE,
    RESULTS_DIR,
    format_metrics_row,
    get_target_and_groups,
    load_modeling_data,
)
from evaluation import build_treatment_pipeline, nested_cv_evaluation


def compose_features(df, audio, lyrics, covers, feature_set):
    """Concatenate the metadata baseline with the requested deep blocks.

    Rows lacking any requested block are dropped so every column of the
    composed matrix is present; the dropped rows differ per feature set,
    which is why coverage is reported per feature set.
    """
    base = df[["Relevance", "Duration_Clean"]].to_numpy(dtype=np.float64)
    dur_missing = df["Duration_Clean"].isna().to_numpy(dtype=np.float64).reshape(-1, 1)
    base = np.hstack([base, dur_missing])
    keep = pd.Series(True, index=df.index)
    blocks = [base]
    names = ["metadata"]

    if feature_set >= 1:
        a = audio.reindex(df["Audio_Song"]).to_numpy(dtype=np.float64)
        keep &= df["Audio_Song"].isin(audio.index)
        blocks.append(a)
        names.append("audio")
    if feature_set >= 2:
        l = lyrics.reindex(df["Lyric_Song"]).to_numpy(dtype=np.float64)
        keep &= df["Lyric_Song"].isin(lyrics.index)
        blocks.append(l)
        names.append("lyrics")
    if feature_set >= 3:
        c = covers.reindex(df["Audio_Song"]).to_numpy(dtype=np.float64)
        keep &= df["Audio_Song"].isin(covers.index)
        blocks.append(c)
        names.append("covers")

    X = np.concatenate(blocks, axis=1)[keep.to_numpy()]
    n_base = base.shape[1]
    return X, names, n_base, keep


def run_pretrained_features():
    t0 = time.time()
    print("loading cleaned data and frozen representation blocks...")
    train_df, test_df, audio, lyrics, covers = load_modeling_data()
    print(f"  train rows: {len(train_df)}, test rows: {len(test_df)}")
    print(
        f"  extractor blocks: audio={len(audio)}, lyrics={len(lyrics)}, covers={len(covers)}"
    )

    fs_names = {0: "FS0 metadata", 1: "FS1 +audio", 2: "FS2 +lyrics", 3: "FS3 +covers"}
    y_raw, groups = get_target_and_groups(train_df)

    # Centralized target encoding
    quadrant_map = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}
    y = np.array([quadrant_map.get(q, -1) for q in y_raw])

    # Ensure all labels were mapped
    if np.any(y == -1):
        raise ValueError(f"Found unmapped labels in Quadrant: {np.unique(y_raw)}")

    cv_rows = []
    for fs in (0, 1, 2, 3):
        X_tr, names, base_dim, keep = compose_features(
            train_df, audio, lyrics, covers, fs
        )
        cov = int(keep.sum())
        print(
            f"\n== {fs_names[fs]}: blocks={names}, raw dims={X_tr.shape[1]} "
            f"(metadata {base_dim}), tracks with full block={cov}/{len(train_df)}"
        )

        y_tr = y[keep.to_numpy()]
        groups_tr = groups[keep.to_numpy()]

        for treatment in ("raw", "scaled", "pca", "lda"):
            # Pass n_samples so LDA can auto-add PCA pre-reduction for high-dim cases
            # Use with_mean=False for FS1/FS2/FS3 (pre-trained embeddings already L2-normalized)
            high_dim = fs >= 1  # FS0=metadata only, FS1+=pre-trained embeddings
            pipe_factory = lambda: build_treatment_pipeline(
                treatment,
                random_state=RANDOM_STATE,
                n_samples=len(y_tr),
                high_dim_pretrained=high_dim,
            )
            results = nested_cv_evaluation(pipe_factory, X_tr, y_tr, groups_tr)

            cv_rows.append(
                format_metrics_row(
                    results,
                    {
                        "feature_set": fs_names[fs],
                        "treatment": treatment,
                        "n_tracks_used": int(len(y_tr)),
                    },
                )
            )

            macro_f1_mean, macro_f1_std = results["macro_f1"]
            print(
                f"  {treatment:8s} -> macro-F1={macro_f1_mean:.4f}±{macro_f1_std:.4f} "
                f"(best k={cv_rows[-1]['best_k']}, metric={cv_rows[-1]['best_metric']}, weights={cv_rows[-1]['best_weights']}, n={len(y_tr)})"
            )

    cv_df = pd.DataFrame(cv_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cv_df.to_csv(RESULTS_DIR / "experiment2_4_cv.csv", index=False)

    # Per-feature-set best configuration
    best_rows = (
        cv_df.sort_values(["feature_set", "macro_f1_mean"], ascending=[True, False])
        .groupby("feature_set", as_index=False)
        .first()
    )
    summary = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "protocol": "5-fold GroupKFold by normalized artist on the training partition; "
        "nested CV for hyperparameter selection (k, metric, weights)",
        "k_grid": list(range(1, 32, 2)),
        "metric_grid": ["euclidean", "manhattan"],
        "weight_grid": ["uniform", "distance"],
        "best_per_feature_set": best_rows.to_dict(orient="records"),
        "n_blocks": {
            "audio": int(len(audio)),
            "lyrics": int(len(lyrics)),
            "covers": int(len(covers)),
        },
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
    }
    (RESULTS_DIR / "experiment2_4_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print("\n== best configuration per feature set (CV macro-F1)==")
    print(best_rows.to_string(index=False))
    print(f"\ndone in {time.time() - t0:.0f} s; results in {RESULTS_DIR}")


# ===== tag_encoding_experiment.py =====

#!/usr/bin/env python3
# Tag encoding experiment

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, StandardScaler

# Import centralized config and utilities
from common import (
    ARTIST_COL,
    RANDOM_STATE,
    RESULTS_DIR,
    TARGET_COL,
    load_ecac_partitions,
    normalize_artist,
    print_section,
    save_json,
)
from evaluation import nested_cv_evaluation


def comma_tokenizer(s):
    """Split comma-separated strings and strip whitespace."""
    if not isinstance(s, str):
        return []
    return [t.strip() for t in s.split(",") if t.strip()]


def build_tag_pipeline():
    """
    Build a pipeline that encodes tags and then applies kNN.
    The CountVectorizer(binary=True) acts as a MultiLabelBinarizer.
    """
    return Pipeline(
        [
            ("flatten", FunctionTransformer(np.ravel, validate=False)),
            (
                "vectorizer",
                CountVectorizer(
                    tokenizer=comma_tokenizer, token_pattern=None, binary=True, min_df=2
                ),
            ),  # Ignore tags that appear only once to reduce noise/dimensionality
            (
                "scaler",
                StandardScaler(with_mean=False),
            ),  # StandardScaler with sparse=True needs with_mean=False
            ("knn", KNeighborsClassifier()),
        ]
    )


def run_tag_experiment(df, column_name):
    """Run nested CV for a specific tag column."""
    print(f"\nEvaluating column: {column_name}")

    X = df[column_name].fillna("").astype(str).to_numpy().reshape(-1, 1)

    # Encode target labels to integers. KNeighborsClassifier.predict_proba
    # (used when weights='distance') internally casts labels to np.intp,
    # which fails on string labels like 'Q1', 'Q2', ....
    # All classification metrics (macro-F1, accuracy, recall) are
    # invariant to the label encoding, so the numbers are unchanged.
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET_COL].astype(str))
    groups = df[ARTIST_COL].apply(normalize_artist).to_numpy()

    # We need a custom nested CV because the pipeline is different
    # and the vectorizer produces sparse matrices.

    def pipeline_factory():
        return build_tag_pipeline()

    results = nested_cv_evaluation(pipeline_factory, X, y, groups)

    return {
        "column": column_name,
        "macro_f1_mean": results["macro_f1"][0],
        "macro_f1_std": results["macro_f1"][1],
        "accuracy_mean": results["accuracy"][0],
        "accuracy_std": results["accuracy"][1],
        "best_params_per_fold": results["best_params_per_fold"].to_dict(
            orient="records"
        ),
    }


def run_tag_encoding():
    print_section("Experiment 10.5: Metadata Tag Encoding")

    # Load clean dataset
    # We only use the training partition (914 songs) as per project rules.
    # The test set (409) is held out.
    train, _, _ = load_ecac_partitions()

    tag_columns = ["Genres", "Themes", "Styles", "Moods", "MoodsAll"]
    results = []

    for col in tag_columns:
        res = run_tag_experiment(train, col)
        results.append(res)
        print(f"  Macro-F1: {res['macro_f1_mean']:.4f} ± {res['macro_f1_std']:.4f}")

    # Save results
    output_path = RESULTS_DIR / "tag_encoding_results.json"
    save_json(results, output_path)

    # Print summary table
    print("\nSummary of Results:")
    print(f"{'Column':<12} | {'Macro-F1':<15} | {'Accuracy':<15}")
    print("-" * 46)
    for res in results:
        print(
            f"{res['column']:<12} | {res['macro_f1_mean']:.4f} ± {res['macro_f1_std']:.3f} | {res['accuracy_mean']:.4f} ± {res['accuracy_std']:.3f}"
        )
