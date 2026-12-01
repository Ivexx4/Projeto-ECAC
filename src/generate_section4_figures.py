#!/usr/bin/env python3
"""
Generate figures for Section 4 (Data Cleaning) report:
- elbow_wcss.png: K-Means elbow curve
- knn_dist_dbscan.png: k-NN distance curve for DBSCAN
- cover_dimensions.png: Width vs Height scatter plot for album covers
- dist_audio_duration.png: Distribution of decoded MP3 durations
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from PIL import Image
from mutagen import File as MutagenFile

# Import config
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import TRAIN_CLEANED_PARQUET, COVERS_DIR, AUDIO_DIR

# Output directory
FIG_DIR = Path(__file__).resolve().parents[1] / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.transparent": False,
    }
)


def generate_elbow_wcss():
    """Generate K-Means elbow curve (WCSS vs k)."""
    train = pd.read_parquet(TRAIN_CLEANED_PARQUET)

    # Select the 4 numerical features
    feats = pd.DataFrame(
        {
            "Relevance": pd.to_numeric(train["Relevance"], errors="coerce"),
            "Duration_Clean": pd.to_numeric(train["Duration_Clean"], errors="coerce"),
            "ActualYear_Clean": pd.to_numeric(
                train["ActualYear_Clean"], errors="coerce"
            ),
            "LowestYear_Parsed": pd.to_numeric(
                train["LowestYear_Parsed"], errors="coerce"
            ),
        }
    ).dropna()

    X = StandardScaler().fit_transform(feats)

    k_range = range(1, 11)
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        km.fit(X)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(k_range, inertias, "o-", linewidth=2, markersize=6, color="#2171b5")
    ax.axvline(
        x=4, color="#cb181d", linestyle="--", linewidth=1.5, label="Selected k=4"
    )
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("WCSS Inertia")
    ax.set_title("K-Means Elbow Curve (4D feature space)")
    ax.set_xticks(list(k_range))
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "elbow_wcss.png")
    plt.close()
    print(f"  Saved: {FIG_DIR / 'elbow_wcss.png'}")


def generate_knn_dist_dbscan():
    """Generate sorted k-NN distance curve for DBSCAN parameter selection."""
    train = pd.read_parquet(TRAIN_CLEANED_PARQUET)

    feats = pd.DataFrame(
        {
            "Relevance": pd.to_numeric(train["Relevance"], errors="coerce"),
            "Duration_Clean": pd.to_numeric(train["Duration_Clean"], errors="coerce"),
            "ActualYear_Clean": pd.to_numeric(
                train["ActualYear_Clean"], errors="coerce"
            ),
            "LowestYear_Parsed": pd.to_numeric(
                train["LowestYear_Parsed"], errors="coerce"
            ),
        }
    ).dropna()

    X = StandardScaler().fit_transform(feats)

    # k=5 (MinPts = 5)
    k = 5
    nbrs = NearestNeighbors(n_neighbors=k).fit(X)
    distances, _ = nbrs.kneighbors(X)
    # Sort by k-th neighbor distance
    kth_distances = np.sort(distances[:, k - 1])

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(kth_distances, linewidth=1.5, color="#2171b5")
    # Mark the inflection at epsilon=1.35
    ax.axhline(
        y=1.35,
        color="#cb181d",
        linestyle="--",
        linewidth=1.5,
        label=r"$\epsilon=1.35$ (inflection)",
    )
    ax.set_xlabel("Points sorted by 5-NN distance")
    ax.set_ylabel("5-NN Distance")
    ax.set_title("Sorted 5-NN Distance for DBSCAN $\\epsilon$ Selection")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "knn_dist_dbscan.png")
    plt.close()
    print(f"  Saved: {FIG_DIR / 'knn_dist_dbscan.png'}")


def generate_cover_dimensions():
    """Generate width vs height scatter plot for album covers."""
    widths = []
    heights = []
    ratios = []

    for q in ["Q1", "Q2", "Q3", "Q4"]:
        d = COVERS_DIR / q
        if not d.is_dir():
            continue
        for f in d.glob("*.jpg"):
            if f.name.startswith("._"):
                continue
            try:
                with Image.open(f) as im:
                    w, h = im.size
                widths.append(w)
                heights.append(h)
                ratios.append(w / h)
            except Exception:
                continue

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(
        widths,
        heights,
        s=8,
        alpha=0.5,
        color="#2171b5",
        label=f"Covers (N={len(widths)})",
    )
    # Diagonal line for square
    max_dim = max(max(widths), max(heights))
    ax.plot([0, max_dim], [0, max_dim], "k--", linewidth=1, label="Square (1:1)")
    # ±5% tolerance band
    ax.fill_between(
        [0, max_dim],
        [0, max_dim * 0.95],
        [0, max_dim * 1.05],
        color="#cb181d",
        alpha=0.1,
        label="±5% tolerance",
    )
    ax.set_xlabel("Width (pixels)")
    ax.set_ylabel("Height (pixels)")
    ax.set_title("Album Cover Dimensions: Width vs Height")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "cover_dimensions.png")
    plt.close()
    print(f"  Saved: {FIG_DIR / 'cover_dimensions.png'}")

    # Also print stats
    ratios = np.array(ratios)
    non_square = np.sum((ratios < 0.95) | (ratios > 1.05))
    print(
        f"  Total covers: {len(widths)}, Non-square: {non_square} ({100 * non_square / len(widths):.2f}%), Ratio range: {ratios.min():.2f}-{ratios.max():.2f}"
    )


def generate_audio_duration_dist():
    """Generate distribution of decoded MP3 durations."""
    durations = []

    for q in ["Q1", "Q2", "Q3", "Q4"]:
        d = AUDIO_DIR / q
        if not d.is_dir():
            continue
        for f in d.glob("*.mp3"):
            if f.name.startswith("._"):
                continue
            try:
                audio = MutagenFile(str(f))
                if audio and hasattr(audio.info, "length"):
                    durations.append(audio.info.length)
            except Exception:
                continue

    durations = np.array(durations)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(durations, bins=50, color="#2171b5", edgecolor="white", alpha=0.85)
    ax.axvline(
        np.mean(durations),
        color="#cb181d",
        linestyle="--",
        linewidth=2,
        label=f"Mean = {np.mean(durations):.1f} s",
    )
    ax.axvline(
        np.median(durations),
        color="#238b45",
        linestyle="--",
        linewidth=2,
        label=f"Median = {np.median(durations):.1f} s",
    )
    ax.set_xlabel("Decoded Duration (seconds)")
    ax.set_ylabel("Count")
    ax.set_title(f"Distribution of MP3 Excerpt Durations (N={len(durations)})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "dist_audio_duration.png")
    plt.close()
    print(f"  Saved: {FIG_DIR / 'dist_audio_duration.png'}")
    print(
        f"  Duration stats: mean={np.mean(durations):.2f}s, std={np.std(durations):.2f}s, min={np.min(durations):.2f}s, max={np.max(durations):.2f}s"
    )


def generate_perceptual_hash_stats():
    """Generate perceptual hash stats for the report (not a figure, but audit data)."""
    import imagehash
    import hashlib

    hashes = {}
    exact_md5 = {}

    for q in ["Q1", "Q2", "Q3", "Q4"]:
        d = COVERS_DIR / q
        if not d.is_dir():
            continue
        for f in d.glob("*.jpg"):
            if f.name.startswith("._"):
                continue
            try:
                with Image.open(f) as im:
                    # dHash (64-bit)
                    dh = str(imagehash.dhash(im, hash_size=8))
                    hashes[f.stem] = dh
                    # MD5 for exact duplicates
                    exact_md5[f.stem] = hashlib.md5(f.read_bytes()).hexdigest()
            except Exception:
                continue

    # Count exact duplicates (same MD5)
    md5_counts = pd.Series(exact_md5).value_counts()
    exact_dupes = md5_counts[md5_counts > 1]
    print(
        f"  Exact MD5 duplicates: {len(exact_dupes)} groups, {exact_dupes.sum()} files"
    )

    # Near duplicates (Hamming distance <= 5)
    # This is O(N^2), so we'll just report a sample for verification
    ids = list(hashes.keys())
    near_pairs = 0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            # Hamming distance
            h1 = hashes[ids[i]]
            h2 = hashes[ids[j]]
            dist = sum(c1 != c2 for c1, c2 in zip(h1, h2))
            if dist <= 5 and dist > 0:
                near_pairs += 1

    print(f"  Near-duplicate pairs (Hamming <= 5): {near_pairs}")


def main():
    print("Generating Section 4 figures...")

    print("\n1. K-Means elbow curve...")
    generate_elbow_wcss()

    print("\n2. DBSCAN k-NN distance curve...")
    generate_knn_dist_dbscan()

    print("\n3. Cover dimensions scatter plot...")
    generate_cover_dimensions()

    print("\n4. Audio duration distribution...")
    generate_audio_duration_dist()

    print("\n5. Perceptual hash audit (text only)...")
    try:
        import importlib.util

        if importlib.util.find_spec("imagehash") is None:
            raise ImportError
        generate_perceptual_hash_stats()
    except ImportError:
        print("  imagehash not installed, skipping perceptual hash audit")


if __name__ == "__main__":
    main()
    print("\nDone!")
