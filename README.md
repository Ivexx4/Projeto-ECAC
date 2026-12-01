# ECAC Music Emotion Recognition

Academic project for 4-quadrant music emotion classification (Russell's circumplex model: Q1 high arousal / positive valence, Q2 high arousal / negative valence, Q3 low arousal / negative valence, Q4 low arousal / positive valence) using kNN classification with rigorous nested cross-validation and leakage prevention.

## Methodological Constraints

- **Validation**: 5-fold GroupKFold CV grouped by normalized artist name.
- **Nested CV**: Outer 5-fold GroupKFold + inner 5-fold GroupKFold for hyperparameter tuning ($k \in \{1, 3, \dots, 31\}$, metric $\in \{\text{euclidean, manhattan}\}$, weights $\in \{\text{uniform, distance}\}$).
- **Leakage Prevention**: Arousal, Valence, and Moods features strictly excluded; all transformations (imputation, scaling, PCA, LDA) fitted strictly inside each fold.
- **Partitioning**: Official test partition (409 tracks, held out via `test_songs.csv`) is frozen until Section 14. All training and cross-validation is performed on the 914 training tracks.

---

## Dataset Structure

The dataset must be placed at `dataset/dataset/` with the following structure:

```
dataset/dataset/
├── audio/
│   ├── Q1/
│   ├── Q2/
│   ├── Q3/
│   └── Q4/
├── lyrics/
│   ├── Q1/
│   ├── Q2/
│   ├── Q3/
│   └── Q4/
└── album_covers/
    ├── Q1/
    ├── Q2/
    ├── Q3/
    └── Q4/
```

- **audio/**: MP3 files, one per track (stem matches `Audio_Song` in metadata)
- **lyrics/**: TXT files, one per track (stem matches `Lyric_Song` in metadata, format `L###-###` or `MT#########`)
- **album_covers/**: Image files (JPG/PNG), one per track (stem matches `Audio_Song`)

Raw metadata and partitioning files live under `dataset/build/MERGE_ECAC/merge_ecac/`:

- `metadata.csv` — Full track metadata (1348 tracks)
- `av_values.csv` — Arousal/Valence values (excluded from features)
- `test_songs.csv` — 409 held-out test tracks (frozen until Section 14)

---

## Installation & Setup

> **Supported Python version: 3.11** (e.g. 3.11.9). The pinned wheels (torch 2.5.1, numpy 2.2.0, ...) build against CPython 3.11; use 3.11. The virtualenv `venv/` is not committed (see `.gitignore`).

1. **Create and activate a virtual environment** (from the repo root, using the 3.11 interpreter):

   ```bash
   python -m venv venv
   # On Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # On Unix / macOS:
   source venv/bin/activate
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

   > **Note**: `matplotlib==3.9.2` and `soxr==0.5.0.post1` are verified on PyPI (the old pins `matplotlib==3.8.5`, `soxr==0.4.2` do not exist). All requirements pass `pip install --dry-run` in a clean Python 3.11.9 venv.

3. **Ensure ffmpeg is in PATH** (required for librosa MP3 support):
   - Windows: Install via `winget install Gyan.FFmpeg` (adds to PATH automatically) or manually add the ffmpeg `bin` folder to PATH.
   - Linux/macOS: `apt install ffmpeg` / `brew install ffmpeg`

---

## Running the Pipeline

To execute all stages of the project in correct order and reproduce all results and evaluation metrics:

```bash
python src/main.py
```

`src/main.py` executes the following steps sequentially (steps with existing outputs are skipped automatically):

| Step | Description                                                       | Output                                                                                                               |
| ---- | ----------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| 1    | **EDA (Sections 2–3)**                                            | `results/eda_*.csv`, `report/figures/*.png`                                                                          |
| 2    | **Data Cleaning (Section 4)**                                     | `data/clean/clean_dataset.csv`, `results/cleaning_report.json`                                                       |
| 3    | **Class Distribution (Section 5)**                                | `results/class_distribution.csv`, `report/figures/class_distribution.png`                                            |
| 4    | **Engineered Features (Section 10.1)**                            | `data/processed/engineered_features.csv` (31 features: 10 audio, 11 lyrics, 10 covers)                               |
| 5    | **Pre-trained Feature Extraction (Section 10.2)**                 | `results/features/{audio,lyrics,covers}_features.csv` (PANNs CNN14 2048-d, all-MiniLM-L6-v2 384-d, ResNet-50 2048-d) |
| 6    | **Cleaning Evaluation (Section 6)**                               | `results/cleaning_evaluation_stats.csv`                                                                              |
| 7    | **The Classifier & Baseline (Section 7)**                         | `results/classifier_stats.json`                                                                                      |
| 8    | **Experiment 1: Validation Protocol (Section 8)**                 | `results/experiment1_cv_comparison.csv`                                                                              |
| 9    | **Experiment 2: Effect of Preprocessing (Section 9)**             | `results/preprocessing_impact*.csv`                                                                                  |
| 10   | **Experiments 2–4: Pre-trained Features (Section 10)**            | `results/experiment2_4_cv.csv`                                                                                       |
| 11   | **Experiment 5: Feature Selection & Transformation (Section 11)** | `results/experiment5_*.csv`                                                                                          |
| 12   | **Experiment 6: Tag Encoding (Section 10.5)**                     | `results/tag_encoding_*.csv`                                                                                         |
| 13   | **Generate Figures & Reports**                                    | `report/figures/*.png`, `report/main.pdf`                                                                            |


**Key points:**

- Steps 4 and 5 are **skipped if their output files already exist** (to avoid re-running slow extraction).
- The test partition (409 tracks in `data/raw/merge_ecac/test_songs.csv`) is **never touched** until Section 14.
- All cross-validation uses **GroupKFold by normalized artist name** (seed 42).

---

## Compiling the Report

To compile the LaTeX report (12 pages):

```bash
cd report
latexmk -pdf main.tex
```

The compiled PDF will be at `report/main.pdf`.

---

## Project Structure

```
├── data/
│   ├── clean/                 # Cleaned dataset (output of Section 4)
│   ├── processed/             # Engineered features (output of Section 10.1)
│   ├── raw/
│   │   ├── merge_ecac/        # Dataset for experiments (metadata, av_values, test_songs)
│   │   ├── merge_original/    # Original MERGE metadata
│   │   └── truth/             # Ground truth labels
│   └── results/               # All experiment outputs (auto-created)
├── dataset/
│   ├── build/                 # Raw metadata & partitioning
│   │   └── MERGE_ECAC/
│   │       ├── merge_ecac/
│   │       ├── merge_original/
│   │       └── truth/
│   └── dataset/               # Raw media files (audio/, lyrics/, album_covers/) — gitignored
├── report/
│   ├── main.tex               # LaTeX source
│   ├── sections/              # Per-section .tex files
│   ├── tables/                # Generated LaTeX tables
│   └── figures/               # Generated plots (referenced by report)
├── src/
│   ├── main.py                # Pipeline orchestrator (run this)
│   ├── config.py              # Centralized paths & constants
│   ├── engineered_features.py # 31 hand-crafted features extraction
│   ├── evaluation.py          # Nested CV evaluation utilities
│   ├── eda_analysis.py        # EDA (Sections 2–3)
│   ├── cleaning.py            # Data cleaning (Section 4)
│   ├── class_distribution.py  # Class distribution (Section 5)
│   ├── cleaning_evaluation.py # Cleaning evaluation (Section 6)
│   ├── the_classifier.py      # Classifier & baseline (Section 7)
│   ├── validation_protocol_experiment.py  # Experiment 1 (Section 8)
│   ├── preprocessing_impact_experiment.py # Experiment 2 (Section 9)
│   ├── pretrained_features_experiment.py  # Experiments 2–4 (Section 10)
│   ├── feature_selection_experiment.py    # Experiment 5 (Section 11)
│   ├── tag_encoding_experiment.py         # Tag encoding (Section 10.5)
│   └── ecac_extractors/       # Pre-trained feature extractors (PANNs, SBERT, ResNet)
│       ├── cli.py
│       ├── audio.py
│       ├── lyrics.py
│       └── covers.py
├── requirements.txt           # Pinned dependencies (Python 3.11)
└── .gitignore
```

---

## Reproducibility Notes

- **Random seed**: 42 (used in GroupKFold, numpy, torch, sklearn)
- **Python**: 3.11.9 (tested)
- **Key versions**: numpy 2.2.0, pandas 2.2.3, scikit-learn 1.5.2, torch 2.5.1, librosa 0.10.2
- **Leakage audit**: Run `python src/evaluation.py` to execute the leakage test (expect macro-F1 ≈ 0.25 on random labels)
