# ECAC Music Emotion Recognition

Academic project for 4-quadrant music emotion classification (Russell's circumplex model: Q1 high arousal / positive valence, Q2 high arousal / negative valence, Q3 low arousal / negative valence, Q4 low arousal / positive valence) using kNN classification with rigorous nested cross-validation and leakage prevention.

## Methodological Constraints

- **Validation**: 5-fold GroupKFold CV grouped by normalized artist name.
- **Nested CV**: Outer 5-fold GroupKFold + inner 5-fold GroupKFold for hyperparameter tuning ($k \in \{1, 3, \dots, 31\}$, metric $\in \{\text{euclidean, manhattan}\}$, weights $\in \{\text{uniform, distance}\}$).
- **Leakage Prevention**: Arousal, Valence, and Moods features strictly excluded; all transformations (imputation, scaling, PCA, LDA) fitted strictly inside each fold.
- **Partitioning**: The official test partition (409 tracks, held out via `test_songs.csv`) is reserved for Section 14 evaluation. Section 3.5 reports its artist overlap using metadata only; test targets are not used for empirical feature associations or model development. All training and cross-validation is performed on the 914 training tracks.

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

Audio decoding uses the `soundfile` dependency installed above. The pinned `soundfile==0.13.1` wheel includes MP3 support, so the Python pipeline does not require a separate FFmpeg installation.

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
| 3–4  | **Duplicate audits (Section 4)**                                  | `results/duplicate_audit.txt` and detailed audit output                                                             |
| 5    | **Class Distribution (Section 5)**                                | `results/class_distribution.csv`, `report/figures/class_distribution.png`                                            |
| 6–7  | **Feature extraction (Section 10)**                               | `data/processed/engineered_features.csv`, `results/features/*.csv`                                                  |
| 8    | **Cleaning Evaluation (Section 6)**                               | `results/cleaning_evaluation_stats.csv`                                                                              |
| 9    | **The Classifier & Baseline (Section 7)**                         | `results/classifier_stats.json`                                                                                      |
| 10   | **Experiment 1: Validation Protocol (Section 8)**                 | `results/experiment1_cv_comparison.csv`                                                                              |
| 11   | **Experiment 2: Effect of Preprocessing (Section 9)**             | `results/preprocessing_impact*.csv`                                                                                  |
| 12, 14 | **Pre-trained features and tag encoding (Section 10)**          | `results/experiment2_4_cv.csv`, `results/tag_encoding_*.csv`                                                        |
| 13   | **Experiment 5: Feature Selection & Transformation (Section 11)** | `results/experiment5_*.csv`                                                                                          |
| 15–16 | **Generate Section 4 results and figures**                       | `results/required_*.csv`, `report/figures/*.png`                                                                     |
| 19   | **Final model and one-time test evaluation (Section 14)**        | `results/section14_*.json`, `results/section14_final_model.joblib`, `report/tables/tab_section14_*.tex`                |
| 20   | **Model interpretation (Section 15)**                             | `results/section15_*.csv/json`, `report/figures/section15_*.png`, `report/tables/tab_section15_*.tex`                    |
| --   | **Deployment verification (Section 16.3)**                       | `results/section16_test_agreement.csv`, `report/tables/tab_section16_test_agreement.tex`                                |


**Key points:**

- Steps 4 and 5 are **skipped if their output files already exist** (to avoid re-running slow extraction).
- Test targets and evaluation metrics remain untouched until Section 14. The prescribed Section 3.5 audit uses only test track IDs and artist names to measure artist overlap.
- Section 14 records a completion marker and refuses to access the official test partition again once evaluation has started or completed.
- Section 15 uses GroupKFold out-of-fold predictions on training data only; it does not reload the official test partition.
- Section 16 deploys the frozen Section 14 estimator. Its ten-song check reads only test IDs and model inputs, never quadrant labels, and computes no test metrics. Run it separately with `python src\section_16.py`.
- All cross-validation uses **GroupKFold by normalized artist name** (seed 42).

---

## Compiling the Report

To optionally compile the LaTeX report, install a TeX distribution that provides `latexmk`:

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
│   ├── section_02.py          # Data understanding
│   ├── section_03.py          # Exploratory data analysis
│   ├── section_04.py          # Cleaning, duplicate audits, figures and outputs
│   ├── section_05.py          # Class distribution
│   ├── section_06.py          # Cleaning evaluation
│   ├── section_07.py          # Classifier and baseline
│   ├── section_08.py          # Validation protocol experiment
│   ├── section_09.py          # Preprocessing impact experiment
│   ├── section_10.py          # Engineered/pre-trained features and tag encoding
│   ├── section_11.py          # Feature selection and transformation
│   ├── section_16.py          # Deployment contract and ten-song prediction agreement
│   ├── common.py              # Shared configuration, data, media and experiment helpers
│   ├── evaluation.py          # Shared nested CV and pipeline utilities
│   ├── base_app/              # Streamlit app loading the frozen Section 14 model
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
