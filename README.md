# ECAC Music Emotion Recognition

Academic project for 4-quadrant music emotion classification (Russell's circumplex model: Q1 high arousal / positive valence, Q2 high arousal / negative valence, Q3 low arousal / negative valence, Q4 low arousal / positive valence) using kNN classification with rigorous nested cross-validation and leakage prevention.

## Methodological Constraints
- **Validation**: 5-fold GroupKFold CV grouped by normalized artist name.
- **Nested CV**: Outer 5-fold GroupKFold + inner 5-fold GroupKFold for hyperparameter tuning ($k \in \{1, 3, \dots, 31\}$, metric $\in \{\text{euclidean, manhattan}\}$, weights $\in \{\text{uniform, distance}\}$).
- **Leakage Prevention**: Arousal, Valence, and Moods features strictly excluded; all transformations (imputation, scaling, PCA, LDA) fitted strictly inside each fold.
- **Partitioning**: Official test partition (409 tracks, held out via `test_songs.csv`) is frozen until Section 14. All training and cross-validation is performed on the 914 training tracks.

---

## Installation & Setup

> **Supported Python version: 3.11** (e.g. 3.11.9). The pinned wheels (torch 2.2.1, numpy 1.26.4, …) build against CPython 3.9–3.11; use 3.11. The virtualenv `venv/` is not committed (see `.gitignore`).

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

---

## Running the Pipeline

To execute all stages of the project in correct order and reproduce all results and evaluation metrics:

```bash
python src/main.py
```

`src/main.py` executes the following steps sequentially:
1. **Data Cleaning (Section 4)** — validates data, cleans duration/year/sentinels, outputs audit reports.
2. **Experiment 1: Validation Protocol (Section 8)** — compares StratifiedKFold vs GroupKFold.
3. **Experiment 2: Effect of Preprocessing (Section 9)** — evaluates cumulative preprocessing stages, ordering impact, and defect families.
4. **Experiments 2–4: Pre-trained Features (Section 10)** — evaluates metadata (FS0), audio (FS1, PANNs CNN14), lyrics (FS2, all-MiniLM-L6-v2), and album covers (FS3, ResNet-50).
5. **Experiment 5: Feature Selection & Transformation (Section 11)** — evaluates feature selection methods (MI, RFE, L1) and dimensionality reduction (PCA, LDA).

---

## Compiling the Report

To compile the LaTeX report (12 pages):

```bash
cd report
latexmk -pdf main.tex
```
