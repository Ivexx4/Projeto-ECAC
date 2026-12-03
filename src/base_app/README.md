# Song Quadrant Deployment

The app loads the frozen Section 14 estimator from `model.joblib`. It does not
fit or refit the model. Its feature order and transformations match the
training pipeline:

1. Relevance, cleaned duration, and a duration-missing indicator;
2. 2048 PANNs CNN14 audio values;
3. 384 all-MiniLM-L6-v2 lyrics values;
4. the fitted median imputer, scaler, adaptive PCA, LDA, and kNN stored in the
   estimator.

The supplied cover image is accepted by the page but is not used: the selected
FS2 model did not include cover features. Missing metadata and media are sent
as NaN values and handled by the fitted training median imputer. The app never
fits a replacement imputer or classifier.

## Run from this repository

The deployment folder is `src/base_app/`. The data lives in the repository's
`dataset/` folder, and the frozen extractors live in the sibling
`src/ecac_extractors/` folder.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r src\base_app\requirements.txt
streamlit run src\base_app\app.py
```

The first audio/lyrics prediction loads the pinned pretrained weights. The
extractor vectors are cached under the user's home cache directory; model
weights are cached by `ecac_extractors`.

The app presents an observation menu or lets a user type Artist, Title,
Relevance, Duration, and Year. Relevance and Duration are the only metadata
inputs used by the final classifier. Artist, Title, and Year are displayed or
retained for identification, not passed as model features.

## Deployment verification

Run the Section 16 check from the repository root:

```powershell
python src\section_16.py
```

It selects ten IDs from `test_songs.csv`, without reading their quadrant
labels, runs each through the same prediction function the page calls, and
compares the output with direct inference from the frozen Section 14 model and
its saved feature matrices. The check writes a prediction-agreement table to
`results/section16_test_agreement.csv` and
`report/tables/tab_section16_test_agreement.tex`. It does not calculate test
metrics.

For a standalone copy of `base_app`, place the `dataset/` folder beside it and
also provide the `ecac_extractors` package beside `base_app` or in its parent
directory. Keep `evaluation.py` with the app: it is the small compatibility
definition needed to deserialize the fitted PCA transformer.
