# Adding an Experiment

To add a new experiment to the ECAC Music Emotion Recognition pipeline, follow these standardized steps to ensure methodological consistency and compatibility with the existing modular architecture.

## 1. Create the Experiment Module
Create a new file in `src/` (e.g., `src/my_experiment.py`). Use existing experiments as a template:

- **Imports**: Import centralized utilities:
  ```python
  from config import ROOT, RESULTS_DIR, RANDOM_STATE
  from data_io import load_modeling_data, get_target_and_groups
  from evaluation import build_treatment_pipeline, nested_cv_evaluation
  from experiment_utils import format_metrics_row
  ```
- **Structure**: Implement a `main()` function that:
  1. Loads data using `load_modeling_data()`.
  2. Defines a `pipeline_factory` that utilizes `evaluation.build_treatment_pipeline` or similar.
  3. Uses `nested_cv_evaluation` for standardized nested CV evaluation.
  4. Saves output as CSV/JSON in `results/`.

## 2. Register the Experiment
Register the new experiment in `src/main.py`:
- Add a dictionary entry to the `STEPS` list in `src/main.py`:
  ```python
  {"name": "X. My Experiment Name", "module": "my_experiment", "func": "main"}
  ```

## 3. Verify Methodology (The Golden Rule)
- Ensure all modeling steps respect:
  - 5-fold `GroupKFold` split by normalized artist name.
  - Nested cross-validation for hyperparameter tuning.
  - Data leakage prevention: Do not fit or tune on the test partition.
- Run `scripts/compare_results.py` to confirm results match the baseline if you have modified shared components.

---
🤖 Generated with [Claude Code](https://claude.com/claude-code)