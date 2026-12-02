# Adding an Experiment

To add a new experiment to the ECAC Music Emotion Recognition pipeline, follow these standardized steps to ensure methodological consistency and compatibility with the existing modular architecture.

## 1. Add the Experiment to its Section Module
Add the implementation to the matching `src/section_XX.py` file rather than creating a separate script. Put reusable configuration, data loading, media helpers, normalization, and report formatting in `src/common.py`; keep model evaluation in `src/evaluation.py`.

- **Imports**: Import centralized utilities:
  ```python
  from common import (
      ROOT,
      RESULTS_DIR,
      RANDOM_STATE,
      format_metrics_row,
      get_target_and_groups,
      load_modeling_data,
  )
  from evaluation import build_treatment_pipeline, nested_cv_evaluation
  ```
- **Structure**: Implement a `main()` function that:
  1. Loads data using `load_modeling_data()`.
  2. Defines a `pipeline_factory` that utilizes `evaluation.build_treatment_pipeline` or similar.
  3. Uses `nested_cv_evaluation` for standardized nested CV evaluation.
  4. Saves output as CSV/JSON in `results/`.

## 2. Register the Experiment
Register the new callable in `src/main.py`:
- Add a tuple to the `STEPS` list:
  ```python
  ("X. My Experiment Name", run_module("section_XX", "run_my_experiment"))
  ```

## 3. Verify Methodology (The Golden Rule)
- Ensure all modeling steps respect:
  - 5-fold `GroupKFold` split by normalized artist name.
  - Nested cross-validation for hyperparameter tuning.
  - Data leakage prevention: Do not fit or tune on the test partition.
- Run `scripts/compare_results.py` to confirm results match the baseline if you have modified shared components.

---
🤖 Generated with [Claude Code](https://claude.com/claude-code)