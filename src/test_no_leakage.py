import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from sklearn.metrics import f1_score
from evaluation import nested_cv_evaluation, build_treatment_pipeline

def test_no_leakage():
    print("Running leakage test...")
    np.random.seed(42)
    n_samples = 200
    n_features = 20
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, 4, n_samples)
    groups = np.repeat(np.arange(40), 5)

    pipe_factory = lambda: build_treatment_pipeline("scaled")
    results = nested_cv_evaluation(pipe_factory, X, y, groups)

    print(f"Macro F1: {results['macro_f1'][0]:.4f}")
    # Random labels should be around 0.25
    assert abs(results['macro_f1'][0] - 0.25) < 0.1, "Leakage suspected!"
    print("Test passed.")

if __name__ == "__main__":
    test_no_leakage()
