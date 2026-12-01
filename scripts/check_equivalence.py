import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import time
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.base import clone
from joblib import Memory
from evaluation import nested_cv_evaluation, build_treatment_pipeline

# Create a small dummy dataset for testing
def get_dummy_data():
    np.random.seed(42)
    X = np.random.randn(200, 10)
    y = np.random.randint(0, 4, 200)
    groups = np.repeat(np.arange(40), 5) # 40 artists, 5 tracks each
    return X, y, groups

def run_test():
    X, y, groups = get_dummy_data()
    k_grid = [1, 3, 5]

    # 1. Without Memory
    print("Running without Memory...")
    start = time.perf_counter()
    res1 = nested_cv_evaluation(lambda: build_treatment_pipeline("scaled"), X, y, groups, k_grid=k_grid)
    time1 = time.perf_counter() - start
    print(f"Time: {time1:.2f}s")

    # 2. With Memory
    print("\nRunning with Memory...")
    mem = Memory(".cache_test", verbose=0)
    # Patch build_treatment_pipeline conceptually to use memory
    def pipeline_with_mem():
        pipe = build_treatment_pipeline("scaled")
        pipe.memory = mem
        return pipe

    start = time.perf_counter()
    res2 = nested_cv_evaluation(pipeline_with_mem, X, y, groups, k_grid=k_grid)
    time2 = time.perf_counter() - start
    print(f"Time: {time2:.2f}s")

    # Verify equivalence
    macro_f1_1 = res1["macro_f1"][0]
    macro_f1_2 = res2["macro_f1"][0]
    print(f"\nMacro F1 Match: {np.allclose(macro_f1_1, macro_f1_2)}")
    print(f"Values: {macro_f1_1:.6f} vs {macro_f1_2:.6f}")

    # Cleanup
    import shutil
    shutil.rmtree(".cache_test")

if __name__ == "__main__":
    run_test()
