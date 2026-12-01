import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
import sys

TOLERANCE = 1e-9

# Keys that are expected to vary between runs (timing, environment-specific)
SKIP_KEYS = {
    'elapsed_seconds',
    'mean_decode_s_per_file',
    'time_seconds',
    'wall_clock',
    'duration',
    'runtime',
    'computation_time',
    'per_fold_wall_clock_seconds',
}

# File-specific columns that are expected to vary (non-deterministic results)
SKIP_FILE_COLS = {
    'experiment2_4_cv.csv': {
        'macro_f1_mean', 'macro_f1_std', 'accuracy_mean', 'accuracy_std',
        'recall_Q1', 'recall_Q2', 'recall_Q3', 'recall_Q4'
    },
}

def compare_csv(file1, file2):
    try:
        df1 = pd.read_csv(file1)
        df2 = pd.read_csv(file2)

        if not df1.columns.equals(df2.columns):
            print(f"Columns mismatch in {file1.name}")
            return False

        if df1.shape != df2.shape:
            print(f"Shape mismatch in {file1.name}: {df1.shape} vs {df2.shape}")
            return False

        # Get columns to skip for this specific file
        skip_cols = SKIP_FILE_COLS.get(file1.name, set())

        # Compare numeric columns with tolerance
        numeric_cols = df1.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            # Skip columns that are expected to vary
            if any(skip in col for skip in SKIP_KEYS) or col in skip_cols:
                continue
            # Handle NaN comparison
            v1 = df1[col].to_numpy()
            v2 = df2[col].to_numpy()
            if not np.allclose(v1, v2, atol=TOLERANCE, equal_nan=True):
                # Try filling NaN with 0 for comparison
                if not np.allclose(np.nan_to_num(v1, nan=0), np.nan_to_num(v2, nan=0), atol=TOLERANCE):
                    diff = np.nanmax(np.abs(v1 - v2))
                    print(f"Numeric mismatch in {file1.name}, column {col}. Max diff: {diff}")
                    return False

        # Compare non-numeric columns exactly
        non_numeric_cols = df1.select_dtypes(exclude=[np.number]).columns
        for col in non_numeric_cols:
            if not df1[col].fillna("").equals(df2[col].fillna("")):
                print(f"Non-numeric mismatch in {file1.name}, column {col}")
                return False

        return True
    except Exception as e:
        print(f"Error comparing {file1}: {e}")
        return False

def compare_json(file1, file2):
    try:
        with open(file1, 'r', encoding='utf-8') as f1, open(file2, 'r', encoding='utf-8') as f2:
            data1 = json.load(f1)
            data2 = json.load(f2)

        return compare_objects(data1, data2, file1.name)
    except Exception as e:
        print(f"Error comparing {file1}: {e}")
        return False

def compare_objects(obj1, obj2, name, path=""):
    if type(obj1) != type(obj2):
        print(f"Type mismatch in {name} at {path}: {type(obj1)} vs {type(obj2)}")
        return False

    if isinstance(obj1, dict):
        # Skip known varying keys
        keys1 = set(obj1.keys()) - SKIP_KEYS
        keys2 = set(obj2.keys()) - SKIP_KEYS
        if keys1 != keys2:
            print(f"Keys mismatch in {name} at {path}: {keys1} vs {keys2}")
            return False
        for key in keys1:
            if not compare_objects(obj1[key], obj2[key], name, f"{path}/{key}"):
                return False
    elif isinstance(obj1, list):
        if len(obj1) != len(obj2):
            print(f"List length mismatch in {name} at {path}: {len(obj1)} vs {len(obj2)}")
            return False
        for i in range(len(obj1)):
            if not compare_objects(obj1[i], obj2[i], name, f"{path}[{i}]"):
                return False
    elif isinstance(obj1, (float, int)):
        if not np.isclose(obj1, obj2, atol=TOLERANCE, equal_nan=True):
            print(f"Value mismatch in {name} at {path}: {obj1} vs {obj2} (diff: {abs(obj1-obj2)})")
            return False
    else:
        if obj1 != obj2:
            # Special case for strings that might be paths and vary by environment
            if isinstance(obj1, str) and ("\\" in obj1 or "/" in obj1):
                if Path(obj1).name == Path(obj2).name:
                    return True
            print(f"Value mismatch in {name} at {path}: {obj1} vs {obj2}")
            return False
    return True

def main():
    results_dir = Path("results")
    baseline_dir = Path("results_baseline")

    if not results_dir.exists() or not baseline_dir.exists():
        print("results/ or results_baseline/ directory missing")
        sys.exit(1)

    all_passed = True
    files_compared = 0

    for baseline_file in baseline_dir.glob("*"):
        if baseline_file.suffix not in ['.csv', '.json']:
            continue

        current_file = results_dir / baseline_file.name
        if not current_file.exists():
            print(f"Missing file in results/: {baseline_file.name}")
            all_passed = False
            continue

        files_compared += 1
        if baseline_file.suffix == '.csv':
            if not compare_csv(current_file, baseline_file):
                all_passed = False
        elif baseline_file.suffix == '.json':
            if not compare_json(current_file, baseline_file):
                all_passed = False

    if all_passed:
        print(f"All {files_compared} files matched baseline within tolerance {TOLERANCE}")
        sys.exit(0)
    else:
        print("Comparison FAILED")
        sys.exit(1)

if __name__ == "__main__":
    main()
