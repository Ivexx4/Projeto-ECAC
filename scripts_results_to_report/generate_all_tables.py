#!/usr/bin/env python3
"""
General LaTeX Table Generator for all CSV results.
==============================================
Iterates through all CSV files in the 'results' directory,
converts them to LaTeX tables, and saves them in 'report/tables'.
Clears the 'report/tables' directory before starting.
"""

from pathlib import Path
import pandas as pd
import shutil

# Paths configuration
ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
REPORT_TABLES_DIR = ROOT / "report" / "tables"

def csv_to_latex(csv_path, tex_path):
    """Converts a CSV file to a basic LaTeX table."""
    df = pd.read_csv(csv_path)

    # Simple converter: assumes all columns should be left-aligned
    cols = df.columns
    col_format = "l" * len(cols)

    tex_content = [
        r"\begin{table}[htbp]",
        r"    \centering",
        f"    \caption{{Results from {csv_path.name}}}",
        f"    \\label{{tab:{csv_path.stem}}}",
        f"    \\begin{{tabular}}{{{col_format}}}",
        r"        \toprule",
        "        " + " & ".join([f"\\textbf{{{c}}}" for c in cols]) + r" \\",
        r"        \midrule",
    ]

    for _, row in df.iterrows():
        # Clean row data: convert to string and escape basic LaTeX special characters
        formatted_row = [str(val).replace('_', r'\_') for val in row]
        tex_content.append("        " + " & ".join(formatted_row) + r" \\")

    tex_content.extend([
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
        ""
    ])

    tex_path.write_text("\n".join(tex_content), encoding='utf-8')

def main():
    # 1. Remove only the tables that will be regenerated
    for csv_path in RESULTS_DIR.glob("*.csv"):
        tex_path = REPORT_TABLES_DIR / f"tab_{csv_path.stem}.tex"
        if tex_path.exists():
            tex_path.unlink()

    REPORT_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Find all CSVs
    csv_files = list(RESULTS_DIR.glob("*.csv"))

    if not csv_files:
        print(f"No CSV files found in {RESULTS_DIR}")
        return

    # 3. Convert each
    for csv_path in csv_files:
        tex_filename = f"tab_{csv_path.stem}.tex"
        tex_path = REPORT_TABLES_DIR / tex_filename

        try:
            csv_to_latex(csv_path, tex_path)
            print(f"Successfully generated: {tex_path.name}")
        except Exception as e:
            print(f"Failed to generate {csv_path.name}: {e}")

if __name__ == '__main__':
    main()
