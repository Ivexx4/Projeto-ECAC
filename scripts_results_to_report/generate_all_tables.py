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

def tex_escape(value):
    """Escape TeX special characters in a value emitted into a table cell
    or column header. A bare % starts a comment and swallows the row's
    trailing \\\\; a bare & adds an alignment tab; _ starts math mode."""
    s = str(value)
    if s == 'nan' or s == '':
        return '--'
    for src, rep in {'\\': r'\textbackslash{}',
                    '&': r'\&', '%': r'\%', '$': r'\$',
                    '#': r'\#', '_': r'\_', '{': r'\{',
                    '}': r'\}', '~': r'\textasciitilde{}',
                    '^': r'\textasciicircum{}'}.items():
        s = s.replace(src, rep)
    return s

def build_table_tex(csv_path, df, label_suffix="", caption=None):
    """Render a CSV (or a slice of one) as a single LaTeX table.

    Columns whose values are long (e.g. the ``dims_out`` descriptions in the
    experiment 2-4 tables) get a wrapping ``p{}`` column instead of a plain
    ``l``; every table is typeset in \\footnotesize so it fits the 9pt page.
    ``label_suffix`` is appended to the table's \\label (used when a wide CSV is
    split into one table per group).
    ``caption`` overrides the default caption; if None, a generic one is used.
    """
    cols = list(df.columns)
    max_len = {c: int(df[c].astype(str).str.len().max()) if len(df) else 0
               for c in cols}
    spec = "".join("p{4.5cm}" if max_len[c] > 25 else "l" for c in cols)
    wide_cols = {c for c in cols if max_len[c] > 25}

    # Default caption if none provided
    if caption is None:
        stem = csv_path.stem.replace("experiment5_", "").replace("_", " ").title()
        caption_text = stem
    else:
        caption_text = caption

    # Append suffix to caption if present (e.g., "_audio" -> "Audio")
    if label_suffix:
        suffix_label = label_suffix.lstrip("_").replace("_", " ").title()
        caption_text = f"{caption_text} — {suffix_label}"

    tex_content = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \footnotesize",
        f"    \\caption{{{tex_escape(caption_text)}}}",
        f"    \\label{{tab:{csv_path.stem}{label_suffix}}}",
        f"    \\begin{{tabular}}{{{spec}}}",
        r"        \toprule",
        "        " + " & ".join([f"\\textbf{{{tex_escape(c)}}}" for c in cols]) + r" \\",
        r"        \midrule",
    ]

    for _, row in df.iterrows():
        cells = []
        for c in cols:
            val = tex_escape(row[c])
            cells.append(f"\\makecell[l]{{{val}}}" if c in wide_cols else val)
        tex_content.append("        " + " & ".join(cells) + r" \\")

    tex_content.extend([
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
        ""
    ])
    return "\n".join(tex_content)

def csv_to_latex(csv_path, tex_path):
    """Convert a CSV to a LaTeX table.

    Grid results that group one block of rows per representation
    (``representation`` as the first column) would overflow a single float at
    120 rows, so they are split into one table per representation, labelled
    ``tab_<stem>_<representation>``.
    """
    df = pd.read_csv(csv_path)

    if "representation" in df.columns:
        for rep, grp in df.groupby("representation", sort=True):
            # rep value needs to be escaped for both the filename and the caption suffix
            rep_escaped = tex_escape(rep)
            suffix = f"_{rep_escaped}"
            part_path = tex_path.with_name(
                f"tab_{csv_path.stem}_{rep_escaped}.tex")
            # suffix is already escaped, pass it directly
            part_path.write_text(
                build_table_tex(csv_path, grp, suffix), encoding='utf-8')
        return  # no single combined table for the grid

    tex_path.write_text(build_table_tex(csv_path, df), encoding='utf-8')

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
