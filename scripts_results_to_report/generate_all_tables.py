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
    # T1-safe: map the em-dash U+2014 to the TeX form that compiles in T1
    s = s.replace('—', '---')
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

def _meanstd(mcol, scol):
    """Render 'mean ± std' from two CSV columns; em-dash when either is missing."""
    try:
        m, s = float(mcol), float(scol)
    except (TypeError, ValueError):
        return "—"
    if m != m:  # NaN
        return "—"
    return f"{m:.4f} ± {s:.4f}"

def _delta(dcol, sdc, sigcol):
    """Render 'diff ± sd'; append ' (real)' when the signal rule flagged it."""
    try:
        d, sd = float(dcol), float(sdc)
    except (TypeError, ValueError):
        return "—"
    if d != d:
        return "—"
    sig = str(sigcol).strip() if sigcol is not None and str(sigcol) != "nan" else ""
    out = f"{d:+.4f} ± {sd:.4f}"
    if sig == "real":
        out += " (real)"
    return out

def _meanacc(mcol, scol):
    try:
        m, s = float(mcol), float(scol)
    except (TypeError, ValueError):
        return "—"
    if m != m:
        return "—"
    return f"{m:.2f} ± {s:.2f}"

def build_preprocessing_table(csv_path, label_suffix, caption, cols):
    """Compact fixed-column table for the Experiment 2 (Section 9) CSVs.

    ``cols`` is a list of (column_name, header, formatter_or_None) — a None
    formatter prints the cell as-is. Numbers are rounded to 3–4 decimals and
    the table is footnotesize, so it fits the page width.
    """
    df = pd.read_csv(csv_path).fillna({})
    spec = "l" * len(cols)
    head = " & ".join(f"\\textbf{{{tex_escape(h)}}}" for _, h, _ in cols)
    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \footnotesize",
        f"    \\caption{{{tex_escape(caption)}}}",
        f"    \\label{{tab:{csv_path.stem}{label_suffix}}}",
        f"    \\begin{{tabular}}{{{spec}}}",
        r"        \toprule",
        f"        {head} \\",
        r"        \midrule",
    ]
    for _, row in df.iterrows():
        cells = []
        for c, _, fmt in cols:
            val = row.get(c, "")
            if fmt is None:
                cells.append(tex_escape(val))
            else:
                cells.append(fmt(row))
        lines.append("        " + " & ".join(cells) + r" \\")
    lines.extend([
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
        ""
    ])
    return "\n".join(lines)

def build_preprocessing_tables():
    """Regenerate the three COMPACT Experiment 2 tables from results/.

    Columns (fixed, page-width fitting): condition, macro-F1 ± std,
    accuracy ± std, combined k/metric/weights, paired Δ macro-F1 ± std.
    Numbers are rounded to 3–4 decimals; the table is footnotesize.
    """
    REPORT_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    dup = REPORT_TABLES_DIR / "tab_preprocessing_impact.tex"
    if dup.exists():
        dup.unlink()  # duplicated combined table — removed per Section 9 fix

    def fmt_mw(r):
        try:
            k = int(float(r.get("best_k")))
        except (TypeError, ValueError):
            return "n/a"
        w = str(r.get("best_weights", "")).strip()
        wshort = {"uniform": "unif.", "distance": "dist."}.get(w, w or "—")
        m = str(r.get("best_metric", "")).strip() or "—"
        return f"{k} {m} {wshort}"

    def cols(first_key, header0):
        return [
            (first_key, header0, None),
            ("macro_f1_mean", "macro-F1",
             lambda r: _meanstd(r.get("macro_f1_mean"), r.get("macro_f1_std"))),
            ("accuracy_mean", "Acc. (%)",
             lambda r: _meanacc(r.get("accuracy_mean"), r.get("accuracy_std"))),
            ("best_k", "k/metric/weights", fmt_mw),
            ("f1_diff_mean", "F1 diff (paired)",
             lambda r: _delta(r.get("f1_diff_mean"), r.get("f1_diff_std"),
                              r.get("f1_diff_sig"))),
        ]

    def family_note(r):
        # n/a rows (C7, F, H) carry no metrics -> show the rule phrase
        try:
            v = float(r.get("macro_f1_mean"))
            if v == v:  # a real metric value (not NaN)
                return "—"
        except (TypeError, ValueError):
            pass
        return "n/a (n\\~ao afeta estas colunas)"

    def p_main(path, caption, first_key, header0, tag, extra_note=False):
        df = pd.read_csv(path).fillna({})
        cs = cols(first_key, header0)
        if extra_note:
            cs = cs + [("note", "Note", lambda r: family_note(r))]
        spec = "l" * len(cs)
        lines = [
            r"\begin{table}[htbp]",
            r"    \centering",
            r"    \footnotesize",
            f"    \\caption{{{tex_escape(caption)}}}",
            f"    \\label{{tab:preprocessing_impact_{tag}}}",
            f"    \\begin{{tabular}}{{{spec}}}",
            r"        \toprule",
            "        " + " & ".join(f"\\textbf{{{tex_escape(h)}}}" for _, h, _ in cs) + r" \\",
            r"        \midrule",
        ]
        for _, row in df.iterrows():
            cells = []
            for i, (c, _, fmt) in enumerate(cs):
                val = row.get(c, "")
                if fmt is None:
                    cells.append(tex_escape(val))
                else:
                    cells.append(fmt(row))
            lines.append("        " + " & ".join(cells) + r" \\")
        lines.extend([r"        \bottomrule", r"    \end{tabular}",
                      r"\end{table}", ""])
        out = REPORT_TABLES_DIR / f"tab_preprocessing_impact_{tag}.tex"
        out.write_text("\n".join(lines), encoding="utf-8")
        print(f"Successfully generated: {out.name}")

    p_main(RESULTS_DIR / "preprocessing_impact_main.csv",
           "Preprocessing impact — cumulative conditions "
           "(diff vs previous step, paired fold-by-fold)",
           "label", "Condition", "main")
    p_main(RESULTS_DIR / "preprocessing_impact_families.csv",
           "Preprocessing impact — defect families "
           "(diff vs baseline, paired fold-by-fold)",
           "defect_family", "Defect family", "families", extra_note=True)
    p_main(RESULTS_DIR / "preprocessing_impact_ordering.csv",
           "Preprocessing impact — ordering case "
           "(impute-then-clean vs clean-then-impute; diff vs A, paired fold-by-fold)",
           "condition", "Ordering case", "ordering")

def _meanacc(mcol, scol):
    try:
        m, s = float(mcol), float(scol)
    except (TypeError, ValueError):
        return "—"
    if m != m:
        return "—"
    return f"{m:.2f} ± {s:.2f}"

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
        # Also keep the single COMBINED table: Section 11 inputs
        # tab_experiment5_transform_summary.tex (label
        # tab:experiment5_transform_summary) even though the per-
        # representation splits exist above.
        tex_path.write_text(build_table_tex(csv_path, df), encoding='utf-8')
        return  # no single combined caption split; the combined one above covers it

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

    # 3. Convert each (the preprocessing CSVs are owned by the compact
    # builder in step 4 — they produce fixed-column tables, and the wide
    # combined tab_preprocessing_impact.tex stays deleted)
    PREPROC_STEMS = {"preprocessing_impact",
                     "preprocessing_impact_main",
                     "preprocessing_impact_families",
                     "preprocessing_impact_ordering"}
    for csv_path in csv_files:
        if csv_path.stem in PREPROC_STEMS:
            continue
        tex_filename = f"tab_{csv_path.stem}.tex"
        tex_path = REPORT_TABLES_DIR / tex_filename

        try:
            csv_to_latex(csv_path, tex_path)
            print(f"Successfully generated: {tex_path.name}")
        except Exception as e:
            print(f"Failed to generate {csv_path.name}: {e}")

    # 4. Experiment 2 (Section 9): compact fixed-column tables, replacing
    # the wide generic ones for the preprocessing CSVs.
    build_preprocessing_tables()

if __name__ == '__main__':
    main()
