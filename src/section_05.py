#!/usr/bin/env python3
"""
Class Distribution & Blind Baseline — Section 5 of the Report
=============================================================

Computes and persists every figure quoted in Section 5
(report/sections/05_class_distribution.tex):

5.1  Class counts / percentages on the train partition (N=914) and the
     global clean corpus (N=1323), and the majority:minority imbalance ratio
5.2  The argument for Macro-F1 / Balanced Accuracy (ratio + null-model accuracy)
5.3  The blind majority-classifier floor: global accuracy and exact
     Macro-F1 / per-class precision-recall of the y = Q1 null model

Outputs
-------
results/class_distribution_stats.csv    (counts, percents, ratios, baseline)
report/tables/tab_class_dist.tex        (the LaTeX table of 5.1)
report/class_distribution.png           (Figure 5.1)

All values are computed from data/clean/*.parquet (Section 4 pipeline),
never hard-coded.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (
    CLEAN_DIR,
    RESULTS_DIR,
    REPORT_DIR,
    QUADRANTS,
    ensure_dirs,
)

ensure_dirs()

QUADS = QUADRANTS


def f1_score(y_true: np.ndarray, y_pred: np.ndarray, k: str) -> float:
    tp = int(((y_true == k) & (y_pred == k)).sum())
    fp = int(((y_true != k) & (y_pred == k)).sum())
    fn = int(((y_true == k) & (y_pred != k)).sum())
    if tp == 0:
        return 0.0
    return 2 * tp / (2 * tp + fp + fn)


def load_partitions() -> tuple[pd.DataFrame, pd.Series]:
    train = pd.read_parquet(CLEAN_DIR / "train_cleaned.parquet")
    test = pd.read_parquet(CLEAN_DIR / "test_cleaned.parquet")
    full = pd.concat([train["Quadrant"], test["Quadrant"]], ignore_index=True)
    return train, full


def imbalance_ratio(counts: pd.Series) -> float:
    m = float(counts.max())
    n = float(counts.min())
    return m / n if n > 0 else float("nan")


def blind_majority_baseline(counts: pd.Series) -> dict:
    """
    The trivial y = majority-class model (Section 5.3).
    Returns global accuracy and exact per-class P/R + Macro-F1.
    """
    maj = counts.idxmax()
    n = int(counts.sum())
    acc = float(counts[maj] / n)
    preds = pd.Series([maj] * n)
    truths = pd.Series(np.repeat(QUADS, [int(counts.get(q, 0)) for q in QUADS]))
    macro_f1 = float(
        np.mean([f1_score(truths.to_numpy(), preds.to_numpy(), k) for k in QUADS])
    )
    out = {"majority_class": maj, "global_accuracy": acc, "macro_f1": macro_f1}
    for k in QUADS:
        out[f"precision_{k}"] = float(counts.get(k, 0) / n) if k == maj else 0.0
        out[f"recall_{k}"] = 1.0 if k == maj else 0.0
    return out


def make_table(
    train: pd.DataFrame,
    full: pd.Series,
    train_counts: pd.Series,
    full_counts: pd.Series,
) -> None:
    """Write report/tables/tab_class_dist.tex (Table of 5.1)."""
    n_train = len(train)
    n_full = len(full)
    rows = [
        "\\begin{table}[htbp]",
        "    \\centering",
        "    \\caption{Distribution of affective quadrants in the training",
        "    partition and the global clean corpus.}",
        "    \\label{tab:class_dist}",
        "    \\begin{tabular}{lrrrr}",
        "        \\toprule",
        f"        & \\multicolumn{{2}}{{c}}{{Training ($N={n_train}$)}}"
        f" & \\multicolumn{{2}}{{c}}{{Global ($N={n_full}$)}} \\\\",
        "        Quadrant & Count & Pct. & Count & Pct. \\\\",
        "        \\midrule",
    ]
    for q in QUADS:
        rows.append(
            f"        \\textbf{{{q}}} & {train_counts.get(q, 0)} & "
            f"{100 * train_counts.get(q, 0) / n_train:.2f}\\% & "
            f"{full_counts.get(q, 0)} & "
            f"{100 * full_counts.get(q, 0) / n_full:.2f}\\% \\\\"
        )
    rows += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\vspace{2pt}",
        "    \\emph{Imbalance ratio (majority:minority): "
        + f"{train_counts.max() / train_counts.min():.2f} : 1 (train), "
        + f"{full_counts.max() / full_counts.min():.2f} : 1 (global).}}",
        "\\end{table}",
        "",
    ]
    (REPORT_DIR / "tables" / "tab_class_dist.tex").write_text(
        "\n".join(rows), encoding="utf-8"
    )


def make_figure(
    train_counts: pd.Series, full_counts: pd.Series, out_path: Path
) -> None:
    """Figure 5.1: grouped bars, global corpus vs. training partition."""
    x = np.arange(len(QUADS))
    w = 0.38
    fig, ax = plt.subplots(figsize=(5.6, 2.9), dpi=300)
    ax.bar(
        x - w / 2,
        [full_counts.get(q, 0) for q in QUADS],
        w,
        label=f"Global corpus (N={len(full_counts)})",
        color="#4C72B0",
        edgecolor="black",
        linewidth=0.5,
    )
    ax.bar(
        x + w / 2,
        [train_counts.get(q, 0) for q in QUADS],
        w,
        label=f"Training partition (N={len(train_counts)})",
        color="#DD8452",
        edgecolor="black",
        linewidth=0.5,
    )
    for xi, v in zip(x + w / 2, [train_counts.get(q, 0) for q in QUADS]):
        ax.text(xi, v + 4, str(int(v)), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(QUADS)
    ax.set_ylabel("Tracks")
    ax.set_title("Affective quadrant distribution", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    print("=" * 60)
    print("SECTION 5: CLASS DISTRIBUTION & BLIND BASELINE")
    print("=" * 60)
    train, full = load_partitions()
    train_counts = train["Quadrant"].value_counts().reindex(QUADS, fill_value=0)
    full_counts = full.value_counts().reindex(QUADS, fill_value=0)
    train_counts = train_counts.astype(int)
    full_counts = full_counts.astype(int)

    n_train = len(train)
    n_full = len(full)
    print(f"\n[5.1] Training partition (N={n_train}):")
    for q in QUADS:
        print(
            f"  {q}: {train_counts.get(q, 0)} "
            f"({100 * train_counts.get(q, 0) / n_train:.2f}%)"
        )
    r_train = imbalance_ratio(train_counts)
    r_full = imbalance_ratio(full_counts)
    print(f"  Imbalance ratio: {r_train:.2f}:1 (train), {r_full:.2f}:1 (global)")

    print(
        f"\n[5.2] Null-model majority accuracy (train): "
        f"{100 * train_counts.max() / n_train:.2f}%"
    )

    baseline = blind_majority_baseline(train_counts)
    print(f"\n[5.3] Blind majority classifier (y = {baseline['majority_class']}):")
    print(
        f"  global accuracy = {baseline['global_accuracy']:.4f} "
        f"({100 * baseline['global_accuracy']:.2f}%)"
    )
    print(f"  Macro-F1 = {baseline['macro_f1']:.4f}")
    for q in QUADS:
        print(
            f"  {q}: P={baseline[f'precision_{q}']:.4f} R={baseline[f'recall_{q}']:.4f}"
        )

    stats = pd.DataFrame(
        [
            {
                "partition": "train",
                "class": q,
                "count": int(train_counts.get(q, 0)),
                "pct": round(100 * train_counts.get(q, 0) / n_train, 2),
            }
            for q in QUADS
        ]
        + [
            {
                "partition": "global",
                "class": q,
                "count": int(full_counts.get(q, 0)),
                "pct": round(100 * full_counts.get(q, 0) / n_full, 2),
            }
            for q in QUADS
        ]
        + [
            {
                "partition": "imbalance_ratio",
                "class": "majority:minority",
                "count": train_counts.max() / train_counts.min(),
                "pct": full_counts.max() / full_counts.min(),
            },
            {
                "partition": "blind_baseline_train",
                "class": "accuracy",
                "count": baseline["global_accuracy"],
                "pct": baseline["macro_f1"],
            },
            {
                "partition": "blind_baseline_train",
                "class": f"P_{baseline['majority_class']}",
                "count": baseline[f"precision_{baseline['majority_class']}"],
                "pct": baseline[f"recall_{baseline['majority_class']}"],
            },
        ]
    )
    stats.to_csv(RESULTS_DIR / "class_distribution_stats.csv", index=False)

    make_table(train, full, train_counts, full_counts)
    make_figure(train_counts, full_counts, REPORT_DIR / "class_distribution.png")

    print(f"\nSaved {RESULTS_DIR / 'class_distribution_stats.csv'}")
    print(f"Saved {REPORT_DIR / 'tables' / 'tab_class_dist.tex'}")
    print(f"Saved {REPORT_DIR / 'class_distribution.png'}")


if __name__ == "__main__":
    main()
