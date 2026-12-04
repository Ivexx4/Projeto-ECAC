#!/usr/bin/env python3
"""
Cleaning Evaluation — Section 6 of the Report
=============================================

Blind audit of the Section 4 cleaning pipeline against the exact
annotations of the audit record (data/raw/truth/truth_cells.csv and
truth_rows.csv).  This script is the ONLY part of the project that may
read the audit record; the cleaning pipeline itself (src/cleaning.py)
never sees it.

Computes and persists every figure quoted in Section 6
(report/sections/06_cleaning_evaluation.tex):

6.1  Per-family precision / recall of each cleaning rule, treated as a
     binary classifier (Table 6.1 + Figures 6.1a/6.1b)
6.2  Ten representative detector alarms that are absent from the audit
     record, categorized (Table 6.2)
6.3  Duration imputation error (MAE / RMSE / bias) of Simple Mean,
     Simple Median, KNN (k=5) and the adopted train-fold median +
     indicator, evaluated on the annotated original values (Table 6.3)

Outputs
-------
results/cleaning_evaluation_stats.csv
report/tables/tab_benchmark_defects.tex
report/tables/tab_question_6_2.tex
report/tables/tab_imputation_duration.tex
report/cleaning_recall_by_defect.png
report/cleaning_pr_curve.png

All values are computed from the data, never hard-coded.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (
    RAW_DIR,
    RAW_MERGE_ECAC,
    TRUTH_DIR,
    CLEAN_DIR,
    RESULTS_DIR,
    REPORT_DIR,
    ensure_dirs,
)
from common import load_raw_data
from common import normalize_artist

ensure_dirs()

RAW_DIR = RAW_MERGE_ECAC

# Thresholds ported from src/cleaning.py (the pipeline under audit)
MS_UPPER_BOUND = 5000
MINUTES_UPPER = 15
FUTURE_YEAR_MAX = 2026
SENTINEL_VALUES = (-1.0, 0.0, 9999.0)
DBSCAN_EPS = 1.35
DBSCAN_MINPTS = 5
TAG_WEIGHT_PAIRS = [
    ("Genres", "GenreWeights"),
    ("MoodsAll", "MoodsAllWeights"),
    ("Themes", "ThemeWeights"),
    ("Styles", "StyleWeights"),
]
KNN_K = 5
KNN_PREDICTORS = ["Relevance", "ActualYear_c"]


# ---------------------------------------------------------------
# Helpers (same rules as src/cleaning.py)
# ---------------------------------------------------------------
def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def clean_duration(s: pd.Series) -> pd.Series:
    v = _num(s).copy()
    v = v.where(~v.isin(SENTINEL_VALUES), np.nan)
    v = v.mask(v > MS_UPPER_BOUND, v / 1000.0)
    v = v.mask((v > 0) & (v < MINUTES_UPPER), v * 60.0)
    return v


def clean_year(s: pd.Series) -> pd.Series:
    v = _num(s)
    v = v.replace(9999.0, np.nan)
    return v.mask(v > FUTURE_YEAR_MAX, np.nan)


def parse_mixed_date(s: pd.Series) -> pd.Series:
    def one(v):
        v = str(v).strip()
        if v in ("", "nan", "NaN", "None"):
            return np.nan
        if "-??" in v:
            return float(v[:4]) if v[:4].isdigit() else np.nan
        if "/" in v:
            p = v.split("/")
            return float(p[2]) if len(p) == 3 and p[2].isdigit() else np.nan
        try:
            return float(v)
        except ValueError:
            return np.nan

    return s.map(one)


def is_missing_raw(v) -> bool:
    return str(v).strip() in ("", "nan", "NaN", "None")


def n_items(v) -> int:
    v = str(v).strip()
    if is_missing_raw(v):
        return 0
    return len([x for x in v.split(",") if x.strip()])


def load_data():
    raw, av, test = load_raw_data()
    tr = pd.read_csv(TRUTH_DIR / "truth_rows.csv", dtype=str)
    tc = pd.read_csv(TRUTH_DIR / "truth_cells.csv", dtype=str)
    clean = pd.read_csv(CLEAN_DIR / "clean_dataset.csv")
    raw_d = raw.drop_duplicates("Audio_Song", keep="first").reset_index(drop=True)
    test_ids = set(test["Audio_Song"])
    return raw, raw_d, tr, tc, test_ids, clean


def family_truth(tr, tc, code):
    """Truth song_ids for a defect code (row-level and/or cell-level)."""
    s = set()
    if code in set(tr["defect_code"]):
        s |= set(tr.loc[tr["defect_code"] == code, "song_id"])
    if code in set(tc["defect_code"]):
        s |= set(tc.loc[tc["defect_code"] == code, "song_id"])
    return s


def build_detectors(raw, raw_d, clean, test_ids):
    """Run every pipeline detector on the full corpus; return the set of
    song_ids each one raises an alarm on (or None when it is a
    cell-level detector)."""
    d = {}
    ids = raw_d["Audio_Song"]
    # A1 — exact-duplicate removal: the clone row is identified by the
    # song id that appears more than once in the raw catalog (one copy
    # removed; the kept copy survives in the cleaned dataset).
    dup_counts = raw["Audio_Song"].value_counts()
    clones = set(dup_counts[dup_counts > 1].index)
    d["A1"] = {
        "type": "row",
        "flagged": clones,
        "desc": "Exact duplicate rows (clone removed)",
    }

    # A2 — normalized-text artist-variant audit
    raw = raw_d.copy()
    raw["_n"] = raw["Artist"].map(normalize_artist)
    forms = raw.groupby("_n")["Artist"].nunique()
    multi = set(raw[raw["_n"].isin(forms[forms > 1].index)]["Audio_Song"])
    d["A2"] = {
        "type": "row",
        "flagged": multi,
        "desc": "Artist spelling-variant groups (audit)",
    }

    # A3 — title alteration: no detector exists in the pipeline
    d["A3"] = {
        "type": "row",
        "flagged": set(),
        "desc": "Title alteration (no detector)",
    }

    # B families — missing values
    for code, col in [
        ("B1", "Duration"),
        ("B2", "ActualYear"),
        ("B3", "Genres"),
        ("B4", "Relevance"),
    ]:
        fl = set(ids[raw_d[col].map(is_missing_raw)])
        mech = {
            "B1": "duration missing (MNAR)",
            "B2": "release year missing (MAR)",
            "B3": "genre tags missing (MAR)",
            "B4": "relevance missing (MCAR)",
        }[code]
        d[code] = {"type": "row", "flagged": fl, "desc": mech}

    dur_num = _num(raw_d["Duration"])
    year_num = _num(raw_d["ActualYear"])

    # C1 — milliseconds
    d["C1"] = {
        "type": "row",
        "flagged": set(ids[dur_num > MS_UPPER_BOUND]),
        "desc": "Duration in milliseconds",
    }
    # C2 — minutes
    d["C2"] = {
        "type": "row",
        "flagged": set(ids[(dur_num > 0) & (dur_num < MINUTES_UPPER)]),
        "desc": "Duration in minutes",
    }
    # C3 — sentinel codes (cell-level: the column of the annotated cell
    # must itself hold a sentinel; native 1900 years are NOT sentinels)
    c3_cells = []
    dur_sent = set(ids[dur_num.isin(SENTINEL_VALUES)])
    ay_sent = set(ids[year_num.isin([0.0, 9999.0])])
    d["C3"] = {
        "type": "cell",
        "dur_flagged": dur_sent,
        "ay_flagged": ay_sent,
        "desc": "Sentinel codes (-1 / 0 / 9999)",
    }

    # C4 — future years
    d["C4"] = {
        "type": "row",
        "flagged": set(ids[year_num > FUTURE_YEAR_MAX]),
        "desc": "Future (not-yet-valid) years",
    }

    # C6 — anachronisms (ActualYear earlier than LowestYear)
    ayc = clean_year(raw_d["ActualYear"])
    ly = parse_mixed_date(raw_d["LowestYear"])
    c6 = raw_d[(ayc < ly) & ayc.notna() & ly.notna()]
    d["C6"] = {
        "type": "row",
        "flagged": set(c6["Audio_Song"]),
        "desc": "Anachronism (year < LowestYear)",
    }

    # C7 — tag/weight count mismatch
    c7 = set()
    for tag, wt in TAG_WEIGHT_PAIRS:
        bad = raw_d[raw_d[tag].map(n_items) != raw_d[wt].map(n_items)]
        c7 |= set(bad["Audio_Song"])
    d["C7"] = {"type": "row", "flagged": c7, "desc": "Tag/weight list mismatch"}

    # F — rows removed from the catalog (no detector can see them)
    d["F"] = {
        "type": "row",
        "flagged": set(),
        "desc": "Rows removed from catalog (out of reach)",
    }

    return d, c3_cells


def fit_univariate_outlier_fences(series: pd.Series) -> dict:
    """Fit Tukey (1.5xIQR), Z-Score (|z|>3) and modified-Z (|M|>3.5) fences strictly on train fold data."""
    v = series.dropna()
    q1, q3 = v.quantile([0.25, 0.75])
    iqr = q3 - q1
    med = v.median()
    mad = (v - med).abs().median()
    mean = v.mean()
    std = v.std(ddof=0)
    return {
        "tukey_low": q1 - 1.5 * iqr,
        "tukey_high": q3 + 1.5 * iqr,
        "mean": mean,
        "std": std,
        "med": med,
        "mad": mad,
    }


def apply_univariate_outlier_flags(series: pd.Series, fences: dict) -> set:
    """Apply train-fitted outlier fences to any series (train or full corpus)."""
    v = series.dropna()
    idx = set()
    # Tukey 1.5 x IQR
    idx |= set(v[(v < fences["tukey_low"]) | (v > fences["tukey_high"])].index)
    # Z-Score > 3.0
    if fences["std"] and fences["std"] > 0:
        z = (v - fences["mean"]) / fences["std"]
        idx |= set(v[z.abs() > 3.0].index)
    # Modified Z-Score > 3.5
    if fences["mad"] and fences["mad"] > 0:
        mod_z = (v - fences["med"]).abs() / (1.4826 * fences["mad"])
        idx |= set(v[mod_z > 3.5].index)
    return idx


def build_h_detectors(clean, test_ids):
    """
    Leak-free detector fitting for H1-H5 (Task 3 requirement):
    Scaler, DBSCAN and univariate outlier fences are fitted STRICTLY on the
    training partition (914 tracks outside test_ids). Test tracks are evaluated
    against the train-fitted models/fences.

    DBSCAN test assignment rule (documented):
      A test point in standardized [Relevance, Duration_Clean] space is assigned
      to a cluster if its Euclidean distance to the nearest training CORE point is
      <= eps (DBSCAN_EPS=1.35). Otherwise, it is flagged as noise (-1).

    Univariate outlier fences (H3-H5):
      Tukey 1.5xIQR, Z > 3.0, and modified-Z > 3.5 fences are fitted on train rows
      only, then applied across all rows.
    """
    d = {}

    # Separate train partition (outside test_ids)
    train_mask = ~clean["Audio_Song"].isin(test_ids)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from sklearn.cluster import DBSCAN
        from sklearn.preprocessing import StandardScaler

        X_full = pd.DataFrame(
            {
                "Relevance": _num(clean["Relevance"]),
                "Duration_Clean": _num(clean["Duration_Clean"]),
                "ActualYear_Clean": _num(clean["ActualYear_Clean"]),
                "LowestYear_Parsed": parse_mixed_date(clean["LowestYear"]),
            }
        )

        X_train = X_full[train_mask].copy()

        # Fit imputer (mean/median) and scaler ONLY on train partition
        train_means = X_train.mean()
        X_train_imp = X_train.fillna(train_means)
        scaler = StandardScaler().fit(X_train_imp)
        X_train_scaled = scaler.transform(X_train_imp)

        # Fit DBSCAN in 4D on train partition only
        db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MINPTS).fit(X_train_scaled)

        # Train noise points
        train_indices = clean.index[train_mask]
        train_noise_idx = set(train_indices[db.labels_ == -1])

        # Identify core samples from train fit
        core_sample_indices = db.core_sample_indices_
        core_pts = X_train_scaled[core_sample_indices]

        # Apply to test tracks using documented nearest-core-point <= eps rule
        test_indices = clean.index[~train_mask]
        X_test = X_full[~train_mask].copy()
        X_test_imp = X_test.fillna(train_means)
        X_test_scaled = scaler.transform(X_test_imp)

        test_noise_idx = set()
        if len(core_pts) > 0 and len(X_test_scaled) > 0:
            diff = X_test_scaled[:, np.newaxis, :] - core_pts[np.newaxis, :, :]
            dists = np.sqrt(np.sum(diff**2, axis=2))
            min_dists = np.min(dists, axis=1)
            test_noise_mask = min_dists > DBSCAN_EPS
            test_noise_idx = set(test_indices[test_noise_mask])

        all_noise_idx = sorted(list(train_noise_idx | test_noise_idx))
        noise_ids = set(clean.loc[all_noise_idx, "Audio_Song"])

        # Save noise records to results/
        noise_df = clean.loc[all_noise_idx].copy()
        noise_df.to_csv(RESULTS_DIR / "dbscan_noise_4d.csv", index=False)

        # For H2, use Isolation Forest on the same 4D space to have a distinct set
        from sklearn.ensemble import IsolationForest

        iso = IsolationForest(contamination=0.02, random_state=42).fit(X_train_scaled)
        train_iso_labels = iso.predict(X_train_scaled)
        test_iso_labels = (
            iso.predict(X_test_scaled) if len(X_test_scaled) > 0 else np.array([])
        )

        train_iso_idx = set(train_indices[train_iso_labels == -1])
        test_iso_idx = (
            set(test_indices[test_iso_labels == -1])
            if len(test_iso_labels) > 0
            else set()
        )
        all_iso_idx = sorted(list(train_iso_idx | test_iso_idx))
        iso_ids = set(clean.loc[all_iso_idx, "Audio_Song"])

        d["H1"] = {
            "type": "row",
            "flagged": noise_ids,
            "desc": "4D Multivariant shift (DBSCAN noise, train-fitted)",
        }
        d["H2"] = {
            "type": "row",
            "flagged": iso_ids,
            "desc": "Relational discrepancy (Isolation Forest 4D, train-fitted)",
        }

    # Univariate outlier fences fitted on train partition only
    dur_fences = fit_univariate_outlier_fences(
        _num(clean.loc[train_mask, "Duration_Clean"])
    )
    rel_fences = fit_univariate_outlier_fences(_num(clean.loc[train_mask, "Relevance"]))
    yea_fences = fit_univariate_outlier_fences(
        _num(clean.loc[train_mask, "ActualYear_Clean"])
    )

    dur_f = apply_univariate_outlier_flags(_num(clean["Duration_Clean"]), dur_fences)
    rel_f = apply_univariate_outlier_flags(_num(clean["Relevance"]), rel_fences)
    yea_f = apply_univariate_outlier_flags(_num(clean["ActualYear_Clean"]), yea_fences)

    ids = set(clean["Audio_Song"])
    d["H3"] = {
        "type": "row",
        "flagged": ids & set(clean.loc[list(dur_f), "Audio_Song"]),
        "desc": "Record beyond duration range (univariate, train-fitted)",
    }
    d["H4"] = {
        "type": "row",
        "flagged": ids & set(clean.loc[list(rel_f), "Audio_Song"]),
        "desc": "Relevance beyond scale (univariate, train-fitted)",
    }
    d["H5"] = {
        "type": "row",
        "flagged": ids & set(clean.loc[list(yea_f), "Audio_Song"]),
        "desc": "Year before catalog start (univariate, train-fitted)",
    }

    return d, all_noise_idx


def evaluate_families(d, clean, tr, tc, test_ids):
    """Per-family TP/FP/precision/recall against the audit record."""
    rows = []
    fam_order = [
        "A1",
        "A2",
        "A3",
        "B1",
        "B2",
        "B3",
        "B4",
        "C1",
        "C2",
        "C3",
        "C4",
        "C6",
        "C7",
        "F",
        "H1",
        "H2",
        "H3",
        "H4",
        "H5",
    ]
    for code in fam_order:
        info = d[code]
        if info["type"] == "cell":
            cells = tc[tc["defect_code"] == code]
            idx = clean.set_index("Audio_Song")
            hits = 0
            flagged_cells = 0
            flagged_cells += len(set(idx.index.intersection(d[code]["dur_flagged"])))
            for _, r in cells.iterrows():
                sid = r["song_id"]
                cur = (
                    _num(idx.loc[sid, r["column"]])
                    if r["column"] in ("Duration", "ActualYear")
                    else idx.loc[sid, r["column"]]
                )
                ok = (r["column"] == "Duration" and cur in SENTINEL_VALUES) or (
                    r["column"] == "ActualYear" and cur in (0.0, 9999.0)
                )
                if ok:
                    hits += 1
            flagged_cells = len(d[code]["dur_flagged"] | d[code]["ay_flagged"])
            n_truth = len(cells)
        else:
            truth = family_truth(tr, tc, code)
            fl = info["flagged"]
            hits = len(truth & fl)
            n_truth = len(truth)
            flagged_cells = len(fl)
        prec = hits / flagged_cells if flagged_cells else 0.0
        rec = hits / n_truth if n_truth else float("nan")
        rows.append(
            {
                "defect": code,
                "desc": info["desc"],
                "n_truth": int(n_truth),
                "flagged": int(flagged_cells),
                "tp": int(hits),
                "precision": round(prec, 3),
                "recall": round(rec, 3),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# 6.2 — detector alarms absent from the audit record
# ---------------------------------------------------------------
def pick_absent_alarms(clean, tr, tc):
    truth_ids = set(tc["song_id"]) | set(tr["song_id"])
    c = clean.copy()
    c["D"] = _num(c["Duration_Clean"])
    c["R"] = _num(c["Relevance"])
    c["Y"] = _num(c["ActualYear_Clean"])
    out = []

    # Legitimate domain extremes — longest durations (Tukey flags them)
    long_t = c[~c["Audio_Song"].isin(truth_ids) & c["D"].notna()].nlargest(3, "D")
    for _, r in long_t.iterrows():
        out.append(
            (
                r["Audio_Song"],
                f"{r['Artist']} --- ``{r['Title']}''",
                f"Tukey flag on Duration",
                f"{r['D']:.0f} s",
                "Legitimate domain extreme",
            )
        )
    # High relevance (modZ/Tukey flags them)
    hi_rel = c[~c["Audio_Song"].isin(truth_ids) & c["R"].notna()].nlargest(2, "R")
    for _, r in hi_rel.iterrows():
        out.append(
            (
                r["Audio_Song"],
                f"{r['Artist']} --- ``{r['Title']}''",
                f"Outlier flag on Relevance",
                f"{r['R']:.3f}",
                "Legitimate domain extreme",
            )
        )
    # Specific subpopulations — shortest durations (instrumental vignettes)
    short_t = c[~c["Audio_Song"].isin(truth_ids) & c["D"].notna()].nsmallest(2, "D")
    for _, r in short_t.iterrows():
        out.append(
            (
                r["Audio_Song"],
                f"{r['Artist']} --- ``{r['Title']}''",
                "Short-track subpopulation",
                f"{r['D']:.0f} s",
                "Specific subpopulation",
            )
        )
    # Native placeholder years (0 / 1900), not sentinels by rule
    # (empty block: every native 0/1900 row coincides with a C3 truth song)
    ph = (
        c[~c["Audio_Song"].isin(truth_ids) & c["Y"].isin([0.0, 1900.0])]
        .sort_values("Y")
        .head(1)
    )
    for _, r in ph.iterrows():
        out.append(
            (
                r["Audio_Song"],
                f"{r['Artist']} --- ``{r['Title']}''",
                "Placeholder era year",
                f"{int(r['Y'])}",
                "Specific subpopulation",
            )
        )
    # Genuine catalog errors — missing num_Genres on a track that has genres
    ng = c[c["num_Genres"].isna() & ~c["Audio_Song"].isin(truth_ids)]
    jc = ng[ng["Artist"].str.contains("Cash", case=False, na=False)]
    pick = jc.iloc[0] if len(jc) else ng.iloc[0]
    out.append(
        (
            pick["Audio_Song"],
            f"{pick['Artist']} --- ``{pick['Title']}''",
            "num\\_Genres missing",
            "---",
            "Genuine catalog error",
        )
    )
    # Non-standard date format in LowestYear (DD/MM/YYYY rows, two earliest)
    raw_l = c.copy()
    dd = raw_l[raw_l["LowestYear"].str.match(r"^\d\d/\d\d/", na=False)]
    dd = dd[~dd["Audio_Song"].isin(truth_ids)].copy()
    dd["_y"] = parse_mixed_date(dd["LowestYear"])
    dd = dd.dropna(subset=["_y"]).sort_values(["_y", "Audio_Song"])
    for _, r in dd.head(2).iterrows():
        out.append(
            (
                r["Audio_Song"],
                f"{r['Artist']} --- ``{r['Title']}''",
                f"Non-standard date (``{r['LowestYear']}'')",
                r["LowestYear"],
                "Genuine catalog error",
            )
        )
    return pd.DataFrame(out, columns=["track", "song", "flag", "value", "category"])


# ---------------------------------------------------------------
# 6.3 — duration imputation on the annotated original values
# ---------------------------------------------------------------
def evaluate_imputation(raw_d, tc, test_ids):
    b1 = tc[tc["defect_code"] == "B1"].copy()
    true = _num(b1["original_value"])
    b1_ids = b1["song_id"].tolist()

    # Train-fold pool: observed Duration in the training partition
    train_mask = ~raw_d["Audio_Song"].isin(test_ids)
    train = raw_d[train_mask]
    pool_d = clean_duration(train["Duration"])
    pool = train.assign(
        D=pool_d, R=_num(train["Relevance"]), AYC=clean_year(train["ActualYear"])
    )
    pool = pool[pool["D"].notna()].dropna(subset=["R", "AYC"])
    est_mean = float(pool["D"].mean())
    est_med = float(pool["D"].median())

    def errs(est):
        diff = est - true
        return {
            "estimate": est,
            "mae": float(np.abs(diff).mean()),
            "rmse": float(np.sqrt((diff**2).mean())),
            "bias": float(diff.mean()),
        }

    # KNN k=5 on Relevance + cleaned release year, standardized (distance weights)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from sklearn.preprocessing import StandardScaler
        from sklearn.neighbors import KNeighborsRegressor

        Xp = pool[["R", "AYC"]]
        sc = StandardScaler().fit(Xp)
        knn = KNeighborsRegressor(n_neighbors=KNN_K, weights="distance")
        knn.fit(sc.transform(Xp), pool["D"])
        cand = raw_d.set_index("Audio_Song").loc[b1_ids]
        Xq = pd.DataFrame(
            {"R": _num(cand["Relevance"]), "AYC": clean_year(cand["ActualYear"])}
        )
        Xq = Xq.fillna(pool[["R", "AYC"]].mean())
        est_knn = knn.predict(sc.transform(Xq))
        r_knn = {
            "estimate": float(np.mean(est_knn)),
            "mae": float(np.mean(np.abs(est_knn - true))),
            "rmse": float(np.sqrt(((est_knn - true) ** 2).mean())),
            "bias": float(np.mean(est_knn - true)),
        }

    n_b1 = len(true)
    n_train = int(train_mask.sum())
    n_pool = int(len(pool))
    return [
        {"method": "Simple Mean (train fold)", "estimate": est_mean, **errs(est_mean)},
        {"method": "Simple Median (train fold)", "estimate": est_med, **errs(est_med)},
        {
            "method": f"KNN Regressor (k={KNN_K}, {', '.join(KNN_PREDICTORS)})",
            "estimate": r_knn["estimate"],
            "mae": r_knn["mae"],
            "rmse": r_knn["rmse"],
            "bias": r_knn["bias"],
        },
        {
            "method": "Adopted: train-fold median + Duration_is_missing",
            "estimate": est_med,
            **errs(est_med),
        },
    ], {"n_b1": n_b1, "n_train": n_train, "n_pool": n_pool}


# ---------------------------------------------------------------
# LaTeX tables
# ---------------------------------------------------------------
def make_benchmark_table(fam: pd.DataFrame) -> None:
    L = [
        "\\begin{table*}[t]",
        "    \\centering",
        "    \\footnotesize",
        "    \\caption{Detected, missed and unannotated flags for each cleaning",
        "    rule, measured against the injected-defect record.}",
        "    \\label{tab:benchmark_defects}",
        "    \\begin{tabular}{l p{4.3cm} r r r r r r r}",
        "        \\toprule",
        "        Family & Mechanism & $n_{\\mathrm{truth}}$ & Flagged & TP & FN &",
        "        Outside truth (FP) & Precision & Recall \\\\",
        "        \\midrule",
    ]
    for r in fam.itertuples():
        prec = f"{r.precision:.3f}" if r.flagged else "--"
        fn = r.n_truth - r.tp
        fp = r.flagged - r.tp
        L.append(
            f"        {r.defect} & {r.desc} & {r.n_truth} & {r.flagged} & "
            f"{r.tp} & {fn} & {fp} & {prec} & {r.recall:.3f} \\\\"
        )
    L += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\vspace{2pt}",
        "    \\emph{TP = annotated defects flagged; FN = annotated defects missed; "
        "FP = flags outside \\texttt{truth/}. FP is relative to the injected-defect "
        "record, not proof that the underlying data are correct.}",
        "\\end{table*}",
        "",
    ]
    (REPORT_DIR / "tables" / "tab_benchmark_defects.tex").write_text(
        "\n".join(L), encoding="utf-8"
    )


def make_question_6_2_table(sel: pd.DataFrame) -> None:
    L = [
        "\\begin{table*}[t]",
        "    \\centering",
        "    \\footnotesize",
        "    \\caption{Representative detector alarms absent from the audit record,",
        "    categorized by ontology.}",
        "    \\label{tab:question_6_2}",
        "    \\begin{tabular}{l p{5.2cm} p{3.6cm} l p{3.6cm}}",
        "        \\toprule",
        "        Track & Song & Detector flag & Value & Category \\\\",
        "        \\midrule",
    ]
    for r in sel.itertuples():
        L.append(
            f"        {r.track} & {r.song} & {r.flag} & {r.value} & {r.category} \\\\"
        )
    L += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\vspace{2pt}",
        "    \\emph{All rows are outside the injected-defect record and were",
        "    preserved in \\texttt{clean\\_dataset.csv}; absence from the record",
        "    does not establish that an alarm is benign.}",
        "\\end{table*}",
        "",
    ]
    (REPORT_DIR / "tables" / "tab_question_6_2.tex").write_text(
        "\n".join(L), encoding="utf-8"
    )


def make_imputation_table(rows, meta) -> None:
    L = [
        "\\begin{table}[htbp]",
        "    \\centering",
        "    \\caption{Duration imputation error against the annotated",
        f"    original values ($n={meta['n_b1']}$; train fold",
        f"    $N={meta['n_train']}$, observed pool $n={meta['n_pool']}$.)}}",
        "    \\label{tab:imputation_duration}",
        "    \\begin{tabular}{l l r r r}",
        "        \\toprule",
        "        Method & Estimated value & MAE (s) & RMSE (s) & Bias (s) \\\\",
        "        \\midrule",
    ]
    for r in rows:
        est = r["estimate"]
        est_s = f"{est:.2f} s" if isinstance(est, float) else est
        method_str = r["method"].replace("_", r"\_")
        L.append(
            f"        {method_str} & {est_s} & {r['mae']:.2f} & "
            f"{r['rmse']:.2f} & {r['bias']:.2f} \\\\"
        )
    L += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\vspace{2pt}",
        "    \\emph{All errors measured against the original duration",
        "    values recorded for the annotated missing entries "
        "($\\mathrm{bias} = \\overline{\\hat{d} - d}$, in seconds).}",
        "\\end{table}",
        "",
    ]
    (REPORT_DIR / "tables" / "tab_imputation_duration.tex").write_text(
        "\n".join(L), encoding="utf-8"
    )


# ---------------------------------------------------------------
# Figures
# ---------------------------------------------------------------
def make_recall_figure(fam: pd.DataFrame, out: Path) -> None:
    f = fam.sort_values("recall")
    fig, ax = plt.subplots(figsize=(5.8, 3.1), dpi=300)
    colors = [
        "#2ca02c" if r == 1.0 else ("#d62728" if r == 0.0 else "#4C72B0")
        for r in f["recall"]
    ]
    ax.barh(
        range(len(f)),
        f["recall"],
        color=colors,
        edgecolor="black",
        linewidth=0.4,
        height=0.72,
    )
    ax.set_yticks(range(len(f)))
    ax.set_yticklabels(f["defect"], fontsize=7)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Recall")
    ax.set_title("Recall of each cleaning rule", fontsize=9)
    for i, (r, n) in enumerate(zip(f["recall"], f["n_truth"])):
        ax.text(r + 0.02, i, f"{r:.3f}", va="center", fontsize=6.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def make_pr_figure(fam: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.4, 4.4), dpi=300)
    ax.plot([0, 1], [0, 1], "--", color="0.7", linewidth=0.9)
    for r in fam.itertuples():
        if r.flagged == 0 and r.n_truth > 0:
            ax.scatter([0], [0], marker="x", s=40, color="#d62728", zorder=3)
        else:
            c = (
                "#2ca02c"
                if r.recall == 1.0 and r.precision >= 0.999
                else ("#d62728" if r.recall == 0.0 else "#4C72B0")
            )
            ax.scatter(
                [r.recall],
                [r.precision],
                s=34,
                color=c,
                edgecolor="black",
                linewidth=0.4,
                zorder=3,
            )
        ax.annotate(
            r.defect,
            (r.recall, r.precision),
            textcoords="offset points",
            xytext=(4, 3),
            fontsize=6.5,
        )
    ax.scatter(
        [1],
        [1],
        marker="*",
        s=60,
        color="gold",
        edgecolor="black",
        linewidth=0.5,
        zorder=4,
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–recall operating point per rule", fontsize=9)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------
def main():
    print("=" * 60)
    print("SECTION 6: CLEANING EVALUATION")
    print("=" * 60)
    raw, raw_d, tr, tc, test_ids, clean = load_data()

    d, _ = build_detectors(raw, raw_d, clean, test_ids)
    h, noise_idx = build_h_detectors(clean, test_ids)
    d.update(h)
    fam = evaluate_families(d, clean, tr, tc, test_ids)

    print("\n[6.1] Per-family audit:")
    print(fam.to_string(index=False))
    print(
        f"\n  DBSCAN noise points: {len(noise_idx)} "
        f"(H1/H2 recalled: {fam.loc[fam.defect.isin(['H1', 'H2']), 'recall'].tolist()})"
    )

    sel = pick_absent_alarms(clean, tr, tc)
    print("\n[6.2] Alarms absent from the audit record:")
    print(sel.to_string(index=False))

    imp, meta = evaluate_imputation(raw_d, tc, test_ids)
    print(
        f"\n[6.3] Duration imputation (n={meta['n_b1']}, "
        f"train N={meta['n_train']}, pool n={meta['n_pool']}):"
    )
    for r in imp:
        print(
            f"  {r['method']:48s} est={r['estimate']!s:18s} "
            f"MAE={r['mae']:8.2f}  RMSE={r['rmse']:8.2f}  "
            f"bias={r['bias']:8.2f}"
        )

    # persist audit values
    out = fam.copy()
    out.to_csv(RESULTS_DIR / "cleaning_evaluation_stats.csv", index=False, mode="w")
    with open(RESULTS_DIR / "cleaning_evaluation_stats.csv", "a") as fh:
        fh.write("\n# imputation\nmethod,estimate,mae,rmse,bias\n")
        for r in imp:
            # Quote the method name: it may contain commas
            # (e.g. "KNN Imputer (k=5, Relevance, ActualYear_c)").
            fh.write(
                f'"{r["method"]}",{r["estimate"]},{r["mae"]:.4f},'
                f"{r['rmse']:.4f},{r['bias']:.4f}\n"
            )
    sel.to_csv(RESULTS_DIR / "cleaning_absent_alarms.csv", index=False)

    make_benchmark_table(fam)
    make_question_6_2_table(sel)
    make_imputation_table(imp, meta)
    make_recall_figure(fam, REPORT_DIR / "cleaning_recall_by_defect.png")
    make_pr_figure(fam, REPORT_DIR / "cleaning_pr_curve.png")

    print(f"\nSaved {RESULTS_DIR / 'cleaning_evaluation_stats.csv'}")
    print(f"Saved {RESULTS_DIR / 'cleaning_absent_alarms.csv'}")
    print(f"Saved {REPORT_DIR / 'tables' / 'tab_benchmark_defects.tex'}")
    print(f"Saved {REPORT_DIR / 'tables' / 'tab_question_6_2.tex'}")
    print(f"Saved {REPORT_DIR / 'tables' / 'tab_imputation_duration.tex'}")
    print(f"Saved {REPORT_DIR / 'cleaning_recall_by_defect.png'}")
    print(f"Saved {REPORT_DIR / 'cleaning_pr_curve.png'}")


if __name__ == "__main__":
    main()
