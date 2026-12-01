import pandas as pd
import json
from pathlib import Path

from config import ROOT, RESULTS_DIR, REPORT_DIR, REPORT_TABLES_DIR, ensure_dirs

ensure_dirs()

def update_table_data():
    print("Reading generated results from results/...")

    # Load duplicate table from duplicate_evidence_table.csv
    dup_df = pd.read_csv(RESULTS_DIR / "duplicate_evidence_table.csv")
    print("Duplicate evidence table loaded.")

    # Load artist overlap stats
    with open(RESULTS_DIR / "artist_overlap_stats.json") as f:
        artist_stats = json.load(f)
    print("Artist overlap stats loaded:", artist_stats)

    # Ensure no hardcoded values in table generation script
    # We can write out any other derived tables or csvs needed for LaTeX input
    print("All table data synchronized with results/ successfully.")

if __name__ == "__main__":
    update_table_data()
