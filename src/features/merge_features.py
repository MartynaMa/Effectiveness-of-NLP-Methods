import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from config import (SEANCE_COMBINED_CSV, TAALES_COMBINED_CSV, TAALED_COMBINED_CSV,
                    TAASSC_COMBINED_CSV, TAACO_COMBINED_CSV, READABILITY_RESULTS_CSV,
                    RESULTS_SECTIONS_CSV, MERGED_FEATURES_CSV)

def col_name(df):
    for col in df.columns:
        if col.lower() == "filename":
            df = df.rename(columns={col: "Filename"})
            return df
    raise ValueError(f"Missing 'filename' column in {df}")

def add_tool_prefix(df, tool_name, exclude_cols=['Filename']):
    rename_dict = {}
    for col in df.columns:
        if col not in exclude_cols:
            rename_dict[col] = f"{col}_{tool_name}"

    return df.rename(columns=rename_dict)


seance = col_name(pd.read_csv(SEANCE_COMBINED_CSV))
taales = col_name(pd.read_csv(TAALES_COMBINED_CSV))
taaled = col_name(pd.read_csv(TAALED_COMBINED_CSV))
taassc = col_name(pd.read_csv(TAASSC_COMBINED_CSV))
taaco = col_name(pd.read_csv(TAACO_COMBINED_CSV))
readability = col_name(pd.read_csv(READABILITY_RESULTS_CSV))

seance = add_tool_prefix(seance, 'SEANCE')
taales = add_tool_prefix(taales, 'TAALES')
taaled = add_tool_prefix(taaled, 'TAALED')
taassc = add_tool_prefix(taassc, 'TAASSC')
taaco = add_tool_prefix(taaco, 'TAACO')
readability = add_tool_prefix(readability, 'Readability')

combined = seance.merge(taales, on='Filename')
combined = combined.merge(taaled, on='Filename')
combined = combined.merge(taassc, on='Filename')
combined = combined.merge(taaco, on='Filename')
combined = combined.merge(readability, on='Filename')

scores = pd.read_csv(RESULTS_SECTIONS_CSV)
cols = ["BIBTEXKEY"] + [
    c for c in scores.columns
    if (c.endswith("_score") and not c.endswith("_max_score"))
    or c.endswith("_ratio")
    or c.endswith("_points")
]
scores_col = scores[cols].copy()


combined["BIBTEXKEY"] = combined["Filename"].astype(str).str.replace(r"\.txt$", "", regex=True)
merged = combined.drop(columns=["Filename"])
merged_all = pd.merge(scores_col, merged, on="BIBTEXKEY", how="inner")


merged_all.to_csv(MERGED_FEATURES_CSV, index=False)
print("Merged all NLP tool results successfully.")
