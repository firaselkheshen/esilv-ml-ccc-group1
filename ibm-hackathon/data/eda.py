# %% [markdown]
# # EDA: Parkinson's Disease True-OFF Motor Score
#
# Exploratory data analysis of the Bobathon-ESILV Kaggle dataset,
# run before designing any model.
#
# - **Raw data** is read-only — `RAW` points to `data/` CSVs. This
#   file never cleans or modifies the raw data.
# - **Outputs** go under `EDA_DIR` (the repo's `data/`):
#   `eda_visits.html`, `eda_target.html`, summarised in `eda.md`.

# %%
import json
from pathlib import Path

import pandas as pd
import skrub

# This file lives in data/, so parents[1] is the repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# EDA outputs always land here (created if missing).
EDA_DIR = PROJECT_ROOT / "data"
EDA_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Load the raw data
#
# Merge X_train + y_train on Index to get the full training table.
# X_test is profiled separately (no target column).

# %%
X_train = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
y_train = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv")
X_test  = pd.read_csv(PROJECT_ROOT / "data" / "X_test.csv")

RAW = X_train.merge(y_train, on="Index")
RAW.shape  # noqa: B018

# %% [markdown]
# ## Table overview — training visits
#
# Full table report (column types, distributions, null rates) saved to
# `data/eda_visits.html`.

# %%
report = skrub.TableReport(RAW, title="Training visits (X_train + y_train)", verbose=0)
report.write_html(EDA_DIR / "eda_visits.html")

summary = json.loads(report.json())
n_rows = summary.get("n_rows")
overview = [
    {
        "column": col.get("name"),
        "dtype": col.get("dtype"),
        "null_pct": col.get("null_proportion"),
        "n_unique": col.get("n_unique"),
    }
    for col in summary.get("columns", [])
]
{"n_rows": n_rows, "n_columns": len(overview), "columns": overview}  # noqa: B018

# %% [markdown]
# ## Table overview — test visits
#
# Same profiling for X_test to compare patient coverage.

# %%
report_test = skrub.TableReport(X_test, title="Test visits (X_test)", verbose=0)
report_test.write_html(EDA_DIR / "eda_test.html")

summary_test = json.loads(report_test.json())
n_rows_test = summary_test.get("n_rows")
overview_test = [
    {
        "column": col.get("name"),
        "dtype": col.get("dtype"),
        "null_pct": col.get("null_proportion"),
        "n_unique": col.get("n_unique"),
    }
    for col in summary_test.get("columns", [])
]
{"n_rows": n_rows_test, "n_columns": len(overview_test), "columns": overview_test}  # noqa: B018

# %% [markdown]
# ## Target
#
# Distribution of `target` (true OFF MDS-UPDRS motor score, 0–132).
# Spread and skew shape the metric and splitter choice.

# %%
TARGET = "target"
target_info = next(
    (col for col in summary.get("columns", []) if col.get("name") == TARGET),
    None,
)
target_info  # noqa: B018

# %% [markdown]
# ## Patient-level structure
#
# `patient_id` repeats across visits — this is the key group column.
# We count visits per patient to understand group sizes.

# %%
visits_per_patient_train = RAW.groupby("patient_id").size()
visits_per_patient_test  = X_test.groupby("patient_id").size()
{
    "train_n_patients": int(RAW["patient_id"].nunique()),
    "test_n_patients":  int(X_test["patient_id"].nunique()),
    "train_visits_mean": float(visits_per_patient_train.mean().round(1)),
    "train_visits_max":  int(visits_per_patient_train.max()),
    "test_visits_mean":  float(visits_per_patient_test.mean().round(1)),
    "test_visits_max":   int(visits_per_patient_test.max()),
}  # noqa: B018

# %% [markdown]
# ## Structure signals
#
# Datetime columns (time-based CV) and high-cardinality id/group
# columns (grouped CV). `patient_id` is the main group key.

# %%
datetime_cols = [
    col.get("name")
    for col in summary.get("columns", [])
    if "date" in str(col.get("dtype", "")).lower()
]
unique_ratio = sorted(
    (
        {
            "column": col.get("name"),
            "unique_ratio": (col.get("n_unique") or 0) / n_rows if n_rows else None,
        }
        for col in summary.get("columns", [])
    ),
    key=lambda r: (r["unique_ratio"] is not None, r["unique_ratio"]),
    reverse=True,
)
{"datetime_cols": datetime_cols, "top_unique_ratio": unique_ratio[:10]}  # noqa: B018

# %% [markdown]
# ## Associations
#
# Strongest pairwise column associations. Feature↔target links are
# candidate predictors; implausibly perfect ones flag possible leakage.

# %%
assoc = skrub.column_associations(RAW)
rows = (
    assoc.to_dicts()
    if hasattr(assoc, "to_dicts")
    else assoc.to_dict(orient="records")
)
target_links = [
    row
    for row in rows
    if row["left_column_name"] == TARGET or row["right_column_name"] == TARGET
]
{"with_target": target_links[:15], "strongest": rows[:10]}  # noqa: B018

# %% [markdown]
# ## Summary
#
# Findings and modelling implications are written up in `data/eda.md`.
