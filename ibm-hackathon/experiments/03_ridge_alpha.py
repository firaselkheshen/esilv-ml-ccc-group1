# %% [markdown]
# # 03_ridge_alpha — Ridge alpha sweep
#
# Step 2 of the Day 2 guide: vary Ridge's regularisation strength (alpha) and
# measure how much RMSE actually moves.
#
# **Design note:** journal/03_ridge_alpha.md
# **Evaluation protocol:** identical to 02_ridge — single 80/20 holdout,
#   random_state=42, splitter passed explicitly so every alpha is scored on
#   exactly the same 8 918 rows as 02_ridge.
# **Scope:** local evaluation only. No Skore Hub put, no submission CSV.
#   02_ridge is not modified.

# %%
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

import skore

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# %%  Load data — identical to 02_ridge
X_train = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
y_train = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv")

visits = X_train.merge(y_train, on="Index")

FEATURE_COLS = [
    "sexM",
    "age_at_diagnosis",
    "age",
    "ledd",
    "time_since_intake_on",
    "time_since_intake_off",
    "on",
    "off",
]

X = visits[FEATURE_COLS]
y = visits["target"]

print(f"Dataset: {X.shape[0]:,} visits x {X.shape[1]} features")

# %%  Reproduce the exact same split as 02_ridge (random_state=42)
RANDOM_STATE = 42
idx_train, idx_test = train_test_split(
    np.arange(len(X)),
    test_size=0.2,
    random_state=RANDOM_STATE,
)
split = [(idx_train, idx_test)]

print(f"Split: {len(idx_train):,} train rows, {len(idx_test):,} holdout rows")

# %%  Alpha values to sweep (guide suggests 0.1, 1.0, 10.0; extend for context)
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]

# Build one pipeline per alpha
models = {
    f"ridge_alpha={a}": make_pipeline(
        SimpleImputer(strategy="median"),
        Ridge(alpha=a),
    )
    for a in ALPHAS
}

print(f"\nAlpha values tested: {ALPHAS}")

# %%  Evaluate all alphas on the same holdout
report = skore.evaluate(
    models,
    X,
    y,
    splitter=split,
)
report  # noqa: B018

# %%  Extract RMSE table for all alphas
rmse_raw = report.metrics.get("rmse", aggregate=None)
print("\n--- Raw RMSE table ---")
print(rmse_raw.to_string())

# %%  Build a clean summary table
#
# Extract unrounded RMSE values; use the alpha=1.0 row from this same
# evaluation as the reference (not a hardcoded constant from 02_ridge).
rows = []
for a in ALPHAS:
    key = f"ridge_alpha={a}"
    try:
        val = float(rmse_raw.loc["RMSE", (key, "Split #0")])
    except KeyError:
        col_candidates = [c for c in rmse_raw.columns if key in str(c)]
        val = float(rmse_raw[col_candidates[0]].iloc[0]) if col_candidates else float("nan")
    rows.append({"alpha": a, "RMSE_raw": val})

summary = pd.DataFrame(rows).set_index("alpha")

# Reference: alpha=1.0 as evaluated in this run (not hardcoded)
reference_alpha1 = summary.loc[1.0, "RMSE_raw"]

summary["RMSE"] = summary["RMSE_raw"].round(4)
summary["delta_vs_alpha1"] = (summary["RMSE_raw"] - reference_alpha1).round(6)
summary["gain_pct"] = (100 * (reference_alpha1 - summary["RMSE_raw"]) / reference_alpha1).round(4)

print(f"\n{'='*62}")
print(f"[03_ridge_alpha] RMSE sweep — 80/20 holdout, random_state=42")
print(f"  Reference (alpha=1.0, this run): RMSE = {reference_alpha1:.6f}")
print(f"{'='*62}")
print(summary[["RMSE", "delta_vs_alpha1", "gain_pct"]].to_string())
print(f"{'='*62}")

# Best alpha selected on unrounded values
best_alpha = summary["RMSE_raw"].idxmin()
best_rmse_raw = summary.loc[best_alpha, "RMSE_raw"]
best_gain = summary.loc[best_alpha, "gain_pct"]
print(f"\nBest alpha (unrounded): {best_alpha}")
print(f"Best RMSE  (unrounded): {best_rmse_raw:.6f}")
print(f"Gain vs alpha=1.0     : {best_gain:+.4f} %")

# A difference is "negligible" if |delta| < 0.05
# (< 0.5 % of dummy RMSE ~16.5 — a threshold meaningful for this task)
threshold = 0.05
print(f"\nDifferences vs alpha=1.0 (threshold for 'notable': |delta| >= {threshold}):")
for a, row in summary.iterrows():
    d = row["delta_vs_alpha1"]
    tag = "notable" if abs(d) >= threshold else "negligible on this holdout"
    print(f"  alpha={a:7.2f}  RMSE={row['RMSE_raw']:.6f}  delta={d:+.6f}  [{tag}]")

# %% Push to Skore Hub
import json
import os
import skore as _skore
from skore import Project

cfg = json.loads((PROJECT_ROOT / ".skore").read_text())
os.environ["SKORE_HUB_API_KEY"] = cfg["api_key"]
os.environ["SKORE_HUB_URI"] = cfg["hub_url"]
_skore.login()
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
# Push each alpha's solo report — Hub only accepts EstimatorReport /
# CrossValidationReport, not ComparisonReport.
# Use default splitter=0.2 (same as 01_dummy) — the explicit list-of-tuples
# splitter triggers a pydantic serialization bug on put().
for a in ALPHAS:
    key = f"ridge_alpha={a}"
    solo = skore.evaluate(models[key], X, y)
    project.put(f"03_ridge_alpha_{a}", solo)
# Console prints: Consult your report at https://skore.probabl.ai/...
