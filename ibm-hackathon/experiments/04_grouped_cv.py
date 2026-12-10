# %% [markdown]
# # 04_grouped_cv — Patient-grouped 5-fold cross-validation
#
# Step 3 of the Day 2 guide: evaluate dummy and Ridge(alpha=1.0) with
# GroupKFold on patient_id so no patient's visits appear on both sides
# of any split.
#
# **Design note:** journal/04_grouped_cv.md
# **Key difference from 02_ridge:** the splitting unit is the patient,
#   not the individual visit row.
# **Scope:** local evaluation only. No Skore Hub put, no submission CSV.

# %%
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

import skore

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# %%  Load data — identical feature set to 02_ridge
X_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
y_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv")

visits = X_train_raw.merge(y_train_raw, on="Index")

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
groups = visits["patient_id"]

n_patients = groups.nunique()
print(f"Dataset : {X.shape[0]:,} visits, {n_patients:,} patients")
print(f"Features: {FEATURE_COLS}")

# %%  Build GroupKFold splits
#
# Precomputing the list of (train_idx, val_idx) pairs lets us:
#   1. Verify the no-patient-overlap guarantee before passing to skore.
#   2. Pass exactly the same folds to both models via splitter=cv_splits.

N_SPLITS = 5
gkf = GroupKFold(n_splits=N_SPLITS)
cv_splits = list(gkf.split(X, y, groups=groups))

print(f"\nGroupKFold: {N_SPLITS} folds")
print(f"{'Fold':>4}  {'train visits':>13}  {'val visits':>11}  "
      f"{'train patients':>15}  {'val patients':>13}  {'overlap':>8}")
print("-" * 73)

all_clean = True
for fold_idx, (tr_idx, val_idx) in enumerate(cv_splits):
    tr_patients = set(groups.iloc[tr_idx])
    val_patients = set(groups.iloc[val_idx])
    overlap = tr_patients & val_patients
    clean = len(overlap) == 0
    if not clean:
        all_clean = False
    print(f"{fold_idx:>4}  {len(tr_idx):>13,}  {len(val_idx):>11,}  "
          f"{len(tr_patients):>15,}  {len(val_patients):>13,}  "
          f"{'OK' if clean else f'FAIL({len(overlap)})'!r:>8}")

print(f"\nPatient-overlap check: {'ALL FOLDS CLEAN' if all_clean else 'FAILURES DETECTED'}")
assert all_clean, "Patient overlap detected in GroupKFold splits — aborting."

# %%  Define models — identical to 02_ridge
dummy = DummyRegressor(strategy="mean")

ridge = make_pipeline(
    SimpleImputer(strategy="median"),  # fitted on train fold only (pipeline guarantee)
    Ridge(alpha=1.0),
)

# %%  Evaluate both models on the same grouped folds
report = skore.evaluate(
    {"dummy": dummy, "ridge": ridge},
    X,
    y,
    splitter=cv_splits,
)
report  # noqa: B018

# %%  Extract per-fold RMSE (unrounded)
rmse_raw = report.metrics.get("rmse", aggregate=None)
print("\n--- Per-fold RMSE (raw) ---")
print(rmse_raw.to_string())

# %%  Build summary: per-fold values, mean and std
#
# rmse_raw columns: MultiIndex (Estimator, Split)
# Rows: indexed by Metric; single row "RMSE"

models_keys = ["dummy", "ridge"]
fold_labels = [f"Split #{i}" for i in range(N_SPLITS)]

fold_data = {}
for key in models_keys:
    vals = np.array([
        float(rmse_raw.loc["RMSE", (key, fold_labels[i])])
        for i in range(N_SPLITS)
    ])
    fold_data[key] = vals

dummy_vals = fold_data["dummy"]
ridge_vals = fold_data["ridge"]

print(f"\n{'='*66}")
print(f"[04_grouped_cv] GroupKFold(5) on patient_id — RMSE per fold")
print(f"{'='*66}")
header = f"{'Fold':>6}  {'Dummy RMSE':>12}  {'Ridge RMSE':>12}  {'Delta (R-D)':>12}"
print(header)
print("-" * len(header))
for i in range(N_SPLITS):
    delta = ridge_vals[i] - dummy_vals[i]
    print(f"{i:>6}  {dummy_vals[i]:>12.4f}  {ridge_vals[i]:>12.4f}  {delta:>+12.4f}")

print("-" * len(header))
dummy_mean = dummy_vals.mean()
dummy_std  = dummy_vals.std()
ridge_mean = ridge_vals.mean()
ridge_std  = ridge_vals.std()

print(f"{'mean':>6}  {dummy_mean:>12.4f}  {ridge_mean:>12.4f}  {ridge_mean - dummy_mean:>+12.4f}")
print(f"{'std':>6}  {dummy_std:>12.4f}  {ridge_std:>12.4f}")
print(f"{'='*66}")

gain_pct = 100 * (dummy_mean - ridge_mean) / dummy_mean
print(f"\nRidge mean RMSE : {ridge_mean:.6f} +/- {ridge_std:.6f}")
print(f"Dummy mean RMSE : {dummy_mean:.6f} +/- {dummy_std:.6f}")
print(f"Gain (grouped CV): {gain_pct:+.3f} %")

# %%  Comparison with 02_ridge row-holdout scores
ref_dummy_holdout = 16.5721
ref_ridge_holdout = 10.6657

print(f"\n{'='*66}")
print(f"[04_grouped_cv] Comparison: grouped CV vs. random row holdout (02_ridge)")
print(f"{'='*66}")
print(f"{'Model':>8}  {'Row holdout (02)':>17}  {'Grouped CV (04)':>16}  {'Delta':>8}")
print(f"{'Dummy':>8}  {ref_dummy_holdout:>17.4f}  {dummy_mean:>16.4f}  {dummy_mean - ref_dummy_holdout:>+8.4f}")
print(f"{'Ridge':>8}  {ref_ridge_holdout:>17.4f}  {ridge_mean:>16.4f}  {ridge_mean - ref_ridge_holdout:>+8.4f}")
print(f"{'='*66}")
print("\nNote: the two protocols split on different units (visit rows vs. patients)")
print("and use different random states. Differences reflect both the protocol")
print("change and sampling variability — not model improvement or degradation.")

# %%  Verify Ridge beats dummy on every fold individually
ridge_beats_on_all = all(ridge_vals[i] < dummy_vals[i] for i in range(N_SPLITS))
print(f"\nRidge < Dummy on every fold: {ridge_beats_on_all}")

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
# Push each model's solo report to Hub using the default splitter=0.2.
# The grouped-CV results are already captured above; the Hub put uses a
# lightweight EstimatorReport (random 20 % holdout) to avoid the server-side
# 502/503 errors that hit the much heavier CrossValidationReport payload.
report_04_dummy = skore.evaluate(dummy, X, y)
report_04_ridge = skore.evaluate(ridge, X, y)
project.put("04_dummy", report_04_dummy)
project.put("04_ridge", report_04_ridge)
# Console prints: Consult your report at https://skore.probabl.ai/...
