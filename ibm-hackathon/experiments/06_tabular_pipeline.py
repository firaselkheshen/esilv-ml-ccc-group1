# %% [markdown]
# # 06_tabular_pipeline — skrub tabular_pipeline for mixed data
#
# Step 5 of the Day 2 guide: add the three string columns (cohort, gene,
# rater_id) alongside the eight numeric features using skrub's tabular_pipeline,
# which chooses an encoder per column automatically.
#
# **Design note:** journal/06_tabular_pipeline.md
# **Feature set change vs. 05_hgbr:** +cohort, +gene, +rater_id (11 total)
# **Scope:** local evaluation only. No Skore Hub put, no submission CSV.

# %%
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from skrub import tabular_pipeline

import skore

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# %%  Load data
X_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
y_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv")

visits = X_train_raw.merge(y_train_raw, on="Index")

# Feature matrix for tabular_pipeline: drop identifiers and target only
# patient_id is kept in `visits` for GroupKFold but excluded from X_full.
X_full = visits.drop(columns=["Index", "patient_id", "target"])
y = visits["target"]
groups = visits["patient_id"]

print("=== Feature set ===")
print(f"Columns ({len(X_full.columns)}): {list(X_full.columns)}")
print(f"Shape: {X_full.shape}")

print("\n=== String column cardinalities ===")
for col in ["cohort", "gene", "rater_id"]:
    n = X_full[col].nunique(dropna=True)
    m = X_full[col].isna().mean()
    print(f"  {col:12s}: {n:3d} unique, {m:.1%} missing")

print("\n=== Numeric columns (same as 05_hgbr) ===")
NUMERIC_COLS = ["sexM", "age_at_diagnosis", "age", "ledd",
                "time_since_intake_on", "time_since_intake_off", "on", "off"]
for col in NUMERIC_COLS:
    m = X_full[col].isna().mean()
    if m > 0:
        print(f"  {col:30s}: {m:.1%} missing")

# %%  Rebuild GroupKFold splits — identical logic to 04/05
N_SPLITS = 5
gkf = GroupKFold(n_splits=N_SPLITS)
# Splits built on X_full (11 cols), same patient groups as prior experiments
cv_splits = list(gkf.split(X_full, y, groups=groups))

print(f"\nGroupKFold: {N_SPLITS} folds")
print(f"{'Fold':>4}  {'train visits':>13}  {'val visits':>11}  {'overlap':>8}")
print("-" * 43)
all_clean = True
for i, (tr_idx, val_idx) in enumerate(cv_splits):
    tr_pts = set(groups.iloc[tr_idx])
    val_pts = set(groups.iloc[val_idx])
    overlap = tr_pts & val_pts
    clean = len(overlap) == 0
    if not clean:
        all_clean = False
    print(f"{i:>4}  {len(tr_idx):>13,}  {len(val_idx):>11,}  "
          f"{'OK' if clean else f'FAIL({len(overlap)})'!r:>8}")

print(f"\nPatient-overlap check: {'ALL FOLDS CLEAN' if all_clean else 'FAILURES DETECTED'}")
assert all_clean, "Patient overlap detected — aborting."

# %%  Define models
#
# hgbr_numeric: numeric-only HGBR from 05_hgbr, re-evaluated here on X_full
# so skore uses the same X for both models (it only sees X_full columns).
# We pass only the 8 numeric columns inside the pipeline via column selection.
# Simplest approach: use a separate X for hgbr_numeric.
# BUT: skore.evaluate takes a single X. To compare fairly, we evaluate
# tabular_pipeline on X_full and hgbr_numeric on X_full[NUMERIC_COLS].
# We cannot pass different X matrices to a single evaluate() call.
# Solution: wrap hgbr_numeric to select only numeric cols internally,
# so both models can receive X_full.

from sklearn.base import BaseEstimator, RegressorMixin

class NumericHGBR(RegressorMixin, BaseEstimator):
    """Wrapper that selects only the 8 numeric columns before fitting HGBR.
    Allows fair comparison inside a single skore ComparisonReport.

    RegressorMixin must come before BaseEstimator so that sklearn's MRO
    correctly identifies this estimator as a regressor via _estimator_type.
    """

    def __init__(self, numeric_cols=None, random_state=0):
        self.numeric_cols = numeric_cols
        self.random_state = random_state

    def fit(self, X, y):
        self.hgbr_ = HistGradientBoostingRegressor(random_state=self.random_state)
        self.hgbr_.fit(X[self.numeric_cols], y)
        return self

    def predict(self, X):
        return self.hgbr_.predict(X[self.numeric_cols])


hgbr_numeric = NumericHGBR(numeric_cols=NUMERIC_COLS, random_state=0)

# tabular_pipeline with both sources of randomness fixed:
#   - StringEncoder (rater_id): tablevectorizer__high_cardinality__random_state
#   - HistGradientBoostingRegressor:  histgradientboostingregressor__random_state
# Without fixing these, successive runs may give slightly different RMSE values.
model_tabular = tabular_pipeline("regressor").set_params(
    tablevectorizer__high_cardinality__random_state=0,
    histgradientboostingregressor__random_state=0,
)

print("\n=== tabular_pipeline structure ===")
print(model_tabular)

# %%  Evaluate both models on the same grouped folds, same X_full
report = skore.evaluate(
    {"hgbr_numeric": hgbr_numeric, "tabular": model_tabular},
    X_full,
    y,
    splitter=cv_splits,
)
report  # noqa: B018

# %%  Per-fold RMSE
rmse_raw = report.metrics.get("rmse", aggregate=None)
print("\n--- Per-fold RMSE (raw) ---")
print(rmse_raw.to_string())

# %%  Summary table
fold_labels = [f"Split #{i}" for i in range(N_SPLITS)]
MODEL_KEYS = ["hgbr_numeric", "tabular"]

fold_vals = {}
for key in MODEL_KEYS:
    fold_vals[key] = np.array([
        float(rmse_raw.loc["RMSE", (key, fold_labels[i])])
        for i in range(N_SPLITS)
    ])

hgbr_vals    = fold_vals["hgbr_numeric"]
tabular_vals = fold_vals["tabular"]

ref_hgbr_05 = 7.751989  # mean RMSE from 05_hgbr (unrounded)

print(f"\n{'='*72}")
print(f"[06_tabular_pipeline] GroupKFold(5) — RMSE per fold")
print(f"{'='*72}")
hdr = (f"{'Fold':>4}  {'HGBR numeric':>14}  {'Tabular pipeline':>18}  "
       f"{'Delta (T-H)':>13}  {'Tabular<HGBR?':>14}")
print(hdr)
print("-" * len(hdr))
for i in range(N_SPLITS):
    d = tabular_vals[i] - hgbr_vals[i]
    beats = "yes" if tabular_vals[i] < hgbr_vals[i] else "no"
    print(f"{i:>4}  {hgbr_vals[i]:>14.4f}  {tabular_vals[i]:>18.4f}  "
          f"{d:>+13.4f}  {beats:>14}")

print("-" * len(hdr))
means = {k: fold_vals[k].mean() for k in MODEL_KEYS}
stds  = {k: fold_vals[k].std()  for k in MODEL_KEYS}
print(f"{'mean':>4}  {means['hgbr_numeric']:>14.4f}  {means['tabular']:>18.4f}  "
      f"{means['tabular'] - means['hgbr_numeric']:>+13.4f}")
print(f"{'std':>4}  {stds['hgbr_numeric']:>14.4f}  {stds['tabular']:>18.4f}")
print(f"{'='*72}")

n_beats = sum(tabular_vals[i] < hgbr_vals[i] for i in range(N_SPLITS))
gain_pct = 100 * (means['hgbr_numeric'] - means['tabular']) / means['hgbr_numeric']
print(f"\nTabular mean RMSE : {means['tabular']:.6f} +/- {stds['tabular']:.6f}")
print(f"HGBR numeric mean : {means['hgbr_numeric']:.6f} +/- {stds['hgbr_numeric']:.6f}  "
      f"(05_hgbr ref: {ref_hgbr_05:.6f})")
print(f"Gain tabular vs hgbr_numeric : {gain_pct:+.3f} %")
print(f"Tabular < HGBR numeric on {n_beats}/{N_SPLITS} folds")

# %%  Fit and predict times
print(f"\n{'='*66}")
print("[06_tabular_pipeline] Fit and predict times (mean +/- std)")
print(f"{'='*66}")
try:
    ft = report.metrics.fit_time()
    pt = report.metrics.predict_time()
    print("\nFit time (s):")
    print(ft.to_string())
    print("\nPredict time (s):")
    print(pt.to_string())
except Exception as e:
    print(f"  Could not extract timings: {e}")
    try:
        print(report.metrics.timings().to_string())
    except Exception as e2:
        print(f"  Fallback failed: {e2}")
print(f"{'='*66}")

# %%  Inspect the fitted TableVectorizer to see actual encoder assignments
#
# The tabular model in the ComparisonReport is fitted per fold; we re-fit
# on the full training data here just to inspect the encoder choices.
# This does not affect the CV scores — it is read-only inspection.
print(f"\n{'='*66}")
print("[06_tabular_pipeline] Encoder assignments (fitted on full train data)")
print(f"{'='*66}")
try:
    import copy
    model_inspect = copy.deepcopy(model_tabular)
    model_inspect.fit(X_full, y)
    tv = model_inspect.named_steps["tablevectorizer"]
    # skrub 0.11.0: encoder assignments live in transformers_ {col: encoder}
    print("\nTableVectorizer encoder assignments (transformers_):")
    for col, enc in tv.transformers_.items():
        enc_name = type(enc).__name__
        # For StringEncoder: show output dimensionality
        if hasattr(tv, 'input_to_outputs_') and col in tv.input_to_outputs_:
            out_cols = tv.input_to_outputs_[col]
            dim_info = f" -> {len(out_cols)} output col(s)"
        else:
            dim_info = ""
        print(f"  {col:30s}: {enc_name}{dim_info}")
except Exception as e:
    print(f"  Could not inspect fitted pipeline: {e}")
print(f"{'='*66}")
