# %% [markdown]
# # 05_hgbr — HistGradientBoostingRegressor with native NaN handling
#
# Step 4 of the Day 2 guide: test a gradient-boosted tree model that routes
# missing values at each split rather than imputing them away.
#
# **Design note:** journal/05_hgbr.md
# **Key difference from 04_grouped_cv:** HGBR receives the raw feature matrix
#   with NaNs intact; no SimpleImputer step.
# **Scope:** local evaluation only. No Skore Hub put, no submission CSV.

# %%
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

import skore

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# %%  Load data — identical feature set to prior experiments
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

# %%  Rebuild GroupKFold splits — identical logic to 04_grouped_cv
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
assert all_clean, "Patient overlap detected — aborting."

# %%  Define models
#
# dummy and ridge are identical to 04_grouped_cv.
# hgbr uses NO imputation — NaNs are passed as-is; HGBR learns their routing.
dummy = DummyRegressor(strategy="mean")

ridge = make_pipeline(
    SimpleImputer(strategy="median"),
    Ridge(alpha=1.0),
)

hgbr = HistGradientBoostingRegressor(random_state=0)

# %%  Evaluate all three models on the same grouped folds
report = skore.evaluate(
    {"dummy": dummy, "ridge": ridge, "hgbr": hgbr},
    X,
    y,
    splitter=cv_splits,
)
report  # noqa: B018

# %%  Per-fold RMSE (unrounded)
rmse_raw = report.metrics.get("rmse", aggregate=None)
print("\n--- Per-fold RMSE (raw) ---")
print(rmse_raw.to_string())

# %%  Summary table: per-fold values, mean, std, comparisons
MODEL_KEYS = ["dummy", "ridge", "hgbr"]
fold_labels = [f"Split #{i}" for i in range(N_SPLITS)]

fold_vals = {}
for key in MODEL_KEYS:
    fold_vals[key] = np.array([
        float(rmse_raw.loc["RMSE", (key, fold_labels[i])])
        for i in range(N_SPLITS)
    ])

dummy_vals = fold_vals["dummy"]
ridge_vals = fold_vals["ridge"]
hgbr_vals  = fold_vals["hgbr"]

ref_ridge_04 = 10.596518   # mean RMSE from 04_grouped_cv (unrounded)
ref_dummy_04 = 16.499184   # mean RMSE from 04_grouped_cv (unrounded)

print(f"\n{'='*78}")
print(f"[05_hgbr] GroupKFold(5) on patient_id — RMSE per fold")
print(f"{'='*78}")
hdr = (f"{'Fold':>4}  {'Dummy':>10}  {'Ridge':>10}  {'HGBR':>10}  "
       f"{'HGBR-Ridge':>12}  {'HGBR<Ridge?':>12}")
print(hdr)
print("-" * len(hdr))
for i in range(N_SPLITS):
    delta = hgbr_vals[i] - ridge_vals[i]
    beats = "yes" if hgbr_vals[i] < ridge_vals[i] else "no"
    print(f"{i:>4}  {dummy_vals[i]:>10.4f}  {ridge_vals[i]:>10.4f}  "
          f"{hgbr_vals[i]:>10.4f}  {delta:>+12.4f}  {beats:>12}")

print("-" * len(hdr))
means = {k: fold_vals[k].mean() for k in MODEL_KEYS}
stds  = {k: fold_vals[k].std()  for k in MODEL_KEYS}
print(f"{'mean':>4}  {means['dummy']:>10.4f}  {means['ridge']:>10.4f}  "
      f"{means['hgbr']:>10.4f}  {means['hgbr'] - means['ridge']:>+12.4f}")
print(f"{'std':>4}  {stds['dummy']:>10.4f}  {stds['ridge']:>10.4f}  "
      f"{stds['hgbr']:>10.4f}")
print(f"{'='*78}")

hgbr_beats_all = all(hgbr_vals[i] < ridge_vals[i] for i in range(N_SPLITS))
n_folds_beaten = sum(hgbr_vals[i] < ridge_vals[i] for i in range(N_SPLITS))
gain_vs_ridge_pct = 100 * (means['ridge'] - means['hgbr']) / means['ridge']
gain_vs_dummy_pct = 100 * (means['dummy'] - means['hgbr']) / means['dummy']

print(f"\nHGBR mean RMSE  : {means['hgbr']:.6f} +/- {stds['hgbr']:.6f}")
print(f"Ridge mean RMSE : {means['ridge']:.6f} +/- {stds['ridge']:.6f}  "
      f"(04_grouped_cv ref: {ref_ridge_04:.6f})")
print(f"Dummy mean RMSE : {means['dummy']:.6f} +/- {stds['dummy']:.6f}  "
      f"(04_grouped_cv ref: {ref_dummy_04:.6f})")
print(f"\nGain HGBR vs Ridge (mean): {gain_vs_ridge_pct:+.3f} %")
print(f"Gain HGBR vs Dummy (mean): {gain_vs_dummy_pct:+.3f} %")
print(f"HGBR beats Ridge on {n_folds_beaten}/{N_SPLITS} folds"
      f" ({'all' if hgbr_beats_all else 'not all'})")

# %%  Fit and predict times
print(f"\n{'='*66}")
print("[05_hgbr] Fit and predict times (mean +/- std across folds)")
print(f"{'='*66}")

try:
    ft = report.metrics.fit_time()
    pt = report.metrics.predict_time()
    print("\nFit time (s):")
    print(ft.to_string())
    print("\nPredict time (s):")
    print(pt.to_string())
except Exception as e:
    print(f"  Could not extract timings via fit_time/predict_time: {e}")
    try:
        print("\nTimings (fit + predict):")
        print(report.metrics.timings().to_string())
    except Exception as e2:
        print(f"  Fallback also failed: {e2}")

print(f"{'='*66}")

# %%  Row alignment check
print(f"\n{'='*66}")
print("[05_hgbr] Row alignment check (all models share the same folds)")
print(f"{'='*66}")
for i, (tr_idx, val_idx) in enumerate(cv_splits):
    print(f"  Fold {i}: {len(tr_idx):,} train rows, {len(val_idx):,} val rows  "
          f"(all models share this fold)")
print(f"{'='*66}")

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
report_05_dummy = skore.evaluate(dummy, X, y)
report_05_ridge = skore.evaluate(ridge, X, y)
report_05_hgbr  = skore.evaluate(hgbr,  X, y)
project.put("05_dummy", report_05_dummy)
project.put("05_ridge", report_05_ridge)
project.put("05_hgbr",  report_05_hgbr)
# Console prints: Consult your report at https://skore.probabl.ai/...

# %%  Permutation importance for HGBR
#
# Guide workbook question 3: which features does HGBR rely on most?
# Computed on the held-out validation data of each fold (data_source="test").
# Metric: neg_root_mean_squared_error (sklearn scorer string; only R², neg_rmse
# etc. are accepted — "rmse" alone is not a valid scorer name).
# Sign convention: more negative value_mean = more important feature
# (permuting it increases RMSE more, i.e. hurts predictions more).
print(f"\n{'='*66}")
print("[05_hgbr] Permutation importance — HGBR (metric: neg_root_mean_squared_error)")
print(f"{'='*66}")
try:
    hgbr_sub = report.reports_["hgbr"]
    pi = hgbr_sub.inspection.permutation_importance(
        metric="neg_root_mean_squared_error",
        n_repeats=5,
        seed=0,
        data_source="test",
    )
    pi_frame = pi.frame()
    # Sort by value_mean ascending (most negative = most important)
    pi_sorted = pi_frame.sort_values("value_mean", ascending=False)
    print(pi_sorted.to_string(index=False))
    print("\nInterpretation: value_mean is the mean decrease in neg_root_mean_squared_error")
    print("when the feature is permuted (averaged over n_repeats and CV folds).")
    print("A larger positive value_mean = more important feature.")
except Exception as e:
    print(f"  ERROR: {e}")

# %%  Compare HGBR permutation importance vs Ridge coefficients
print(f"\n{'='*66}")
print("[05_hgbr] Ridge permutation importance (same metric, for comparison)")
print(f"{'='*66}")
try:
    ridge_sub = report.reports_["ridge"]
    pi_ridge = ridge_sub.inspection.permutation_importance(
        metric="neg_root_mean_squared_error",
        n_repeats=5,
        seed=0,
        data_source="test",
    )
    pi_ridge_frame = pi_ridge.frame().sort_values("value_mean", ascending=False)
    print(pi_ridge_frame.to_string(index=False))
except Exception as e:
    print(f"  ERROR: {e}")
