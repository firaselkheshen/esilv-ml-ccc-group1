# %% [markdown]
# # 02_ridge — Ridge linear model vs. dummy baseline
#
# First real model for the Bobathon-ESILV challenge.
# Ridge draws a straight line through the eight numeric clinical features
# to predict the true OFF MDS-UPDRS motor score.
#
# **Design note:** journal/02_ridge.md
# **Evaluation protocol:** skore.evaluate with splitter=0.2 (random 20 % row
#   holdout), fixed random_state so dummy and Ridge are scored on exactly the
#   same rows — enabling a clean like-for-like RMSE comparison.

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

# %%  Load and merge training data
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

print(f"Dataset: {X.shape[0]:,} visits × {X.shape[1]} features")
print(f"Target  — mean: {y.mean():.4f}, std: {y.std():.4f}")

# %%  Missingness check (corrects the note if needed)
missing = X.isna().mean().sort_values(ascending=False)
print("\nMissingness per feature:")
for col, rate in missing.items():
    print(f"  {col:30s}: {rate:.1%}")

# %%  Build a shared 80/20 split so both models see IDENTICAL rows
#
# skore.evaluate with splitter=0.2 draws a fresh random split internally.
# To guarantee that dummy and Ridge are compared on the same holdout, we
# pre-compute a single split and pass it as an index-pair list to splitter=.
# This also lets us verify that the dummy RMSE reproduces Day 1's 16.4779.

RANDOM_STATE = 42
idx_train, idx_test = train_test_split(
    np.arange(len(X)),
    test_size=0.2,
    random_state=RANDOM_STATE,
)
# skore expects a list of (train_indices, test_indices) tuples
split = [(idx_train, idx_test)]

print(f"\nSplit — train rows: {len(idx_train):,}, holdout rows: {len(idx_test):,}")

# %%  Define models
dummy = DummyRegressor(strategy="mean")

ridge = make_pipeline(
    SimpleImputer(strategy="median"),
    Ridge(alpha=1.0),
)

# %%  Joint evaluation — both models on the same holdout
#
# Passing a dict gives a ComparisonReport; both models share the split.
report = skore.evaluate(
    {"dummy": dummy, "ridge": ridge},
    X,
    y,
    splitter=split,
)
report  # noqa: B018

# %%  Extract RMSE for both models
#
# With a single split (not CV), the default aggregate=('mean', 'std') fails
# because there's no std column. Use aggregate=None to get raw values.
rmse_table = report.metrics.get("rmse", aggregate=None)
print(f"\n{'='*55}")
print(f"[02_ridge] RMSE comparison — random 20 % row holdout")
print(f"{'='*55}")
print(rmse_table.to_string())

# Extract the scalar RMSE for each model from the DataFrame
# rmse_table is indexed by Metric, columns are (Estimator, Split)
try:
    # Pivot to get a cleaner view: row = Metric, columns = Estimator
    # The table has MultiIndex columns: level 0 = Estimator, level 1 = Split
    dummy_rmse = float(rmse_table.loc["RMSE", ("dummy", "Split #0")])
    ridge_rmse = float(rmse_table.loc["RMSE", ("ridge", "Split #0")])
    gain_pct = 100 * (dummy_rmse - ridge_rmse) / dummy_rmse
    print(f"\n  Dummy RMSE : {dummy_rmse:.4f}  (Day 1 reference: 16.4779)")
    print(f"  Ridge RMSE : {ridge_rmse:.4f}")
    print(f"  RMSE gain  : {gain_pct:+.2f} %  ({'improvement' if gain_pct > 0 else 'degradation'})")
    ref = 16.4779
    diff = abs(dummy_rmse - ref)
    print(f"\n  Dummy vs Day 1 reference: |{dummy_rmse:.4f} - {ref}| = {diff:.4f}")
    if diff < 0.05:
        print("  OK  Dummy RMSE reproduces Day 1 reference (difference < 0.05).")
    else:
        print("  NOTE: Dummy RMSE differs from Day 1 reference by", round(diff, 4))
        print("  Likely cause: different random_state in today's fixed split vs.")
        print("  the default skore internal split used on Day 1.")
        print("  Both models share the same rows here, so comparison is valid.")
except Exception as exc:
    print(f"  (Scalar extraction failed: {exc})")
    print("  Read rmse_table above for the raw values.")

print(f"{'='*55}")

# %%  Ridge coefficients (for workbook questions)
#
# Fit Ridge on the TRAINING split only (as skore did internally) to inspect
# the coefficients. We refit explicitly so we can read .coef_.
from sklearn.base import clone

ridge_refit = clone(ridge)
X_tr = X.iloc[idx_train]
y_tr = y.iloc[idx_train]
ridge_refit.fit(X_tr, y_tr)

coefs = pd.Series(
    ridge_refit.named_steps["ridge"].coef_,
    index=FEATURE_COLS,
).sort_values(key=abs, ascending=False)

print(f"\n{'='*55}")
print("[02_ridge] Ridge coefficients (fit on 80 % training split)")
print(f"{'='*55}")
print(coefs.to_string())
print(f"{'='*55}\n")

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
# skore Hub only accepts EstimatorReport / CrossValidationReport.
# Re-evaluate each model individually with the default splitter=0.2 so Hub
# can store them (the explicit list-of-tuples splitter triggers a serialization
# bug; the default random holdout produces a properly serializable report).
report_02_dummy = skore.evaluate(dummy, X, y)
report_02_ridge = skore.evaluate(ridge, X, y)
project.put("02_dummy", report_02_dummy)
project.put("02_ridge", report_02_ridge)
# Console prints: Consult your report at https://skore.probabl.ai/...

# %% Kaggle submission — fit on ALL training visits, predict on X_test
#
# Clone the same Ridge pipeline (median imputer + Ridge, same FEATURE_COLS)
# and fit it on the full visits table so the model sees every training row.
# Predict on X_test using the identical feature columns, then write the CSV
# in sample_submission row order (11,013 rows, columns Index,target).

X_test = pd.read_csv(PROJECT_ROOT / "data" / "X_test.csv")
sample_sub = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")

final = clone(ridge).fit(X[FEATURE_COLS], y)
preds = final.predict(X_test[FEATURE_COLS])

submission = sample_sub[["Index"]].copy()
submission["target"] = preds

assert len(submission) == 11_013, f"Expected 11,013 rows, got {len(submission)}"
assert submission.isna().sum().sum() == 0, "Submission contains missing values"

submissions_dir = PROJECT_ROOT / "submissions"
submissions_dir.mkdir(exist_ok=True)
submission.to_csv(submissions_dir / "02_ridge.csv", index=False)
print(f"\nSubmission written: {submissions_dir / '02_ridge.csv'}")
print(f"Rows: {len(submission):,}  |  Missing values: {submission.isna().sum().sum()}")
