# %% [markdown]
# # 01_dummy — Dummy mean baseline
#
# Establishes the RMSE floor for the Bobathon-ESILV challenge.
# A DummyRegressor(strategy="mean") always predicts the global mean of
# `target` — it ignores every feature. Any real model must beat this.
#
# Day 1 evaluation uses skore.evaluate with the default random 20 %
# holdout (splitter=0.2). GroupKFold by patient_id is introduced on Day 2.
#
# **Publication gate**: project.put is commented out below.
# Run this script to check the local RMSE. Uncomment the put block only
# after the team has reviewed and approved the results.

# %%
import json
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor

import skore

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# %%  Load data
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

X.shape, y.shape  # noqa: B018

# %% Evaluate dummy regressor with skore
dummy = DummyRegressor(strategy="mean")
report = skore.evaluate(dummy, X, y)
report  # noqa: B018

# %% RMSE on the holdout — printed explicitly so it is always visible
rmse = report.metrics.rmse()
print(f"\n{'='*50}")
print(f"[01_dummy] RMSE measured (holdout 20 %): {rmse:.4f}")
print(f"[01_dummy] Protocol: DummyRegressor(strategy='mean'), skore.evaluate default splitter=0.2, random row holdout")
print(f"[01_dummy] Floor to beat: RMSE < {rmse:.4f}")
print(f"{'='*50}\n")
rmse  # noqa: B018

# %% Target statistics for reference (expected RMSE ≈ std dev)
{
    "target_mean": float(y.mean().round(4)),
    "target_std":  float(y.std().round(4)),
    "target_min":  float(y.min()),
    "target_max":  float(y.max()),
}  # noqa: B018

# %% Save submission template for this experiment
# Uses sample_submission.csv as the column template.
X_test = pd.read_csv(PROJECT_ROOT / "data" / "X_test.csv")
sample = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")

# Fit on all training data, then predict on test.
dummy_full = DummyRegressor(strategy="mean")
dummy_full.fit(X, y)
preds = dummy_full.predict(X_test[FEATURE_COLS])

submission = sample.copy()
submission["target"] = preds
submissions_dir = PROJECT_ROOT / "submissions"
submissions_dir.mkdir(exist_ok=True)
out_path = submissions_dir / "01_dummy.csv"
submission.to_csv(out_path, index=False)
f"Submission saved to {out_path}"  # noqa: B018

# %% Push to Skore Hub
import json
from skore import Project, login

cfg = json.loads((PROJECT_ROOT / ".skore").read_text())
login(mode="hub")
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("01_dummy", report)
# Console prints: Consult your report at https://skore.probabl.ai/...
