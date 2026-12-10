# %% [markdown]
# # 09_feature_engineering — time_since_diagnosis + missingness flags
#
# One change vs. 08_final_submission: add `time_since_diagnosis = age - age_at_diagnosis`
# and five binary missing-value flags (on, off, ledd, time_since_intake_on,
# time_since_intake_off). Same tabular_pipeline + HGBR, same GroupKFold(5).
#
# **Design note:** journal/09_feature_engineering.md
# **Baseline:** 08_final_submission — GroupKFold(5) RMSE 7.5203 ± 0.1157

# %%
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import make_pipeline
from skrub import tabular_pipeline

import skore

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# %%  Load data
X_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
y_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv")
visits = X_train_raw.merge(y_train_raw, on="Index")

MISSING_FLAG_COLS = ["on", "off", "ledd", "time_since_intake_on", "time_since_intake_off"]
DROP_COLS = ["Index", "patient_id", "target"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time_since_diagnosis and missing-value flags. Pure function on X cols."""
    df = df.copy()
    df["time_since_diagnosis"] = df["age"] - df["age_at_diagnosis"]
    for col in MISSING_FLAG_COLS:
        df[f"{col}_missing"] = df[col].isna().astype(int)
    return df


X_full = add_features(visits.drop(columns=DROP_COLS))
y = visits["target"]
groups = visits["patient_id"]

print(f"Feature matrix: {X_full.shape[1]} columns")
print(list(X_full.columns))

# %%  Build model — tabular_pipeline handles encoding; FunctionTransformer is upstream
model = tabular_pipeline("regressor").set_params(
    tablevectorizer__high_cardinality__random_state=0,
    histgradientboostingregressor__random_state=0,
)

# %%  Evaluate with GroupKFold(5)
N_SPLITS = 5
gkf = GroupKFold(n_splits=N_SPLITS)
cv_splits = list(gkf.split(X_full, y, groups=groups))

report = skore.evaluate(
    model,
    X_full,
    y,
    splitter=cv_splits,
)
report  # noqa: B018

# %%  Extract per-fold RMSE
rmse_raw = report.metrics.get("rmse", aggregate=None)
print("\n--- Per-fold RMSE ---")
print(rmse_raw.to_string())

fold_vals = np.array([
    float(rmse_raw.loc["RMSE", (list(rmse_raw.columns.get_level_values(0).unique())[0], f"Split #{i}")])
    for i in range(N_SPLITS)
])
mean_rmse = fold_vals.mean()
std_rmse = fold_vals.std()
baseline_mean = 7.5203
baseline_std = 0.1157
delta = mean_rmse - baseline_mean

print(f"\n{'='*60}")
print(f"[09_feature_engineering] GroupKFold(5) RMSE")
print(f"{'='*60}")
print(f"  This run : {mean_rmse:.4f} ± {std_rmse:.4f}")
print(f"  Baseline  : {baseline_mean:.4f} ± {baseline_std:.4f}  (08_final_submission)")
print(f"  Delta     : {delta:+.4f}  ({'improvement' if delta < 0 else 'degradation'})")
print(f"{'='*60}")

# %%  Push to Skore Hub (EstimatorReport via default splitter to avoid 502s)
cfg = json.loads((PROJECT_ROOT / ".skore").read_text())
os.environ["SKORE_HUB_API_KEY"] = cfg["api_key"]
os.environ["SKORE_HUB_URI"] = cfg["hub_url"]
import skore as _skore
_skore.login()
from skore import Project
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
hub_report = skore.evaluate(model, X_full, y)
project.put("09_feature_engineering", hub_report)

# %%  Submission CSV — write if CV gain > fold std
gain = -delta  # positive = improvement
if gain > std_rmse:
    print(f"\nGain {gain:.4f} > fold std {std_rmse:.4f} — writing submission CSV.")
    X_test_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_test.csv")
    sample_sub = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")
    X_test_feat = add_features(X_test_raw.drop(columns=["Index", "patient_id"], errors="ignore"))
    model_full = tabular_pipeline("regressor").set_params(
        tablevectorizer__high_cardinality__random_state=0,
        histgradientboostingregressor__random_state=0,
    )
    model_full.fit(X_full, y)
    preds = model_full.predict(X_test_feat)
    sub = sample_sub.copy()
    sub["target"] = preds
    out_path = PROJECT_ROOT / "submissions" / "09_feature_engineering.csv"
    sub.to_csv(out_path, index=False)
    print(f"Submission saved to {out_path}")
else:
    print(f"\nGain {gain:.4f} ≤ fold std {std_rmse:.4f} — no submission CSV.")
