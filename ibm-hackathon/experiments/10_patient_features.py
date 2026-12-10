# %% [markdown]
# # 10_patient_features — Patient-level aggregates + per-patient linear trend
#
# Adds per-patient summary stats (visit count; mean/median/min/max/std of off and on)
# and a per-patient linear fit of off (and on) against time_since_diagnosis.
# All computed inside each training fold to avoid leakage from validation patients.
#
# **Design note:** journal/10_patient_features.md
# **Baseline:** 09_feature_engineering — GroupKFold(5) RMSE 7.4478 ± 0.1369

# %%
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from skrub import tabular_pipeline

import skore

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# %%  Load data
X_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
y_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv")
visits = X_train_raw.merge(y_train_raw, on="Index")

MISSING_FLAG_COLS = ["on", "off", "ledd", "time_since_intake_on", "time_since_intake_off"]
DROP_COLS = ["Index", "patient_id", "target"]


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time_since_diagnosis and missing-value flags (from exp 09)."""
    df = df.copy()
    df["time_since_diagnosis"] = df["age"] - df["age_at_diagnosis"]
    for col in MISSING_FLAG_COLS:
        df[f"{col}_missing"] = df[col].isna().astype(int)
    return df


def _linear_fit_coefs(times: np.ndarray, values: np.ndarray):
    """Return (intercept, slope) for values ~ times via OLS. Robust to degenerate inputs."""
    mask = ~np.isnan(values)
    n = mask.sum()
    if n == 0:
        return np.nan, 0.0
    if n == 1:
        return float(values[mask][0]), 0.0
    t = times[mask]
    v = values[mask]
    # Degenerate: all times equal → slope undefined
    if np.ptp(t) < 1e-10:
        return float(np.mean(v)), 0.0
    # Use lstsq (robust) rather than polyfit (can SVD-fail on near-collinear data)
    try:
        A = np.column_stack([np.ones_like(t), t])
        coefs, _, _, _ = np.linalg.lstsq(A, v, rcond=None)
        return float(coefs[0]), float(coefs[1])
    except np.linalg.LinAlgError:
        return float(np.mean(v)), 0.0


def add_patient_features(X: pd.DataFrame, patient_ids: pd.Series) -> pd.DataFrame:
    """Compute patient-level aggregates and linear trends. Operates on X only."""
    X = X.copy().reset_index(drop=True)
    X["_pid"] = patient_ids.values

    scalar_rows = []
    fit_cols = {col: np.full(len(X), np.nan) for col in
                ["pt_off_fit_at_visit", "pt_on_fit_at_visit"]}

    for pid, grp in X.groupby("_pid", sort=False):
        pos = grp.index  # integer positions after reset_index
        t = grp["time_since_diagnosis"].values
        n_visits = len(grp)

        row = {"_pid": pid, "pt_visit_count": n_visits}

        for col in ["off", "on"]:
            v = grp[col].values
            finite = v[~np.isnan(v)]
            row[f"pt_{col}_mean"]   = np.nanmean(v) if len(finite) else np.nan
            row[f"pt_{col}_median"] = np.nanmedian(v) if len(finite) else np.nan
            row[f"pt_{col}_min"]    = np.nanmin(v) if len(finite) else np.nan
            row[f"pt_{col}_max"]    = np.nanmax(v) if len(finite) else np.nan
            row[f"pt_{col}_std"]    = np.nanstd(v) if len(finite) >= 2 else np.nan
            row[f"pt_{col}_n"]      = len(finite)

            intercept, slope = _linear_fit_coefs(t, v)
            row[f"pt_{col}_intercept"] = intercept
            row[f"pt_{col}_slope"]     = slope
            if not np.isnan(intercept):
                fit_cols[f"pt_{col}_fit_at_visit"][pos] = intercept + slope * t

        scalar_rows.append(row)

    # Merge scalar patient-level features back
    pat_df = pd.DataFrame(scalar_rows).set_index("_pid")
    X = X.join(pat_df, on="_pid")
    for col_name, arr in fit_cols.items():
        X[col_name] = arr
    X = X.drop(columns=["_pid"])
    return X


class PatientFeatureTransformer(BaseEstimator, TransformerMixin):
    """Transformer that adds patient-level features. patient_id must be a column."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # patient_id column must be present at transform time
        pid = X["patient_id"]
        X_feat = X.drop(columns=["patient_id"])
        X_feat = base_features(X_feat)
        X_feat = add_patient_features(X_feat, pid)
        return X_feat


# %%  Prepare data — keep patient_id in X so transformer can use it
visits_X = visits.drop(columns=["Index", "target"])  # keep patient_id
y = visits["target"]
groups = visits["patient_id"]

print(f"Input shape (with patient_id): {visits_X.shape}")

# %%  Build pipeline
#  PatientFeatureTransformer → tabular_pipeline (drops patient_id implicitly via
#  the transformer, then feeds encoded features to HGBR)
#
#  Note: tabular_pipeline can't receive patient_id as a feature, so we drop it
#  inside PatientFeatureTransformer.transform() and return only model-ready cols.

inner_model = tabular_pipeline("regressor").set_params(
    tablevectorizer__high_cardinality__random_state=0,
    histgradientboostingregressor__random_state=0,
)

model = Pipeline([
    ("patient_features", PatientFeatureTransformer()),
    ("tabular", inner_model),
])

# %%  Evaluate with GroupKFold(5)
N_SPLITS = 5
gkf = GroupKFold(n_splits=N_SPLITS)
cv_splits = list(gkf.split(visits_X, y, groups=groups))

report = skore.evaluate(model, visits_X, y, splitter=cv_splits)
report  # noqa: B018

# %%  Extract per-fold RMSE
rmse_raw = report.metrics.get("rmse", aggregate=None)
print("\n--- Per-fold RMSE ---")
print(rmse_raw.to_string())

estimator_name = list(rmse_raw.columns.get_level_values(0).unique())[0]
fold_vals = np.array([
    float(rmse_raw.loc["RMSE", (estimator_name, f"Split #{i}")])
    for i in range(N_SPLITS)
])
mean_rmse = fold_vals.mean()
std_rmse = fold_vals.std()
baseline_mean = 7.4478
baseline_std  = 0.1369
delta = mean_rmse - baseline_mean

print(f"\n{'='*60}")
print(f"[10_patient_features] GroupKFold(5) RMSE")
print(f"{'='*60}")
print(f"  This run : {mean_rmse:.4f} ± {std_rmse:.4f}")
print(f"  Baseline  : {baseline_mean:.4f} ± {baseline_std:.4f}  (09_feature_engineering)")
print(f"  Delta     : {delta:+.4f}  ({'improvement' if delta < 0 else 'degradation'})")
print(f"{'='*60}")

# %%  Push to Skore Hub
cfg = json.loads((PROJECT_ROOT / ".skore").read_text())
os.environ["SKORE_HUB_API_KEY"] = cfg["api_key"]
os.environ["SKORE_HUB_URI"] = cfg["hub_url"]
import skore as _skore
_skore.login()
from skore import Project
from sklearn.base import clone
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
# Fit a fresh clone on a random 80/20 split, push as prefit EstimatorReport
from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(visits_X, y, test_size=0.2, random_state=42)
hub_model = clone(model)
hub_model.fit(X_tr, y_tr)
hub_report = skore.evaluate(hub_model, X_te, y_te, splitter="prefit")
project.put("10_patient_features", hub_report)

# %%  Submission CSV — write if CV gain > fold std
gain = -delta
if gain > std_rmse:
    print(f"\nGain {gain:.4f} > fold std {std_rmse:.4f} — writing submission CSV.")
    X_test_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_test.csv")
    sample_sub = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")
    # Keep patient_id for transformer, drop Index
    X_test_in = X_test_raw.drop(columns=["Index"], errors="ignore")

    model_full = Pipeline([
        ("patient_features", PatientFeatureTransformer()),
        ("tabular", tabular_pipeline("regressor").set_params(
            tablevectorizer__high_cardinality__random_state=0,
            histgradientboostingregressor__random_state=0,
        )),
    ])
    model_full.fit(visits_X, y)
    preds = model_full.predict(X_test_in)
    sub = sample_sub.copy()
    sub["target"] = preds
    out_path = PROJECT_ROOT / "submissions" / "10_patient_features.csv"
    sub.to_csv(out_path, index=False)
    print(f"Submission saved to {out_path}")
else:
    print(f"\nGain {gain:.4f} ≤ fold std {std_rmse:.4f} — no submission CSV.")
