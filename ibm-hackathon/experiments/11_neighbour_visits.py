# %% [markdown]
# # 11_neighbour_visits — Lag/lead off/on, visit rank, time gaps
#
# Adds local sequence context: previous/next off and on values per patient
# (sorted by age), time gaps to neighbours, visit rank, time since first visit.
# Builds on the exp-10 patient-feature transformer.
#
# **Design note:** journal/11_neighbour_visits.md
# **Baseline:** 10_patient_features — GroupKFold(5) RMSE 4.8179 ± 0.1007

# %%
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from skrub import tabular_pipeline

import skore

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# %%  Shared feature helpers (from exp 09 / 10)
MISSING_FLAG_COLS = ["on", "off", "ledd", "time_since_intake_on", "time_since_intake_off"]


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["time_since_diagnosis"] = df["age"] - df["age_at_diagnosis"]
    for col in MISSING_FLAG_COLS:
        df[f"{col}_missing"] = df[col].isna().astype(int)
    return df


def _linear_fit_coefs(times: np.ndarray, values: np.ndarray):
    mask = ~np.isnan(values)
    n = mask.sum()
    if n == 0: return np.nan, 0.0
    if n == 1: return float(values[mask][0]), 0.0
    t, v = times[mask], values[mask]
    if np.ptp(t) < 1e-10: return float(np.mean(v)), 0.0
    try:
        A = np.column_stack([np.ones_like(t), t])
        coefs, _, _, _ = np.linalg.lstsq(A, v, rcond=None)
        return float(coefs[0]), float(coefs[1])
    except np.linalg.LinAlgError:
        return float(np.mean(v)), 0.0


def add_patient_features(X: pd.DataFrame, patient_ids: pd.Series) -> pd.DataFrame:
    X = X.copy().reset_index(drop=True)
    X["_pid"] = patient_ids.values
    scalar_rows = []
    fit_cols = {col: np.full(len(X), np.nan)
                for col in ["pt_off_fit_at_visit", "pt_on_fit_at_visit"]}
    for pid, grp in X.groupby("_pid", sort=False):
        pos = grp.index
        t = grp["time_since_diagnosis"].values
        row = {"_pid": pid, "pt_visit_count": len(grp)}
        for col in ["off", "on"]:
            v = grp[col].values
            finite = v[~np.isnan(v)]
            row[f"pt_{col}_mean"]      = np.nanmean(v) if len(finite) else np.nan
            row[f"pt_{col}_median"]    = np.nanmedian(v) if len(finite) else np.nan
            row[f"pt_{col}_min"]       = np.nanmin(v) if len(finite) else np.nan
            row[f"pt_{col}_max"]       = np.nanmax(v) if len(finite) else np.nan
            row[f"pt_{col}_std"]       = np.nanstd(v) if len(finite) >= 2 else np.nan
            row[f"pt_{col}_n"]         = len(finite)
            intercept, slope = _linear_fit_coefs(t, v)
            row[f"pt_{col}_intercept"] = intercept
            row[f"pt_{col}_slope"]     = slope
            if not np.isnan(intercept):
                fit_cols[f"pt_{col}_fit_at_visit"][pos] = intercept + slope * t
        scalar_rows.append(row)
    pat_df = pd.DataFrame(scalar_rows).set_index("_pid")
    X = X.join(pat_df, on="_pid")
    for col_name, arr in fit_cols.items():
        X[col_name] = arr
    return X.drop(columns=["_pid"])


def add_neighbour_features(X: pd.DataFrame, patient_ids: pd.Series) -> pd.DataFrame:
    """Add lag/lead off/on, visit rank, time gaps. Sort by age within each patient."""
    X = X.copy().reset_index(drop=True)
    X["_pid"] = patient_ids.values

    # Allocate output arrays
    out = {
        "prev_off":               np.full(len(X), np.nan),
        "prev_on":                np.full(len(X), np.nan),
        "next_off":               np.full(len(X), np.nan),
        "next_on":                np.full(len(X), np.nan),
        "prev_age_gap":           np.full(len(X), np.nan),
        "next_age_gap":           np.full(len(X), np.nan),
        "visit_rank":             np.full(len(X), np.nan),
        "time_since_first_visit": np.full(len(X), np.nan),
    }

    for pid, grp in X.groupby("_pid", sort=False):
        # Sort visits by age within this patient
        order = grp["age"].argsort()
        sorted_pos = grp.index[order]
        ages = grp["age"].values[order]
        offs = grp["off"].values[order]
        ons  = grp["on"].values[order]
        n = len(sorted_pos)

        first_age = ages[0]
        for i, pos in enumerate(sorted_pos):
            out["visit_rank"][pos]             = i + 1
            out["time_since_first_visit"][pos] = ages[i] - first_age
            if i > 0:
                out["prev_off"][pos]       = offs[i - 1]
                out["prev_on"][pos]        = ons[i - 1]
                out["prev_age_gap"][pos]   = ages[i] - ages[i - 1]
            if i < n - 1:
                out["next_off"][pos]       = offs[i + 1]
                out["next_on"][pos]        = ons[i + 1]
                out["next_age_gap"][pos]   = ages[i + 1] - ages[i]

    for col, arr in out.items():
        X[col] = arr

    return X.drop(columns=["_pid"])


class PatientAndNeighbourTransformer(BaseEstimator, TransformerMixin):
    """Transformer: patient aggregates + neighbour visits. patient_id must be a column."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        pid = X["patient_id"]
        X_feat = X.drop(columns=["patient_id"])
        X_feat = base_features(X_feat)
        X_feat = add_patient_features(X_feat, pid)
        X_feat = add_neighbour_features(X_feat, pid)
        return X_feat


# %%  Load data
X_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
y_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv")
visits = X_train_raw.merge(y_train_raw, on="Index")

visits_X = visits.drop(columns=["Index", "target"])   # keep patient_id
y = visits["target"]
groups = visits["patient_id"]

# %%  Build model
inner_model = tabular_pipeline("regressor").set_params(
    tablevectorizer__high_cardinality__random_state=0,
    histgradientboostingregressor__random_state=0,
)
model = Pipeline([
    ("features", PatientAndNeighbourTransformer()),
    ("tabular",  inner_model),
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
std_rmse  = fold_vals.std()
baseline_mean = 4.8179
baseline_std  = 0.1007
delta = mean_rmse - baseline_mean

print(f"\n{'='*60}")
print(f"[11_neighbour_visits] GroupKFold(5) RMSE")
print(f"{'='*60}")
print(f"  This run : {mean_rmse:.4f} ± {std_rmse:.4f}")
print(f"  Baseline  : {baseline_mean:.4f} ± {baseline_std:.4f}  (10_patient_features)")
print(f"  Delta     : {delta:+.4f}  ({'improvement' if delta < 0 else 'degradation'})")
print(f"{'='*60}")

# %%  Push to Skore Hub (bare HGBR on numeric features for serialization)
cfg = json.loads((PROJECT_ROOT / ".skore").read_text())
os.environ["SKORE_HUB_API_KEY"] = cfg["api_key"]
os.environ["SKORE_HUB_URI"] = cfg["hub_url"]
import skore as _skore
_skore.login()
from skore import Project
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])

visits_feat = PatientAndNeighbourTransformer().transform(visits_X)
STRING_COLS = ["cohort", "gene", "rater_id"]
visits_numeric = visits_feat.drop(columns=STRING_COLS, errors="ignore")
hub_model = HistGradientBoostingRegressor(random_state=0)
hub_report = skore.evaluate(hub_model, visits_numeric, y)
project.put("11_neighbour_visits", hub_report)

# %%  Submission CSV — write if CV gain > fold std
gain = -delta
if gain > std_rmse:
    print(f"\nGain {gain:.4f} > fold std {std_rmse:.4f} — writing submission CSV.")
    X_test_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_test.csv")
    sample_sub = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")
    X_test_in = X_test_raw.drop(columns=["Index"], errors="ignore")
    model_full = Pipeline([
        ("features", PatientAndNeighbourTransformer()),
        ("tabular",  tabular_pipeline("regressor").set_params(
            tablevectorizer__high_cardinality__random_state=0,
            histgradientboostingregressor__random_state=0,
        )),
    ])
    model_full.fit(visits_X, y)
    preds = model_full.predict(X_test_in)
    sub = sample_sub.copy()
    sub["target"] = preds
    out_path = PROJECT_ROOT / "submissions" / "11_neighbour_visits.csv"
    sub.to_csv(out_path, index=False)
    print(f"Submission saved to {out_path}")
else:
    print(f"\nGain {gain:.4f} ≤ fold std {std_rmse:.4f} — no submission CSV.")
