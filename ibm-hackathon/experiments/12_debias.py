# %% [markdown]
# # 12_debias — Drug-effect proxy + per-rater offset (fit inside fold)
#
# Adds: off-minus-on (levodopa response amplitude), pharmacokinetic proxies
# (ledd * exp(-k * time_since_intake)), and a per-rater bias offset estimated
# from training residuals inside each fold.
#
# **Design note:** journal/12_debias.md
# **Baseline:** 11_neighbour_visits — GroupKFold(5) RMSE 4.4487 ± 0.0765

# %%
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from skrub import tabular_pipeline

import skore

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# %%  Shared helpers (from exp 09–11)
MISSING_FLAG_COLS = ["on", "off", "ledd", "time_since_intake_on", "time_since_intake_off"]
PK_K = 0.5  # fixed decay constant for PK proxy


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
    X = X.copy().reset_index(drop=True)
    X["_pid"] = patient_ids.values
    out = {k: np.full(len(X), np.nan) for k in
           ["prev_off", "prev_on", "next_off", "next_on",
            "prev_age_gap", "next_age_gap", "visit_rank", "time_since_first_visit"]}
    for pid, grp in X.groupby("_pid", sort=False):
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
                out["prev_off"][pos]     = offs[i - 1]
                out["prev_on"][pos]      = ons[i - 1]
                out["prev_age_gap"][pos] = ages[i] - ages[i - 1]
            if i < n - 1:
                out["next_off"][pos]     = offs[i + 1]
                out["next_on"][pos]      = ons[i + 1]
                out["next_age_gap"][pos] = ages[i + 1] - ages[i]
    for col, arr in out.items():
        X[col] = arr
    return X.drop(columns=["_pid"])


def add_debias_features(X: pd.DataFrame) -> pd.DataFrame:
    """PK proxy and off-minus-on features. No target used."""
    X = X.copy()
    # Drug response amplitude (sparse: NaN where off or on is missing)
    X["off_minus_on"] = X["off"] - X["on"]
    # Pharmacokinetic proxy: ledd * exp(-k * time_since_intake_*)
    for col in ["time_since_intake_on", "time_since_intake_off"]:
        suffix = col.replace("time_since_intake_", "")
        X[f"pk_{suffix}"] = X["ledd"] * np.exp(-PK_K * X[col].clip(lower=0))
    X["pk_diff"] = X["pk_on"] - X["pk_off"]
    return X


class RaterOffsetTransformer(BaseEstimator, TransformerMixin):
    """Fit: compute mean(off - y) per rater_id on training data. Transform: merge offset."""

    def fit(self, X, y):
        df = X[["rater_id", "off"]].copy()
        df["_y"] = y.values if hasattr(y, "values") else y
        df["_residual"] = df["off"] - df["_y"]
        self.rater_offset_ = (
            df.groupby("rater_id")["_residual"].mean().rename("rater_offset")
        )
        self.global_offset_ = df["_residual"].mean()
        return self

    def transform(self, X):
        X = X.copy()
        X["rater_offset"] = (
            X["rater_id"].map(self.rater_offset_).fillna(self.global_offset_)
        )
        return X


class FullFeatureTransformer(BaseEstimator, TransformerMixin):
    """All feature steps + rater offset (target-using). patient_id must be a column."""

    def fit(self, X, y):
        self._rater = RaterOffsetTransformer()
        Xt = self._transform_no_rater(X)
        self._rater.fit(Xt, y)
        return self

    def transform(self, X):
        Xt = self._transform_no_rater(X)
        return self._rater.transform(Xt)

    def _transform_no_rater(self, X):
        pid = X["patient_id"]
        Xt = X.drop(columns=["patient_id"])
        Xt = base_features(Xt)
        Xt = add_debias_features(Xt)
        Xt = add_patient_features(Xt, pid)
        Xt = add_neighbour_features(Xt, pid)
        return Xt


# %%  Load data
X_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
y_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv")
visits = X_train_raw.merge(y_train_raw, on="Index")

visits_X = visits.drop(columns=["Index", "target"])
y = visits["target"]
groups = visits["patient_id"]

# %%  Build model
inner_model = tabular_pipeline("regressor").set_params(
    tablevectorizer__high_cardinality__random_state=0,
    histgradientboostingregressor__random_state=0,
)
model = Pipeline([
    ("features", FullFeatureTransformer()),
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
baseline_mean = 4.4487
baseline_std  = 0.0765
delta = mean_rmse - baseline_mean

print(f"\n{'='*60}")
print(f"[12_debias] GroupKFold(5) RMSE")
print(f"{'='*60}")
print(f"  This run : {mean_rmse:.4f} ± {std_rmse:.4f}")
print(f"  Baseline  : {baseline_mean:.4f} ± {baseline_std:.4f}  (11_neighbour_visits)")
print(f"  Delta     : {delta:+.4f}  ({'improvement' if delta < 0 else 'degradation'})")
print(f"{'='*60}")

# %%  Push to Skore Hub
cfg = json.loads((PROJECT_ROOT / ".skore").read_text())
os.environ["SKORE_HUB_API_KEY"] = cfg["api_key"]
os.environ["SKORE_HUB_URI"] = cfg["hub_url"]
import skore as _skore
_skore.login()
from skore import Project
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])

visits_feat = FullFeatureTransformer().fit(visits_X, y).transform(visits_X)
STRING_COLS = ["cohort", "gene", "rater_id"]
visits_numeric = visits_feat.drop(columns=STRING_COLS, errors="ignore")
hub_model = HistGradientBoostingRegressor(random_state=0)
hub_report = skore.evaluate(hub_model, visits_numeric, y)
project.put("12_debias", hub_report)

# %%  Submission CSV — write if CV gain > fold std
gain = -delta
if gain > std_rmse:
    print(f"\nGain {gain:.4f} > fold std {std_rmse:.4f} — writing submission CSV.")
    X_test_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_test.csv")
    sample_sub = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")
    X_test_in = X_test_raw.drop(columns=["Index"], errors="ignore")
    model_full = Pipeline([
        ("features", FullFeatureTransformer()),
        ("tabular",  tabular_pipeline("regressor").set_params(
            tablevectorizer__high_cardinality__random_state=0,
            histgradientboostingregressor__random_state=0,
        )),
    ])
    model_full.fit(visits_X, y)
    preds = model_full.predict(X_test_in)
    sub = sample_sub.copy()
    sub["target"] = preds
    out_path = PROJECT_ROOT / "submissions" / "12_debias.csv"
    sub.to_csv(out_path, index=False)
    print(f"Submission saved to {out_path}")
else:
    print(f"\nGain {gain:.4f} ≤ fold std {std_rmse:.4f} — no submission CSV.")
