# %% [markdown]
# # 13_two_stage — Stage-1 HGBR OOF → Stage-2 per-patient linear smoother
#
# Stage 1: produce out-of-fold predictions with GroupKFold(3) inside each outer fold.
# Stage 2: fit a per-patient linear smoother (oof_pred ~ time_since_diagnosis).
# Outer evaluation: GroupKFold(5). No cross-fold OOF leakage.
#
# **Design note:** journal/13_two_stage.md
# **Baseline:** 12_debias — GroupKFold(5) RMSE 4.4183 ± 0.0760

# %%
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from skrub import tabular_pipeline

import skore

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# %%  Shared helpers (from exp 09–12, inlined)
MISSING_FLAG_COLS = ["on", "off", "ledd", "time_since_intake_on", "time_since_intake_off"]
PK_K = 0.5


def base_features(df):
    df = df.copy()
    df["time_since_diagnosis"] = df["age"] - df["age_at_diagnosis"]
    for col in MISSING_FLAG_COLS:
        df[f"{col}_missing"] = df[col].isna().astype(int)
    return df


def _linear_fit_coefs(times, values):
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


def add_patient_features(X, patient_ids):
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


def add_neighbour_features(X, patient_ids):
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


def add_debias_features(X):
    X = X.copy()
    X["off_minus_on"] = X["off"] - X["on"]
    for col in ["time_since_intake_on", "time_since_intake_off"]:
        suffix = col.replace("time_since_intake_", "")
        X[f"pk_{suffix}"] = X["ledd"] * np.exp(-PK_K * X[col].clip(lower=0))
    X["pk_diff"] = X["pk_on"] - X["pk_off"]
    return X


class RaterOffsetTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y):
        df = X[["rater_id", "off"]].copy()
        df["_y"] = y.values if hasattr(y, "values") else y
        df["_residual"] = df["off"] - df["_y"]
        self.rater_offset_ = df.groupby("rater_id")["_residual"].mean().rename("rater_offset")
        self.global_offset_ = df["_residual"].mean()
        return self

    def transform(self, X):
        X = X.copy()
        X["rater_offset"] = X["rater_id"].map(self.rater_offset_).fillna(self.global_offset_)
        return X


class FullFeatureTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y):
        self._rater = RaterOffsetTransformer()
        Xt = self._transform_no_rater(X)
        self._rater.fit(Xt, y)
        return self

    def transform(self, X):
        return self._rater.transform(self._transform_no_rater(X))

    def _transform_no_rater(self, X):
        pid = X["patient_id"]
        Xt = X.drop(columns=["patient_id"])
        Xt = base_features(Xt)
        Xt = add_debias_features(Xt)
        Xt = add_patient_features(Xt, pid)
        Xt = add_neighbour_features(Xt, pid)
        return Xt


# %%  Per-patient linear smoother
def _smooth_patient_predictions(preds: np.ndarray, tsd: np.ndarray, pids: np.ndarray) -> np.ndarray:
    """Fit line(pred ~ tsd) per patient; fall back to patient mean when fit is degenerate."""
    out = preds.copy()
    for pid in np.unique(pids):
        mask = pids == pid
        t = tsd[mask]
        v = preds[mask]
        # Use only rows where both t and v are finite
        finite = np.isfinite(t) & np.isfinite(v)
        if finite.sum() == 0:
            # No finite data — leave as-is
            continue
        t_f, v_f = t[finite], v[finite]
        intercept, slope = _linear_fit_coefs(t_f, v_f)
        if np.isnan(intercept):
            # Degenerate — use mean of valid predictions
            out[mask] = np.where(np.isfinite(v), v, np.nanmean(v_f))
        else:
            smoothed = intercept + slope * t
            # Where t is NaN, keep original prediction
            out[mask] = np.where(np.isfinite(t), smoothed, v)
    return out


class TwoStageRegressor(BaseEstimator, RegressorMixin):
    """
    Stage 1: feature pipeline + HGBR, evaluated with inner GroupKFold to get OOF preds.
    Stage 2: per-patient linear smoother applied to OOF predictions.
    At test time: stage-1 is fit on all training data, stage-2 smooths those predictions
    per test patient (using test data's own time_since_diagnosis).
    """

    def __init__(self, stage1_pipeline, n_inner_splits=3):
        self.stage1_pipeline = stage1_pipeline
        self.n_inner_splits = n_inner_splits

    def fit(self, X, y, groups=None):
        # Must have patient_id for inner GroupKFold
        if groups is None:
            groups = X["patient_id"].values
        gkf = GroupKFold(n_splits=self.n_inner_splits)

        # Produce OOF predictions
        oof = np.zeros(len(y))
        for tr_idx, val_idx in gkf.split(X, y, groups=groups):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr = (y.iloc[tr_idx] if hasattr(y, "iloc") else y[tr_idx])
            pipe = clone(self.stage1_pipeline)
            pipe.fit(X_tr, y_tr)
            oof[val_idx] = pipe.predict(X_val)

        # Compute time_since_diagnosis for smoothing
        tsd = (X["age"] - X["age_at_diagnosis"]).values
        pids = X["patient_id"].values

        # Smooth OOF predictions per patient
        self.oof_smoothed_ = _smooth_patient_predictions(oof, tsd, pids)

        # Fit stage-1 on all training data
        self.stage1_ = clone(self.stage1_pipeline)
        self.stage1_.fit(X, y)

        return self

    def predict(self, X):
        preds = self.stage1_.predict(X)
        tsd = (X["age"] - X["age_at_diagnosis"]).values
        pids = X["patient_id"].values
        return _smooth_patient_predictions(preds, tsd, pids)


# %%  Load data
X_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
y_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv")
visits = X_train_raw.merge(y_train_raw, on="Index")

visits_X = visits.drop(columns=["Index", "target"])
y = visits["target"]
groups = visits["patient_id"]

# %%  Stage-1 pipeline (from exp 12)
stage1_pipe = Pipeline([
    ("features", FullFeatureTransformer()),
    ("tabular",  tabular_pipeline("regressor").set_params(
        tablevectorizer__high_cardinality__random_state=0,
        histgradientboostingregressor__random_state=0,
    )),
])

model = TwoStageRegressor(stage1_pipeline=stage1_pipe, n_inner_splits=3)

# %%  Outer GroupKFold(5) evaluation — manual loop (skore.evaluate can't pass groups= to fit)
N_SPLITS = 5
gkf_outer = GroupKFold(n_splits=N_SPLITS)
fold_rmses = []

print("Running outer GroupKFold(5)...")
for fold_idx, (tr_idx, val_idx) in enumerate(gkf_outer.split(visits_X, y, groups=groups)):
    X_tr, X_val = visits_X.iloc[tr_idx], visits_X.iloc[val_idx]
    y_tr = y.iloc[tr_idx]
    y_val = y.iloc[val_idx]
    g_tr  = groups.iloc[tr_idx]

    m = clone(model)
    m.fit(X_tr, y_tr, groups=g_tr)
    preds = m.predict(X_val)
    rmse = np.sqrt(np.mean((y_val.values - preds) ** 2))
    fold_rmses.append(rmse)
    print(f"  Fold {fold_idx}: RMSE = {rmse:.4f}")

fold_vals = np.array(fold_rmses)
mean_rmse = fold_vals.mean()
std_rmse  = fold_vals.std()
baseline_mean = 4.4183
baseline_std  = 0.0760
delta = mean_rmse - baseline_mean

print(f"\n{'='*60}")
print(f"[13_two_stage] GroupKFold(5) RMSE")
print(f"{'='*60}")
print(f"  This run : {mean_rmse:.4f} ± {std_rmse:.4f}")
print(f"  Baseline  : {baseline_mean:.4f} ± {baseline_std:.4f}  (12_debias)")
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

# Use stage-1 only on numeric features for Hub push
feat_tr = FullFeatureTransformer().fit(visits_X, y).transform(visits_X)
STRING_COLS = ["cohort", "gene", "rater_id"]
visits_numeric = feat_tr.drop(columns=STRING_COLS, errors="ignore")
hub_model = HistGradientBoostingRegressor(random_state=0)
hub_report = skore.evaluate(hub_model, visits_numeric, y)
project.put("13_two_stage", hub_report)

# %%  Submission CSV — write if CV gain > fold std
gain = -delta
if gain > std_rmse:
    print(f"\nGain {gain:.4f} > fold std {std_rmse:.4f} — writing submission CSV.")
    X_test_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_test.csv")
    sample_sub = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")
    X_test_in = X_test_raw.drop(columns=["Index"], errors="ignore")
    model_full = clone(model)
    model_full.fit(visits_X, y, groups=groups.values)
    preds = model_full.predict(X_test_in)
    sub = sample_sub.copy()
    sub["target"] = preds
    out_path = PROJECT_ROOT / "submissions" / "13_two_stage.csv"
    sub.to_csv(out_path, index=False)
    print(f"Submission saved to {out_path}")
else:
    print(f"\nGain {gain:.4f} ≤ fold std {std_rmse:.4f} — no submission CSV.")
