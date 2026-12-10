# %% [markdown]
# # 08_final_submission — Step 7: final fit + submission CSV
#
# Fits the corrected 07_dataops model on all 44 590 training visits and
# predicts on X_test (11 013 visits).  Produces a local candidate CSV at
# submissions/07_dataops.csv.  Prepares the skore CrossValidationReport
# from experiment 07 for Hub publication (gated — not put here).
#
# **Model:** same DataOp graph as 07_dataops.py, corrected configuration:
#   TableVectorizer(low_cardinality=ToCategorical(),
#                   high_cardinality=StringEncoder(random_state=0))
#   + HistGradientBoostingRegressor(random_state=0)
# **CV scores (07_dataops corrected run):** mean RMSE 7.5203 ± 0.1157
#   GroupKFold(5) by patient_id.
# **Scope:** local only. No Skore Hub put, no Kaggle submission, no commit/push.

# %%
from pathlib import Path

import numpy as np
import pandas as pd
import skrub
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from skrub import StringEncoder, TableVectorizer, ToCategorical

import skore

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# %%  Load data
X_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
y_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv")
X_test_raw  = pd.read_csv(PROJECT_ROOT / "data" / "X_test.csv")
sample_sub  = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")

visits = X_train_raw.merge(y_train_raw, on="Index")

print(f"Training set : {visits.shape[0]:,} visits, "
      f"{visits['patient_id'].nunique():,} patients")
print(f"Test set     : {X_test_raw.shape[0]:,} visits, "
      f"{X_test_raw['patient_id'].nunique():,} patients")
print(f"Sample sub   : {sample_sub.shape[0]:,} rows, "
      f"columns {list(sample_sub.columns)}")

# %%  Verify X_test has no target column and correct feature set
assert "target" not in X_test_raw.columns, \
    "X_test contains 'target' — should not happen with competition data."

DROPPED_COLS = ["Index", "patient_id", "target"]
FEATURE_COLS = [c for c in visits.columns if c not in DROPPED_COLS]
test_feature_cols = [c for c in X_test_raw.columns if c not in ["Index", "patient_id"]]

assert set(FEATURE_COLS) == set(test_feature_cols), (
    f"Feature set mismatch between train and test.\n"
    f"  Train-only: {set(FEATURE_COLS) - set(test_feature_cols)}\n"
    f"  Test-only : {set(test_feature_cols) - set(FEATURE_COLS)}"
)
print(f"\nFeature columns ({len(FEATURE_COLS)}): {FEATURE_COLS}")
print("Feature set: train == test. OK.")

# %%  Build the DataOp graph — identical to 07_dataops.py (corrected)
#
# GroupKFold baked into the graph for reproducible CV. mark_as_X ensures
# the same node that feeds X_op also provides the groups used for splitting.

data   = skrub.var("visits", visits)
groups = data["patient_id"]

# errors="ignore" makes the drop a no-op for columns absent at predict time.
# At train time: drops Index, patient_id, target (all present).
# At test time : drops Index and patient_id; "target" is absent in X_test,
#               so errors="ignore" prevents a KeyError without touching X_op.
X_op = data.drop(columns=DROPPED_COLS, errors="ignore").skb.mark_as_X(
    cv=GroupKFold(n_splits=5),
    split_kwargs={"groups": groups},
)
y_op = data["target"].skb.mark_as_y()

tv = TableVectorizer(
    low_cardinality=ToCategorical(),
    high_cardinality=StringEncoder(random_state=0),
)

pred = (
    X_op
    .skb.apply(tv)
    .skb.apply(HistGradientBoostingRegressor(random_state=0), y=y_op)
)

# %%  Confirm feature matrix before fit (blocking checks)
preview_cols = list(X_op.skb.preview().columns)
assert "Index" not in preview_cols, \
    "Index found in X_op — row-id leakage, aborting."
assert "patient_id" not in preview_cols, \
    "patient_id found in X_op — group-id leakage, aborting."
assert "target" not in preview_cols, \
    "target found in X_op — target leakage, aborting."
print(f"\nX_op preview cols ({len(preview_cols)}): {preview_cols}")
print("No identifiers or target in feature matrix. OK.")

# %%  Re-evaluate via skore (CV report — same graph, same data)
#
# This run produces the CrossValidationReport that would be put to Hub.
# project.put accepts EstimatorReport | CrossValidationReport; the DataOps
# path returns CrossValidationReport, which is accepted.
# ComparisonReport (multi-model dict) is NOT accepted by project.put.
#
# The report key proposed for Hub publication: "07_dataops"
# (names the CV experiment whose scores back this submission).

print("\nRunning skore.evaluate (GroupKFold-5) for the Hub report...")
cv_report = skore.evaluate(pred, data={"visits": visits})
cv_report  # noqa: B018

# %%  Extract and display CV scores for the record
rmse_raw = cv_report.metrics.get("rmse", aggregate=None)
print("\n--- Per-fold RMSE (this run) ---")
print(rmse_raw.to_string())

N_SPLITS = 5
fold_labels = [f"Split #{i}" for i in range(N_SPLITS)]
rmse_vals = np.array([
    float(rmse_raw.loc["RMSE", ("SkrubLearner", fold_labels[i])])
    for i in range(N_SPLITS)
])
mean_rmse = rmse_vals.mean()
std_rmse  = rmse_vals.std()

# Reference: corrected 07_dataops run
ref_07 = np.array([7.568018, 7.652274, 7.361026, 7.406007, 7.614364])
deltas  = rmse_vals - ref_07

print(f"\n{'='*66}")
print("[08] CV RMSE vs corrected 07_dataops reference")
print(f"{'='*66}")
hdr = f"{'Fold':>4}  {'07_ref':>10}  {'this run':>10}  {'delta':>10}"
print(hdr)
print("-" * len(hdr))
for i in range(N_SPLITS):
    print(f"{i:>4}  {ref_07[i]:>10.4f}  {rmse_vals[i]:>10.4f}  {deltas[i]:>+10.4f}")
print("-" * len(hdr))
print(f"{'mean':>4}  {ref_07.mean():>10.4f}  {mean_rmse:>10.4f}  {deltas.mean():>+10.4f}")
print(f"{'std':>4}  {ref_07.std():>10.4f}  {std_rmse:>10.4f}")
print(f"{'='*66}")

# %%  Final fit on all training data via make_learner
#
# make_learner() freezes the DataOp graph into a SkrubLearner.
# fit() and predict() take an environment dict {"visits": <DataFrame>}
# because the input was declared as a named skrub.var("visits", …).

print("\nFitting SkrubLearner on all 44 590 training visits...")
learner = pred.skb.make_learner()
learner.fit({"visits": visits})
print("Fit complete.")

# %%  Predict on X_test
#
# X_test has no target column (verified above). The DataOp graph's drop step
# removes "Index" and "patient_id" inside the graph; X_test is passed with
# those columns present so the graph can apply the same drop.

print("\nPredicting on X_test (11 013 visits)...")
y_pred = learner.predict({"visits": X_test_raw})
print(f"Predictions shape: {y_pred.shape}")
print(f"Predictions dtype: {y_pred.dtype}")
print(f"Sample (first 5): {y_pred[:5]}")

# %%  CSV checks
#
# Build submission DataFrame, then run all validity checks before writing.

submission = X_test_raw[["Index"]].copy()
submission["target"] = y_pred

print(f"\n{'='*60}")
print("[08] Submission CSV checks")
print(f"{'='*60}")

# 1. Columns are exactly Index, target — in that order
assert list(submission.columns) == ["Index", "target"], \
    f"Column order wrong: {list(submission.columns)}"
print("  [OK] Columns: Index, target (correct order)")

# 2. Row count matches X_test and sample_submission
assert len(submission) == len(X_test_raw), \
    f"Row count {len(submission)} != X_test {len(X_test_raw)}"
assert len(submission) == len(sample_sub), \
    f"Row count {len(submission)} != sample_submission {len(sample_sub)}"
print(f"  [OK] Row count: {len(submission):,} (== X_test == sample_submission)")

# 3. No duplicate Index values
n_dup = submission["Index"].duplicated().sum()
assert n_dup == 0, f"Duplicate Index values: {n_dup}"
print(f"  [OK] No duplicate Index values")

# 4. No missing Index values
n_null_idx = submission["Index"].isna().sum()
assert n_null_idx == 0, f"Missing Index values: {n_null_idx}"
print(f"  [OK] No missing Index values")

# 5. All predictions are finite (no NaN, no Inf)
n_non_finite = (~np.isfinite(submission["target"])).sum()
assert n_non_finite == 0, f"Non-finite predictions: {n_non_finite}"
print(f"  [OK] All {len(submission):,} predictions are finite")

# 6. Index set matches X_test exactly
assert set(submission["Index"]) == set(X_test_raw["Index"]), \
    "Index set in submission differs from X_test"
print(f"  [OK] Index set matches X_test exactly")

# 7. Row order matches sample_submission (same Index sequence)
order_match = list(submission["Index"]) == list(sample_sub["Index"])
assert order_match, "Row order differs from sample_submission"
print(f"  [OK] Row order matches sample_submission")

# 8. Prediction range sanity (target in training: mean 37.5, std 16.5)
p_min, p_max = submission["target"].min(), submission["target"].max()
p_mean, p_std = submission["target"].mean(), submission["target"].std()
print(f"\n  Prediction stats: min={p_min:.2f}, max={p_max:.2f}, "
      f"mean={p_mean:.2f}, std={p_std:.2f}")
# Soft check — warn if predictions are wildly outside training range
train_mean = float(visits["target"].mean())
train_std  = float(visits["target"].std())
if not (train_mean - 5*train_std < p_min and p_max < train_mean + 5*train_std):
    print("  [WARN] Some predictions are far outside the training target range.")
else:
    print(f"  [OK] Predictions within +/-5 std of training mean "
          f"({train_mean:.1f} +/- {train_std:.1f})")

print(f"\n{'='*60}")
print("All checks passed.")
print(f"{'='*60}")

# %%  Write CSV
submissions_dir = PROJECT_ROOT / "submissions"
submissions_dir.mkdir(exist_ok=True)
out_path = submissions_dir / "07_dataops.csv"
submission.to_csv(out_path, index=False)
print(f"\nCSV written: {out_path.relative_to(PROJECT_ROOT)}")
print(f"  Shape: {submission.shape}")
print(f"  Head:\n{submission.head(3).to_string(index=False)}")

# %%  Skore Hub report note (gated — not put here)
#
# To publish: project.put("07_dataops", cv_report)
# project.put accepts EstimatorReport | CrossValidationReport.
# cv_report is a CrossValidationReport (DataOps evaluate always returns one).
# ComparisonReport (multi-model dict) is not accepted by project.put.
#
# The report key "07_dataops" names the CV experiment backing this submission:
#   - CV method: GroupKFold(5) by patient_id (baked into the DataOp graph)
#   - CV RMSE: 7.5203 ± 0.1157 (corrected run, ToCategorical aligned)
#   - Final model: same graph, fit on all 44 590 training visits
#   - Submission CSV: submissions/07_dataops.csv
#
# Publication and Kaggle submission require separate approval.
print("\n[GATED] Skore Hub report not published. Key would be: '07_dataops'")
print("[GATED] Kaggle submission not uploaded.")
