# %% [markdown]
# # 07_dataops — skrub DataOps: GroupKFold baked into the graph
#
# Step 6 of the Day 2 guide: express the tabular_pipeline model as a skrub
# DataOp graph so that patient_id groups and GroupKFold are bound to the
# feature node — making split/feature misalignment structurally impossible.
#
# **Design note:** journal/07_dataops.md
# **Leakage fix vs guide example:** the guide drops only "target", leaving
#   Index and patient_id in X. This script drops all three identifiers.
# **Scope:** local evaluation only. No Skore Hub put, no submission CSV.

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

visits = X_train_raw.merge(y_train_raw, on="Index")

y = visits["target"]
groups_series = visits["patient_id"]

n_patients = groups_series.nunique()
print(f"Dataset : {visits.shape[0]:,} visits, {n_patients:,} patients")
print(f"All columns: {list(visits.columns)}")

# %%  Columns check: what goes into X, what stays out
DROPPED_COLS = ["Index", "patient_id", "target"]
FEATURE_COLS = [c for c in visits.columns if c not in DROPPED_COLS]
print(f"\nDropped (identifiers + target): {DROPPED_COLS}")
print(f"Feature columns ({len(FEATURE_COLS)}): {FEATURE_COLS}")
print("\nNote: Index excluded (not clinical); patient_id used only for")
print("GroupKFold groups, extracted from the graph before the drop.")

# %%  Build the DataOp graph
#
# 1. data is a named input — at predict time we substitute a test table.
# 2. groups is derived from data["patient_id"] BEFORE the drop.
# 3. X_op drops the three non-feature columns; mark_as_X bakes the split.
# 4. y_op marks the target column.
# 5. pred chains TableVectorizer then HGBR, both with random_state=0.
#
# TableVectorizer is configured to match tabular_pipeline("regressor") exactly:
#   - low_cardinality=ToCategorical()  (tabular_pipeline default; plain
#     TableVectorizer() would use OneHotEncoder — different encoder)
#   - high_cardinality=StringEncoder(random_state=0)
#   - cardinality_threshold=40  (default, same in both)
#   - same HGBR random_state=0
#   - same GroupKFold(n_splits=5) on patient_id

data = skrub.var("visits", visits)
groups = data["patient_id"]

X_op = data.drop(columns=DROPPED_COLS).skb.mark_as_X(
    cv=GroupKFold(n_splits=5),
    split_kwargs={"groups": groups},
)
y_op = data["target"].skb.mark_as_y()

# TableVectorizer configured to mirror tabular_pipeline("regressor"):
#   - low_cardinality=ToCategorical() so cohort (2 unique) and gene (4 unique)
#     become pandas category dtype fed to HGBR's native categorical support,
#     exactly as in 06_tabular_pipeline.  The default TableVectorizer() uses
#     OneHotEncoder for low-cardinality columns — a different encoding.
#   - high_cardinality=StringEncoder(random_state=0) for rater_id (50 unique,
#     above cardinality_threshold=40).
tv = TableVectorizer(
    low_cardinality=ToCategorical(),
    high_cardinality=StringEncoder(random_state=0),
)

pred = (
    X_op
    .skb.apply(tv)
    .skb.apply(HistGradientBoostingRegressor(random_state=0), y=y_op)
)

print("\n=== DataOp graph ===")
preview_cols = list(X_op.skb.preview().columns)
print(f"X_op feature columns ({len(preview_cols)}): {preview_cols}")
assert "Index" not in preview_cols, \
    "Index found in X_op — row-id leakage, aborting."
assert "patient_id" not in preview_cols, \
    "patient_id found in X_op — group-id leakage, aborting."
assert "target" not in preview_cols, \
    "target found in X_op — target leakage, aborting."
print("  -> No identifiers or target in feature matrix. OK.")

# %%  Evaluate — skore reads cv/groups from the DataOp graph
report = skore.evaluate(pred, data={"visits": visits})
report  # noqa: B018

print(f"\nReport type: {type(report).__name__}")
print(f"Splitter from graph: {report.splitter}")

# %%  Per-fold overlap check from report.split_indices
print(f"\n{'='*66}")
print("[07_dataops] Fold verification")
print(f"{'='*66}")
print(f"{'Fold':>4}  {'train':>9}  {'val':>7}  {'overlap':>8}")
print("-" * 36)
all_clean = True
for i, (tr_idx, val_idx) in enumerate(report.split_indices):
    tr_pts = set(visits.iloc[tr_idx]["patient_id"])
    val_pts = set(visits.iloc[val_idx]["patient_id"])
    overlap = tr_pts & val_pts
    clean = len(overlap) == 0
    if not clean:
        all_clean = False
    print(f"{i:>4}  {len(tr_idx):>9,}  {len(val_idx):>7,}  "
          f"{'OK' if clean else f'FAIL({len(overlap)})'!r:>8}")
print(f"\nPatient-overlap check: {'ALL FOLDS CLEAN' if all_clean else 'FAILURES'}")
assert all_clean, "Patient overlap in DataOps folds — aborting."

# %%  Compare split_indices with 06_tabular_pipeline's precomputed splits
#
# GroupKFold is deterministic (no shuffle). If visits has the same row order
# as in 06, the fold index arrays must be identical — same rows, same groups,
# same n_splits.  Order is also checked (not just set equality) because skore
# uses the index arrays positionally when slicing the data.
cv_splits_reference = list(
    GroupKFold(n_splits=5).split(
        visits.drop(columns=DROPPED_COLS),
        y,
        groups=groups_series,
    )
)

N_SPLITS = 5
fold_labels_06 = [f"Split #{i}" for i in range(N_SPLITS)]

assert len(list(report.split_indices)) == N_SPLITS, \
    f"Expected {N_SPLITS} folds from DataOps report, got {len(list(report.split_indices))}"

for i, ((tr_07, val_07), (tr_06, val_06)) in enumerate(
    zip(report.split_indices, cv_splits_reference)
):
    # Check both membership and order
    order_match = (
        np.array_equal(tr_07, tr_06) and np.array_equal(val_07, val_06)
    )
    print(f"  Fold {i}: index arrays (order-sensitive) match 06 -> {order_match}")
    assert order_match, (
        f"Fold {i} index arrays differ from 06_tabular_pipeline — "
        "preprocessing mismatch or row-order change, aborting."
    )

print(f"\nAll {N_SPLITS} fold index arrays (order-sensitive) identical to 06_tabular_pipeline: OK")

# %%  Per-fold RMSE from DataOp report
rmse_raw_07 = report.metrics.get("rmse", aggregate=None)
print("\n--- Per-fold RMSE (DataOps, raw) ---")
print(rmse_raw_07.to_string())

# %%  Summary: DataOps vs 06_tabular_pipeline
#
# Reference values from 06_tabular_pipeline (fixed random_state=0)
rmse_06 = np.array([7.568853, 7.660985, 7.375975, 7.436854, 7.618828])
# Note: these are the values from the final run of 06_tabular_pipeline.

fold_labels_07 = [f"Split #{i}" for i in range(N_SPLITS)]
rmse_07 = np.array([
    float(rmse_raw_07.loc["RMSE", ("SkrubLearner", fold_labels_07[i])])
    for i in range(N_SPLITS)
])

mean_07 = rmse_07.mean()
std_07  = rmse_07.std()
mean_06 = rmse_06.mean()

paired_deltas = rmse_07 - rmse_06
mean_delta = paired_deltas.mean()
std_delta  = paired_deltas.std()

print(f"\n{'='*72}")
print(f"[07_dataops] Comparison: DataOps vs 06_tabular_pipeline")
print(f"{'='*72}")
hdr = f"{'Fold':>4}  {'06_tabular':>12}  {'07_dataops':>12}  {'Delta (07-06)':>14}"
print(hdr)
print("-" * len(hdr))
for i in range(N_SPLITS):
    print(f"{i:>4}  {rmse_06[i]:>12.4f}  {rmse_07[i]:>12.4f}  {paired_deltas[i]:>+14.4f}")
print("-" * len(hdr))
print(f"{'mean':>4}  {mean_06:>12.4f}  {mean_07:>12.4f}  {mean_delta:>+14.4f}")
print(f"{'std':>4}  {rmse_06.std():>12.4f}  {std_07:>12.4f}")
print(f"{'='*72}")

print(f"\nDataOps mean RMSE   : {mean_07:.6f} +/- {std_07:.6f}")
print(f"06_tabular mean RMSE: {mean_06:.6f}")
print(f"Mean paired delta   : {mean_delta:+.6f}  (std of deltas: {std_delta:.4f})")

if abs(mean_delta) < 0.05:
    print("\nScores are consistent with 06_tabular_pipeline (mean delta < 0.05).")
else:
    print("\nScores differ from 06_tabular_pipeline. Check configuration.")

# %%  Fit and predict times
print(f"\n{'='*66}")
print("[07_dataops] Timings (mean +/- std across folds)")
print(f"{'='*66}")
try:
    ft = report.metrics.fit_time()
    pt = report.metrics.predict_time()
    print("Fit time (s):")
    print(ft.to_string())
    print("\nPredict time (s):")
    print(pt.to_string())
except Exception as e:
    print(f"  {e}")
    try:
        print(report.metrics.timings().to_string())
    except Exception as e2:
        print(f"  Fallback failed: {e2}")
print(f"{'='*66}")
