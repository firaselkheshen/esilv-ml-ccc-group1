# 08_final_submission

## Question / hypothesis

Does the 07_dataops model (corrected configuration, `ToCategorical` for
low-cardinality columns) fit successfully on the full 44 590-visit training set
and produce a valid submission CSV for X_test?

## Motivation

- **Sourcing strategy:** lab-guide (docs/DAY2.md § 7 — direct next step)
- **Source(s):**
  - Day 2 guide step 7: fit the chosen model on all training visits, predict on
    `X_test`, write the submission CSV, and put the CV report to Hub.
- **Why this matters:** GroupKFold CV (07_dataops) shows the model generalises
  across held-out patient groups.  The final fit uses all available data; the
  DataOps graph guarantees the same drop/encode/fit steps apply at predict time
  without a separate alignment step.

## Method

- **Files touched:** `experiments/08_final_submission.py` only. All prior
  experiments are untouched.
- **Model:** identical DataOp graph to 07_dataops (corrected):
  ```python
  data   = skrub.var("visits", visits)
  groups = data["patient_id"]
  X_op   = data.drop(columns=["Index", "patient_id", "target"],
                     errors="ignore").skb.mark_as_X(
               cv=GroupKFold(n_splits=5),
               split_kwargs={"groups": groups},
           )
  y_op   = data["target"].skb.mark_as_y()
  tv     = TableVectorizer(
               low_cardinality=ToCategorical(),
               high_cardinality=StringEncoder(random_state=0),
           )
  pred   = X_op.skb.apply(tv).skb.apply(
               HistGradientBoostingRegressor(random_state=0), y=y_op
           )
  ```
  `errors="ignore"` in `drop` is required: at predict time X_test has no
  `target` column; without it the graph raises `KeyError: ['target']`.
- **CV re-evaluation:** `skore.evaluate(pred, data={"visits": visits})` run
  again to produce the `CrossValidationReport` that would be put to Hub.
  `project.put` accepts `EstimatorReport | CrossValidationReport`; the DataOps
  evaluate path always returns `CrossValidationReport`.
  `ComparisonReport` (multi-model dict) is not accepted by `project.put`.
- **Final fit:** `pred.skb.make_learner()` freezes the graph into a
  `SkrubLearner`.  `learner.fit({"visits": visits})` trains on all 44 590
  visits.  `learner.predict({"visits": X_test_raw})` runs the same
  drop/encode path on X_test (no `target` column present).
- **Proposed report key:** `"07_dataops"` — names the CV experiment backing
  this submission.
- **No Skore Hub put.** No Kaggle submission. No commit/push.

## Risks / things that could invalidate the result

- **`errors="ignore"` scope:** the `ignore` flag suppresses KeyError for any
  absent column at predict time, not just `target`.  If a feature column were
  accidentally missing from X_test, the drop would silently omit it rather than
  raising an error.  The explicit feature-set equality assert before the graph
  build catches this case.
- **Final fit vs CV fit:** the full-data fit uses more training data than any
  single CV fold, so the model may differ from the CV folds.  CV RMSE remains
  the best available estimate of generalisation; the final fit score cannot be
  measured directly.
- **`project.put` type constraint:** `put` rejects `ComparisonReport`.  The
  DataOps evaluate path always returns `CrossValidationReport`, so this is
  satisfied structurally.  Verified via `isinstance` check in skore source.

## Status

- **State:** done — awaiting review before publication
- **CV RMSE (this run, identical to 07_dataops corrected):** 7.5203 +/- 0.1157,
  GroupKFold(5) by patient_id.  Per-fold deltas vs. 07_dataops reference: all
  within floating-point rounding (< 0.0001).
- **Final fit:** SkrubLearner fit on 44 590 visits.  Fit time not recorded.
- **Submission CSV checks (all passed):**
  - Columns: `Index, target` (correct order)
  - Row count: 11,013 (== X_test == sample_submission)
  - No duplicate Index values
  - No missing Index values
  - All 11,013 predictions are finite
  - Index set matches X_test exactly
  - Row order matches sample_submission
  - Predictions within +/-5 std of training mean (37.5 +/- 16.5):
    min=3.72, max=79.11, mean=36.78, std=14.61
- **CSV path:** `submissions/07_dataops.csv`
- **Proposed Hub report key:** `"07_dataops"` (CrossValidationReport, accepted
  by `project.put`).
- **Publication gated:** `project.put("07_dataops", cv_report)` is commented
  out.  Kaggle upload requires separate approval.
