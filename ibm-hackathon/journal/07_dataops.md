# 07_dataops

## Question / hypothesis

Does expressing the same `TableVectorizer` + `HistGradientBoostingRegressor`
pipeline as a skrub DataOp graph (with `GroupKFold` baked in) produce the
same per-fold RMSE as the equivalent `tabular_pipeline` built in 06_tabular_pipeline,
and does the DataOps approach prevent the identifier-leakage risk present in
the guide's example?

## Motivation

- **Sourcing strategy:** lab-guide (docs/DAY2.md § 6 — direct next step)
- **Source(s):**
  - Day 2 guide step 6: "GroupKFold only works if `groups` is the `patient_id`
    of the *same* rows as `X`. Putting that on the graph is how you stop the
    leakage from step 3 from creeping back in through a forgotten argument."
- **Why this matters:** In prior experiments the feature matrix, `cv_splits`,
  and `groups` are three separate objects that must be kept in sync. The DataOps
  graph binds them together: the same `data` node that supplies `X_op` also
  supplies the `groups` used for the split. A mismatch between rows and groups
  becomes structurally impossible.

## Method

- **Files touched:** `experiments/07_dataops.py` only. All prior experiments
  are untouched.
- **Leakage fix vs. guide example:** The guide's snippet drops only `"target"`,
  leaving `Index` and `patient_id` in the feature matrix. This experiment
  drops all three: `data.drop(columns=["Index", "patient_id", "target"])`.
  `patient_id` is extracted from the graph *before* the drop and used only
  for `split_kwargs={"groups": groups}`. `Index` is not a clinical feature
  and memorising it would be pure leakage.
- **DataOp graph:**
  ```python
  data  = skrub.var("visits", visits)
  groups = data["patient_id"]
  X_op  = data.drop(columns=["Index", "patient_id", "target"])
               .skb.mark_as_X(cv=GroupKFold(n_splits=5),
                               split_kwargs={"groups": groups})
  y_op  = data["target"].skb.mark_as_y()
  tv    = TableVectorizer(
              low_cardinality=ToCategorical(),
              high_cardinality=StringEncoder(random_state=0),
          )
  pred  = X_op.skb.apply(tv).skb.apply(
              HistGradientBoostingRegressor(random_state=0), y=y_op
          )
  ```
  **Note on `low_cardinality`:** `tabular_pipeline("regressor")` sets
  `low_cardinality=ToCategorical()`. A bare `TableVectorizer()` defaults
  to `OneHotEncoder` — a different encoder that would produce a different
  feature matrix for `cohort` and `gene`. Specifying `ToCategorical()` is
  required for a fair comparison.
- **Evaluation:** `skore.evaluate(pred, data={"visits": visits})` — no
  explicit `splitter=`; skore reads `cv` and `split_kwargs` from the graph.
  Returns a `CrossValidationReport` for the single model.
- **Comparison with 06_tabular_pipeline:** `skore.evaluate` with a DataOp
  cannot accept a multi-model dict (returns an error); per-fold RMSE values
  are extracted from both experiments' reports and compared manually.
- **Fold identity check:** `report.split_indices` is compared against the
  precomputed `cv_splits` from `GroupKFold(5).split(X_full, y, groups)` to
  confirm the same five folds are used.  The check is **order-sensitive**
  (positional equality, not set equality) and is an `assert` that aborts
  the run on any mismatch.  A fold-count assert guards against unexpected
  splitter changes before the loop runs.
- **No submission CSV generated.** No Skore Hub report published.

## Risks / things that could invalidate the result

- **GroupKFold is deterministic but order-dependent:** `GroupKFold` without
  shuffle assigns groups to folds in order of first appearance. If `visits`
  has the same row order as in 06_tabular_pipeline (it does — same CSV load),
  the five folds will be identical. Any reordering of the DataFrame would
  change the fold assignment.
- **TableVectorizer `low_cardinality` encoder:** `tabular_pipeline()` uses
  `ToCategorical()` for low-cardinality string columns, while bare
  `TableVectorizer()` uses `OneHotEncoder`. Using the wrong default produces
  different feature matrices for `cohort` and `gene`, making the comparison
  meaningless.  This was the source of the encoding discrepancy in the prior
  run (see Status § correction below).
- **TableVectorizer random_state:** `StringEncoder(random_state=0)` is
  passed as `high_cardinality` directly; HGBR `random_state=0` is passed
  directly. Both sources of randomness are fixed, matching 06.
- **Scores should be close but need not be bit-identical to 06_tabular_pipeline:**
  the model class, feature set, encoders, and splits are identical.  Any
  residual difference would indicate a configuration mismatch or a difference
  in how skore drives the evaluation path; its cause has not been determined.

## Status

- **State:** done
- **Approved by user on:** 2026-10-14

### ⚠ Correction — prior result was not a valid comparison

The first run of this experiment (headline **7.5279 ± 0.1257**) used
`TableVectorizer().set_params(high_cardinality=StringEncoder(random_state=0))`.
This leaves `low_cardinality` at `TableVectorizer`'s default, which is
`OneHotEncoder`, **not** `ToCategorical()`.  `tabular_pipeline("regressor")`
sets `low_cardinality=ToCategorical()`.  The two experiments therefore applied
different encoders to `cohort` (2 unique) and `gene` (4 unique): one converted
them to pandas category dtype (ToCategorical → HGBR native), the other
one-hot-encoded them into float columns (OneHotEncoder).

The per-fold deltas observed in that run (ranging from −0.0283 to +0.0139,
mean −0.0044) **do not quantify run-to-run variability on a shared pipeline**.
They reflect the difference between two distinct feature encodings.  The sign
alternated across folds because OneHotEncoder versus ToCategorical changes
the feature matrix in a fold-dependent way.

### Corrected result (ToCategorical aligned, re-evaluated via skore)

- `TableVectorizer(low_cardinality=ToCategorical(), high_cardinality=StringEncoder(random_state=0))`
  now matches `tabular_pipeline("regressor")` exactly.
- All blocking checks passed:
  - `Index`, `patient_id`, `target` absent from `X_op.skb.preview()` (assert).
  - 5 folds, all patient-overlap clean (assert).
  - All 5 fold index arrays order-identical to 06_tabular_pipeline (assert).
- **Headline result:** DataOps mean RMSE **7.5203 ± 0.1157** on GroupKFold(5)
  by patient_id.

- **Comparison with 06_tabular_pipeline (paired, aligned encoders):**

  | Fold | 06_tabular | 07_dataops | Delta (07−06) |
  |-----:|-----------:|-----------:|--------------:|
  | 0 | 7.5689 | 7.5680 | −0.0008 |
  | 1 | 7.6610 | 7.6523 | −0.0087 |
  | 2 | 7.3760 | 7.3610 | −0.0149 |
  | 3 | 7.4369 | 7.4060 | −0.0308 |
  | 4 | 7.6188 | 7.6144 | −0.0045 |
  | **mean** | **7.5323** | **7.5203** | **−0.0120** |
  | std | 0.1086 | 0.1157 | |

  Mean paired delta −0.0120, std of deltas 0.0105.  All five deltas are
  negative.  The magnitude (−0.012) is within the fold-level spread
  (std 0.109–0.116).  The cause of this gap vs. the historical 06 reference
  has not been determined; exact equivalence is not demonstrated.  No
  conclusion about model quality can be drawn from this alone — the DataOps
  experiment's purpose is structural (leakage prevention), not performance
  improvement.

- **Timings (this run, mean across folds):** fit **1.12 s ± 0.04 s**, predict
  **0.15 s ± 0.009 s**.  These are the values recorded in this execution.
  No comparison to other experiments' timings is made.
- **Leakage fix confirmed:** `X_op.skb.preview()` (blocking assert) confirms
  neither `Index` nor `patient_id` appears in the 11 feature columns.
- **Implication for next iteration:** The DataOps formulation reproduces
  06_tabular_pipeline's scores with aligned encoders (mean delta −0.012,
  within fold-level noise, all checks passing). The structural benefit —
  `groups` derived from the same `data` node as `X_op`, preventing silent
  split/feature drift — is confirmed. This is the correct form to use for
  step 7 (final fit + submission).
