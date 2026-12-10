# 06_tabular_pipeline

## Question / hypothesis

Does `tabular_pipeline("regressor")` — which adds `cohort`, `gene`, and
`rater_id` to the eight numeric features used in 05_hgbr — reduce mean
grouped-CV RMSE compared with numeric-only HGBR (mean RMSE 7.7520 ± 0.1383)?

## Motivation

- **Sourcing strategy:** lab-guide (docs/DAY2.md § 5 — direct next step)
- **Source(s):**
  - Day 2 guide step 5: "Ridge and the numeric HGBR above never saw `gene` or
    `cohort`: those are strings. This step is how you stop throwing `gene` /
    `cohort` away just because Ridge could not read them."
- **Why this matters:** Prior experiments used only the eight numeric features,
  discarding the three string columns present in the data. `tabular_pipeline`
  encodes them automatically per column, letting HGBR potentially exploit
  cohort membership, genetic mutation status, and rater identity as additional
  signal.

## Method

- **Files touched:** `experiments/06_tabular_pipeline.py` only. All prior
  experiments are untouched.
- **Feature set:**
  - **Removed** (identifiers, not clinical): `Index`, `patient_id`, `target`.
  - **Added vs. 05_hgbr**: `cohort` (2 unique, 0 % missing),
    `gene` (4 unique, 32.4 % missing), `rater_id` (50 unique, 0 % missing).
  - **Retained from 05_hgbr**: `sexM`, `age_at_diagnosis`, `age`, `ledd`,
    `time_since_intake_on`, `time_since_intake_off`, `on`, `off`.
  - Full feature set passed to the model: 11 columns (8 numeric + 3 string).
- **Model:** `tabular_pipeline("regressor").set_params(
  tablevectorizer__high_cardinality__random_state=0,
  histgradientboostingregressor__random_state=0)` (skrub 0.11.0).
  Structure: `Pipeline([TableVectorizer(low_cardinality=ToCategorical(),
  high_cardinality=StringEncoder(random_state=0), cardinality_threshold=40),
  HistGradientBoostingRegressor(random_state=0,
  categorical_features="from_dtype")])`.
  Both `random_state` values fixed to 0 so the experiment is reproducible
  across runs. `StringEncoder` is non-deterministic by default (random
  projection); `HistGradientBoostingRegressor` uses random subsampling.
  Expected encoder routing (based on cardinality probe):
  - `cohort` (2 unique) → `ToCategorical` → pandas category → HGBR native
  - `gene` (4 unique, with NaN) → `ToCategorical` → pandas category → HGBR native
  - `rater_id` (50 unique, above threshold=40) → `StringEncoder`
  - numeric columns → `PassThrough` (NaNs preserved for HGBR)
- **HGBR parameters inside tabular_pipeline:**
  `random_state=0` (set via `set_params`); `categorical_features="from_dtype"`
  (set by `tabular_pipeline` automatically). Both HGBR and StringEncoder have
  their randomness fixed, making the pipeline fully reproducible.
- **Cross-validation:** same `GroupKFold(n_splits=5)` on `patient_id`,
  precomputed with identical logic to 04_grouped_cv / 05_hgbr. All
  preprocessing and encoding learned on each fold's training data only
  (sklearn pipeline contract).
- **Evaluation:** `skore.evaluate({"hgbr_numeric": hgbr_numeric,
  "tabular": model}, X_full, y, splitter=cv_splits)` — single
  `ComparisonReport`, both models on identical folds. `hgbr_numeric` is
  re-evaluated here for direct within-experiment comparison.
- **No submission CSV generated.** No Skore Hub report published.

## Risks / things that could invalidate the result

- **Multiple simultaneous changes:** tabular_pipeline differs from 05_hgbr in
  two ways at once — feature set (+3 columns) and encoder type (ToCategorical /
  StringEncoder vs. no encoding). HGBR `random_state=0` is now the same in
  both models. Any measured RMSE difference cannot be attributed to a single
  change.
- **StringEncoder for rater_id:** rater_id (50 raters) is compressed into
  a small numeric embedding. If rater effect is large this could help;
  if rater identity is orthogonal to patient disease state it adds noise.
- **gene missing 32.4 %:** NaN in a category column is handled by HGBR's
  native missing-value routing when `ToCategorical` is used, provided pandas
  category dtype preserves NaN. Verify in the fitted pipeline.
- **Fold-to-fold variance:** with only 5 folds, a difference of < 0.1 RMSE
  points is within the fold-level spread and should not be over-interpreted.

## Status

- **State:** done
- **Approved by user on:** 2026-10-14
- **Headline result:** Tabular pipeline mean RMSE **7.5323 ± 0.1086** vs.
  numeric HGBR **7.7520 ± 0.1383** on the same GroupKFold(5) folds. Both
  random states fixed to 0 (StringEncoder + HGBR); results are reproducible.
  Tabular pipeline beats numeric HGBR on all 5 folds; gain **+2.83 %** (mean
  delta −0.2197). No submission CSV; no Skore Hub report published.
- **Per-fold paired deltas (tabular − numeric):** −0.2619, −0.2704, −0.2054,
  −0.1612, −0.1996. Mean −0.2197, std of deltas ≈ 0.041 (ddof=0). The
  improvement is consistent in direction across all five folds, with a spread
  of about ±0.041 around the mean.
- **Encoder assignments (TableVectorizer fitted on full training data):**
  - 8 numeric columns → `PassThrough` (1 output each; NaNs preserved)
  - `cohort` (2 unique, cardinality < 40) → `ToCategorical` (1 output)
  - `gene` (4 unique, cardinality < 40) → `ToCategorical` (1 output)
  - `rater_id` (50 unique, cardinality ≥ 40) → `StringEncoder` (30 outputs)
  - Total output width: 11 inputs → 40 columns fed to HGBR
- **Timings (mean across folds):** Tabular fit 2.2 s ± 0.13 s, predict
  0.23 s ± 0.04 s; numeric HGBR fit 0.54 s ± 0.12 s, predict 0.03 s ± 0.009 s.
  Tabular is ≈4× slower to fit and ≈8× slower to predict than numeric HGBR.
  The pipeline includes `TableVectorizer` (encoding step), `StringEncoder`
  (embedding rater_id), and HGBR; the timing overhead likely comes from the
  encoding step, though this has not been measured individually.
- **Implication for next iteration:** Adding `cohort`, `gene`, and `rater_id`
  via tabular_pipeline yields a consistent −0.22 RMSE improvement on these
  five folds (all deltas negative, spread ≈ 0.044). The comparison changes
  two things simultaneously — feature set and encoding — so the individual
  contributions cannot be separated here. The fold-to-fold std is also smaller
  for the tabular pipeline (0.109 vs. 0.138).
