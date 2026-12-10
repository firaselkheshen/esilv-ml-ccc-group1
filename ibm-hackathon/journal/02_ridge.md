# 02_ridge

## Question / hypothesis

Does a Ridge regression on the eight numeric clinical features (`sexM`,
`age_at_diagnosis`, `age`, `ledd`, `time_since_intake_on`,
`time_since_intake_off`, `on`, `off`) beat the dummy RMSE of 16.4779
when evaluated with the same random 20 % row holdout?

## Motivation

- **Sourcing strategy:** lab-guide (docs/DAY2.md § 1 — forced next step)
- **Source(s):**
  - Day 2 guide step 1: "Numeric clinical variables may carry a simple
    additive signal. Ridge is a first check that the numbers matter
    at all."
- **Why this matters:** The dummy experiment confirmed the RMSE floor is
  ≈ 16.48. `on` and `off` correlate with the target at r = 0.67 and r = 0.87
  (EDA). The most-missing feature is `time_since_intake_off` (≈ 79 %), followed
  by `time_since_intake_on` (≈ 46 %), `off` (≈ 42 %), and `on` (≈ 30 %).
  A linear model over the same eight numeric features is the minimal step to
  turn that correlation into actual predictive power and establish whether a
  linear signal alone is exploitable.

## Method

- **Files touched:** `experiments/02_ridge.py` only (self-contained script;
  no shared `src/` module yet).
- **Change versus baseline (01_dummy):**
  - Estimator swapped from `DummyRegressor(strategy="mean")` to
    `make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=1.0))`.
  - `SimpleImputer` fills NaNs (median per feature) before Ridge, which
    cannot handle missing values.
  - Same eight numeric feature columns as 01_dummy.
  - Comparison report built with
    `skore.evaluate({"dummy": dummy, "ridge": ridge}, X, y, splitter=split)`
    so both models are scored on exactly the same rows.
  - Ridge coefficients extracted and printed for the workbook questions.
  - **No submission CSV generated** (`submissions/02_ridge.csv` not yet written)
    and **no report published to Skore Hub** — both await team sign-off.
- **Cross-validation:** a single 80/20 row holdout, `random_state=42`, passed
  explicitly as `splitter=[(idx_train, idx_test)]`. Both dummy and Ridge share
  this identical split (8 918 holdout rows). This differs from the Day 1
  protocol (skore's internal default split, different random state) — scores
  are not directly comparable across days, but the dummy/Ridge comparison
  within this experiment is perfectly like-for-like.
  Note: this protocol leaks patient rows (a patient's visits can appear on
  both sides) — grouped CV is introduced in step 3.
- **Out of scope for this experiment:** grouped CV, categorical features
  (`gene`, `cohort`), HGBR, skrub DataOps — all introduced in later steps.

## Risks / things that could invalidate the result

- **Row leakage**: the same patient's visits can appear on both sides of the
  80/20 split. Ridge can partly memorise individual patients' scores rather than
  generalising to unseen patients. The observed gain of 35.64 % must be confirmed
  by patient-grouped CV (step 3) before drawing conclusions about real-world
  performance.
- **Median imputation hides missingness signal**: `time_since_intake_off`
  (≈ 79 %), `time_since_intake_on` (≈ 46 %), `off` (≈ 42 %), `ledd` (≈ 37 %),
  and `on` (≈ 30 %) are filled with their medians. This removes the information
  that "no OFF exam was done" carries. HGBR in step 4 tests whether keeping
  the holes is better.
- **Unscaled features — regularisation and coefficient interpretation**: Ridge's
  L2 penalty shrinks coefficients in the *coefficient* space, not the *effect*
  space. A feature with a large numeric range (e.g. `age` 0–100) needs a
  smaller coefficient to produce the same prediction shift as a narrow-range
  feature (e.g. `sexM` 0–1). Ridge therefore shrinks large-range coefficients
  less aggressively, which can alter which features are regularised away. Raw
  coefficient magnitudes cannot be used to rank feature importance; a proper
  ranking requires either scaled inputs or permutation importance.

## Status

- **State:** done
- **Approved by user on:** 2026-10-14
- **Headline result:** Dummy RMSE 16.5721, Ridge RMSE 10.6657 — apparent gain **−35.64 %** (80/20 holdout, random_state=42, both models on identical rows). Dummy differs from the Day 1 reference (16.4779) by 0.0942 because different random states were used; the within-experiment dummy/Ridge comparison is valid. No submission CSV and no Skore Hub report published.
- **Implication for next iteration:** Ridge reduces the dummy's error by ≈ 36 % under a row holdout, confirming a linear signal in the numeric features. The gain is likely optimistic due to patient row leakage; step 3 (GroupKFold) will give the honest grouped estimate. Features are unscaled, so raw coefficients (`time_since_intake_on` +1.72, `age` +1.08, …) reflect units and regularisation bias rather than pure importance.
