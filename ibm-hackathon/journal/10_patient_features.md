# 10_patient_features — Patient-level aggregates + per-patient linear trend

## Question / hypothesis
Per-patient summary statistics (visit count, off/on mean/median/min/max/std) and a per-patient linear fit of off (and on) against time_since_diagnosis will give the model each visit's context within its patient's trajectory, capturing inter-patient variability and the progression slope that a per-visit model misses.

## Motivation
The target is a **patient-level trajectory**. The current models treat each visit independently. Knowing that a patient's off readings usually sit around 45 (their personal mean) and are trending up at +0.8 per year is a very strong prior for any single visit's prediction. These features use only X columns (off, on, age, age_at_diagnosis) and are computed per-patient within train; at test time they are computed from X_test alone — no target leakage.

## Method
Features computed by grouping on `patient_id`, then merged back by visit:
- `pt_visit_count`: number of visits for that patient
- For `off` and `on` separately: `pt_{col}_mean`, `pt_{col}_median`, `pt_{col}_min`, `pt_{col}_max`, `pt_{col}_std`, `pt_{col}_n` (count of non-NaN measurements)
- Per-patient linear fit of `off` (and `on`) against `time_since_diagnosis = age - age_at_diagnosis`:
  - `pt_off_slope`, `pt_off_intercept`, `pt_off_fit_at_visit` (fitted value at this visit's time_since_diagnosis)
  - Same for `on`
  - For patients with 0 non-NaN values: intercept = NaN, slope = 0, fit = NaN
  - For patients with exactly 1 non-NaN value: slope = 0, intercept = that value, fit = that value

All features are computed inside each training fold (to avoid leakage from the validation patients' statistics). A `FunctionTransformer` wrapper or a custom `BaseEstimator` handles the fit/transform contract.

Model: HGBR (same `HistGradientBoostingRegressor(random_state=0)`), using the 09 feature set + these new patient aggregates.

Evaluation: GroupKFold(5) on patient_id. Compare vs. 09 (and 08 baseline).

Hub key: `10_patient_features`. Submission CSV if gain > fold std.

## Risks
- Patient aggregates computed on the training fold contain all training visits for that patient including earlier and later ones — this is valid (no target used) but the mean off of a patient seen many times is a strong feature that compresses the signal.
- Patients in X_test are unseen: their aggregates are computed from X_test rows only — if a test patient has only 1–2 visits the statistics are noisy.
- The linear fit for patients with few visits (0 or 1 measured) will be noisy/zero — handle explicitly.

## Status
- State: planned
- Approved by user on: —
- Headline result: —
- Implication for next iteration: —
