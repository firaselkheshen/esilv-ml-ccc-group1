# 05_hgbr

## Question / hypothesis

Does `HistGradientBoostingRegressor(random_state=0)` — which handles missing
values natively without imputation — produce a lower mean grouped-CV RMSE than
`Ridge(alpha=1.0)` (mean RMSE 10.5965 ± 0.2388 from 04_grouped_cv) on the
same eight numeric features?

## Motivation

- **Sourcing strategy:** lab-guide (docs/DAY2.md § 4 — direct next step)
- **Source(s):**
  - Day 2 guide step 4: "ON/OFF/LEDD/genetics are often missing; missingness
    is part of the generative process. Ridge had to *fill* those holes with a
    median. Here we keep the holes. […] 'OFF was not measured' can be a signal,
    not a defect."
- **Why this matters:** Ridge uses `SimpleImputer(median)` which replaces
  missing `on`, `off`, `ledd`, `time_since_intake_on`, `time_since_intake_off`
  with central values, erasing the information that "no OFF exam was done."
  HGBR learns a dedicated routing direction at each missing-value split point
  during training. If missingness is informative (e.g. missing OFF often means
  the visit was ON-only), HGBR should capture that signal and improve beyond
  Ridge.

## Method

- **Files touched:** `experiments/05_hgbr.py` only. All prior experiments
  are untouched.
- **Models evaluated:** `DummyRegressor(strategy="mean")`,
  `make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=1.0))`,
  `HistGradientBoostingRegressor(random_state=0)` — exactly as proposed in
  the guide.
- **Feature set:** same eight numeric columns as 02_ridge–04_grouped_cv.
  No imputation step for HGBR (it accepts NaNs natively).
- **Cross-validation:** same `GroupKFold(n_splits=5)` on `patient_id`,
  precomputed from `visits["patient_id"]` using identical logic to
  04_grouped_cv. Patient-overlap verified explicitly for each fold.
- **Evaluation:** `skore.evaluate({"dummy": dummy, "ridge": ridge, "hgbr": hgbr},
  X, y, splitter=cv_splits)` — single `ComparisonReport` so all three models
  share identical folds.
- **Diagnostics:** fit and predict times and permutation importance both
  extracted from the report via `report.reports_["hgbr"].inspection
  .permutation_importance(metric="neg_root_mean_squared_error", seed=0,
  data_source="test")`. Same computed for Ridge for comparison.
- **No submission CSV generated.** No Skore Hub report published.

## Risks / things that could invalidate the result

- **HGBR overfits within grouped folds:** HGBR has more capacity than Ridge
  and could memorise patient-level patterns within a fold's training visits.
  The grouped CV prevents cross-patient leakage. Whether temporal ordering
  within patients creates additional leakage has not been studied here and
  cannot be asserted without further analysis.
- **NaN routing is learned, not guaranteed:** HGBR's NaN handling is
  data-driven. If missingness is random rather than informative, HGBR gains
  nothing over imputation and may perform similarly to Ridge.
- **`random_state=0` fixes reproducibility but not fold stability:** results
  are reproducible; fold-to-fold RMSE spread reflects genuine patient
  heterogeneity, not random seed sensitivity.
- **Unscaled features:** HGBR uses histogram binning, so scale does not
  affect it. This is not a risk but a difference from Ridge worth noting.
- **Comparison with Ridge is within-experiment:** all three models share
  the same precomputed folds, so the RMSE comparison is fair.

## Status

- **State:** done
- **Approved by user on:** 2026-10-14
- **Headline result:** GroupKFold(5) on patient_id, all 5 folds verified
  clean (zero patient overlap). HGBR mean RMSE **7.7520 ± 0.1383** vs. Ridge
  **10.5965 ± 0.2388** vs. Dummy **16.4992 ± 0.3067**. HGBR beats Ridge on
  all 5 folds individually (gain +26.84 % vs. Ridge, +53.02 % vs. Dummy).
  No submission CSV; no Skore Hub report published.
- **Timings (mean across folds, second run):** HGBR fit 0.48 s ± 0.04 s,
  predict 0.024 s ± 0.003 s. Ridge fit 0.059 s ± 0.010 s, predict 0.004 s
  ± 0.002 s. HGBR is ≈8× slower to fit and ≈6× slower to predict than Ridge;
  both are fast enough for this dataset size. (Timings vary across runs.)
- **Permutation importance (neg_root_mean_squared_error, validation data):**
  HGBR ranking (most to least important): `off` (7.48) > `on` (5.22) > `age`
  (2.26) > `age_at_diagnosis` (1.90) > `time_since_intake_on` (0.30) > `ledd`
  (0.06) > `sexM` (0.002) ≈ `time_since_intake_off` (0.000). Ridge ranking:
  `age` (10.00) > `age_at_diagnosis` (7.33) > `off` (4.53) > `on` (1.71) >
  `time_since_intake_on` (0.21) > `time_since_intake_off` (0.004) > `ledd`
  (0.000) > `sexM` (0.000). The two models rely on different features most:
  HGBR's top signal is `off` and `on`; Ridge's top signal (by permutation
  importance, not raw coefficient) is `age` and `age_at_diagnosis`. Values
  are mean decrease in neg_root_mean_squared_error; larger positive = more
  important.
- **Implication for next iteration:** HGBR with native NaN handling
  outperforms Ridge with median imputation — mean RMSE 7.75 vs. 10.60 on the
  same grouped folds. This experiment does not separate the contributions of
  non-linearity and NaN routing; both change simultaneously. The RMSE values
  on these five folds are less dispersed for HGBR (std 0.138) than for Ridge
  (std 0.239). Step 5 (tabular_pipeline with skrub) will test whether adding
  categorical features (`gene`, `cohort`) improves further.
